"""Fit a trainable tensor to a ReLU projection, alternating eager and replay."""

from std.ffi import external_call
from std.sys import argv
from std.sys.defines import get_defined_int

from ember import Device, Tensor, matmul_into, relu_
import ember.autograd as ag
from ember.nn.param import Parameter, ParamRef
from ember.optim import SGD
from ember.tensor import capture
from ember.tensor._gpu import gpu_context

comptime TRACEABLE = get_defined_int["EMBER_SPARK", 0]() == 1
comptime F32 = DType.float32
comptime T = Tensor[F32]
comptime N = 16


def check(status: Int32) raises:
    if status != 0:
        raise Error("Spark session or step failed with status ", status)


def main() raises:
    var args = argv()
    var trace = len(args) == 2 and args[1] == "trace"
    if len(args) != 2 or (not trace and args[1] != "control"):
        raise Error("usage: auto {control|trace}")
    if trace and not TRACEABLE:
        raise Error("Rebuild with -D EMBER_SPARK=1 to trace")

    var gpu = Device.gpu()
    var x = T.zeros([N, N], gpu)
    x.fill(1)
    var host = T(N, N)
    for i in range(N):
        for j in range(N):
            host[i, j] = Float32(1 if j % 2 == 0 else -1) / N
    var w = host.to(gpu)
    var target = T.zeros([N, N], gpu)
    var p = Parameter[F32](T.zeros([N, N], gpu))
    var param = ParamRef[F32](p)
    var opt = SGD[F32]([param.copy()], lr=64)
    var tape = ag.Tape[F32]()

    def train() raises {mut opt, mut tape, imm x, imm w, imm target, imm param}:
        opt.zero_grad()
        var y = target.view()
        matmul_into(y, x, w)
        relu_(y)
        var prediction = tape.param(param)
        var goal = tape.input(y^)
        var loss = ag.mse(tape, prediction, goal)
        tape.backward(loss)
        opt.step()
        tape.reset()

    train()
    gpu_context(gpu).synchronize()
    var graph = capture(gpu, train)
    graph.replay()
    p.value.fill(0)
    gpu_context(gpu).synchronize()

    comptime if TRACEABLE:
        if trace:
            check(external_call["spark_start", Int32]())
    for step in range(1, 5):
        comptime if TRACEABLE:
            if trace:
                check(external_call["spark_step_push", Int32](UInt64(step)))
        try:
            if step % 2 == 1:
                train()
            else:
                graph.replay()
        finally:
            comptime if TRACEABLE:
                if trace:
                    check(external_call["spark_step_pop", Int32]())
    gpu_context(gpu).synchronize()
    comptime if TRACEABLE:
        if trace:
            check(external_call["spark_stop", Int32]())

    # SGD halves the distance to the target on every step (2 * lr / N²).
    var result = p.value.cpu()
    for i in range(N):
        for j in range(N):
            var expected = Float32(0.9375 if j % 2 == 0 else 0.0)
            if result[i, j] != expected:
                raise Error("Unexpected trained value at ", i, ", ", j)
    print(args[1], "verified all 256 parameters after 4 SGD steps")
