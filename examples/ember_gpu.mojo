"""External Spark ranges over Ember operations and a CUDA graph replay."""

from std.ffi import external_call
from std.sys import argv
from std.time import perf_counter_ns

from ember import Device, Tensor, matmul_into, relu_
from ember.tensor import capture
from ember.tensor._gpu import gpu_context

comptime N = 512
comptime T = Tensor[DType.float32]


def check(status: Int32) raises:
    if status != 0:
        raise Error("Spark API failed with status ", status)


def verify(result: T) raises:
    var host = result.cpu()
    for i in range(N):
        for j in range(N):
            var expected = Float32(N if j % 2 == 0 else 0)
            if host[i, j] != expected:
                raise Error("Incorrect output at ", i, ", ", j)


def main() raises:
    var args = argv()
    if len(args) != 3 or (args[1] != "control" and args[1] != "trace"):
        raise Error("usage: ember_gpu {control|trace} iterations")
    var tracing = args[1] == "trace"
    var iterations = Int(args[2])
    if iterations <= 0:
        raise Error("Expected positive iteration count")

    var gpu = Device.gpu()
    var a = T.zeros([N, N], gpu)
    a.fill(1)
    var weights = T(N, N)
    for i in range(N):
        for j in range(N):
            weights[i, j] = Float32(1 if j % 2 == 0 else -1)
    var b = weights.to(gpu)
    var eager = T.zeros([N, N], gpu)
    var replayed = T.zeros([N, N], gpu)
    matmul_into(eager, a, b)
    relu_(eager)
    gpu_context(gpu).synchronize()

    def step() raises {imm a, imm b, imm replayed}:
        var dst = replayed.view()
        matmul_into(dst, a, b)
        relu_(dst)

    var graph = capture(gpu, step)
    graph.replay()
    gpu_context(gpu).synchronize()
    # Clear warmup outputs so a skipped submission cannot pass verification.
    eager.fill(0)
    replayed.fill(0)
    gpu_context(gpu).synchronize()

    var setup = perf_counter_ns()
    if tracing:
        check(external_call["spark_start", Int32]())
    var start = perf_counter_ns()
    for _ in range(iterations):
        if tracing:
            check(external_call["spark_push", Int32](UInt64(1)))
        matmul_into(eager, a, b)
        if tracing:
            check(external_call["spark_pop", Int32]())
            check(external_call["spark_push", Int32](UInt64(2)))
        relu_(eager)
        if tracing:
            check(external_call["spark_pop", Int32]())
            check(external_call["spark_push", Int32](UInt64(3)))
        graph.replay()
        if tracing:
            check(external_call["spark_pop", Int32]())
    gpu_context(gpu).synchronize()
    var stop = perf_counter_ns()
    if tracing:
        check(external_call["spark_stop", Int32]())

    var done = perf_counter_ns()
    verify(eager)
    verify(replayed)
    print(
        args[1], "iterations", iterations, "elapsed_ns", stop - start,
        "setup_ns", start - setup, "stop_ns", done - stop, "verified",
    )
