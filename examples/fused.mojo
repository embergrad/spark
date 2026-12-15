"""A single map kernel for a square followed by an increment."""
from std.ffi import external_call
from ember import Device, Tensor
from ember.ops import map
from ember.tensor._gpu import gpu_context


def square_plus_one[d: DType, w: Int](x: SIMD[d, w]) -> SIMD[d, w]:
    return x * x + 1


def check(status: Int32) raises:
    if status != 0:
        raise Error("Spark API failed with status ", status)


def main() raises:
    var gpu = Device.gpu()
    var host = Tensor[DType.float32](64, 64)
    for i in range(64):
        for j in range(64):
            host[i, j] = Float32(i - j)
    var x = host.to(gpu)
    gpu_context(gpu).synchronize()
    check(external_call["spark_start", Int32]())
    check(external_call["spark_push", Int32](UInt64(4)))
    var result = map[square_plus_one[DType.float32, ...]](x)
    check(external_call["spark_pop", Int32]())
    gpu_context(gpu).synchronize()
    check(external_call["spark_stop", Int32]())
    var out = result.cpu()
    for i in range(64):
        for j in range(64):
            if out[i, j] != Float32((i - j) * (i - j) + 1):
                raise Error("Incorrect output at ", i, ", ", j)
