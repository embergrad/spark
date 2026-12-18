"""Exercise the label ABI with real CUPTI launches, independently of Ember."""

import ctypes as c
import os
import tempfile
from pathlib import Path

from validate import read_trace


def check(status):
    if status:
        raise RuntimeError(f"Native call failed with status {status}")


def run(collector, trace):
    cuda = c.CDLL("libcuda.so.1")
    ctx, module, kernel = (c.c_void_p() for _ in range(3))
    check(cuda.cuInit(0))
    check(cuda.cuDevicePrimaryCtxRetain(c.byref(ctx), 0))
    check(cuda.cuCtxSetCurrent(ctx))
    ptx = b".version 7.0\n.target sm_80\n.address_size 64\n.visible .entry tiny(){ ret; }\n"
    check(cuda.cuModuleLoadData(c.byref(module), ptx))
    check(cuda.cuModuleGetFunction(c.byref(kernel), module, b"tiny"))

    os.environ["SPARK_TRACE"] = str(trace)
    # This explicit ID is the default hash of compile.occupied.
    os.environ["SPARK_NAMES"] = "1074507996=manual,3=graph_replay"
    spark = c.CDLL(str(collector))
    register = spark.spark_register_name
    register.argtypes = [c.c_char_p, c.c_uint64]
    register.restype = c.c_uint64
    spark.spark_push.argtypes = [c.c_uint64]

    def name(label):
        value = label.encode()
        return register(value, len(value))

    def launch(operation):
        check(spark.spark_push(operation))
        check(cuda.cuLaunchKernel(kernel, 1, 1, 1, 1, 1, 1, 0, None, None, None))
        check(spark.spark_pop())

    for invalid in [
        b"",
        b"\x80",
        b"\xc0\x80",
        b"\xe2",
        b"\xed\xa0\x80",
        b"\xf4\x90\x80\x80",
        b"x" * 1025,
    ]:
        assert register(invalid, len(invalid)) == 0
    assert register(None, 1) == 0
    assert name("x" * 1024)
    assert name("compile.test") == 1523461044
    first = name("compile.occupied")
    assert first == 1074507997
    check(spark.spark_start())
    assert first == name("compile.occupied")
    special = 'compile.λ🚀"\\\n\x00tab\t'
    late = name(special)
    assert 2**30 <= late < 2**31
    # Distinct names with the same 30-bit hash, including a repeated lookup.
    assert name("compile.fnadi4o6") == 1598644453
    assert name("compile.fn-ecyyzb") == name("compile.fn-ecyyzb") == 1598644454
    expected = [
        (1074507996, "manual"),
        (first, "compile.occupied"),
        (late, special),
        (3, "graph_replay"),
    ]
    for operation, _ in expected:
        launch(operation)
    check(cuda.cuCtxSynchronize())
    check(spark.spark_stop())
    check(cuda.cuModuleUnload(module))
    check(cuda.cuDevicePrimaryCtxRelease_v2(0))
    events, _ = read_trace(trace)
    assert [(k["external_id"], k["operation"]) for k in events] == expected
    print(
        "Verified 4 labeled kernels, early and late registration, collisions and UTF-8"
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        run(
            Path(__file__).resolve().with_name("libspark.so"), Path(tmp) / "trace.jsonl"
        )
