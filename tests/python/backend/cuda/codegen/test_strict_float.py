# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
"""Exercise native float equations and their CUDA lowering without an application pipeline."""

import shutil

import numpy as np
import pytest
import tvm_ffi

import tvm_tirx as tx
from tvm_tirx import ir
from tvm_tirx.backend.cuda.transform import LowerStrictFloat, strict_float_enabled
from tvm_tirx.script import tirx as T
from tvm_tirx.support.nvcc import get_cuda_version
from tvm_tirx.sym import Analyzer

STRICT_FLOAT = strict_float_enabled()
requires_strict = pytest.mark.skipif(not STRICT_FLOAT, reason="requires TVM_TIRX_STRICT_FLOAT=ON")


@pytest.mark.skipif(STRICT_FLOAT, reason="requires the default compiler")
def test_default_build_rejects_strict_lowering():
    assert (
        tvm_ffi.get_global_func("tirx.backend.cuda.transform.LowerStrictFloat", allow_missing=True)
        is None
    )
    with pytest.raises(RuntimeError, match="TVM_TIRX_STRICT_FLOAT=ON"):
        LowerStrictFloat()


@requires_strict
@pytest.mark.parametrize("dtype", ("float16", "bfloat16", "float32", "float64"))
def test_float_equations_survive_source_and_analyzer(dtype):
    x = ir.Var("x", dtype)
    zero = ir.const(0.0, dtype)
    analyzer = Analyzer()
    for expression, source in (
        (x * zero, ir.prim.Mul(x, zero)),
        (x + zero, ir.prim.Add(x, zero)),
        (x - x, ir.prim.Sub(x, x)),
        (x / x, ir.prim.Div(x, x)),
    ):
        assert isinstance(expression, type(source))
        assert tvm_ffi.structural_equal(expression, source)
        assert tvm_ffi.structural_equal(analyzer.simplify(expression), source)


def test_integer_index_optimizations():
    analyzer = Analyzer()
    index = ir.Var("index", "int32")
    assert int(analyzer.simplify(index * 0)) == 0
    assert tvm_ffi.structural_equal(analyzer.simplify(index + 0), index)
    assert int(analyzer.simplify(index - index)) == 0
    assert tvm_ffi.structural_equal(analyzer.simplify(index // 1), index)


def blackwell_target(target_format):
    if not shutil.which("nvcc") or get_cuda_version() < (12, 8):
        pytest.skip("Blackwell code generation requires NVCC 12.8+")
    config = {
        "arch": "sm_100a",
        "compiler": "nvcc",
        "target_format": target_format,
        "nvcc": ["-O3", "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true"],
    }
    return tx.target.Target({"kind": "cuda", "arch": "sm_100a", "backend_config": {"cuda": config}})


def test_cuda_constant_emission():
    target = blackwell_target("ptx")

    @T.function
    def literals(
        d: T.Tensor((1,), "float64"), h: T.Tensor((1,), "float16"), b: T.Tensor((1,), "bfloat16")
    ):
        with T.launch_thread("blockIdx.x", 1):
            with T.launch_thread("threadIdx.x", 1):
                d[0] = T.float64(2.0**-60)
                h[0] = T.float16(1.5)
                b[0] = T.bfloat16(1.5)

    source = (
        tx.compile(tx.IRModule({"main": literals}), target=target, pipeline="tirx")
        .mod.imports[0]
        .inspect_source()
    )
    if STRICT_FLOAT:
        assert "0x1p-60" in source
        assert "__double2half(0x1.8p+0)" in source
        assert "__double2bfloat16(0x1.8p+0)" in source
    else:
        assert "0.000000000000000" in source
        assert "__float2half_rn(0x1.8p+0f" in source
        assert "__float2bfloat16_rn(0x1.8p+0f" in source


def compile_strict(target_format):
    target = blackwell_target(target_format)

    @T.function
    def arithmetic(
        x: T.Tensor((32,), "float32"),
        y: T.Tensor((32,), "float32"),
        small: T.Tensor((32,), "float64"),
    ):
        with T.launch_thread("blockIdx.x", 1):
            with T.launch_thread("threadIdx.x", 32) as lane:
                y[lane] = x[lane] * T.float32(0.0)
                small[lane] = T.float64(2.0**-60)

    return tx.compile(
        LowerStrictFloat()(tx.IRModule({"main": arithmetic})), target=target, pipeline="tirx"
    )


@requires_strict
def test_blackwell_ptx_preserves_multiply_zero():
    ptx = compile_strict("ptx").mod.imports[0].inspect_source("ptx")
    assert ".target sm_100a" in ptx and "mul.rn.f32" in ptx


@pytest.mark.gpu
@requires_strict
def test_blackwell_signed_zero_and_small_literal():
    dev = tx.cuda()
    if not dev.exist or dev.compute_version != "10.0":
        pytest.skip("requires an SM100 device")
    x = np.tile(np.array([-1.0, +1.0, np.inf, -np.inf], dtype="float32"), 8)
    y = tx.runtime.empty((32,), "float32", dev)
    small = tx.runtime.empty((32,), "float64", dev)
    compile_strict("cubin")(tx.runtime.tensor(x, dev), y, small)
    result = y.numpy().reshape(-1, 4)
    assert np.all(result[:, :2].view("uint32") == np.array([0x80000000, 0], dtype="uint32"))
    assert np.isnan(result[:, 2:]).all()
    assert np.all(small.numpy() == 2.0**-60)
