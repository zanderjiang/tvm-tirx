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
from tvm_tirx.script import tirx as T
from tvm_tirx.support.nvcc import get_cuda_version
from tvm_tirx.sym import Analyzer


@pytest.mark.parametrize("dtype", ("float16", "bfloat16", "float32", "float64"))
def test_float_equations_survive_source_and_analyzer(dtype):
    x = ir.Var("x", dtype)
    zero = ir.const(0.0, dtype)
    analyzer = Analyzer()
    for expression, op in (
        (x * zero, ir.prim.Mul),
        (x + zero, ir.prim.Add),
        (x - x, ir.prim.Sub),
        (x / x, ir.prim.Div),
    ):
        assert isinstance(expression, op)
        assert tvm_ffi.structural_equal(analyzer.simplify(expression), expression)
    index = ir.Var("index", "int32")
    assert int(analyzer.simplify(index * 0)) == 0


def compile_strict(target_format):
    if not shutil.which("nvcc") or get_cuda_version() < (12, 8):
        pytest.skip("Blackwell code generation requires NVCC 12.8+")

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

    config = {
        "arch": "sm_100a",
        "compiler": "nvcc",
        "target_format": target_format,
        "nvcc": ["-O3", "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true"],
    }
    target = tx.target.Target(
        {"kind": "cuda", "arch": "sm_100a", "backend_config": {"cuda": config}}
    )
    lower = tvm_ffi.get_global_func("tirx.backend.cuda.transform.LowerStrictFloat")
    return tx.compile(lower()(tx.IRModule({"main": arithmetic})), target=target, pipeline="tirx")


def test_blackwell_ptx_preserves_multiply_zero():
    ptx = compile_strict("ptx").mod.imports[0].inspect_source("ptx")
    assert ".target sm_100a" in ptx and "mul.rn.f32" in ptx


@pytest.mark.gpu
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
