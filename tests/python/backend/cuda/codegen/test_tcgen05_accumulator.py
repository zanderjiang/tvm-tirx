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
"""Inspect the K slices and accumulator operand of a split SM100 MMA tile."""

import shutil

import pytest
import tvm_ffi

import tvm_tirx as tvm
from tvm_tirx.backend.cuda.layout import mma_shared_layout, tmem_datapath_layout
from tvm_tirx.backend.cuda.ptx import instruction_forms
from tvm_tirx.backend.cuda.ptx.table import operand_layout
from tvm_tirx.script import tirx as T
from tvm_tirx.support.nvcc import get_cuda_version
from tvm_tirx.tirx import transform

MMA = "tcgen05.mma.cta_group::1.kind::f16"


@T.inline
def issue(d, a, b, first_atom, end_atom, accum):
    T.cuda.tile.apply(
        T.ptx[MMA],
        d,
        a[:, first_atom:end_atom, :, :],
        b[:, first_atom:end_atom, :, :],
        instruction_shape=(128, 64, 16),
        accum=accum,
    )


def make_probe(first_tile_atoms, carry_into_second):
    a_layout = mma_shared_layout("bfloat16", 3, (128, 64))
    b_layout = mma_shared_layout("bfloat16", 3, (64, 64))
    d_layout = tmem_datapath_layout("D", 128, 64)

    @T.function
    def leaf():
        T.device_entry(launch=T.cuda.LaunchConfig(grid=1, block=128))
        a = T.alloc_shared((128, 64), "bfloat16", layout=a_layout, align=1024)
        b = T.alloc_shared((64, 64), "bfloat16", layout=b_layout, align=1024)
        d = T.cuda.decl_tmem(
            0, ty_args=[T.Tensor((128, 64), "float32", scope="tmem", layout=d_layout)]
        )
        av = a.rearrange("m (kr k) -> kr m k", k=16).view(1, 4, 128, 16)
        bv = b.rearrange("n (kr k) -> kr n k", k=16).view(1, 4, 64, 16)
        dv = d.view(1, 1, 128, 64)
        if T.cuda.thread_idx("x") == 0:
            issue(dv, av, bv, 0, first_tile_atoms, False)
            if T.constexpr(first_tile_atoms < 4):
                issue(dv, av, bv, first_tile_atoms, 4, carry_into_second)

    return leaf


def calls(function, op_name):
    found = []

    def visit(call):
        if isinstance(call.op, tvm.ir.Op) and call.op.name == op_name:
            found.append(call)

    tvm_ffi.structural_walk(function.body, (tvm.ir.Call, visit))
    return found


def k_interval(tile):
    opcode, operands, params = tile.args
    assert opcode.value == MMA
    d, a, b = operands.fields
    assert all(isinstance(region, tvm.ir.TensorRegion) for region in (d, a, b))
    assert [str(r.source.ty.dtype.dtype) for r in (d, a, b)] == ["float32", "bfloat16", "bfloat16"]
    options = {p.fields[0].value: p.fields[1] for p in params.fields}
    _, _, atom_k = map(int, options["instruction_shape"].fields)
    # Both views put the K repeat on axis 1 and the K atom on the last axis.
    intervals = []
    for region in (a, b):
        repeat = region.region[1]
        assert int(region.region[-1].extent) == atom_k
        begin = int(repeat.begin) * atom_k
        intervals.append((begin, begin + int(repeat.extent) * atom_k))
    assert intervals[0] == intervals[1]
    return intervals[0]


def test_split_k_preserves_tcgen05_accumulator():
    if not shutil.which("nvcc") or get_cuda_version() < (12, 8):
        pytest.skip("Blackwell code generation requires NVCC 12.8+")
    cuda_config = {
        "arch": "sm_100a",
        "compiler": "nvcc",
        "target_format": "ptx",
        "nvcc": ["-O3", "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true"],
    }
    target = tvm.target.Target(
        {"kind": "cuda", "arch": "sm_100a", "backend_config": {"cuda": cuda_config}}
    )
    entry, modifiers = next(
        (form, mods) for form, mods in instruction_forms(MMA) if form.name == "tcgen05_mma_ss"
    )
    enable_d = next(
        index
        for slot, index, _ in operand_layout(entry, modifiers)
        if slot.name == "enable_input_d"
    )

    emitted_ptx = []
    for first_atoms, carry, expected_flags in (
        (4, False, [0, 1, 1, 1]),
        (2, True, [0, 1, 1, 1]),
        (2, False, [0, 1, 0, 1]),
    ):
        func = make_probe(first_atoms, carry)
        tiles = calls(func, "tirx.cuda.tile.apply")
        spans = [k_interval(tile) for tile in tiles]
        assert spans == ([(0, 64)] if first_atoms == 4 else [(0, 32), (32, 64)])
        bound = transform.BindTarget(target)(tvm.IRModule({"main": func}))
        dispatched = transform.TileDispatch()(bound)
        assert not calls(dispatched["main"], "tirx.cuda.tile.apply")
        expanded = transform.StmtSimplify()(transform.UnrollLoop()(dispatched))
        flags = [int(call.args[enable_d]) for call in calls(expanded["main"], entry.op_name)]
        assert flags == expected_flags

        ptx = tvm.compile(func, target=target, pipeline="tirx").mod.imports[0].inspect_source("ptx")
        assert any(line.split()[:2] == [".target", "sm_100a"] for line in ptx.splitlines())
        emitted_ptx.append(ptx)
        count = ptx.count(MMA)
        assert count == len(flags)

    whole, carried, reset = emitted_ptx
    assert whole == carried
    assert whole != reset
