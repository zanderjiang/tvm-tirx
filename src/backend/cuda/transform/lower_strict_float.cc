/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

/*! \file lower_strict_float.cc
 *  \brief Select explicitly rounded CUDA scalar operations before algebraic lowering.
 */
#include <tvm/ffi/extra/structural_mutate.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/tirx/op/abi.h>
#include <tvm/tirx/transform.h>

#include <string>

namespace tvm::tirx::transform {
namespace {

template <typename Op>
ffi::UnchangedOr<ffi::Any> RoundedBinary(const Op& op, const char* mnemonic) {
  PrimType dtype = op.ty();
  if (!dtype.MatchesCode(DLDataTypeCode::kDLFloat, DLDataTypeCode::kDLBfloat)) {
    return ffi::Unchanged();
  }
  TVM_FFI_CHECK(dtype.IsScalar() && (dtype.bits() == 16 || dtype.bits() == 32 || dtype.bits() == 64),
                ValueError) << "Strict CUDA arithmetic needs a scalar FP16, BF16, FP32 or FP64";
  std::string name = dtype.bits() == 64 ? "__d" : dtype.bits() == 32 ? "__f" : "__h";
  name += mnemonic;
  // Both 16-bit types use CUDA's overloaded rounded half intrinsics. Their
  // division is named __hdiv; the other three provide explicit _rn variants.
  if (name != "__hdiv") name += "_rn";
  return ffi::Any(Call(dtype, call_pure_extern_op(), {StringImm(name), op->a, op->b},
                       std::nullopt, {}, op->loc));
}

Pass LowerStrictFloat() {
  auto lower = [](Function func, IRModule, PassContext) -> Function {
    auto body = ffi::StructuralMap<ffi::WalkOrder::kPostOrder>(
        func->body, [](const prim::Add& op) { return RoundedBinary(op, "add"); },
        [](const prim::Sub& op) { return RoundedBinary(op, "sub"); },
        [](const prim::Mul& op) { return RoundedBinary(op, "mul"); },
        [](const prim::Div& op) { return RoundedBinary(op, "div"); });
    func.CopyOnWrite()->body = body.as_or_throw<SeqStmt>();
    return func;
  };
  return CreateFunctionPass(lower, 0, "cuda.LowerStrictFloat");
}

}  // namespace

TVM_FFI_STATIC_INIT_BLOCK() {
  ffi::reflection::GlobalDef().def("tirx.backend.cuda.transform.LowerStrictFloat", LowerStrictFloat);
}
}  // namespace tvm::tirx::transform
