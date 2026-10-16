//===- PrepareMemoriesForBTOR2.cpp - Select a formal memory model ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass makes the memory abstraction used by BTOR2 conversion explicit.
// It can move memory interfaces to top-level ports, expand memory state into a
// scalar register bank, or validate and retain seq.firmem for BTOR2 arrays.
//
//===----------------------------------------------------------------------===//

#include "circt/Conversion/HWToBTOR2.h"
#include "circt/Dialect/Comb/CombOps.h"
#include "circt/Dialect/HW/HWOps.h"
#include "circt/Dialect/Seq/SeqOps.h"
#include "circt/Support/BackedgeBuilder.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/SmallVector.h"

namespace circt {
#define GEN_PASS_DEF_PREPAREMEMORIESFORBTOR2
#include "circt/Conversion/Passes.h.inc"
} // namespace circt

using namespace circt;
using namespace mlir;

namespace {

static constexpr StringLiteral preparedArrayAttr =
    "circt.btor2.prepared_array";

struct MemoryPorts {
  SmallVector<seq::FirMemReadOp> reads;
  SmallVector<seq::FirMemWriteOp> writes;
  SmallVector<seq::FirMemReadWriteOp> readWrites;
};

/// Collect ports in block order so ordered writes have deterministic priority.
static FailureOr<MemoryPorts> collectPorts(seq::FirMemOp memory) {
  MemoryPorts ports;
  for (Operation *user : memory.getMemory().getUsers()) {
    if (user->getBlock() != memory->getBlock())
      return user->emitOpError(
          "must be in the same block as its memory for BTOR2 preparation");
  }
  for (Operation &operation : *memory->getBlock()) {
    if (auto read = dyn_cast<seq::FirMemReadOp>(operation)) {
      if (read.getMemory() == memory.getMemory())
        ports.reads.push_back(read);
      continue;
    }
    if (auto write = dyn_cast<seq::FirMemWriteOp>(operation)) {
      if (write.getMemory() == memory.getMemory())
        ports.writes.push_back(write);
      continue;
    }
    if (auto readWrite = dyn_cast<seq::FirMemReadWriteOp>(operation))
      if (readWrite.getMemory() == memory.getMemory())
        ports.readWrites.push_back(readWrite);
  }
  if (ports.reads.size() + ports.writes.size() + ports.readWrites.size() !=
      static_cast<size_t>(std::distance(memory.getMemory().use_begin(),
                                        memory.getMemory().use_end())))
    return memory.emitOpError("has unsupported users");
  return ports;
}

/// Check timing and initialization shared by all three exact memory models.
static LogicalResult validateCommon(seq::FirMemOp memory,
                                    MemoryPorts &ports) {
  auto type = memory.getMemory().getType();
  if (type.getDepth() == 0 || type.getWidth() == 0)
    return memory.emitOpError("requires positive depth and width");
  if (memory.getReadLatency() != 0 || memory.getWriteLatency() != 1)
    return memory.emitOpError(
        "requires read latency 0 and write latency 1");
  if (memory.getInit())
    return memory.emitOpError(
        "file-backed initialization is not supported by BTOR2 memory models");

  Value clock;
  auto checkClock = [&](Value candidate, Operation *port) -> LogicalResult {
    if (!clock) {
      clock = candidate;
      return success();
    }
    if (clock != candidate)
      return port->emitOpError(
          "uses a different clock; multi-clock memories are unsupported");
    return success();
  };
  for (auto read : ports.reads)
    if (failed(checkClock(read.getClk(), read)))
      return failure();
  for (auto write : ports.writes)
    if (failed(checkClock(write.getClk(), write)))
      return failure();
  for (auto readWrite : ports.readWrites)
    if (failed(checkClock(readWrite.getClk(), readWrite)))
      return failure();
  return success();
}

static std::string memoryName(seq::FirMemOp memory) {
  if (auto name = memory.getName(); name && !name->empty())
    return name->str();
  return "memory";
}

/// Return the explicit enable or materialize the implicit true value.
static Value getEnable(OpBuilder &builder, Location loc, Value enable) {
  if (enable)
    return enable;
  return hw::ConstantOp::create(builder, loc, builder.getI1Type(), 1);
}

/// Move one memory behind a natural-direction top-level interface.
static LogicalResult externalizeMemory(seq::FirMemOp memory,
                                       MemoryPorts &ports) {
  auto module = memory->getParentOfType<hw::HWModuleOp>();
  if (!module)
    return memory.emitOpError("must be nested in an hw.module");

  OpBuilder builder(memory);
  std::string base = memoryName(memory);
  for (auto [index, read] : llvm::enumerate(ports.reads)) {
    std::string prefix = (Twine(base) + "_r" + Twine(index)).str();
    auto response = module.appendInput(prefix + "_data", read.getData().getType())
                        .second;
    read.getData().replaceAllUsesWith(response);
    module.appendOutput(prefix + "_addr", read.getAddress());
    module.appendOutput(prefix + "_en",
                        getEnable(builder, read.getLoc(), read.getEnable()));
  }
  for (auto [index, write] : llvm::enumerate(ports.writes)) {
    std::string prefix = (Twine(base) + "_w" + Twine(index)).str();
    module.appendOutput(prefix + "_addr", write.getAddress());
    module.appendOutput(prefix + "_data", write.getData());
    module.appendOutput(prefix + "_en",
                        getEnable(builder, write.getLoc(), write.getEnable()));
    if (write.getMask())
      module.appendOutput(prefix + "_mask", write.getMask());
  }
  for (auto [index, readWrite] : llvm::enumerate(ports.readWrites)) {
    std::string prefix = (Twine(base) + "_rw" + Twine(index)).str();
    auto response =
        module.appendInput(prefix + "_rdata", readWrite.getReadData().getType())
            .second;
    readWrite.getReadData().replaceAllUsesWith(response);
    module.appendOutput(prefix + "_addr", readWrite.getAddress());
    module.appendOutput(prefix + "_wdata", readWrite.getWriteData());
    module.appendOutput(prefix + "_mode", readWrite.getMode());
    module.appendOutput(
        prefix + "_en",
        getEnable(builder, readWrite.getLoc(), readWrite.getEnable()));
    if (readWrite.getMask())
      module.appendOutput(prefix + "_mask", readWrite.getMask());
  }

  for (auto op : ports.reads)
    op.erase();
  for (auto op : ports.writes)
    op.erase();
  for (auto op : ports.readWrites)
    op.erase();
  memory.erase();
  return success();
}

/// Expand one canonical memory into scalar state and explicit decode/mux logic.
static LogicalResult lowerToRegisterBank(seq::FirMemOp memory,
                                         MemoryPorts &ports) {
  auto type = memory.getMemory().getType();
  uint64_t depth = type.getDepth();
  if (depth < 2 || !llvm::isPowerOf2_64(depth))
    return memory.emitOpError(
        "register-bank mode requires a power-of-two depth of at least two");
  if (type.getMaskWidth())
    return memory.emitOpError("register-bank mode does not support write masks");
  if (!ports.readWrites.empty())
    return memory.emitOpError(
        "register-bank mode does not support combined read-write ports");
  for (auto read : ports.reads)
    if (read.getEnable())
      return memory.emitOpError(
          "register-bank mode does not support enabled read ports");
  if (memory.getRuw() != seq::RUW::Old)
    return memory.emitOpError("register-bank mode requires old-data reads");
  if (ports.writes.size() > 1 && memory.getWuw() != seq::WUW::PortOrder)
    return memory.emitOpError(
        "multiple writes require port-order collision semantics");

  Value clock;
  if (!ports.writes.empty())
    clock = ports.writes.front().getClk();
  else if (!ports.reads.empty())
    clock = ports.reads.front().getClk();
  else {
    memory.erase();
    return success();
  }

  OpBuilder builder(memory);
  BackedgeBuilder backedges(builder, memory.getLoc());
  auto dataType = builder.getIntegerType(type.getWidth());
  auto addressType = builder.getIntegerType(llvm::Log2_64_Ceil(depth));
  SmallVector<Value> registers;
  SmallVector<Backedge> nextValues;
  std::string base = memoryName(memory);
  registers.reserve(depth);
  nextValues.reserve(depth);

  for (uint64_t index = 0; index < depth; ++index) {
    auto next = backedges.get(dataType);
    auto reg = seq::CompRegOp::create(builder, memory.getLoc(), (Value)next,
                                      clock);
    reg.setNameAttr(builder.getStringAttr(
        (Twine(base) + "_" + Twine(index)).str()));
    nextValues.push_back(next);
    registers.push_back(reg);
  }

  for (uint64_t index = 0; index < depth; ++index) {
    Value next = registers[index];
    for (auto write : ports.writes) {
      auto address = hw::ConstantOp::create(builder, write.getLoc(), addressType,
                                            index);
      Value selected = comb::ICmpOp::create(
          builder, write.getLoc(), comb::ICmpPredicate::eq, write.getAddress(),
          address);
      if (write.getEnable())
        selected = comb::AndOp::create(builder, write.getLoc(), selected,
                                       write.getEnable());
      next = comb::MuxOp::create(builder, write.getLoc(), selected,
                                 write.getData(), next);
    }
    nextValues[index].setValue(next);
  }

  for (auto read : ports.reads) {
    Value selected = registers.front();
    for (uint64_t index = 1; index < depth; ++index) {
      auto address = hw::ConstantOp::create(builder, read.getLoc(), addressType,
                                            index);
      auto matches = comb::ICmpOp::create(builder, read.getLoc(),
                                          comb::ICmpPredicate::eq,
                                          read.getAddress(), address);
      selected = comb::MuxOp::create(builder, read.getLoc(), matches,
                                     registers[index], selected);
    }
    read.getData().replaceAllUsesWith(selected);
  }

  for (auto op : ports.reads)
    op.erase();
  for (auto op : ports.writes)
    op.erase();
  memory.erase();
  return success();
}

/// Validate the direct-array subset and mark it for the BTOR2 printer.
static LogicalResult prepareArrayMemory(seq::FirMemOp memory,
                                        MemoryPorts &ports) {
  auto type = memory.getMemory().getType();
  if (type.getMaskWidth())
    return memory.emitOpError("array mode does not support write masks");
  if (!ports.readWrites.empty())
    return memory.emitOpError(
        "array mode does not support combined read-write ports");
  for (auto read : ports.reads)
    if (read.getEnable())
      return memory.emitOpError(
          "array mode does not support enabled read ports");
  if (memory.getRuw() != seq::RUW::Old)
    return memory.emitOpError("array mode requires old-data reads");
  if (ports.writes.size() > 1 && memory.getWuw() != seq::WUW::PortOrder)
    return memory.emitOpError(
        "multiple writes require port-order collision semantics");
  memory->setAttr(preparedArrayAttr, UnitAttr::get(memory.getContext()));
  return success();
}

struct PrepareMemoriesForBTOR2Pass
    : public circt::impl::PrepareMemoriesForBTOR2Base<
          PrepareMemoriesForBTOR2Pass> {
  using Base::Base;

  void runOnOperation() override {
    if (mode != "ports" && mode != "register-bank" && mode != "array") {
      getOperation()->emitError()
          << "unknown BTOR2 memory mode '" << mode
          << "'; expected ports, register-bank, or array";
      return signalPassFailure();
    }

    SmallVector<seq::FirMemOp> memories;
    getOperation().walk([&](seq::FirMemOp memory) {
      memories.push_back(memory);
    });
    for (auto memory : memories) {
      auto ports = collectPorts(memory);
      if (failed(ports) || failed(validateCommon(memory, *ports))) {
        signalPassFailure();
        return;
      }
      LogicalResult result = success();
      if (mode == "ports")
        result = externalizeMemory(memory, *ports);
      else if (mode == "register-bank")
        result = lowerToRegisterBank(memory, *ports);
      else
        result = prepareArrayMemory(memory, *ports);
      if (failed(result)) {
        signalPassFailure();
        return;
      }
    }
  }
};

} // namespace

std::unique_ptr<Pass> circt::createPrepareMemoriesForBTOR2Pass() {
  return std::make_unique<PrepareMemoriesForBTOR2Pass>();
}
