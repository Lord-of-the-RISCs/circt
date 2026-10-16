// RUN: circt-opt %s --prepare-memories-for-btor2=mode=ports | FileCheck %s --check-prefix=PORTS
// RUN: circt-opt %s --prepare-memories-for-btor2=mode=register-bank | FileCheck %s --check-prefix=BANK
// RUN: circt-opt %s --prepare-memories-for-btor2=mode=array | FileCheck %s --check-prefix=ARRAY
// RUN: circt-opt %s --prepare-memories-for-btor2=mode=array --convert-hw-to-btor2 -o %t | FileCheck %s --check-prefix=BTOR2

// This module exercises the canonical memory subset shared by all three
// formal models: asynchronous old-data reads and synchronous ordered writes.
hw.module @Memory(in %clock: !seq.clock, in %address: i2, in %data: i8, in %enable: i1, out result: i8) {
  // ARRAY: %[[MEM:.+]] = seq.firmem 0, 1, old, port_order {circt.btor2.prepared_array} : <4 x 8>
  // BANK-NOT: seq.firmem
  // PORTS-NOT: seq.firmem
  %mem = seq.firmem name "mem" 0, 1, old, port_order : <4 x 8>

  // ARRAY: %[[READ:.+]] = seq.firmem.read_port %[[MEM]][%address], clock %clock : <4 x 8>
  // BANK-NOT: seq.firmem.read_port
  // PORTS-NOT: seq.firmem.read_port
  %read = seq.firmem.read_port %mem[%address], clock %clock : <4 x 8>

  // ARRAY: seq.firmem.write_port %[[MEM]][%address] = %data, clock %clock enable %enable : <4 x 8>
  // BANK-NOT: seq.firmem.write_port
  // PORTS-NOT: seq.firmem.write_port
  seq.firmem.write_port %mem[%address] = %data, clock %clock enable %enable : <4 x 8>
  hw.output %read : i8
}

// Natural-direction externalization returns read data as an input and exports
// the request and write channels as outputs.
// PORTS-LABEL: hw.module @Memory(
// PORTS-SAME: in %mem_r0_data : i8
// PORTS-SAME: out mem_r0_addr : i2
// PORTS-SAME: out mem_r0_en : i1
// PORTS-SAME: out mem_w0_addr : i2
// PORTS-SAME: out mem_w0_data : i8
// PORTS-SAME: out mem_w0_en : i1
// PORTS: hw.output %mem_r0_data, %address, %true, %address, %data, %enable : i8, i2, i1, i2, i8, i1

// Register-bank lowering creates one state element per memory word and uses
// explicit decode and mux logic for writes and reads.
// BANK-LABEL: hw.module @Memory(
// BANK-DAG: %[[REG0:mem_0]] = seq.compreg %{{.+}}, %clock : i8
// BANK-DAG: %[[REG1:mem_1]] = seq.compreg %{{.+}}, %clock : i8
// BANK-DAG: %[[REG2:mem_2]] = seq.compreg %{{.+}}, %clock : i8
// BANK-DAG: %[[REG3:mem_3]] = seq.compreg %{{.+}}, %clock : i8
// BANK: comb.icmp eq %address, %{{.+}} : i2
// BANK: comb.and %{{.+}}, %enable : i1
// BANK: comb.mux %{{.+}}, %data, %[[REG0]] : i8
// BANK: hw.output %{{.+}} : i8

// The direct model uses a structural array sort and one array state. Reads use
// the pre-state; an enabled write is composed into the sole next transition.
// BTOR2-DAG: [[I1:[0-9]+]] sort bitvec 1
// BTOR2-DAG: [[I2:[0-9]+]] sort bitvec 2
// BTOR2-DAG: [[I8:[0-9]+]] sort bitvec 8
// BTOR2: [[ARRAYSORT:[0-9]+]] sort array [[I2]] [[I8]]
// BTOR2: [[MEM:[0-9]+]] state [[ARRAYSORT]] mem
// BTOR2: [[READ:[0-9]+]] read [[I8]] [[MEM]] {{[0-9]+}}
// BTOR2: [[OLD:[0-9]+]] read [[I8]] [[MEM]] {{[0-9]+}}
// BTOR2: [[DATA:[0-9]+]] ite [[I8]] {{[0-9]+}} {{[0-9]+}} [[OLD]]
// BTOR2: [[WRITE:[0-9]+]] write [[ARRAYSORT]] [[MEM]] {{[0-9]+}} [[DATA]]
// BTOR2: {{[0-9]+}} next [[ARRAYSORT]] [[MEM]] [[WRITE]]
