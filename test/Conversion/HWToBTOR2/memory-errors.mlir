// RUN: circt-opt %s --prepare-memories-for-btor2=mode=array --verify-diagnostics --split-input-file -o /dev/null

// The direct array model accepts only asynchronous reads and one-cycle writes.
hw.module @bad_latency() {
  // expected-error @below {{requires read latency 0 and write latency 1}}
  %mem = seq.firmem 1, 1, old, port_order : <4 x 8>
}

// -----

// Enabled asynchronous reads do not have a canonical disabled return value.
hw.module @enabled_read(in %clock: !seq.clock, in %address: i2, in %enable: i1) {
  // expected-error @below {{array mode does not support enabled read ports}}
  %mem = seq.firmem 0, 1, old, port_order : <4 x 8>
  %read = seq.firmem.read_port %mem[%address], clock %clock enable %enable : <4 x 8>
}

// -----

// Masked writes require a distinct element-update policy and are rejected.
hw.module @masked_write(in %clock: !seq.clock, in %address: i2, in %data: i8, in %mask: i2) {
  // expected-error @below {{array mode does not support write masks}}
  %mem = seq.firmem 0, 1, old, port_order : <4 x 8, mask 2>
  seq.firmem.write_port %mem[%address] = %data, clock %clock mask %mask : <4 x 8, mask 2>, i2
}
