//! A deterministic RV64 emulator with shared-memory multi-hart scheduling.
//!
//! [`riscv_test`] builds and runs `no_std` RISC-V test binaries from host Rust
//! tests. [`debug`] provides host-side inspection and a separate modeled
//! Debug Module/JTAG DTM interface.

pub mod debug;
pub mod elf;
pub mod hart;
pub mod machine;
pub mod memory;
pub mod riscv_test;
