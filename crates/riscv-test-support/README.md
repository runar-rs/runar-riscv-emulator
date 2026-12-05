# riscv-test-support

`riscv-test-support` is a small `no_std` runtime for writing Rust test cases
that execute as a RISC-V guest in `runar-riscv-emulator`. It registers test
functions, reports discovery and outcomes to the emulator, and reports panic
locations. It does not build or run guest binaries itself; the host-side
`RiscvTestRunner` API in `runar-riscv-emulator` does that.

## Requirements

- Rust and Cargo
- The `riscv64imac-unknown-none-elf` target:

  ```sh
  rustup target add riscv64imac-unknown-none-elf
  ```

- A host test crate with a dependency on `runar-riscv-emulator`
- A separate guest binary crate with a dependency on `riscv-test-support`

The dependency paths below are examples for projects that keep the emulator
repository and guest crate as sibling directories. Replace them with the
appropriate registry, Git, or local path dependency for your project.

## 1. Create a guest binary

The guest package must provide a `no_std`, `no_main` binary and use
`riscv_test_suite!` to declare its zero-argument test functions. Its panic
handler must call `report_panic`, and the guest profile must use `panic = "abort"`.

`guest/Cargo.toml`:

```toml
[package]
name = "my-riscv-tests"
version = "0.1.0"
edition = "2024"

[[bin]]
name = "my-riscv-tests"
path = "src/main.rs"

[dependencies]
riscv-test-support = { path = "../runar-riscv-emulator/crates/riscv-test-support" }

[profile.dev]
panic = "abort"
```

`guest/src/main.rs`:

```rust
#![no_std]
#![no_main]

use core::panic::PanicInfo;
use riscv_test_support::riscv_test_suite;

fn adds_in_guest() {
    assert_eq!(19u64 + 23, 42);
}

fn updates_guest_memory() {
    let mut values = [3u64, 4, 5];
    values[1] += values[0];
    assert_eq!(values, [3, 7, 5]);
}

riscv_test_suite!(adds_in_guest, updates_guest_memory);

#[panic_handler]
fn panic(info: &PanicInfo<'_>) -> ! {
    riscv_test_support::report_panic(info)
}
```

The macro generates the guest entry point, stack initialization, and test
registration. Test names are taken from the function identifiers. A normal
return reports success; a panic is reported as a failed case with its source
location.

## 2. Run the guest from a host-side test

Add the emulator crate as a dependency of the host project:

```toml
[dev-dependencies]
runar-riscv-emulator = { path = "../runar-riscv-emulator" }
```

Then create a host integration test, for example
`tests/riscv_guest.rs`:

```rust
use runar_riscv_emulator::riscv_test::{RiscvTestRunner, TestOutcome};
use std::path::PathBuf;

#[test]
fn guest_cases_pass() {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("guest")
        .join("Cargo.toml");
    let report = RiscvTestRunner::new(manifest)
        .run()
        .expect("guest should build and run");

    assert!(report.all_passed(), "{report:#?}");
    assert_eq!(report.passed_count(), 2);
    assert!(report
        .cases
        .iter()
        .all(|case| case.outcome == TestOutcome::Passed));
}
```

Run the host tests as usual:

```sh
cargo test
```

The runner builds the guest for `riscv64imac-unknown-none-elf`, loads its ELF,
discovers registered cases, and returns a structured `TestReport`.

## Execution modes and options

By default, cases run sequentially on one guest machine, so guest memory and
other machine state persist between cases. Select a fresh machine for every
case when isolation is needed:

```rust
use runar_riscv_emulator::riscv_test::{ExecutionMode, RiscvTestRunner};

let report = RiscvTestRunner::new("guest/Cargo.toml")
    .execution_mode(ExecutionMode::PerTestReset)
    .instruction_limit(2_000_000)
    .memory_size(8 * 1024 * 1024)
    .run()?;
```

`RiscvTestRunner::binary("name")` selects a particular guest binary when its
Cargo package has more than one. `cargo_timeout` controls the guest build
timeout. Each case result is available by name in `report.cases`; outcomes
include pass, failure, timeout, trap, and not-run states.

## Guest support API

- `riscv_test_suite!(...)` declares test functions and emits the guest entry
  point.
- `report_panic(&PanicInfo)` reports an aborting panic and stops guest
  execution. Call it from the binary's `#[panic_handler]`.
- `run(&[TestCase], selection)` is the suite runtime used by the generated
  entry point.
- `TestCase::new(name, function)` creates a registered test entry.
- `RUN_ALL` and `DISCOVER` are the selection values used by the host protocol;
  ordinary zero-based values select one test case.

Most users only need the macro and panic handler. The event protocol is an
internal interface shared with the emulator runner; guest crates should not
call or depend on its low-level details.
