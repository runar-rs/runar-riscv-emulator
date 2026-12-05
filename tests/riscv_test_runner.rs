use runar_riscv_emulator::riscv_test::{ExecutionMode, RiscvTestRunner, TestOutcome};
use std::path::PathBuf;

fn guest_manifest(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("guests")
        .join(name)
        .join("Cargo.toml")
}

#[test]
fn cargo_builds_and_runs_guest_cases_in_both_execution_modes() {
    let shared = RiscvTestRunner::new(guest_manifest("basic"))
        .run()
        .expect("guest suite builds and runs");
    assert!(shared.all_passed(), "{shared:#?}");
    assert_eq!(shared.passed_count(), 2);
    assert_eq!(
        shared
            .cases
            .iter()
            .map(|case| case.name.as_str())
            .collect::<Vec<_>>(),
        ["adds_in_guest", "writes_guest_stack"]
    );

    let isolated = RiscvTestRunner::new(guest_manifest("basic"))
        .execution_mode(ExecutionMode::PerTestReset)
        .run()
        .expect("isolated guest cases build and run");
    assert!(isolated.all_passed(), "{isolated:#?}");
    assert_eq!(isolated.passed_count(), 2);
}

#[test]
fn guest_assertion_panic_is_reported_as_a_test_failure() {
    let report = RiscvTestRunner::new(guest_manifest("failure"))
        .run()
        .expect("failing guest suite builds and runs");
    assert_eq!(report.cases.len(), 1);
    assert!(matches!(
        &report.cases[0].outcome,
        TestOutcome::Failed { reason } if reason.contains("main.rs")
    ));
}
