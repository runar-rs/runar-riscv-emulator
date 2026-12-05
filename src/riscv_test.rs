use crate::elf::{ElfLoadError, load_elf_bytes};
use crate::hart::{PrivilegeMode, Trap};
use crate::machine::{Machine, MachineError};
use serde_json::Value;
use std::collections::hash_map::DefaultHasher;
use std::ffi::OsStr;
use std::fmt;
use std::fs;
use std::hash::{Hash, Hasher};
use std::io::Read;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

const GUEST_TARGET: &str = "riscv64imac-unknown-none-elf";
const ABI_MAGIC: u64 = 0x5255_4e41_5254_5354;
const EVENT_DISCOVER: u64 = 1;
const EVENT_START: u64 = 2;
const EVENT_PASS: u64 = 3;
const EVENT_FAIL: u64 = 4;
const EVENT_FINISH: u64 = 5;
const DEFAULT_RAM_SIZE: usize = 16 * 1024 * 1024;
const MAX_GUEST_STRING: u64 = 4096;

/// Controls whether guest test cases share one machine state or start clean.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionMode {
    /// Run cases sequentially in one guest execution and preserve shared state.
    SharedMachine,
    /// Reset the guest machine before each case.
    PerTestReset,
}

/// The outcome of one guest test case.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TestOutcome {
    Passed,
    Failed { reason: String },
    TimedOut { instruction_limit: u64 },
    Trapped { reason: String },
    NotRun { reason: String },
}

/// A named result from the guest test suite.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TestCaseResult {
    pub name: String,
    pub outcome: TestOutcome,
}

/// All guest test outcomes from one runner invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TestReport {
    pub execution_mode: ExecutionMode,
    pub cases: Vec<TestCaseResult>,
}

impl TestReport {
    /// Returns true only if the suite contained cases and all passed.
    pub fn all_passed(&self) -> bool {
        !self.cases.is_empty()
            && self
                .cases
                .iter()
                .all(|case| case.outcome == TestOutcome::Passed)
    }

    /// Returns the number of cases that passed.
    pub fn passed_count(&self) -> usize {
        self.cases
            .iter()
            .filter(|case| case.outcome == TestOutcome::Passed)
            .count()
    }
}

/// Errors while building, loading, or driving a guest test suite.
#[derive(Debug)]
pub enum TestRunnerError {
    Io(String),
    CargoTimeout { timeout: Duration },
    CargoFailed { status: String, output: String },
    MissingExecutable,
    MultipleExecutables(Vec<PathBuf>),
    InvalidCargoMessage(String),
    Elf(ElfLoadError),
    Machine(MachineError),
    InvalidGuestProtocol(String),
    NoTests,
    DiscoveryFailed(String),
}

impl fmt::Display for TestRunnerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for TestRunnerError {}

/// Builds and executes a `no_std` RISC-V test binary from a host-side Rust test.
pub struct RiscvTestRunner {
    manifest_path: PathBuf,
    binary_name: Option<String>,
    execution_mode: ExecutionMode,
    instruction_limit: u64,
    cargo_timeout: Duration,
    memory_size: usize,
}

impl RiscvTestRunner {
    /// Creates a runner for the guest Cargo manifest.
    pub fn new(manifest_path: impl Into<PathBuf>) -> Self {
        Self {
            manifest_path: manifest_path.into(),
            binary_name: None,
            execution_mode: ExecutionMode::SharedMachine,
            instruction_limit: 10_000_000,
            cargo_timeout: Duration::from_secs(180),
            memory_size: DEFAULT_RAM_SIZE,
        }
    }

    /// Selects one binary when the guest package defines multiple binaries.
    pub fn binary(mut self, name: impl Into<String>) -> Self {
        self.binary_name = Some(name.into());
        self
    }

    /// Selects shared guest state or a fresh machine for every test case.
    pub fn execution_mode(mut self, mode: ExecutionMode) -> Self {
        self.execution_mode = mode;
        self
    }

    /// Sets the maximum guest instruction count per execution.
    pub fn instruction_limit(mut self, limit: u64) -> Self {
        self.instruction_limit = limit;
        self
    }

    /// Sets the Cargo build timeout.
    pub fn cargo_timeout(mut self, timeout: Duration) -> Self {
        self.cargo_timeout = timeout;
        self
    }

    /// Sets the flat guest RAM size.
    pub fn memory_size(mut self, size: usize) -> Self {
        self.memory_size = size;
        self
    }

    /// Builds the guest ELF and returns structured per-case results.
    pub fn run(&self) -> Result<TestReport, TestRunnerError> {
        let image_path = self.build_guest()?;
        let image = fs::read(&image_path)
            .map_err(|error| TestRunnerError::Io(format!("{}: {error}", image_path.display())))?;
        let cases = self.discover_cases(&image)?;
        if cases.is_empty() {
            return Err(TestRunnerError::NoTests);
        }
        let results = match self.execution_mode {
            ExecutionMode::SharedMachine => self.run_shared(&image, &cases),
            ExecutionMode::PerTestReset => self.run_isolated(&image, &cases),
        };
        Ok(TestReport {
            execution_mode: self.execution_mode,
            cases: results,
        })
    }

    fn build_guest(&self) -> Result<PathBuf, TestRunnerError> {
        let manifest = fs::canonicalize(&self.manifest_path).map_err(|error| {
            TestRunnerError::Io(format!(
                "guest manifest {}: {error}",
                self.manifest_path.display()
            ))
        })?;
        let working_directory = manifest
            .parent()
            .ok_or_else(|| TestRunnerError::Io("guest manifest has no parent directory".into()))?;

        let mut hasher = DefaultHasher::new();
        manifest.hash(&mut hasher);
        self.binary_name.hash(&mut hasher);
        let target_directory = std::env::temp_dir()
            .join("runar-riscv-guest-build")
            .join(format!("{:016x}", hasher.finish()));

        let cargo = std::env::var_os("CARGO").unwrap_or_else(|| OsStr::new("cargo").to_owned());
        let mut command = Command::new(cargo);
        command
            .current_dir(working_directory)
            .arg("build")
            .arg("--manifest-path")
            .arg(&manifest)
            .arg("--target")
            .arg(GUEST_TARGET)
            .arg("--target-dir")
            .arg(&target_directory)
            .arg("--message-format=json-render-diagnostics")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(binary_name) = &self.binary_name {
            command.arg("--bin").arg(binary_name);
        }

        let output = run_command_with_timeout(&mut command, self.cargo_timeout)?;
        if !output.status.success() {
            let mut diagnostic = String::from_utf8_lossy(&output.stderr).into_owned();
            if diagnostic.is_empty() {
                diagnostic = String::from_utf8_lossy(&output.stdout).into_owned();
            }
            return Err(TestRunnerError::CargoFailed {
                status: output.status.to_string(),
                output: diagnostic,
            });
        }

        let stdout = String::from_utf8_lossy(&output.stdout);
        let mut executables = Vec::new();
        for line in stdout.lines() {
            let message: Value = serde_json::from_str(line)
                .map_err(|error| TestRunnerError::InvalidCargoMessage(error.to_string()))?;
            if message.get("reason").and_then(Value::as_str) != Some("compiler-artifact") {
                continue;
            }
            if let Some(path) = message.get("executable").and_then(Value::as_str) {
                executables.push(PathBuf::from(path));
            }
        }
        executables.sort();
        executables.dedup();
        match executables.as_slice() {
            [executable] => Ok(executable.clone()),
            [] => Err(TestRunnerError::MissingExecutable),
            _ => Err(TestRunnerError::MultipleExecutables(executables)),
        }
    }

    fn discover_cases(&self, image: &[u8]) -> Result<Vec<GuestCase>, TestRunnerError> {
        let run = self.run_guest(image, DISCOVER, self.instruction_limit)?;
        if let Some(stop) = run.stop {
            return Err(TestRunnerError::DiscoveryFailed(stop.to_string()));
        }
        let mut cases = Vec::new();
        for event in run.events {
            if let GuestEvent::Discovered { id, name } = event {
                if id as usize != cases.len() {
                    return Err(TestRunnerError::InvalidGuestProtocol(
                        "test discovery IDs must be dense and zero-based".into(),
                    ));
                }
                cases.push(GuestCase { id, name });
            }
        }
        Ok(cases)
    }

    fn run_shared(&self, image: &[u8], cases: &[GuestCase]) -> Vec<TestCaseResult> {
        let run = match self.run_guest(image, RUN_ALL, self.instruction_limit) {
            Ok(run) => run,
            Err(error) => {
                return cases
                    .iter()
                    .map(|case| TestCaseResult {
                        name: case.name.clone(),
                        outcome: TestOutcome::Trapped {
                            reason: error.to_string(),
                        },
                    })
                    .collect();
            }
        };
        outcomes_from_run(cases, run, self.instruction_limit)
    }

    fn run_isolated(&self, image: &[u8], cases: &[GuestCase]) -> Vec<TestCaseResult> {
        cases
            .iter()
            .map(|case| {
                let outcome = match self.run_guest(image, case.id, self.instruction_limit) {
                    Ok(run) => {
                        outcomes_from_run(std::slice::from_ref(case), run, self.instruction_limit)
                            .into_iter()
                            .next()
                            .map(|result| result.outcome)
                            .unwrap_or_else(|| TestOutcome::Trapped {
                                reason: "guest returned no result for selected test".into(),
                            })
                    }
                    Err(error) => TestOutcome::Trapped {
                        reason: error.to_string(),
                    },
                };
                TestCaseResult {
                    name: case.name.clone(),
                    outcome,
                }
            })
            .collect()
    }

    fn run_guest(
        &self,
        image: &[u8],
        selection: u64,
        instruction_limit: u64,
    ) -> Result<GuestRun, TestRunnerError> {
        let mut machine = Machine::new(self.memory_size);
        let entry = load_elf_bytes(image, machine.memory_mut()).map_err(TestRunnerError::Elf)?;
        machine.add_hart(0).map_err(TestRunnerError::Machine)?;
        let hart = machine.hart_mut(0).expect("newly added hart is available");
        hart.set_pc(entry);
        hart.set_register(10, selection);
        hart.set_register(2, (self.memory_size as u64) & !0xf);

        let mut run = GuestRun::default();
        while run.instructions < instruction_limit {
            run.instructions += 1;
            match machine.step() {
                Ok(0) => {}
                Ok(_) => unreachable!("machine contains exactly one hart"),
                Err(MachineError::HartTrap {
                    id: 0,
                    trap: Trap::EnvironmentCall,
                }) => {
                    let event = self.decode_guest_call(&mut machine)?;
                    if matches!(event, GuestEvent::Finished) {
                        run.events.push(event);
                        run.finished = true;
                        break;
                    }
                    let failed = matches!(event, GuestEvent::Failed { .. });
                    run.events.push(event);
                    if failed {
                        run.stop = Some(GuestStop::GuestPanic);
                        break;
                    }
                }
                Err(error) => {
                    run.stop = Some(GuestStop::Trap(error.to_string()));
                    break;
                }
            }
        }
        if !run.finished && run.stop.is_none() {
            run.stop = Some(GuestStop::InstructionLimit);
        }
        Ok(run)
    }

    fn decode_guest_call(&self, machine: &mut Machine) -> Result<GuestEvent, TestRunnerError> {
        let hart = machine.hart(0).expect("runner machine has one hart");
        if hart.csr(0x342) != Some(11) || hart.register(17) != Some(ABI_MAGIC) {
            return Err(TestRunnerError::InvalidGuestProtocol(
                "unexpected guest ECALL".into(),
            ));
        }
        let event_code = hart.register(16).unwrap_or_default();
        let a0 = hart.register(10).unwrap_or_default();
        let a1 = hart.register(11).unwrap_or_default();
        let a2 = hart.register(12).unwrap_or_default();
        let a3 = hart.register(13).unwrap_or_default();
        let a4 = hart.register(14).unwrap_or_default();
        let event = match event_code {
            EVENT_DISCOVER => GuestEvent::Discovered {
                id: a0,
                name: self.read_guest_string(machine, a1, a2)?,
            },
            EVENT_START => GuestEvent::Started {
                id: a0,
                name: self.read_guest_string(machine, a1, a2)?,
            },
            EVENT_PASS => GuestEvent::Passed { id: a0 },
            EVENT_FAIL => {
                let file = if a3 == 0 || a4 == 0 {
                    String::new()
                } else {
                    self.read_guest_string(machine, a3, a4)?
                };
                GuestEvent::Failed {
                    id: a0,
                    reason: format!("panic at {file}:{a1}:{a2}"),
                }
            }
            EVENT_FINISH => GuestEvent::Finished,
            other => {
                return Err(TestRunnerError::InvalidGuestProtocol(format!(
                    "unknown guest event code {other}"
                )));
            }
        };
        let hart = machine.hart_mut(0).expect("runner machine has one hart");
        if hart.privilege_mode() != PrivilegeMode::Machine {
            return Err(TestRunnerError::InvalidGuestProtocol(
                "test ABI ECALL must originate in M-mode".into(),
            ));
        }
        hart.resume_from_host_call().map_err(|trap| {
            TestRunnerError::InvalidGuestProtocol(format!(
                "could not resume guest after test ABI ECALL: {trap}"
            ))
        })?;
        Ok(event)
    }

    fn read_guest_string(
        &self,
        machine: &Machine,
        address: u64,
        length: u64,
    ) -> Result<String, TestRunnerError> {
        if length == 0 || length > MAX_GUEST_STRING {
            return Err(TestRunnerError::InvalidGuestProtocol(
                "guest string length is zero or exceeds the protocol limit".into(),
            ));
        }
        let start = usize::try_from(address).map_err(|_| {
            TestRunnerError::InvalidGuestProtocol("guest string address is too large".into())
        })?;
        let size = usize::try_from(length).map_err(|_| {
            TestRunnerError::InvalidGuestProtocol("guest string length is too large".into())
        })?;
        let end = start.checked_add(size).ok_or_else(|| {
            TestRunnerError::InvalidGuestProtocol("guest string range overflowed".into())
        })?;
        let bytes = machine.memory().get(start..end).ok_or_else(|| {
            TestRunnerError::InvalidGuestProtocol("guest string is outside RAM".into())
        })?;
        std::str::from_utf8(bytes)
            .map(str::to_owned)
            .map_err(|error| {
                TestRunnerError::InvalidGuestProtocol(format!("guest string is not UTF-8: {error}"))
            })
    }
}

const RUN_ALL: u64 = u64::MAX;
const DISCOVER: u64 = u64::MAX - 1;

#[derive(Debug, Clone)]
struct GuestCase {
    id: u64,
    name: String,
}

#[derive(Debug, Default)]
struct GuestRun {
    events: Vec<GuestEvent>,
    instructions: u64,
    finished: bool,
    stop: Option<GuestStop>,
}

#[derive(Debug, Clone)]
enum GuestEvent {
    Discovered { id: u64, name: String },
    Started { id: u64, name: String },
    Passed { id: u64 },
    Failed { id: u64, reason: String },
    Finished,
}

#[derive(Debug, Clone)]
enum GuestStop {
    GuestPanic,
    InstructionLimit,
    Trap(String),
}

impl fmt::Display for GuestStop {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::GuestPanic => f.write_str("guest panic"),
            Self::InstructionLimit => f.write_str("instruction limit exceeded"),
            Self::Trap(reason) => f.write_str(reason),
        }
    }
}

fn outcomes_from_run(cases: &[GuestCase], run: GuestRun, limit: u64) -> Vec<TestCaseResult> {
    let mut outcomes: Vec<Option<TestOutcome>> = vec![None; cases.len()];
    let mut current = None;
    for event in run.events {
        match event {
            GuestEvent::Started { id, name } => {
                if let Some(index) = cases.iter().position(|case| case.id == id) {
                    let case = &cases[index];
                    if case.name == name {
                        current = Some(index);
                    } else if let Some(outcome) = outcomes.get_mut(index) {
                        *outcome = Some(TestOutcome::Failed {
                            reason: "guest test name differed from discovery".into(),
                        });
                    }
                }
            }
            GuestEvent::Passed { id } => {
                if let Some(index) = cases.iter().position(|case| case.id == id) {
                    let outcome = &mut outcomes[index];
                    *outcome = Some(TestOutcome::Passed);
                    current = None;
                }
            }
            GuestEvent::Failed { id, reason } => {
                if let Some(index) = cases.iter().position(|case| case.id == id) {
                    let outcome = &mut outcomes[index];
                    *outcome = Some(TestOutcome::Failed { reason });
                    current = Some(index);
                };
            }
            GuestEvent::Discovered { .. } | GuestEvent::Finished => {}
        }
    }

    if let Some(stop) = run.stop {
        let reason = stop.to_string();
        let result = match stop {
            GuestStop::GuestPanic => None,
            GuestStop::InstructionLimit => Some(TestOutcome::TimedOut {
                instruction_limit: limit,
            }),
            GuestStop::Trap(_) => Some(TestOutcome::Trapped {
                reason: reason.clone(),
            }),
        };
        let index = current.or_else(|| outcomes.iter().position(Option::is_none));
        let slot = index.and_then(|index| outcomes.get_mut(index));
        if let (Some(slot @ None), Some(outcome)) = (slot, result) {
            *slot = Some(outcome);
        }
        for outcome in &mut outcomes {
            if outcome.is_none() {
                *outcome = Some(TestOutcome::NotRun {
                    reason: reason.clone(),
                });
            }
        }
    }

    cases
        .iter()
        .enumerate()
        .map(|(index, case)| TestCaseResult {
            name: case.name.clone(),
            outcome: outcomes[index]
                .take()
                .unwrap_or_else(|| TestOutcome::NotRun {
                    reason: "guest did not report a result".into(),
                }),
        })
        .collect()
}

fn run_command_with_timeout(
    command: &mut Command,
    timeout: Duration,
) -> Result<std::process::Output, TestRunnerError> {
    let mut child = command
        .spawn()
        .map_err(|error| TestRunnerError::Io(error.to_string()))?;
    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| TestRunnerError::Io("Cargo stdout was not captured".into()))?;
    let mut stderr = child
        .stderr
        .take()
        .ok_or_else(|| TestRunnerError::Io("Cargo stderr was not captured".into()))?;
    let stdout_reader = thread::spawn(move || {
        let mut bytes = Vec::new();
        let result = stdout.read_to_end(&mut bytes);
        (bytes, result)
    });
    let stderr_reader = thread::spawn(move || {
        let mut bytes = Vec::new();
        let result = stderr.read_to_end(&mut bytes);
        (bytes, result)
    });

    let start = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if start.elapsed() < timeout => thread::sleep(Duration::from_millis(10)),
            Ok(None) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = stdout_reader.join();
                let _ = stderr_reader.join();
                return Err(TestRunnerError::CargoTimeout { timeout });
            }
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(TestRunnerError::Io(error.to_string()));
            }
        }
    }
    let status = child
        .wait()
        .map_err(|error| TestRunnerError::Io(error.to_string()))?;
    let (stdout, stdout_result) = stdout_reader
        .join()
        .map_err(|_| TestRunnerError::Io("Cargo stdout reader panicked".into()))?;
    let (stderr, stderr_result) = stderr_reader
        .join()
        .map_err(|_| TestRunnerError::Io("Cargo stderr reader panicked".into()))?;
    stdout_result.map_err(|error| TestRunnerError::Io(error.to_string()))?;
    stderr_result.map_err(|error| TestRunnerError::Io(error.to_string()))?;
    Ok(std::process::Output {
        status,
        stdout,
        stderr,
    })
}
