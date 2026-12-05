#![no_std]
//! `no_std` guest-side registration and reporting for the host RISC-V test runner.
//!
//! A guest binary declares its cases with [`riscv_test_suite!`] and supplies a
//! panic handler that calls [`report_panic`]. The host runner discovers cases
//! and receives their names and outcomes through the private ECALL event ABI.

use core::panic::PanicInfo;

/// Selection value that asks the guest runtime to execute every registered case.
pub const RUN_ALL: u64 = u64::MAX;
/// Selection value that asks the guest runtime to report case names without running them.
pub const DISCOVER: u64 = u64::MAX - 1;

const ABI_MAGIC: u64 = 0x5255_4e41_5254_5354;
const EVENT_DISCOVER: u64 = 1;
const EVENT_START: u64 = 2;
const EVENT_PASS: u64 = 3;
const EVENT_FAIL: u64 = 4;
const EVENT_FINISH: u64 = 5;

static mut CURRENT_TEST: usize = usize::MAX;

/// A registered guest test and its stable display name.
pub struct TestCase {
    name: &'static str,
    test: fn(),
}

impl TestCase {
    /// Creates a test entry for [`riscv_test_suite!`].
    pub const fn new(name: &'static str, test: fn()) -> Self {
        Self { name, test }
    }
}

/// Runs the registered cases selected by the host runner and then stops.
///
/// The runner passes [`RUN_ALL`] in `a0` to run a suite, [`DISCOVER`] to
/// enumerate case names without executing them, or a zero-based case index to
/// execute one case. Results are sent to the host through the test event ABI.
///
/// This function does not return: after reporting its completion it enters a
/// spin loop so that the guest cannot continue into uninitialized code.
pub fn run(tests: &[TestCase], selection: u64) -> ! {
    if selection == DISCOVER {
        for (index, test) in tests.iter().enumerate() {
            report(
                EVENT_DISCOVER,
                index as u64,
                test.name.as_ptr() as u64,
                test.name.len() as u64,
                0,
                0,
            );
        }
        report(EVENT_FINISH, 0, 0, 0, 0, 0);
        stop();
    }

    if selection == RUN_ALL {
        for (index, test) in tests.iter().enumerate() {
            run_case(index, test);
        }
        report(EVENT_FINISH, 0, 0, 0, 0, 0);
        stop();
    }

    let Some(test) = tests.get(selection as usize) else {
        report(EVENT_FAIL, selection, 0, 0, 0, 0);
        stop();
    };
    run_case(selection as usize, test);
    report(EVENT_FINISH, 0, 0, 0, 0, 0);
    stop()
}

/// Reports an aborting guest panic to the host before stopping execution.
pub fn report_panic(info: &PanicInfo<'_>) -> ! {
    let index = unsafe { core::ptr::addr_of!(CURRENT_TEST).read_volatile() };
    let (file, line, column) = info
        .location()
        .map(|location| {
            (
                location.file().as_ptr() as u64,
                location.line() as u64,
                location.column() as u64,
            )
        })
        .unwrap_or((0, 0, 0));
    let file_length = info.location().map_or(0, |location| location.file().len() as u64);
    report(EVENT_FAIL, index as u64, line, column, file, file_length);
    stop()
}

/// Reports a case start, calls its test function, and reports success on return.
///
/// A panic does not return from the test function; the guest panic handler
/// reports that failure instead.
fn run_case(index: usize, test: &TestCase) {
    unsafe {
        core::ptr::addr_of_mut!(CURRENT_TEST).write_volatile(index);
    }
    report(
        EVENT_START,
        index as u64,
        test.name.as_ptr() as u64,
        test.name.len() as u64,
        0,
        0,
    );
    (test.test)();
    report(EVENT_PASS, index as u64, 0, 0, 0, 0);
}

/// Sends one guest test event and its payload to the emulator using `ecall`.
///
/// Payload meanings depend on the event type and are decoded by the host
/// runner. Guest programs should use the public suite and panic APIs rather
/// than call this internal protocol function.
fn report(event: u64, a0: u64, a1: u64, a2: u64, a3: u64, a4: u64) {
    unsafe {
        core::arch::asm!(
            "ecall",
            in("a7") ABI_MAGIC,
            in("a6") event,
            in("a0") a0,
            in("a1") a1,
            in("a2") a2,
            in("a3") a3,
            in("a4") a4,
            options(nostack)
        );
    }
}

/// Keeps the guest in a terminal spin loop after its final event.
fn stop() -> ! {
    loop {
        core::hint::spin_loop();
    }
}

/// Declares the functions included in a guest suite and emits its bare-metal
/// entry point.
///
/// Each identifier must name a zero-argument function with the signature
/// `fn()`. The macro generates the `_start` assembly entry and the
/// `__riscv_test_main` function used by the host runner. The binary must also
/// provide a panic handler that calls [`report_panic`].
///
/// # Example
///
/// ```ignore
/// use core::panic::PanicInfo;
/// use riscv_test_support::riscv_test_suite;
///
/// fn adds_two_numbers() {
///     assert_eq!(20u64 + 22, 42);
/// }
///
/// riscv_test_suite!(adds_two_numbers);
///
/// #[panic_handler]
/// fn panic(info: &PanicInfo<'_>) -> ! {
///     riscv_test_support::report_panic(info)
/// }
/// ```
#[macro_export]
macro_rules! riscv_test_suite {
    ($($test:ident),+ $(,)?) => {
        core::arch::global_asm!(
            ".section .text.entry",
            ".globl _start",
            ".type _start,@function",
            "_start:",
            "la sp, __stack_top",
            "call __riscv_test_main",
            "1: j 1b"
        );

        #[doc = "Guest entry point generated by `riscv_test_suite!`."]
        #[unsafe(no_mangle)]
        pub extern "C" fn __riscv_test_main(selection: u64) -> ! {
            let tests = [$(
                $crate::TestCase::new(stringify!($test), $test),
            )+];
            $crate::run(&tests, selection)
        }
    };
}
