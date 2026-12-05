#![no_std]
#![no_main]

use core::panic::PanicInfo;
use riscv_test_support::riscv_test_suite;

fn reports_assertion_failure() {
    assert_eq!(1u32, 2);
}

riscv_test_suite!(reports_assertion_failure);

#[panic_handler]
fn panic(info: &PanicInfo<'_>) -> ! {
    riscv_test_support::report_panic(info)
}
