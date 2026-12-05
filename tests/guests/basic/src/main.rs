#![no_std]
#![no_main]

use core::panic::PanicInfo;
use riscv_test_support::riscv_test_suite;

fn adds_in_guest() {
    assert_eq!(19u64 + 23, 42);
}

fn writes_guest_stack() {
    let mut values = [3u64, 4, 5];
    values[1] += values[0];
    assert_eq!(values, [3, 7, 5]);
}

riscv_test_suite!(adds_in_guest, writes_guest_stack);

#[panic_handler]
fn panic(info: &PanicInfo<'_>) -> ! {
    riscv_test_support::report_panic(info)
}
