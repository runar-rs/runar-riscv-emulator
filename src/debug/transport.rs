use super::module::{DebugModule, DmiOperation, DmiStatus};
use crate::machine::Machine;

const IR_IDCODE: u8 = 0x01;
const IR_DTMCS: u8 = 0x10;
const IR_DMI: u8 = 0x11;
const IR_BYPASS: u8 = 0x1f;
const DTM_IDCODE: u32 = 0x10e3_1913;
const DMI_ABITS: u8 = 7;

/// State in the standard 16-state IEEE 1149.1 TAP controller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TapState {
    TestLogicReset,
    RunTestIdle,
    SelectDrScan,
    CaptureDr,
    ShiftDr,
    Exit1Dr,
    PauseDr,
    Exit2Dr,
    UpdateDr,
    SelectIrScan,
    CaptureIr,
    ShiftIr,
    Exit1Ir,
    PauseIr,
    Exit2Ir,
    UpdateIr,
}

/// Signal-level JTAG DTM model connected to a software Debug Module.
///
/// Each [`JtagDtm::clock`] call represents one rising TCK edge with sampled
/// TMS/TDI inputs and returns the TDO bit for that edge.
pub struct JtagDtm {
    state: TapState,
    instruction: u8,
    ir_shift: u8,
    dr_shift: u64,
    dmi_response: u64,
    dmi_status: u8,
}

impl Default for JtagDtm {
    fn default() -> Self {
        Self::new()
    }
}

impl JtagDtm {
    /// Creates a TAP in Test-Logic-Reset with IDCODE selected.
    pub fn new() -> Self {
        Self {
            state: TapState::TestLogicReset,
            instruction: IR_IDCODE,
            ir_shift: 0,
            dr_shift: 0,
            dmi_response: 0,
            dmi_status: 0,
        }
    }

    /// Returns the current TAP state.
    pub fn state(&self) -> TapState {
        self.state
    }

    /// Clocks one TAP edge and services DMI requests at Update-DR.
    pub fn clock(
        &mut self,
        tms: bool,
        tdi: bool,
        debug_module: &mut DebugModule,
        machine: &mut Machine,
    ) -> bool {
        let tdo = match self.state {
            TapState::ShiftIr => {
                let bit = self.ir_shift & 1 != 0;
                self.ir_shift = (self.ir_shift >> 1) | (u8::from(tdi) << 4);
                bit
            }
            TapState::ShiftDr => {
                let bit = self.dr_shift & 1 != 0;
                self.dr_shift >>= 1;
                if tdi {
                    self.dr_shift |= 1 << (self.dr_width() - 1);
                }
                bit
            }
            _ => false,
        };

        match self.state {
            TapState::CaptureIr => self.ir_shift = 0x01,
            TapState::UpdateIr => self.instruction = self.ir_shift & 0x1f,
            TapState::CaptureDr => self.capture_dr(),
            TapState::UpdateDr => self.update_dr(debug_module, machine),
            _ => {}
        }
        let next = next_state(self.state, tms);
        if next == TapState::TestLogicReset {
            self.reset_tap();
        } else {
            self.state = next;
        }
        tdo
    }

    fn dr_width(&self) -> u32 {
        match self.instruction {
            IR_IDCODE | IR_DTMCS => 32,
            IR_BYPASS => 1,
            IR_DMI => 34 + u32::from(DMI_ABITS),
            _ => 1,
        }
    }

    fn capture_dr(&mut self) {
        self.dr_shift = match self.instruction {
            IR_IDCODE => u64::from(DTM_IDCODE),
            IR_DTMCS => {
                u64::from(1 | (u32::from(DMI_ABITS) << 4) | (u32::from(self.dmi_status) << 10))
            }
            IR_DMI => self.dmi_response,
            _ => 0,
        };
    }

    fn update_dr(&mut self, debug_module: &mut DebugModule, machine: &mut Machine) {
        match self.instruction {
            IR_DTMCS => {
                if self.dr_shift & ((1 << 16) | (1 << 17)) != 0 {
                    self.dmi_status = 0;
                    self.dmi_response = 0;
                }
            }
            IR_DMI => {
                if self.dmi_status != 0 {
                    return;
                }
                let operation = (self.dr_shift & 3) as u8;
                let data = (self.dr_shift >> 2) as u32;
                let address = (self.dr_shift >> 34) as u32;
                let op = match operation {
                    0 => DmiOperation::Nop,
                    1 => DmiOperation::Read,
                    2 => DmiOperation::Write,
                    _ => {
                        self.dmi_status = 2;
                        return;
                    }
                };
                let response = debug_module.access(op, address, data, machine);
                let status = match response.status {
                    DmiStatus::Success => 0,
                    DmiStatus::Failed => 2,
                    DmiStatus::Busy => 3,
                };
                self.dmi_response = (u64::from(address) << 34)
                    | (u64::from(response.data) << 2)
                    | u64::from(status);
                if status != 0 {
                    self.dmi_status = status;
                }
            }
            _ => {}
        }
    }

    fn reset_tap(&mut self) {
        self.state = TapState::TestLogicReset;
        self.instruction = IR_IDCODE;
        self.dmi_status = 0;
        self.dmi_response = 0;
    }
}

fn next_state(state: TapState, tms: bool) -> TapState {
    use TapState::*;
    match (state, tms) {
        (TestLogicReset, false) => RunTestIdle,
        (TestLogicReset, true) => TestLogicReset,
        (RunTestIdle, false) => RunTestIdle,
        (RunTestIdle, true) => SelectDrScan,
        (SelectDrScan, false) => CaptureDr,
        (SelectDrScan, true) => SelectIrScan,
        (CaptureDr, false) => ShiftDr,
        (CaptureDr, true) => Exit1Dr,
        (ShiftDr, false) => ShiftDr,
        (ShiftDr, true) => Exit1Dr,
        (Exit1Dr, false) => PauseDr,
        (Exit1Dr, true) => UpdateDr,
        (PauseDr, false) => PauseDr,
        (PauseDr, true) => Exit2Dr,
        (Exit2Dr, false) => ShiftDr,
        (Exit2Dr, true) => UpdateDr,
        (UpdateDr, false) => RunTestIdle,
        (UpdateDr, true) => SelectDrScan,
        (SelectIrScan, false) => CaptureIr,
        (SelectIrScan, true) => TestLogicReset,
        (CaptureIr, false) => ShiftIr,
        (CaptureIr, true) => Exit1Ir,
        (ShiftIr, false) => ShiftIr,
        (ShiftIr, true) => Exit1Ir,
        (Exit1Ir, false) => PauseIr,
        (Exit1Ir, true) => UpdateIr,
        (PauseIr, false) => PauseIr,
        (PauseIr, true) => Exit2Ir,
        (Exit2Ir, false) => ShiftIr,
        (Exit2Ir, true) => UpdateIr,
        (UpdateIr, false) => RunTestIdle,
        (UpdateIr, true) => SelectDrScan,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clock(tap: &mut JtagDtm, tms: bool, tdi: bool, dm: &mut DebugModule, machine: &mut Machine) {
        tap.clock(tms, tdi, dm, machine);
    }

    fn select_instruction(
        tap: &mut JtagDtm,
        instruction: u8,
        dm: &mut DebugModule,
        machine: &mut Machine,
    ) {
        clock(tap, true, false, dm, machine);
        clock(tap, true, false, dm, machine);
        clock(tap, false, false, dm, machine);
        clock(tap, false, false, dm, machine);
        for bit in 0..5 {
            clock(tap, bit == 4, instruction & (1 << bit) != 0, dm, machine);
        }
        clock(tap, true, false, dm, machine);
        clock(tap, false, false, dm, machine);
    }

    fn scan_dr(
        tap: &mut JtagDtm,
        input: u64,
        width: u32,
        dm: &mut DebugModule,
        machine: &mut Machine,
    ) -> u64 {
        clock(tap, true, false, dm, machine);
        clock(tap, false, false, dm, machine);
        clock(tap, false, false, dm, machine);
        let mut output = 0;
        for bit in 0..width {
            let tdo = tap.clock(bit + 1 == width, input & (1 << bit) != 0, dm, machine);
            output |= u64::from(tdo) << bit;
        }
        clock(tap, true, false, dm, machine);
        clock(tap, false, false, dm, machine);
        output
    }

    #[test]
    fn tap_reset_and_idle_transitions_follow_jtag_state_machine() {
        let mut tap = JtagDtm::new();
        let mut debug = DebugModule::new();
        let mut machine = Machine::new(8);
        machine.add_hart(0).unwrap();

        assert_eq!(tap.state(), TapState::TestLogicReset);
        tap.clock(false, false, &mut debug, &mut machine);
        assert_eq!(tap.state(), TapState::RunTestIdle);
        tap.clock(true, false, &mut debug, &mut machine);
        assert_eq!(tap.state(), TapState::SelectDrScan);
        tap.clock(true, false, &mut debug, &mut machine);
        assert_eq!(tap.state(), TapState::SelectIrScan);
        tap.clock(true, false, &mut debug, &mut machine);
        assert_eq!(tap.state(), TapState::TestLogicReset);
    }

    #[test]
    fn jtag_dtm_transfers_a_dmi_status_read() {
        let mut tap = JtagDtm::new();
        let mut debug = DebugModule::new();
        let mut machine = Machine::new(8);
        machine.add_hart(0).unwrap();
        clock(&mut tap, false, false, &mut debug, &mut machine);
        select_instruction(&mut tap, IR_DMI, &mut debug, &mut machine);

        let activate = (u64::from(0x10u32) << 34) | (1 << 2) | 2;
        scan_dr(
            &mut tap,
            activate,
            34 + u32::from(DMI_ABITS),
            &mut debug,
            &mut machine,
        );
        let status_read = (u64::from(0x11u32) << 34) | 1;
        scan_dr(
            &mut tap,
            status_read,
            34 + u32::from(DMI_ABITS),
            &mut debug,
            &mut machine,
        );
        let response = scan_dr(
            &mut tap,
            0,
            34 + u32::from(DMI_ABITS),
            &mut debug,
            &mut machine,
        );
        assert_eq!(response & 3, 0);
        assert_eq!((response >> 2) as u32 & 0xf, 3);
    }

    #[test]
    fn dtmcs_dmireset_clears_a_sticky_dmi_error() {
        let mut tap = JtagDtm::new();
        let mut debug = DebugModule::new();
        let mut machine = Machine::new(8);
        machine.add_hart(0).unwrap();
        clock(&mut tap, false, false, &mut debug, &mut machine);
        select_instruction(&mut tap, IR_DMI, &mut debug, &mut machine);
        scan_dr(
            &mut tap,
            3,
            34 + u32::from(DMI_ABITS),
            &mut debug,
            &mut machine,
        );

        select_instruction(&mut tap, IR_DTMCS, &mut debug, &mut machine);
        let status = scan_dr(&mut tap, 0, 32, &mut debug, &mut machine);
        assert_eq!((status >> 10) & 7, 2);
        scan_dr(&mut tap, 1 << 16, 32, &mut debug, &mut machine);
        let cleared = scan_dr(&mut tap, 0, 32, &mut debug, &mut machine);
        assert_eq!((cleared >> 10) & 7, 0);
    }
}
