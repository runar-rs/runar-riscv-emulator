use crate::machine::Machine;

const DMCONTROL: u32 = 0x10;
const DMSTATUS: u32 = 0x11;
const HARTINFO: u32 = 0x12;
const HAWINDOWSEL: u32 = 0x14;
const HAWINDOW: u32 = 0x15;
const ABSTRACTCS: u32 = 0x16;
const COMMAND: u32 = 0x17;
const ABSTRACTAUTO: u32 = 0x18;
const PROGBUF0: u32 = 0x20;
const SBCS: u32 = 0x38;
const SBADDRESS0: u32 = 0x39;
const SBDATA0: u32 = 0x3c;

const DMCONTROL_HALTREQ: u32 = 1 << 31;
const DMCONTROL_RESUMEREQ: u32 = 1 << 30;
const DMCONTROL_HARTRESET: u32 = 1 << 29;
const DMCONTROL_ACKHAVERESET: u32 = 1 << 28;
const DMCONTROL_NDMRESET: u32 = 1 << 1;
const DMCONTROL_DMACTIVE: u32 = 1;
const DMCONTROL_HASEL: u32 = 1 << 26;

/// Operation requested through the Debug Module Interface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DmiOperation {
    Nop,
    Read,
    Write,
}

/// Result code returned by a DMI request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DmiStatus {
    Success,
    Failed,
    Busy,
}

/// A DMI request and its response value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DmiResponse {
    pub status: DmiStatus,
    pub data: u32,
}

/// Software model of the core RISC-V Debug Specification v1.0 Debug Module.
///
/// It models DMI registers, hart control and selection, GPR/CSR abstract
/// access, quick access, program-buffer execution, flat-RAM SBA, and basic
/// `mcontrol` triggers with chaining and before/after timing. Authentication is
/// fixed to authenticated; asynchronous DMI busy timing, data-select matching,
/// `MASK_LOW`/`MASK_HIGH`, and non-match trigger modes are not modeled. Physical
/// JTAG signaling is provided by [`super::transport`].
pub struct DebugModule {
    active: bool,
    hartsel: u32,
    hasel: bool,
    hawindowsel: u32,
    hawindow: u32,
    haltreq: bool,
    resumereq: bool,
    ndmreset: bool,
    resumeack: Vec<u64>,
    havereset: Vec<u64>,
    data: [u32; 12],
    command: u32,
    abstractauto: u32,
    cmderr: u8,
    progbuf: [u32; 16],
    sbcs: u32,
    sbaddress: u64,
    sbdata: u64,
}

impl Default for DebugModule {
    fn default() -> Self {
        Self::new()
    }
}

impl DebugModule {
    /// Creates an inactive debug module with no pending commands.
    pub fn new() -> Self {
        Self {
            active: false,
            hartsel: 0,
            hasel: false,
            hawindowsel: 0,
            hawindow: 0,
            haltreq: false,
            resumereq: false,
            ndmreset: false,
            resumeack: Vec::new(),
            havereset: Vec::new(),
            data: [0; 12],
            command: 0,
            abstractauto: 0,
            cmderr: 0,
            progbuf: [0x0010_0073; 16],
            sbcs: 3 << 17,
            sbaddress: 0,
            sbdata: 0,
        }
    }

    /// Executes one DMI operation against this module and the supplied machine.
    pub fn access(
        &mut self,
        operation: DmiOperation,
        address: u32,
        value: u32,
        machine: &mut Machine,
    ) -> DmiResponse {
        if !self.active && address != DMCONTROL {
            return DmiResponse {
                status: DmiStatus::Success,
                data: 0,
            };
        }
        match operation {
            DmiOperation::Nop => DmiResponse {
                status: DmiStatus::Success,
                data: 0,
            },
            DmiOperation::Read => DmiResponse {
                status: DmiStatus::Success,
                data: self.read_register(address, machine).unwrap_or(0),
            },
            DmiOperation::Write => {
                self.write_register(address, value, machine);
                DmiResponse {
                    status: DmiStatus::Success,
                    data: 0,
                }
            }
        }
    }

    fn read_register(&mut self, address: u32, machine: &mut Machine) -> Option<u32> {
        match address {
            0x04..=0x0f => Some(self.data[(address - 0x04) as usize]),
            DMCONTROL => Some(self.dmcontrol_value()),
            DMSTATUS => Some(self.dmstatus_value(machine)),
            HARTINFO => Some(2 << 20),
            HAWINDOWSEL => Some(self.hawindowsel),
            HAWINDOW => Some(self.hawindow),
            ABSTRACTCS => Some((16 << 24) | 12 | ((self.cmderr as u32) << 8)),
            COMMAND => Some(self.command),
            ABSTRACTAUTO => Some(self.abstractauto),
            PROGBUF0..=0x2f => Some(self.progbuf[(address - PROGBUF0) as usize]),
            SBCS => Some(self.sbcs_value()),
            SBADDRESS0..=0x3a => Some((self.sbaddress >> (32 * (address - SBADDRESS0))) as u32),
            SBDATA0..=0x3f => {
                let index = (address - SBDATA0) as usize;
                let data = (self.sbdata >> (32 * index)) as u32;
                if address == SBDATA0 && self.sbcs & (1 << 15) != 0 {
                    self.perform_sba_read(machine);
                }
                Some(data)
            }
            _ => None,
        }
    }

    fn write_register(&mut self, address: u32, value: u32, machine: &mut Machine) -> bool {
        match address {
            0x04..=0x0f => {
                self.data[(address - 0x04) as usize] = value;
                if self.abstractauto & (1 << (address - 0x04)) != 0 {
                    self.execute_abstract_command(machine);
                }
                true
            }
            DMCONTROL => self.write_dmcontrol(value, machine),
            HAWINDOWSEL => {
                self.hawindowsel = value & 0x1f_ffff;
                true
            }
            HAWINDOW => {
                self.hawindow = value;
                true
            }
            ABSTRACTCS => {
                let clear = ((value >> 8) & 7) as u8;
                if self.cmderr != 0 && clear != 0 {
                    self.cmderr = 0;
                }
                true
            }
            COMMAND => {
                self.command = value;
                self.execute_abstract_command(machine);
                true
            }
            ABSTRACTAUTO => {
                self.abstractauto = value & 0xffff_0fff;
                true
            }
            PROGBUF0..=0x2f => {
                let index = (address - PROGBUF0) as usize;
                self.progbuf[index] = value;
                if self.abstractauto & (1 << (16 + index)) != 0 {
                    self.execute_abstract_command(machine);
                }
                true
            }
            SBCS => {
                let old_error = self.sbcs & (7 << 12);
                let written_error = value & (7 << 12);
                let error = if written_error != 0 {
                    old_error & !written_error
                } else {
                    old_error
                };
                self.sbcs = (value & ((1 << 20) | (1 << 16) | (1 << 15) | (7 << 17)))
                    | (3 << 29)
                    | (64 << 5)
                    | error;
                true
            }
            SBADDRESS0..=0x3a => {
                let shift = 32 * (address - SBADDRESS0);
                let mask = !(u64::from(u32::MAX) << shift);
                self.sbaddress = (self.sbaddress & mask) | (u64::from(value) << shift);
                if address == SBADDRESS0 && self.sbcs & (1 << 20) != 0 {
                    self.perform_sba_read(machine);
                }
                true
            }
            SBDATA0..=0x3f => {
                let shift = 32 * (address - SBDATA0);
                let mask = !(u64::from(u32::MAX) << shift);
                self.sbdata = (self.sbdata & mask) | (u64::from(value) << shift);
                if address == SBDATA0 {
                    self.perform_sba_write(machine);
                }
                true
            }
            _ => false,
        }
    }

    fn write_dmcontrol(&mut self, value: u32, machine: &mut Machine) -> bool {
        let was_active = self.active;
        self.active = value & DMCONTROL_DMACTIVE != 0;
        self.hartsel = ((value >> 16) & 0x3ff) << 10 | ((value >> 6) & 0x3ff);
        if !self.active {
            if was_active {
                self.data = [0; 12];
                self.command = 0;
                self.abstractauto = 0;
                self.cmderr = 0;
                self.progbuf = [0x0010_0073; 16];
                self.sbcs = 0;
                self.sbaddress = 0;
                self.sbdata = 0;
                self.haltreq = false;
                self.resumereq = false;
                self.ndmreset = false;
                self.hasel = false;
                self.hawindowsel = 0;
                self.hawindow = 0;
                self.resumeack.clear();
                self.havereset.clear();
            }
            return true;
        }
        self.haltreq = value & DMCONTROL_HALTREQ != 0;
        self.resumereq = value & DMCONTROL_RESUMEREQ != 0;
        self.hasel = value & DMCONTROL_HASEL != 0;
        let ndmreset = value & DMCONTROL_NDMRESET != 0;
        if ndmreset && !self.ndmreset {
            machine.reset_harts();
            self.havereset = (0..machine.hart_count())
                .filter_map(|index| machine.hart_id_for_index(index))
                .collect();
            self.resumeack.clear();
        }
        self.ndmreset = ndmreset;
        let requested = self.requested_hart_indices();
        let selected: Vec<u64> = requested
            .iter()
            .filter_map(|index| machine.hart_id_for_index(*index))
            .collect();
        let has_hart_action =
            value & (DMCONTROL_HALTREQ | DMCONTROL_RESUMEREQ | DMCONTROL_HARTRESET) != 0;
        if has_hart_action && (selected.is_empty() || selected.len() != requested.len()) {
            return false;
        }
        for hart_id in &selected {
            if value & DMCONTROL_HARTRESET != 0 {
                if machine.reset_hart(*hart_id).is_err() {
                    return false;
                }
                self.resumeack.retain(|id| id != hart_id);
                if !self.havereset.contains(hart_id) {
                    self.havereset.push(*hart_id);
                }
            }
            if value & DMCONTROL_ACKHAVERESET != 0 {
                self.havereset.retain(|id| id != hart_id);
            }
            if value & DMCONTROL_HALTREQ != 0 {
                if machine.debug_halt_hart(*hart_id, 3).is_err() {
                    return false;
                }
                self.resumeack.retain(|id| id != hart_id);
            }
            if value & DMCONTROL_RESUMEREQ != 0 {
                match machine.debug_resume_hart(*hart_id) {
                    Ok(true) => {
                        if !self.resumeack.contains(hart_id) {
                            self.resumeack.push(*hart_id);
                        }
                    }
                    Ok(false) => {}
                    Err(_) => return false,
                }
            }
        }
        true
    }

    fn dmcontrol_value(&self) -> u32 {
        ((self.hartsel & 0x3ff) << 6)
            | (((self.hartsel >> 10) & 0x3ff) << 16)
            | (u32::from(self.haltreq) << 31)
            | (u32::from(self.resumereq) << 30)
            | (u32::from(self.hasel) << 26)
            | (u32::from(self.ndmreset) << 1)
            | u32::from(self.active)
    }

    fn dmstatus_value(&self, machine: &Machine) -> u32 {
        let requested = self.requested_hart_indices();
        let selected: Vec<_> = requested
            .iter()
            .map(|index| machine.hart_id_for_index(*index))
            .collect();
        let available: Vec<_> = selected
            .iter()
            .filter_map(|id| id.and_then(|id| machine.hart(id).map(|hart| (id, hart))))
            .collect();
        let mut status = 3 | (1 << 7) | (1 << 22);
        let any_halted = available.iter().any(|(_, hart)| hart.is_debug_halted());
        let all_halted = !selected.is_empty()
            && available.len() == selected.len()
            && available.iter().all(|(_, hart)| hart.is_debug_halted());
        let any_running = available.iter().any(|(_, hart)| !hart.is_debug_halted());
        let all_running = !selected.is_empty()
            && available.len() == selected.len()
            && available.iter().all(|(_, hart)| !hart.is_debug_halted());
        if any_halted {
            status |= 1 << 8;
        }
        if all_halted {
            status |= 1 << 9;
        }
        if any_running {
            status |= 1 << 10;
        }
        if all_running {
            status |= 1 << 11;
        }
        if selected.iter().any(Option::is_none) {
            status |= 1 << 14;
        }
        if !selected.is_empty() && selected.iter().all(Option::is_none) {
            status |= (1 << 14) | (1 << 15);
        }
        let any_resumeack = available.iter().any(|(id, _)| self.resumeack.contains(id));
        let all_resumeack = !selected.is_empty()
            && available.len() == selected.len()
            && available.iter().all(|(id, _)| self.resumeack.contains(id));
        if any_resumeack {
            status |= 1 << 16;
        }
        if all_resumeack {
            status |= 1 << 17;
        }
        let any_havereset = available.iter().any(|(id, _)| self.havereset.contains(id));
        let all_havereset = !selected.is_empty()
            && available.len() == selected.len()
            && available.iter().all(|(id, _)| self.havereset.contains(id));
        if any_havereset {
            status |= 1 << 18;
        }
        if all_havereset {
            status |= 1 << 19;
        }
        status
    }

    fn requested_hart_indices(&self) -> Vec<usize> {
        if !self.hasel {
            return vec![self.hartsel as usize];
        }
        let Some(base) = self.hawindowsel.checked_mul(32) else {
            return Vec::new();
        };
        (0..32)
            .filter(|bit| self.hawindow & (1 << bit) != 0)
            .filter_map(|bit| base.checked_add(bit))
            .map(|index| index as usize)
            .collect()
    }

    fn execute_abstract_command(&mut self, machine: &mut Machine) {
        if self.cmderr != 0 {
            return;
        }
        let command_type = self.command >> 24;
        if command_type == 1 {
            self.execute_quick_access(machine);
            return;
        }
        if command_type != 0 {
            self.cmderr = 2;
            return;
        }
        let Some(hart_id) = machine.hart_id_for_index(self.hartsel as usize) else {
            self.cmderr = 2;
            return;
        };
        let transfer = self.command & (1 << 17) != 0;
        let postexec = self.command & (1 << 18) != 0;
        let postincrement = self.command & (1 << 19) != 0;
        if transfer {
            let size = (self.command >> 20) & 7;
            if size != 2 && size != 3 {
                self.cmderr = 2;
                return;
            }
            let register = (self.command & 0xffff) as u16;
            let write = self.command & (1 << 16) != 0;
            let value = if size == 2 {
                u64::from(self.data[0])
            } else {
                u64::from(self.data[0]) | (u64::from(self.data[1]) << 32)
            };
            let Some(hart) = machine.hart_mut(hart_id) else {
                self.cmderr = 2;
                return;
            };
            if !hart.is_debug_halted() {
                self.cmderr = 4;
                return;
            }
            if write {
                let success = if (0x1000..=0x101f).contains(&register) {
                    hart.set_register((register - 0x1000) as usize, value)
                } else if register >= 0x1000 {
                    false
                } else if (0x7a0..=0x7a3).contains(&register) || (0x7b0..=0x7b3).contains(&register)
                {
                    hart.debug_write_csr(register, value)
                } else {
                    hart.set_csr(register, value)
                };
                if !success {
                    self.cmderr = 3;
                    return;
                }
            } else {
                let read = if (0x1000..=0x101f).contains(&register) {
                    hart.register((register - 0x1000) as usize)
                } else if register >= 0x1000 {
                    None
                } else {
                    hart.debug_read_csr(register)
                };
                let Some(read) = read else {
                    self.cmderr = 3;
                    return;
                };
                self.data[0] = read as u32;
                if size == 3 {
                    self.data[1] = (read >> 32) as u32;
                }
            }

            if postincrement {
                self.command = (self.command & !0xffff) | (register.wrapping_add(1) as u32);
            }
        } else if !postexec {
            return;
        } else if machine
            .hart(hart_id)
            .is_none_or(|hart| !hart.is_debug_halted())
        {
            self.cmderr = 4;
            return;
        }
        if postexec {
            let program_length = self
                .progbuf
                .iter()
                .position(|instruction| *instruction == 0x0010_0073)
                .map_or(self.progbuf.len(), |index| index + 1);
            if machine
                .execute_debug_program(hart_id, &self.progbuf[..program_length], 1024)
                .is_err()
            {
                self.cmderr = 3;
            }
        }
    }

    fn execute_quick_access(&mut self, machine: &mut Machine) {
        if self.command & 0x00ff_ffff != 0 {
            self.cmderr = 2;
            return;
        }
        let Some(hart_id) = machine.hart_id_for_index(self.hartsel as usize) else {
            self.cmderr = 2;
            return;
        };
        if machine
            .hart(hart_id)
            .is_none_or(|hart| hart.is_debug_halted())
        {
            self.cmderr = 4;
            return;
        }
        if machine.debug_halt_hart(hart_id, 3).is_err() {
            self.cmderr = 4;
            return;
        }

        let program_length = self
            .progbuf
            .iter()
            .position(|instruction| *instruction == 0x0010_0073)
            .map_or(self.progbuf.len(), |index| index + 1);
        if machine
            .execute_debug_program(hart_id, &self.progbuf[..program_length], 1024)
            .is_err()
        {
            self.cmderr = 3;
            return;
        }
        match machine.debug_resume_hart(hart_id) {
            Ok(true) | Ok(false) => {}
            Err(_) => self.cmderr = 4,
        }
    }

    fn sbcs_value(&self) -> u32 {
        (3 << 29)
            | (7 << 25)
            | (64 << 5)
            | (self.sbcs & ((1 << 20) | (1 << 16) | (1 << 15) | (7 << 17) | (7 << 12)))
    }

    fn sba_width(&self) -> Option<usize> {
        match (self.sbcs >> 17) & 7 {
            0 => Some(1),
            1 => Some(2),
            2 => Some(4),
            3 => Some(8),
            _ => None,
        }
    }

    fn perform_sba_read(&mut self, machine: &Machine) {
        let Some(width) = self.sba_width() else {
            self.set_sb_error(4);
            return;
        };
        let Some(start) = usize::try_from(self.sbaddress).ok() else {
            self.set_sb_error(2);
            return;
        };
        if !self.sbaddress.is_multiple_of(width as u64) {
            self.set_sb_error(3);
            return;
        }
        let Some(end) = start.checked_add(width) else {
            self.set_sb_error(2);
            return;
        };
        let Some(bytes) = machine.memory().get(start..end) else {
            self.set_sb_error(2);
            return;
        };
        self.sbdata = bytes.iter().enumerate().fold(0, |value, (index, byte)| {
            value | ((*byte as u64) << (index * 8))
        });
        if self.sbcs & (1 << 16) != 0 {
            self.sbaddress = self.sbaddress.wrapping_add(width as u64);
        }
    }

    fn perform_sba_write(&mut self, machine: &mut Machine) {
        let Some(width) = self.sba_width() else {
            self.set_sb_error(4);
            return;
        };
        let Some(start) = usize::try_from(self.sbaddress).ok() else {
            self.set_sb_error(2);
            return;
        };
        if !self.sbaddress.is_multiple_of(width as u64) {
            self.set_sb_error(3);
            return;
        }
        let Some(end) = start.checked_add(width) else {
            self.set_sb_error(2);
            return;
        };
        let Some(bytes) = machine.memory_mut().get_mut(start..end) else {
            self.set_sb_error(2);
            return;
        };
        for (index, byte) in bytes.iter_mut().enumerate() {
            *byte = (self.sbdata >> (index * 8)) as u8;
        }
        if self.sbcs & (1 << 16) != 0 {
            self.sbaddress = self.sbaddress.wrapping_add(width as u64);
        }
    }

    fn set_sb_error(&mut self, error: u32) {
        self.sbcs = (self.sbcs & !(7 << 12)) | ((error & 7) << 12);
    }

    /// Requests an architectural single-step on a halted hart.
    pub fn step_hart(&mut self, machine: &mut Machine) -> Result<(), u64> {
        let Some(hart_id) = machine.hart_id_for_index(self.hartsel as usize) else {
            return Err(u64::from(self.hartsel));
        };
        if !machine
            .hart_mut(hart_id)
            .is_some_and(|hart| hart.resume_debug_mode())
        {
            return Err(hart_id);
        }
        let result = machine.step_hart(hart_id);
        let cause = match result {
            Ok(()) => 4,
            Err(_) => 2,
        };
        machine
            .debug_halt_hart(hart_id, cause)
            .map_err(|_| hart_id)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_dm(debug: &mut DebugModule, machine: &mut Machine, address: u32, value: u32) {
        assert_eq!(
            debug
                .access(DmiOperation::Write, address, value, machine)
                .status,
            DmiStatus::Success
        );
    }

    fn read_dm(debug: &mut DebugModule, machine: &mut Machine, address: u32) -> u32 {
        let response = debug.access(DmiOperation::Read, address, 0, machine);
        assert_eq!(response.status, DmiStatus::Success);
        response.data
    }

    #[test]
    fn dmi_controls_harts_and_accesses_gprs() {
        let mut machine = Machine::new(32);
        machine.add_hart(99).unwrap();
        let mut debug = DebugModule::new();
        write_dm(&mut debug, &mut machine, DMCONTROL, DMCONTROL_DMACTIVE);
        write_dm(
            &mut debug,
            &mut machine,
            DMCONTROL,
            DMCONTROL_DMACTIVE | DMCONTROL_HALTREQ,
        );
        assert_ne!(read_dm(&mut debug, &mut machine, DMSTATUS) & (1 << 8), 0);

        write_dm(&mut debug, &mut machine, 0x04, 0x1234_5678);
        write_dm(&mut debug, &mut machine, 0x05, 0x9abc_def0);
        write_dm(
            &mut debug,
            &mut machine,
            COMMAND,
            (3 << 20) | (1 << 17) | (1 << 16) | 0x1001,
        );
        write_dm(
            &mut debug,
            &mut machine,
            COMMAND,
            (3 << 20) | (1 << 17) | 0x1001,
        );
        assert_eq!(read_dm(&mut debug, &mut machine, 0x04), 0x1234_5678);
        assert_eq!(read_dm(&mut debug, &mut machine, 0x05), 0x9abc_def0);
        assert_eq!(read_dm(&mut debug, &mut machine, ABSTRACTCS) & (7 << 8), 0);
    }

    #[test]
    fn system_bus_access_reads_and_writes_flat_ram() {
        let mut machine = Machine::new(16);
        machine.add_hart(0).unwrap();
        let mut debug = DebugModule::new();
        write_dm(&mut debug, &mut machine, DMCONTROL, DMCONTROL_DMACTIVE);
        write_dm(&mut debug, &mut machine, SBCS, 2 << 17);
        write_dm(&mut debug, &mut machine, SBADDRESS0, 4);
        write_dm(&mut debug, &mut machine, SBDATA0, 0x1234_5678);
        assert_eq!(
            u32::from_le_bytes(machine.memory()[4..8].try_into().unwrap()),
            0x1234_5678
        );

        write_dm(&mut debug, &mut machine, SBCS, (2 << 17) | (1 << 15));
        assert_eq!(read_dm(&mut debug, &mut machine, SBDATA0), 0x1234_5678);
        let sbcs = read_dm(&mut debug, &mut machine, SBCS);
        assert_eq!((sbcs >> 17) & 7, 2);
        assert_eq!((sbcs >> 25) & 7, 7);
        assert_eq!((sbcs >> 29) & 7, 3);
    }

    #[test]
    fn sba_readondata_returns_the_current_word_before_fetching_the_next() {
        let mut machine = Machine::new(32);
        machine.add_hart(0).unwrap();
        machine.memory_mut()[4..8].copy_from_slice(&0x1122_3344u32.to_le_bytes());
        machine.memory_mut()[8..12].copy_from_slice(&0x5566_7788u32.to_le_bytes());
        let mut debug = DebugModule::new();
        write_dm(&mut debug, &mut machine, DMCONTROL, DMCONTROL_DMACTIVE);
        write_dm(
            &mut debug,
            &mut machine,
            SBCS,
            (2 << 17) | (1 << 16) | (1 << 20),
        );
        write_dm(&mut debug, &mut machine, SBADDRESS0, 4);
        write_dm(
            &mut debug,
            &mut machine,
            SBCS,
            (2 << 17) | (1 << 16) | (1 << 15),
        );

        assert_eq!(read_dm(&mut debug, &mut machine, SBDATA0), 0x1122_3344);
        assert_eq!(read_dm(&mut debug, &mut machine, SBDATA0), 0x5566_7788);
    }

    #[test]
    fn sba_reports_and_clears_unsupported_access_errors() {
        let mut machine = Machine::new(32);
        machine.add_hart(0).unwrap();
        let mut debug = DebugModule::new();
        write_dm(&mut debug, &mut machine, DMCONTROL, DMCONTROL_DMACTIVE);
        write_dm(&mut debug, &mut machine, SBCS, 4 << 17);
        write_dm(&mut debug, &mut machine, SBDATA0, 0xfeed_beef);
        assert_eq!((read_dm(&mut debug, &mut machine, SBCS) >> 12) & 7, 4);

        write_dm(&mut debug, &mut machine, SBCS, (4 << 12) | (4 << 17));
        assert_eq!((read_dm(&mut debug, &mut machine, SBCS) >> 12) & 7, 0);
    }

    #[test]
    fn hart_can_be_single_stepped_while_halted() {
        let mut machine = Machine::new(16);
        machine.add_hart(4).unwrap();
        machine.memory_mut()[0..4].copy_from_slice(&0x02a0_0093u32.to_le_bytes());
        let mut debug = DebugModule::new();
        write_dm(&mut debug, &mut machine, DMCONTROL, DMCONTROL_DMACTIVE);
        write_dm(
            &mut debug,
            &mut machine,
            DMCONTROL,
            DMCONTROL_DMACTIVE | DMCONTROL_HALTREQ,
        );

        debug.step_hart(&mut machine).unwrap();
        assert_eq!(machine.hart(4).unwrap().register(1), Some(42));
        assert!(machine.hart(4).unwrap().is_debug_halted());
        assert_eq!(
            (machine.hart(4).unwrap().debug_read_csr(0x7b0).unwrap() >> 6) & 7,
            4
        );
        assert_eq!(machine.hart(4).unwrap().debug_read_csr(0x7b1), Some(4));
    }

    #[test]
    fn abstract_command_executes_program_buffer_without_register_transfer() {
        let mut machine = Machine::new(256);
        machine.add_hart(0).unwrap();
        let mut debug = DebugModule::new();
        write_dm(&mut debug, &mut machine, DMCONTROL, DMCONTROL_DMACTIVE);
        write_dm(
            &mut debug,
            &mut machine,
            DMCONTROL,
            DMCONTROL_DMACTIVE | DMCONTROL_HALTREQ,
        );
        write_dm(&mut debug, &mut machine, PROGBUF0, 0x02a0_0293); // addi x5, x0, 42
        write_dm(&mut debug, &mut machine, COMMAND, 1 << 18);

        assert_eq!(machine.hart(0).unwrap().register(5), Some(42));
        assert!(machine.hart(0).unwrap().is_debug_halted());
        assert_eq!(read_dm(&mut debug, &mut machine, ABSTRACTCS) & (7 << 8), 0);
    }

    #[test]
    fn dret_in_program_buffer_resumes_the_hart() {
        let mut machine = Machine::new(256);
        machine.add_hart(0).unwrap();
        let mut debug = DebugModule::new();
        write_dm(&mut debug, &mut machine, DMCONTROL, DMCONTROL_DMACTIVE);
        write_dm(
            &mut debug,
            &mut machine,
            DMCONTROL,
            DMCONTROL_DMACTIVE | DMCONTROL_HALTREQ,
        );
        write_dm(&mut debug, &mut machine, PROGBUF0, 0x7b20_0073);
        write_dm(&mut debug, &mut machine, COMMAND, 1 << 18);

        assert!(!machine.hart(0).unwrap().is_debug_halted());
        assert_eq!(machine.hart(0).unwrap().pc(), 0);
    }

    #[test]
    fn dmcontrol_tracks_requests_and_ndmreset_reports_havereset() {
        let mut machine = Machine::new(32);
        machine.add_hart(0).unwrap();
        machine.add_hart(1).unwrap();
        machine.hart_mut(0).unwrap().set_pc(8);
        machine.hart_mut(1).unwrap().set_pc(12);
        let mut debug = DebugModule::new();
        write_dm(&mut debug, &mut machine, DMCONTROL, DMCONTROL_DMACTIVE);
        write_dm(
            &mut debug,
            &mut machine,
            DMCONTROL,
            DMCONTROL_DMACTIVE | DMCONTROL_HALTREQ,
        );
        assert_ne!(
            read_dm(&mut debug, &mut machine, DMCONTROL) & DMCONTROL_HALTREQ,
            0
        );

        write_dm(
            &mut debug,
            &mut machine,
            DMCONTROL,
            DMCONTROL_DMACTIVE | DMCONTROL_NDMRESET,
        );
        assert_eq!(machine.hart(0).unwrap().pc(), 0);
        assert_eq!(machine.hart(1).unwrap().pc(), 0);
        assert_ne!(read_dm(&mut debug, &mut machine, DMSTATUS) & (3 << 18), 0);
    }

    #[test]
    fn dcsr_step_rehalts_the_hart_after_one_resumed_instruction() {
        let mut machine = Machine::new(32);
        machine.add_hart(0).unwrap();
        machine.memory_mut()[0..4].copy_from_slice(&0x02a0_0093u32.to_le_bytes());
        let mut debug = DebugModule::new();
        write_dm(&mut debug, &mut machine, DMCONTROL, DMCONTROL_DMACTIVE);
        write_dm(
            &mut debug,
            &mut machine,
            DMCONTROL,
            DMCONTROL_DMACTIVE | DMCONTROL_HALTREQ,
        );
        write_dm(&mut debug, &mut machine, 0x04, (1 << 2) | 3);
        write_dm(
            &mut debug,
            &mut machine,
            COMMAND,
            (3 << 20) | (1 << 17) | (1 << 16) | 0x7b0,
        );
        write_dm(
            &mut debug,
            &mut machine,
            DMCONTROL,
            DMCONTROL_DMACTIVE | DMCONTROL_RESUMEREQ,
        );

        assert_eq!(machine.step_hart(0), Ok(()));
        assert_eq!(machine.hart(0).unwrap().register(1), Some(42));
        assert!(machine.hart(0).unwrap().is_debug_halted());
        assert_eq!(
            (machine.hart(0).unwrap().debug_read_csr(0x7b0).unwrap() >> 6) & 7,
            4
        );
    }

    #[test]
    fn hasel_and_hawindow_select_multiple_harts() {
        let mut machine = Machine::new(32);
        machine.add_hart(0).unwrap();
        machine.add_hart(1).unwrap();
        machine.add_hart(2).unwrap();
        let mut debug = DebugModule::new();
        write_dm(&mut debug, &mut machine, DMCONTROL, DMCONTROL_DMACTIVE);
        write_dm(&mut debug, &mut machine, HAWINDOW, 0b101);
        write_dm(
            &mut debug,
            &mut machine,
            DMCONTROL,
            DMCONTROL_DMACTIVE | DMCONTROL_HASEL | DMCONTROL_HALTREQ,
        );

        assert!(machine.hart(0).unwrap().is_debug_halted());
        assert!(!machine.hart(1).unwrap().is_debug_halted());
        assert!(machine.hart(2).unwrap().is_debug_halted());
        let status = read_dm(&mut debug, &mut machine, DMSTATUS);
        assert_ne!(status & (1 << 8), 0);
        assert_ne!(status & (1 << 9), 0);
        assert_eq!(status & (1 << 10), 0);
        assert_ne!(
            read_dm(&mut debug, &mut machine, DMCONTROL) & DMCONTROL_HASEL,
            0
        );
    }

    #[test]
    fn quick_access_runs_program_buffer_then_resumes_running_hart() {
        let mut machine = Machine::new(256);
        machine.add_hart(0).unwrap();
        machine.memory_mut()[0..4].copy_from_slice(&0x02a0_0093u32.to_le_bytes());
        let mut debug = DebugModule::new();
        write_dm(&mut debug, &mut machine, DMCONTROL, DMCONTROL_DMACTIVE);
        write_dm(&mut debug, &mut machine, PROGBUF0, 0x02a0_0293); // addi x5, x0, 42
        write_dm(&mut debug, &mut machine, COMMAND, 1 << 24);

        assert_eq!(machine.hart(0).unwrap().register(5), Some(42));
        assert!(!machine.hart(0).unwrap().is_debug_halted());
        assert_eq!(machine.hart(0).unwrap().pc(), 0);
        assert_eq!(read_dm(&mut debug, &mut machine, ABSTRACTCS) & (7 << 8), 0);
    }

    #[test]
    fn quick_access_reports_halted_harts_and_program_buffer_exceptions() {
        let mut machine = Machine::new(256);
        machine.add_hart(0).unwrap();
        let mut debug = DebugModule::new();
        write_dm(&mut debug, &mut machine, DMCONTROL, DMCONTROL_DMACTIVE);
        write_dm(
            &mut debug,
            &mut machine,
            DMCONTROL,
            DMCONTROL_DMACTIVE | DMCONTROL_HALTREQ,
        );
        write_dm(&mut debug, &mut machine, COMMAND, 1 << 24);
        assert_eq!((read_dm(&mut debug, &mut machine, ABSTRACTCS) >> 8) & 7, 4);

        write_dm(&mut debug, &mut machine, ABSTRACTCS, 1 << 8);
        write_dm(
            &mut debug,
            &mut machine,
            DMCONTROL,
            DMCONTROL_DMACTIVE | DMCONTROL_RESUMEREQ,
        );
        write_dm(&mut debug, &mut machine, DMCONTROL, DMCONTROL_DMACTIVE);
        write_dm(&mut debug, &mut machine, PROGBUF0, 0x0000_10b7); // lui x1, 1
        write_dm(&mut debug, &mut machine, PROGBUF0 + 1, 0x0000_a103); // lw x2, 0(x1)
        write_dm(&mut debug, &mut machine, COMMAND, 1 << 24);
        assert_eq!((read_dm(&mut debug, &mut machine, ABSTRACTCS) >> 8) & 7, 3);
        assert!(machine.hart(0).unwrap().is_debug_halted());
        assert_eq!(machine.hart(0).unwrap().csr(0x342), Some(0));
    }
}
