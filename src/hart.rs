use crate::memory::{AccessKind, PhysicalAddress, PhysicalMemory, SliceMemory, VirtualAddress};
use std::fmt;

/// An exception raised while executing an instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Trap {
    InstructionAddressMisaligned { pc: u64 },
    InstructionAccessFault { pc: u64 },
    IllegalInstruction { instruction: u32 },
    LoadAddressMisaligned { address: u64 },
    LoadAccessFault { address: u64 },
    StoreAddressMisaligned { address: u64 },
    StoreAccessFault { address: u64 },
    InstructionPageFault { address: u64 },
    LoadPageFault { address: u64 },
    StorePageFault { address: u64 },
    EnvironmentCall,
    Breakpoint,
}

/// The current RISC-V privilege mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum PrivilegeMode {
    User = 0,
    Supervisor = 1,
    Machine = 3,
}

impl fmt::Display for Trap {
    /// Formats the trap using its variant name and associated fault data.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for Trap {}

/// A single RV64IMAC hart with M/S/U modes and Sv39/Sv48/Sv57 translation.
///
/// The byte-slice passed to [`Hart::step`] is treated as memory starting at
/// physical address zero. For coordinated inter-hart LR/SC reservations,
/// execute harts through [`crate::machine::Machine`].
pub struct Hart {
    /// The hart's unique identifier.
    id: u64,
    /// x0 to x31 registers.
    registers: [u64; 32],
    /// Control and Status Registers, indexed by their 12-bit address.
    csrs: [u64; 4096],
    pc: u64,
    privilege: PrivilegeMode,
    halted: bool,
    debug_mode: bool,
    dcsr: u64,
    dpc: u64,
    dscratch: [u64; 2],
    debug_program: Option<(u64, Vec<u8>)>,
    pending_trigger: Option<TriggerMatch>,
    trigger_select: usize,
    triggers: [Trigger; 4],
    reservation: Option<Reservation>,
    tlb: Vec<TlbEntry>,
    pmpcfg: [u8; 16],
    pmpaddr: [u64; 16],
    memory_writes: Vec<MemoryWrite>,
}

/// The address and access width reserved by the most recent LR instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Reservation {
    address: u64,
    width: usize,
}

#[derive(Debug, Clone, Copy)]
struct Trigger {
    tdata1: u64,
    tdata2: u64,
}

impl Default for Trigger {
    fn default() -> Self {
        Self {
            tdata1: 2 << 60,
            tdata2: 0,
        }
    }
}

fn normalize_mcontrol(value: u64) -> u64 {
    let allowed = (1 << 59)
        | (1 << 18)
        | (1 << 11)
        | (1 << 6)
        | (1 << 4)
        | (1 << 3)
        | (1 << 2)
        | (1 << 1)
        | 1
        | (3 << 7)
        | (1 << 12);
    let mut tdata1 = (value & allowed) | (2 << 60);
    if (value >> 12) & 0xf > 1 {
        tdata1 &= !(1 << 12);
    }
    if (value >> 7) & 0xf > 3 {
        tdata1 &= !(3 << 7);
    }
    tdata1
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TriggerAction {
    DebugMode,
    BreakpointException,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TriggerMatch {
    action: TriggerAction,
    timing_after: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PagingMode {
    Sv39,
    Sv48,
    Sv57,
}

impl PagingMode {
    fn levels(self) -> u32 {
        match self {
            Self::Sv39 => 3,
            Self::Sv48 => 4,
            Self::Sv57 => 5,
        }
    }

    fn canonical_bits(self) -> u32 {
        match self {
            Self::Sv39 => 39,
            Self::Sv48 => 48,
            Self::Sv57 => 57,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct TlbEntry {
    mode: PagingMode,
    asid: u16,
    root_ppn: u64,
    vpn: u64,
    ppn: u64,
    level: u8,
    read: bool,
    write: bool,
    execute: bool,
    user: bool,
    global: bool,
    pte_address: PhysicalAddress,
    pte_value: u64,
}

/// A successful memory write, used by the machine to invalidate other harts' reservations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MemoryWrite {
    pub(crate) address: u64,
    pub(crate) width: usize,
}

impl Hart {
    /// Creates a hart with all registers, CSRs, and its program counter zeroed.
    pub fn new(id: u64) -> Self {
        Self {
            id,
            registers: [0; 32],
            csrs: [0; 4096],
            pc: 0,
            privilege: PrivilegeMode::Machine,
            halted: false,
            debug_mode: false,
            dcsr: 4 << 28,
            dpc: 0,
            dscratch: [0; 2],
            debug_program: None,
            pending_trigger: None,
            trigger_select: 0,
            triggers: [Trigger::default(); 4],
            reservation: None,
            tlb: Vec::new(),
            pmpcfg: [0; 16],
            pmpaddr: [0; 16],
            memory_writes: Vec::new(),
        }
    }

    /// Returns this hart's unique identifier.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Returns the address of the next instruction to execute.
    pub fn pc(&self) -> u64 {
        self.pc
    }

    /// Sets the address from which the next instruction will be fetched.
    pub fn set_pc(&mut self, pc: u64) {
        self.pc = pc;
    }

    /// Returns the hart's current privilege mode.
    pub fn privilege_mode(&self) -> PrivilegeMode {
        self.privilege
    }

    /// Sets privilege mode directly, primarily for machine setup and tests.
    pub fn set_privilege_mode(&mut self, mode: PrivilegeMode) {
        self.privilege = mode;
    }

    /// Returns the value of an integer register. Register x0 always reads as zero.
    pub fn register(&self, index: usize) -> Option<u64> {
        self.registers.get(index).copied()
    }

    /// Sets an integer register, ignoring writes to x0.
    ///
    /// Returns `false` if `index` is outside the x0–x31 register range.
    pub fn set_register(&mut self, index: usize, value: u64) -> bool {
        if index >= self.registers.len() {
            return false;
        }
        if index != 0 {
            self.registers[index] = value;
        }
        true
    }

    /// Starts executing a program-buffer image from the halted debug state.
    pub(crate) fn begin_debug_program(&mut self, address: u64, instructions: &[u32]) -> bool {
        if !self.is_debug_halted() {
            return false;
        }
        let Some(capacity) = instructions
            .len()
            .checked_add(1)
            .and_then(|length| length.checked_mul(4))
        else {
            return false;
        };
        let mut program = Vec::with_capacity(capacity);
        for instruction in instructions
            .iter()
            .copied()
            .chain(std::iter::once(0x0010_0073))
        {
            program.extend_from_slice(&instruction.to_le_bytes());
        }
        self.privilege = PrivilegeMode::Machine;
        self.pc = address;
        self.debug_program = Some((address, program));
        self.halted = false;
        true
    }

    /// Executes one debug-mode instruction; `false` indicates debug execution ended.
    pub(crate) fn debug_program_step(
        &mut self,
        memory: &mut dyn PhysicalMemory,
    ) -> Result<bool, Trap> {
        let result = self.step_with_write(memory);
        match result {
            Ok(()) if self.debug_mode => Ok(true),
            Ok(()) => Ok(false),
            Err(Trap::Breakpoint) if self.debug_mode => {
                self.halted = true;
                self.privilege = privilege_from_bits(self.dcsr & 3);
                self.pc = self.dpc;
                Ok(false)
            }
            Err(trap) => {
                self.halted = true;
                self.privilege = privilege_from_bits(self.dcsr & 3);
                self.pc = self.dpc;
                Err(trap)
            }
        }
    }

    /// Restores the halted state after normal program-buffer termination.
    pub(crate) fn finish_debug_program(&mut self) {
        self.debug_program = None;
        if self.debug_mode {
            self.halted = true;
            self.privilege = privilege_from_bits(self.dcsr & 3);
            self.pc = self.dpc;
        }
    }

    /// Returns the value of a CSR addressed by its 12-bit CSR number.
    pub fn csr(&self, address: u16) -> Option<u64> {
        self.read_csr(address as usize)
    }

    /// Sets a CSR directly, bypassing instruction-level access checks.
    ///
    /// Returns `false` if `address` is outside the implemented 12-bit CSR range.
    pub fn set_csr(&mut self, address: u16, value: u64) -> bool {
        self.write_csr(address as usize, value).is_ok()
    }

    /// Returns whether this hart is halted in architectural Debug Mode.
    pub fn is_debug_halted(&self) -> bool {
        self.halted && self.debug_mode
    }

    /// Reads an implemented debug CSR for the host debug module.
    pub(crate) fn debug_read_csr(&self, address: u16) -> Option<u64> {
        match address {
            0x7a0 => Some(self.trigger_select as u64),
            0x7a1 => Some(
                self.triggers
                    .get(self.trigger_select)
                    .map_or(0, |trigger| trigger.tdata1 | (2 << 60)),
            ),
            0x7a2 => Some(
                self.triggers
                    .get(self.trigger_select)
                    .map_or(0, |trigger| trigger.tdata2),
            ),
            0x7a3 => Some(0),
            0x7a4 => Some(1 << 2),
            0x7b0 => Some(self.dcsr),
            0x7b1 => Some(self.dpc),
            0x7b2 => Some(self.dscratch[0]),
            0x7b3 => Some(self.dscratch[1]),
            _ => self.read_csr(address as usize),
        }
    }

    /// Writes a debug CSR through its architectural writable-bit mask.
    pub(crate) fn debug_write_csr(&mut self, address: u16, value: u64) -> bool {
        match address {
            0x7a0 => {
                self.trigger_select = value as usize;
                true
            }
            0x7a1 => {
                self.write_tdata1(value, true);
                true
            }
            0x7a2 => {
                if let Some(trigger) = self.triggers.get_mut(self.trigger_select) {
                    trigger.tdata2 = value;
                }
                true
            }
            0x7a3 => true,
            0x7b0 => {
                const DCSR_WRITABLE: u64 = 3
                    | (1 << 2)
                    | (1 << 4)
                    | (1 << 10)
                    | (1 << 11)
                    | (1 << 12)
                    | (1 << 13)
                    | (1 << 15);
                let privilege = match value & 3 {
                    0 | 1 | 3 => value & 3,
                    _ => self.dcsr & 3,
                };
                self.dcsr =
                    (self.dcsr & !DCSR_WRITABLE) | (value & (DCSR_WRITABLE & !3)) | privilege;
                true
            }
            0x7b1 => {
                self.dpc = value & !1;
                true
            }
            0x7b2..=0x7b3 => {
                self.dscratch[(address - 0x7b2) as usize] = value;
                true
            }
            _ => false,
        }
    }

    pub(crate) fn enter_debug_mode(&mut self, cause: u64) {
        if !self.debug_mode {
            self.dpc = self.pc & !1;
            self.dcsr = (self.dcsr & !(3 | (7 << 6))) | self.privilege as u64 | ((cause & 7) << 6);
            self.debug_mode = true;
        }
        self.halted = true;
    }

    pub(crate) fn resume_debug_mode(&mut self) -> bool {
        if !self.is_debug_halted() {
            return false;
        }
        self.pc = self.dpc;
        self.privilege = match self.dcsr & 3 {
            0 => PrivilegeMode::User,
            1 => PrivilegeMode::Supervisor,
            _ => PrivilegeMode::Machine,
        };
        self.debug_mode = false;
        self.halted = false;
        true
    }

    fn write_tdata1(&mut self, value: u64, allow_dmode_write: bool) {
        let Some(trigger) = self.triggers.get_mut(self.trigger_select) else {
            return;
        };
        let old_dmode = trigger.tdata1 & (1 << 59);
        let mut tdata1 = (value & !(0xf << 60)) | (2 << 60);
        if allow_dmode_write {
            if (tdata1 >> 12) & 0xf == 1 {
                tdata1 |= 1 << 59;
            }
        } else {
            tdata1 = (tdata1 & !(1 << 59)) | old_dmode;
            if (tdata1 >> 12) & 0xf == 1 {
                tdata1 &= !(1 << 12);
            }
        }
        trigger.tdata1 = normalize_mcontrol(tdata1);
    }

    fn record_timing_trigger(&mut self, trigger: TriggerMatch) {
        let replace_pending = match self.pending_trigger {
            None => true,
            Some(pending) => {
                pending.action != TriggerAction::DebugMode
                    || trigger.action == TriggerAction::DebugMode
            }
        };
        if replace_pending {
            self.pending_trigger = Some(trigger);
        }
    }

    /// Returns the action for a matching instruction or data access trigger.
    fn trigger_action(
        &self,
        address: u64,
        execute: bool,
        load: bool,
        store: bool,
    ) -> Option<TriggerMatch> {
        if self.debug_mode {
            return None;
        }
        let mut chain_active = false;
        let mut chain_matches = true;
        let mut chain_timing = false;
        let mut exception_match = None;
        for trigger in &self.triggers {
            let tdata1 = trigger.tdata1;
            let trigger_type = tdata1 >> 60;
            let privilege_enabled = match self.privilege {
                PrivilegeMode::Machine => tdata1 & (1 << 6) != 0,
                PrivilegeMode::Supervisor => tdata1 & (1 << 4) != 0,
                PrivilegeMode::User => tdata1 & (1 << 3) != 0,
            };
            let action = (tdata1 >> 12) & 0xf;
            let match_mode = (tdata1 >> 7) & 0xf;
            let timing_after = tdata1 & (1 << 18) != 0;
            let chain = tdata1 & (1 << 11) != 0;
            let supported = trigger_type == 2
                && privilege_enabled
                && action <= 1
                && match_mode <= 3
                && (action != 1 || tdata1 & (1 << 59) != 0)
                && tdata1 & (1 << 19) == 0;
            let select = tdata1 & (1 << 19) != 0;
            let address_matches = supported
                && if select {
                    false
                } else {
                    match match_mode {
                        0 => address == trigger.tdata2,
                        1 => {
                            let trailing_ones = trigger.tdata2.trailing_ones();
                            let ignored_bits = trailing_ones.saturating_add(1);
                            let mask = if ignored_bits >= 64 {
                                0
                            } else {
                                u64::MAX << ignored_bits
                            };
                            address & mask == trigger.tdata2 & mask
                        }
                        2 => address >= trigger.tdata2,
                        3 => address < trigger.tdata2,
                        _ => false,
                    }
                };
            let access_matches = (execute && tdata1 & (1 << 2) != 0)
                || (load && tdata1 & (1 << 0) != 0)
                || (store && tdata1 & (1 << 1) != 0);
            let trigger_matches = address_matches && access_matches;
            if chain_active {
                chain_matches &= trigger_matches && timing_after == chain_timing;
            } else {
                chain_matches = trigger_matches;
                chain_timing = timing_after;
            }
            if chain {
                chain_active = true;
                continue;
            }
            if chain_matches {
                let matched = TriggerMatch {
                    action: if action == 1 {
                        TriggerAction::DebugMode
                    } else {
                        TriggerAction::BreakpointException
                    },
                    timing_after,
                };
                if matched.action == TriggerAction::DebugMode {
                    return Some(matched);
                }
                exception_match.get_or_insert(matched);
            }
            chain_active = false;
            chain_matches = true;
        }
        exception_match
    }

    /// Fetches and executes one 16-bit or 32-bit instruction from memory.
    ///
    /// Compressed instructions are fetched when the low two bits of the first
    /// halfword are not `11`. The PC advances by the instruction's length
    /// after a successful ordinary instruction. On a trap, architectural trap
    /// state is saved and execution is redirected to the selected trap vector;
    /// the trap is also returned to the caller for observation.
    pub fn step(&mut self, memory: &mut [u8]) -> Result<(), Trap> {
        let mut memory = SliceMemory::new(memory);
        self.step_with_write(&mut memory).map(|_| ())
    }

    /// Fetches and executes one instruction, returning any successful memory write.
    ///
    /// The write information lets the shared-memory machine invalidate other
    /// harts' load-reserved reservations.
    pub(crate) fn step_with_write(&mut self, memory: &mut dyn PhysicalMemory) -> Result<(), Trap> {
        self.memory_writes.clear();
        self.pending_trigger = None;
        if self.halted {
            return Ok(());
        }
        let fault_pc = self.pc;
        match self.step_once(memory) {
            Ok(write) => {
                if let Some(write) = write {
                    self.memory_writes.push(write);
                }
                if let Some(trigger) = self.pending_trigger.take() {
                    match trigger.action {
                        TriggerAction::DebugMode => self.enter_debug_mode(2),
                        TriggerAction::BreakpointException => {
                            self.enter_exception(Trap::Breakpoint, self.pc);
                            return Err(Trap::Breakpoint);
                        }
                    }
                }
                if self.dcsr & (1 << 2) != 0 && !self.debug_mode {
                    self.enter_debug_mode(4);
                }
                Ok(())
            }
            Err(trap) => {
                self.pending_trigger = None;
                if !self.debug_mode {
                    self.enter_exception(trap, fault_pc);
                }
                if self.dcsr & (1 << 2) != 0 && !self.debug_mode {
                    self.enter_debug_mode(4);
                }
                Err(trap)
            }
        }
    }

    pub(crate) fn take_memory_writes(&mut self) -> Vec<MemoryWrite> {
        std::mem::take(&mut self.memory_writes)
    }

    fn step_once(&mut self, memory: &mut dyn PhysicalMemory) -> Result<Option<MemoryWrite>, Trap> {
        let pc = self.pc;
        if pc & 1 != 0 {
            return Err(Trap::InstructionAddressMisaligned { pc });
        }
        if let Some(trigger) = self.trigger_action(pc, true, false, false) {
            if trigger.timing_after {
                self.record_timing_trigger(trigger);
            } else {
                if trigger.action == TriggerAction::DebugMode {
                    self.enter_debug_mode(2);
                }
                return Err(Trap::Breakpoint);
            }
        }
        let halfword = self.fetch_instruction_halfword(memory, pc)?;
        if halfword & 3 != 3 {
            let instruction = compressed_to_standard(halfword).ok_or(illegal(halfword as u32))?;
            self.execute(instruction, 2, memory)
        } else {
            let second_pc = pc
                .checked_add(2)
                .ok_or(Trap::InstructionAccessFault { pc })?;
            let second = self.fetch_instruction_halfword(memory, second_pc)? as u32;
            let instruction = halfword as u32 | (second << 16);
            self.execute(instruction, 4, memory)
        }
    }

    fn fetch_instruction_halfword(
        &mut self,
        memory: &mut dyn PhysicalMemory,
        address: u64,
    ) -> Result<u16, Trap> {
        let debug_bytes = self.debug_program.as_ref().and_then(|(base, program)| {
            let offset = usize::try_from(address.checked_sub(*base)?).ok()?;
            program.get(offset..offset.checked_add(2)?)
        });
        if let Some(bytes) = debug_bytes {
            return Ok(u16::from_le_bytes([bytes[0], bytes[1]]));
        }
        let physical_address = self.translate_address(
            VirtualAddress(address),
            2,
            AccessKind::InstructionFetch,
            memory,
        )?;
        memory
            .read(physical_address, 2, AccessKind::InstructionFetch)
            .map(|value| value as u16)
            .map_err(|_| Trap::InstructionAccessFault { pc: address })
    }

    /// Decodes and executes one instruction, updating its destination and PC.
    ///
    /// Returns an illegal-instruction or memory-related trap when the encoding
    /// or operands cannot be executed.
    fn execute(
        &mut self,
        instruction: u32,
        instruction_len: u64,
        memory: &mut dyn PhysicalMemory,
    ) -> Result<Option<MemoryWrite>, Trap> {
        let pc = self.pc;
        let opcode = instruction & 0x7f;
        let rd = ((instruction >> 7) & 0x1f) as usize;
        let funct3 = (instruction >> 12) & 7;
        let rs1 = ((instruction >> 15) & 0x1f) as usize;
        let rs2 = ((instruction >> 20) & 0x1f) as usize;
        let funct7 = instruction >> 25;
        let a = self.registers[rs1];
        let b = self.registers[rs2];
        let mut next_pc = pc.wrapping_add(instruction_len);
        let mut result = None;
        let mut memory_write = None;

        match opcode {
            0x37 => result = Some(sign_extend((instruction & 0xfffff000) as u64, 32)), // LUI
            0x17 => {
                result = Some(pc.wrapping_add(sign_extend((instruction & 0xfffff000) as u64, 32)))
            } // AUIPC
            0x6f => {
                result = Some(next_pc);
                next_pc = pc.wrapping_add(j_immediate(instruction));
            } // JAL
            0x67 if funct3 == 0 => {
                let target = a.wrapping_add(i_immediate(instruction)) & !1;
                result = Some(next_pc);
                next_pc = target;
            } // JALR
            0x63 => {
                let taken = match funct3 {
                    0 => a == b,
                    1 => a != b,
                    4 => (a as i64) < (b as i64),
                    5 => (a as i64) >= (b as i64),
                    6 => a < b,
                    7 => a >= b,
                    _ => return Err(illegal(instruction)),
                };
                if taken {
                    next_pc = pc.wrapping_add(b_immediate(instruction));
                }
            }
            0x03 => {
                let address = a.wrapping_add(i_immediate(instruction));
                let (width, signed) = match funct3 {
                    0 => (1, true),  // LB
                    1 => (2, true),  // LH
                    2 => (4, true),  // LW
                    3 => (8, true),  // LD
                    4 => (1, false), // LBU
                    5 => (2, false), // LHU
                    6 => (4, false), // LWU
                    _ => return Err(illegal(instruction)),
                };
                result = Some(self.load(memory, address, width, signed)?);
            }
            0x23 => {
                let address = a.wrapping_add(s_immediate(instruction));
                let width = match funct3 {
                    0 => 1,
                    1 => 2,
                    2 => 4,
                    3 => 8,
                    _ => return Err(illegal(instruction)),
                };
                let physical = self.store(memory, address, width, b)?;
                self.invalidate_reservation(physical, width);
                memory_write = Some(MemoryWrite {
                    address: physical,
                    width,
                });
            }
            0x13 => {
                let immediate = i_immediate(instruction);
                let shift = (instruction >> 20) & 0x3f;
                result = Some(match funct3 {
                    0 => a.wrapping_add(immediate),                       // ADDI
                    2 => ((a as i64) < (immediate as i64)) as u64,        // SLTI
                    3 => (a < immediate) as u64,                          // SLTIU
                    4 => a ^ immediate,                                   // XORI
                    6 => a | immediate,                                   // ORI
                    7 => a & immediate,                                   // ANDI
                    1 if instruction >> 26 == 0 => a.wrapping_shl(shift), // SLLI
                    5 if instruction >> 26 == 0 => a.wrapping_shr(shift), // SRLI
                    5 if instruction >> 26 == 0x10 => ((a as i64) >> shift) as u64, // SRAI
                    _ => return Err(illegal(instruction)),
                });
            }
            0x1b => {
                let immediate = i_immediate(instruction);
                let shift = (instruction >> 20) & 0x1f;
                let value = match funct3 {
                    0 => a.wrapping_add(immediate),                            // ADDIW
                    1 if funct7 == 0 => (a as u32).wrapping_shl(shift) as u64, // SLLIW
                    5 if funct7 == 0 => (a as u32).wrapping_shr(shift) as u64, // SRLIW
                    5 if funct7 == 0x20 => ((a as u32 as i32) >> shift) as u32 as u64, // SRAIW
                    _ => return Err(illegal(instruction)),
                };
                result = Some(sign_extend(value as u32 as u64, 32));
            }
            0x33 => {
                result = Some(match (funct3, funct7) {
                    (0, 0) => a.wrapping_add(b),                    // ADD
                    (0, 0x20) => a.wrapping_sub(b),                 // SUB
                    (1, 0) => a.wrapping_shl((b & 0x3f) as u32),    // SLL
                    (2, 0) => ((a as i64) < (b as i64)) as u64,     // SLT
                    (3, 0) => (a < b) as u64,                       // SLTU
                    (4, 0) => a ^ b,                                // XOR
                    (5, 0) => a.wrapping_shr((b & 0x3f) as u32),    // SRL
                    (5, 0x20) => ((a as i64) >> (b & 0x3f)) as u64, // SRA
                    (6, 0) => a | b,                                // OR
                    (7, 0) => a & b,                                // AND
                    (0, 1) => a.wrapping_mul(b),                    // MUL
                    (1, 1) => (((a as i64 as i128) * (b as i64 as i128)) >> 64) as u64, // MULH
                    (2, 1) => (((a as i64 as i128) * (b as i128)) as u128 >> 64) as u64, // MULHSU
                    (3, 1) => ((a as u128 * b as u128) >> 64) as u64, // MULHU
                    (4, 1) => signed_div(a, b),                     // DIV
                    (5, 1) => unsigned_div(a, b),                   // DIVU
                    (6, 1) => signed_rem(a, b),                     // REM
                    (7, 1) => unsigned_rem(a, b),                   // REMU
                    _ => return Err(illegal(instruction)),
                });
            }
            0x3b => {
                let shift = (b & 0x1f) as u32;
                let value = match (funct3, funct7) {
                    (0, 0) => (a as u32).wrapping_add(b as u32),      // ADDW
                    (0, 0x20) => (a as u32).wrapping_sub(b as u32),   // SUBW
                    (1, 0) => (a as u32).wrapping_shl(shift),         // SLLW
                    (5, 0) => (a as u32).wrapping_shr(shift),         // SRLW
                    (5, 0x20) => ((a as u32 as i32) >> shift) as u32, // SRAW
                    (0, 1) => (a as u32).wrapping_mul(b as u32),      // MULW
                    (4, 1) => signed_div32(a as u32, b as u32),       // DIVW
                    (5, 1) => unsigned_div(a as u32 as u64, b as u32 as u64) as u32, // DIVUW
                    (6, 1) => signed_rem32(a as u32, b as u32),       // REMW
                    (7, 1) => unsigned_rem(a as u32 as u64, b as u32 as u64) as u32, // REMUW
                    _ => return Err(illegal(instruction)),
                };
                result = Some(sign_extend(value as u64, 32));
            }
            0x0f if funct3 == 0 && rd == 0 && rs1 == 0 && instruction >> 28 == 0 => {} // FENCE
            0x0f if funct3 == 1 && rd == 0 && rs1 == 0 && instruction >> 20 == 0 => {} // FENCE.I
            0x2f => {
                let (value, write) = self.execute_atomic(instruction, rs2, funct3, a, b, memory)?;
                result = value;
                memory_write = write;
            }
            0x73 => {
                if let Some(target) = self.execute_system(instruction, rd, rs1, rs2, funct3)? {
                    next_pc = target;
                }
            }
            _ => return Err(illegal(instruction)),
        }

        if next_pc & 1 != 0 {
            return Err(Trap::InstructionAddressMisaligned { pc: next_pc });
        }
        if let Some(value) = result {
            self.write_register(rd, value);
        }
        self.pc = next_pc;
        Ok(memory_write)
    }

    /// Handles ECALL/EBREAK and the Zicsr read, write, set, and clear operations.
    fn execute_system(
        &mut self,
        instruction: u32,
        rd: usize,
        rs1: usize,
        rs2: usize,
        funct3: u32,
    ) -> Result<Option<u64>, Trap> {
        if funct3 == 0 {
            return match instruction {
                0x0000_0073 => Err(Trap::EnvironmentCall),
                0x0010_0073 => {
                    let ebreak = match self.privilege {
                        PrivilegeMode::User => self.dcsr & (1 << 12) != 0,
                        PrivilegeMode::Supervisor => self.dcsr & (1 << 13) != 0,
                        PrivilegeMode::Machine => self.dcsr & (1 << 15) != 0,
                    };
                    if ebreak {
                        self.enter_debug_mode(1);
                    }
                    Err(Trap::Breakpoint)
                }
                0x3020_0073 => self.machine_return(),
                0x1020_0073 => self.supervisor_return(),
                0x7b20_0073 if self.debug_mode => {
                    let privilege = privilege_from_bits(self.dcsr & 3);
                    self.debug_mode = false;
                    self.halted = false;
                    self.privilege = privilege;
                    Ok(Some(self.dpc))
                }
                _ if instruction & 0xfe00_7fff == 0x1200_0073
                    && self.privilege != PrivilegeMode::User
                    && !(self.privilege == PrivilegeMode::Supervisor
                        && self.csrs[0x300] & (1 << 20) != 0) =>
                {
                    self.sfence_vma(
                        (rs1 != 0).then_some(self.registers[rs1]),
                        (rs2 != 0).then_some(self.registers[rs2] as u16),
                    );
                    Ok(None) // SFENCE.VMA
                }
                _ => Err(illegal(instruction)),
            };
        }

        let address = ((instruction >> 20) & 0xfff) as usize;
        if ((address >> 8) & 3) as u8 > self.privilege as u8 {
            return Err(illegal(instruction));
        }
        if address == 0x180
            && self.privilege == PrivilegeMode::Supervisor
            && self.csrs[0x300] & (1 << 20) != 0
        {
            return Err(illegal(instruction));
        }
        let old = self.read_csr(address).ok_or(illegal(instruction))?;
        let immediate = funct3 & 4 != 0;
        let source = if immediate {
            rs1 as u64
        } else {
            self.registers[rs1]
        };
        let (new, should_write) = match funct3 {
            1 | 5 => (source, true),               // CSRRW[I]
            2 | 6 => (old | source, source != 0),  // CSRRS[I]
            3 | 7 => (old & !source, source != 0), // CSRRC[I]
            _ => return Err(illegal(instruction)),
        };

        if should_write {
            if address >> 10 == 3 {
                return Err(illegal(instruction));
            }
            self.write_csr(address, new)
                .map_err(|()| illegal(instruction))?;
        }
        self.write_register(rd, old);
        Ok(None)
    }

    fn read_csr(&self, address: usize) -> Option<u64> {
        if self.debug_mode && matches!(address, 0x7a0..=0x7a4 | 0x7b0..=0x7b3) {
            return self.debug_read_csr(address as u16);
        }
        if !self.debug_mode && matches!(address, 0x7a0..=0x7a4) {
            if self.privilege != PrivilegeMode::Machine
                || (matches!(address, 0x7a1..=0x7a3)
                    && self
                        .triggers
                        .get(self.trigger_select)
                        .is_some_and(|trigger| trigger.tdata1 & (1 << 59) != 0))
            {
                return None;
            }
            return self.debug_read_csr(address as u16);
        }
        let value = match address {
            0x100 => self.csrs[0x300] & SSTATUS_MASK,
            0x104 => self.csrs[0x304] & self.csrs[0x303],
            0x144 => self.csrs[0x344] & self.csrs[0x303],
            0x180 => self.csrs[0x180],
            0x300 => self.csrs[0x300] | (2u64 << 32) | (2u64 << 34),
            0x301 => MISA_VALUE,
            0xf11..=0xf13 => 0,
            0xf14 => self.id,
            0x3a0 => self.read_pmpcfg(0),
            0x3a2 => self.read_pmpcfg(8),
            0x3b0..=0x3bf => self.pmpaddr[address - 0x3b0],
            _ if is_supported_csr(address) => self.csrs[address],
            _ => return None,
        };
        Some(value)
    }

    fn write_csr(&mut self, address: usize, value: u64) -> Result<(), ()> {
        if self.debug_mode && matches!(address, 0x7a0..=0x7a3 | 0x7b0..=0x7b3) {
            return self
                .debug_write_csr(address as u16, value)
                .then_some(())
                .ok_or(());
        }
        if matches!(address, 0x7a0..=0x7a4) {
            if self.privilege != PrivilegeMode::Machine
                || address == 0x7a4
                || (matches!(address, 0x7a1..=0x7a3)
                    && self
                        .triggers
                        .get(self.trigger_select)
                        .is_some_and(|trigger| trigger.tdata1 & (1 << 59) != 0))
            {
                return Err(());
            }
            if address == 0x7a1 {
                self.write_tdata1(value, false);
                return Ok(());
            }
            return self
                .debug_write_csr(address as u16, value)
                .then_some(())
                .ok_or(());
        }
        match address {
            0x100 => {
                let old = self.csrs[0x300];
                self.csrs[0x300] = (old & !SSTATUS_MASK) | (value & SSTATUS_MASK);
            }
            0x104 => {
                let mask = self.csrs[0x303];
                self.csrs[0x304] = (self.csrs[0x304] & !mask) | (value & mask);
            }
            0x144 => {
                let mask = self.csrs[0x303];
                self.csrs[0x344] = (self.csrs[0x344] & !mask) | (value & mask);
            }
            0x180 => {
                let mode = value >> 60;
                if matches!(mode, 0 | 8 | 9 | 10) {
                    self.csrs[0x180] = value;
                }
            }
            0x300 => {
                let mut value = value & MSTATUS_WRITABLE_MASK;
                let mpp = (value >> 11) & 3;
                if mpp == 2 {
                    value &= !(3 << 11);
                }
                self.csrs[0x300] = value;
            }
            0x302 => self.csrs[address] = value & MEDELEG_MASK,
            0x303 => self.csrs[address] = value & MIDELEG_MASK,
            0x304 | 0x344 => self.csrs[address] = value,
            0x305 | 0x105 => self.csrs[address] = normalize_tvec(value),
            0x306 | 0x106 => self.csrs[address] = value & 0x7,
            0x3a0 => self.write_pmpcfg(0, value),
            0x3a2 => self.write_pmpcfg(8, value),
            0x3b0..=0x3bf => self.write_pmpaddr(address - 0x3b0, value),
            0x340..=0x343 | 0x140..=0x143 => {
                self.csrs[address] = if matches!(address, 0x341 | 0x141) {
                    value & !1
                } else {
                    value
                };
            }
            0x301 | 0xf11..=0xf14 => return Err(()),
            _ if is_supported_csr(address) => self.csrs[address] = value,
            _ => return Err(()),
        }
        Ok(())
    }

    fn machine_return(&mut self) -> Result<Option<u64>, Trap> {
        if self.privilege != PrivilegeMode::Machine {
            return Err(Trap::IllegalInstruction {
                instruction: 0x3020_0073,
            });
        }
        let status = self.csrs[0x300];
        let previous = match (status >> 11) & 3 {
            0 => PrivilegeMode::User,
            1 => PrivilegeMode::Supervisor,
            _ => PrivilegeMode::Machine,
        };
        let mut status = status;
        status = set_status_bit(status, 3, status & (1 << 7) != 0);
        status = set_status_bit(status, 7, true);
        status &= !(3 << 11);
        if previous != PrivilegeMode::Machine {
            status &= !(1 << 17);
        }
        self.csrs[0x300] = status;
        self.privilege = previous;
        Ok(Some(self.csrs[0x341] & !1))
    }

    /// Resumes after a host-handled M-mode ABI ECALL using normal MRET state.
    pub(crate) fn resume_from_host_call(&mut self) -> Result<(), Trap> {
        self.csrs[0x341] = self.csrs[0x341].wrapping_add(4);
        self.pc = self.machine_return()?.unwrap_or(self.pc);
        Ok(())
    }

    fn supervisor_return(&mut self) -> Result<Option<u64>, Trap> {
        if self.privilege == PrivilegeMode::User
            || (self.privilege == PrivilegeMode::Supervisor && self.csrs[0x300] & (1 << 22) != 0)
        {
            return Err(Trap::IllegalInstruction {
                instruction: 0x1020_0073,
            });
        }
        let status = self.csrs[0x300];
        let previous = if status & (1 << 8) != 0 {
            PrivilegeMode::Supervisor
        } else {
            PrivilegeMode::User
        };
        let mut status = status;
        status = set_status_bit(status, 1, status & (1 << 5) != 0);
        status = set_status_bit(status, 5, true);
        status &= !(1 << 8);
        if previous == PrivilegeMode::User {
            status &= !(1 << 17);
        }
        self.csrs[0x300] = status;
        self.privilege = previous;
        Ok(Some(self.csrs[0x141] & !1))
    }

    fn enter_exception(&mut self, trap: Trap, pc: u64) {
        let (cause, tval) = exception_cause(trap, self.privilege);
        let delegated =
            self.privilege != PrivilegeMode::Machine && self.csrs[0x302] & (1u64 << cause) != 0;
        if delegated {
            self.csrs[0x141] = pc & !1;
            self.csrs[0x142] = cause;
            self.csrs[0x143] = tval;
            let mut status = self.csrs[0x300];
            status = set_status_bit(status, 8, self.privilege == PrivilegeMode::Supervisor);
            status = set_status_bit(status, 5, status & (1 << 1) != 0);
            status &= !(1 << 1);
            self.csrs[0x300] = status;
            self.privilege = PrivilegeMode::Supervisor;
            self.pc = self.csrs[0x105] & !3;
        } else {
            self.csrs[0x341] = pc & !1;
            self.csrs[0x342] = cause;
            self.csrs[0x343] = tval;
            let mut status = self.csrs[0x300];
            status = (status & !(3 << 11)) | ((self.privilege as u64) << 11);
            status = set_status_bit(status, 7, status & (1 << 3) != 0);
            status &= !(1 << 3);
            self.csrs[0x300] = status;
            self.privilege = PrivilegeMode::Machine;
            self.pc = self.csrs[0x305] & !3;
        }
    }

    fn sfence_vma(&mut self, virtual_address: Option<u64>, asid: Option<u16>) {
        self.tlb.retain(|entry| {
            let address_matches = virtual_address.is_none_or(|address| {
                let vpn = address >> 12;
                let level_bits = 9 * entry.level;
                (vpn >> level_bits) == (entry.vpn >> level_bits)
            });
            let asid_matches = asid.is_none_or(|asid| !entry.global && entry.asid == asid);
            !(address_matches && asid_matches)
        });
    }

    /// Executes one RV64A LR/SC or AMO.W/AMO.D instruction.
    fn execute_atomic(
        &mut self,
        instruction: u32,
        rs2: usize,
        funct3: u32,
        address: u64,
        operand: u64,
        memory: &mut dyn PhysicalMemory,
    ) -> Result<(Option<u64>, Option<MemoryWrite>), Trap> {
        let width = match funct3 {
            2 => 4,
            3 => 8,
            _ => return Err(illegal(instruction)),
        };
        let operation = (instruction >> 27) & 0x1f;
        if !matches!(
            operation,
            0b00010
                | 0b00011
                | 0b00000
                | 0b00001
                | 0b00100
                | 0b01000
                | 0b01100
                | 0b10000
                | 0b10100
                | 0b11000
                | 0b11100
        ) {
            return Err(illegal(instruction));
        }
        match operation {
            0b00010 => {
                if rs2 != 0 {
                    return Err(illegal(instruction));
                }
                if !address.is_multiple_of(width as u64) {
                    return Err(Trap::LoadAddressMisaligned { address });
                }
                let physical = self.translate_address(
                    VirtualAddress(address),
                    width,
                    AccessKind::Load,
                    memory,
                )?;
                let value = memory
                    .read(physical, width, AccessKind::Load)
                    .map_err(|_| Trap::LoadAccessFault { address })?;
                let value = if width == 4 {
                    sign_extend(value, 32)
                } else {
                    value
                };
                self.reservation = Some(Reservation {
                    address: physical.0,
                    width,
                });
                Ok((Some(value), None))
            }
            0b00011 => {
                if !address.is_multiple_of(width as u64) {
                    return Err(Trap::StoreAddressMisaligned { address });
                }
                let physical = self.translate_address(
                    VirtualAddress(address),
                    width,
                    AccessKind::StoreConditional,
                    memory,
                )?;
                Self::store_start(memory, physical.0, width)?;
                let succeeds = self.reservation
                    == Some(Reservation {
                        address: physical.0,
                        width,
                    });
                self.reservation = None;
                if succeeds {
                    let physical = self.translate_address(
                        VirtualAddress(address),
                        width,
                        AccessKind::Store,
                        memory,
                    )?;
                    memory
                        .write(physical, width, operand, AccessKind::Atomic)
                        .map_err(|_| Trap::StoreAccessFault { address })?;
                    self.invalidate_reservation(physical.0, width);
                    Ok((
                        Some(0),
                        Some(MemoryWrite {
                            address: physical.0,
                            width,
                        }),
                    ))
                } else {
                    Ok((Some(1), None))
                }
            }
            operation => {
                let physical = self.translate_address(
                    VirtualAddress(address),
                    width,
                    AccessKind::Atomic,
                    memory,
                )?;
                Self::store_start(memory, physical.0, width)?;
                let old = memory
                    .read(physical, width, AccessKind::Atomic)
                    .map_err(|_| Trap::StoreAccessFault { address })?;
                let new =
                    atomic_result(operation, old, operand, width).ok_or(illegal(instruction))?;
                memory
                    .write(physical, width, new, AccessKind::Atomic)
                    .map_err(|_| Trap::StoreAccessFault { address })?;
                self.invalidate_reservation(physical.0, width);
                let old = if width == 4 {
                    sign_extend(old, 32)
                } else {
                    old
                };
                Ok((
                    Some(old),
                    Some(MemoryWrite {
                        address: physical.0,
                        width,
                    }),
                ))
            }
        }
    }

    /// Reads a value from memory, checking alignment, bounds, and sign extension.
    fn load(
        &mut self,
        memory: &mut dyn PhysicalMemory,
        address: u64,
        width: usize,
        signed: bool,
    ) -> Result<u64, Trap> {
        if !address.is_multiple_of(width as u64) {
            return Err(Trap::LoadAddressMisaligned { address });
        }
        let physical =
            self.translate_address(VirtualAddress(address), width, AccessKind::Load, memory)?;
        if let Some(trigger) = self.trigger_action(address, false, true, false) {
            if trigger.timing_after {
                self.record_timing_trigger(trigger);
            } else {
                if trigger.action == TriggerAction::DebugMode {
                    self.enter_debug_mode(2);
                }
                return Err(Trap::Breakpoint);
            }
        }
        let value = memory
            .read(physical, width, AccessKind::Load)
            .map_err(|_| Trap::LoadAccessFault { address })?;
        Ok(if signed {
            sign_extend(value, (width * 8) as u32)
        } else {
            value
        })
    }

    /// Writes the low `width` bytes of `value` to aligned, in-range memory.
    fn store(
        &mut self,
        memory: &mut dyn PhysicalMemory,
        address: u64,
        width: usize,
        value: u64,
    ) -> Result<u64, Trap> {
        if !address.is_multiple_of(width as u64) {
            return Err(Trap::StoreAddressMisaligned { address });
        }
        let physical =
            self.translate_address(VirtualAddress(address), width, AccessKind::Store, memory)?;
        if let Some(trigger) = self.trigger_action(address, false, false, true) {
            if trigger.timing_after {
                self.record_timing_trigger(trigger);
            } else {
                if trigger.action == TriggerAction::DebugMode {
                    self.enter_debug_mode(2);
                }
                return Err(Trap::Breakpoint);
            }
        }
        memory
            .write(physical, width, value, AccessKind::Store)
            .map_err(|_| Trap::StoreAccessFault { address })?;
        Ok(physical.0)
    }

    /// Checks atomic/store alignment and bounds without changing memory.
    fn store_start(
        memory: &dyn PhysicalMemory,
        address: u64,
        width: usize,
    ) -> Result<PhysicalAddress, Trap> {
        if !address.is_multiple_of(width as u64) {
            return Err(Trap::StoreAddressMisaligned { address });
        }
        let end = address.checked_add(width as u64);
        if end.is_some_and(|end| end <= memory.len()) {
            Ok(PhysicalAddress(address))
        } else {
            Err(Trap::StoreAccessFault { address })
        }
    }

    /// Translates a virtual address and checks its final physical access.
    fn translate_address(
        &mut self,
        virtual_address: VirtualAddress,
        width: usize,
        access: AccessKind,
        memory: &mut dyn PhysicalMemory,
    ) -> Result<PhysicalAddress, Trap> {
        let virtual_address = virtual_address.0;
        let mprv_enabled =
            self.csrs[0x300] & (1 << 17) != 0 && (!self.debug_mode || self.dcsr & (1 << 4) != 0);
        let effective_privilege = if access != AccessKind::InstructionFetch
            && self.privilege == PrivilegeMode::Machine
            && mprv_enabled
        {
            privilege_from_bits((self.csrs[0x300] >> 11) & 3)
        } else {
            self.privilege
        };
        let satp = self.csrs[0x180];
        let mode = if effective_privilege == PrivilegeMode::Machine {
            None
        } else {
            match satp >> 60 {
                0 => None,
                8 => Some(PagingMode::Sv39),
                9 => Some(PagingMode::Sv48),
                10 => Some(PagingMode::Sv57),
                _ => None,
            }
        };

        let physical = if let Some(mode) = mode {
            if !is_canonical(virtual_address, mode) {
                return Err(page_fault(access, virtual_address));
            }
            let asid = ((satp >> 44) & 0xffff) as u16;
            let root_ppn = satp & ((1u64 << 44) - 1);
            let vpn = virtual_address >> 12;

            if let Some(index) = self.tlb.iter().position(|entry| {
                entry.mode == mode
                    && entry.root_ppn == root_ppn
                    && (entry.global || entry.asid == asid)
                    && vpn >> (9 * entry.level) == entry.vpn >> (9 * entry.level)
            }) {
                let mut entry = self.tlb[index];
                if !translation_permits(
                    entry.read,
                    entry.write,
                    entry.execute,
                    entry.user,
                    access,
                    effective_privilege,
                    self.csrs[0x300],
                ) {
                    return Err(page_fault(access, virtual_address));
                }
                if entry.pte_value & (1 << 6) == 0
                    || (matches!(access, AccessKind::Store | AccessKind::Atomic)
                        && entry.pte_value & (1 << 7) == 0)
                {
                    if !self.pmp_allows(
                        entry.pte_address,
                        8,
                        AccessKind::PageTableWrite,
                        PrivilegeMode::Supervisor,
                    ) {
                        return Err(access_fault(access, virtual_address));
                    }
                    entry.pte_value |= 1 << 6;
                    if matches!(access, AccessKind::Store | AccessKind::Atomic) {
                        entry.pte_value |= 1 << 7;
                    }
                    memory
                        .write(
                            entry.pte_address,
                            8,
                            entry.pte_value,
                            AccessKind::PageTableWrite,
                        )
                        .map_err(|_| access_fault(access, virtual_address))?;
                    self.memory_writes.push(MemoryWrite {
                        address: entry.pte_address.0,
                        width: 8,
                    });
                    self.tlb[index] = entry;
                }
                let ppn = combine_superpage_ppn(entry.ppn, vpn, entry.level);
                PhysicalAddress((ppn << 12) | (virtual_address & 0xfff))
            } else {
                self.walk_page_table(
                    virtual_address,
                    mode,
                    asid,
                    root_ppn,
                    access,
                    effective_privilege,
                    memory,
                )?
            }
        } else {
            PhysicalAddress(virtual_address)
        };

        if !self.pmp_allows(physical, width, access, effective_privilege) {
            return Err(access_fault(access, virtual_address));
        }
        Ok(physical)
    }

    /// Walks the configured Sv page tables, updates A/D bits, and fills the TLB.
    #[allow(clippy::too_many_arguments)]
    fn walk_page_table(
        &mut self,
        virtual_address: u64,
        mode: PagingMode,
        asid: u16,
        root_ppn: u64,
        access: AccessKind,
        privilege: PrivilegeMode,
        memory: &mut dyn PhysicalMemory,
    ) -> Result<PhysicalAddress, Trap> {
        let original_address = virtual_address;
        let vpn = virtual_address >> 12;
        let mut table_ppn = root_ppn;
        let mut global = false;

        for level in (0..mode.levels()).rev() {
            let vpn_index = (virtual_address >> (12 + 9 * level)) & 0x1ff;
            let pte_address = (table_ppn << 12)
                .checked_add(vpn_index * 8)
                .ok_or_else(|| access_fault(access, original_address))?;
            let pte_physical = PhysicalAddress(pte_address);
            if !self.pmp_allows(
                pte_physical,
                8,
                AccessKind::PageTableRead,
                PrivilegeMode::Supervisor,
            ) {
                return Err(access_fault(access, original_address));
            }
            let mut pte = memory
                .read(pte_physical, 8, AccessKind::PageTableRead)
                .map_err(|_| access_fault(access, original_address))?;

            let valid = pte & 1 != 0;
            let read = pte & (1 << 1) != 0;
            let write = pte & (1 << 2) != 0;
            let execute = pte & (1 << 3) != 0;
            let user = pte & (1 << 4) != 0;
            let entry_global = pte & (1 << 5) != 0;
            if !valid || (!read && write) || pte >> 54 != 0 {
                return Err(page_fault(access, original_address));
            }
            global |= entry_global;

            let ppn = (pte >> 10) & ((1u64 << 44) - 1);
            if !read && !execute {
                if level == 0 || pte & ((1 << 4) | (1 << 6) | (1 << 7)) != 0 {
                    return Err(page_fault(access, original_address));
                }
                table_ppn = ppn;
                continue;
            }

            if level != 0 && ppn & ((1u64 << (9 * level)) - 1) != 0 {
                return Err(page_fault(access, original_address));
            }
            if !translation_permits(
                read,
                write,
                execute,
                user,
                access,
                privilege,
                self.csrs[0x300],
            ) {
                return Err(page_fault(access, original_address));
            }

            let accessed = pte & (1 << 6) != 0;
            let dirty = pte & (1 << 7) != 0;
            if !accessed || (matches!(access, AccessKind::Store | AccessKind::Atomic) && !dirty) {
                if !self.pmp_allows(
                    pte_physical,
                    8,
                    AccessKind::PageTableWrite,
                    PrivilegeMode::Supervisor,
                ) {
                    return Err(access_fault(access, original_address));
                }
                pte |= 1 << 6;
                if matches!(access, AccessKind::Store | AccessKind::Atomic) {
                    pte |= 1 << 7;
                }
                memory
                    .write(pte_physical, 8, pte, AccessKind::PageTableWrite)
                    .map_err(|_| access_fault(access, original_address))?;
                self.memory_writes.push(MemoryWrite {
                    address: pte_physical.0,
                    width: 8,
                });
            }

            self.cache_translation(TlbEntry {
                mode,
                asid,
                root_ppn,
                vpn,
                ppn,
                level: level as u8,
                read,
                write,
                execute,
                user,
                global,
                pte_address: pte_physical,
                pte_value: pte,
            });
            let ppn = combine_superpage_ppn(ppn, vpn, level as u8);
            return Ok(PhysicalAddress((ppn << 12) | (virtual_address & 0xfff)));
        }
        Err(page_fault(access, original_address))
    }

    fn cache_translation(&mut self, entry: TlbEntry) {
        const TLB_CAPACITY: usize = 32;
        if self.tlb.len() == TLB_CAPACITY {
            self.tlb.remove(0);
        }
        self.tlb.push(entry);
    }

    fn pmp_allows(
        &self,
        address: PhysicalAddress,
        width: usize,
        access: AccessKind,
        privilege: PrivilegeMode,
    ) -> bool {
        let Some(access_end) = address.0.checked_add(width as u64) else {
            return false;
        };

        for index in 0..self.pmpcfg.len() {
            let Some((range_start, range_end)) = self.pmp_range(index) else {
                continue;
            };
            if address.0 < range_end && range_start < access_end {
                if address.0 < range_start || access_end > range_end {
                    return false;
                }
                let locked = self.pmpcfg[index] & 0x80 != 0;
                if privilege == PrivilegeMode::Machine && !locked {
                    return true;
                }
                let permissions = self.pmpcfg[index] & 7;
                return match access {
                    AccessKind::InstructionFetch => permissions & 4 != 0,
                    AccessKind::Load | AccessKind::PageTableRead => permissions & 1 != 0,
                    AccessKind::Store
                    | AccessKind::StoreConditional
                    | AccessKind::PageTableWrite => permissions & 2 != 0,
                    AccessKind::Atomic => permissions & 3 == 3,
                };
            }
        }

        privilege == PrivilegeMode::Machine
    }

    fn pmp_range(&self, index: usize) -> Option<(u64, u64)> {
        let cfg = self.pmpcfg[index];
        match (cfg >> 3) & 3 {
            0 => None,
            1 => {
                let lower = if index == 0 {
                    0
                } else {
                    self.pmpaddr[index - 1] << 2
                };
                let upper = self.pmpaddr[index] << 2;
                (lower < upper).then_some((lower, upper))
            }
            2 => {
                let start = self.pmpaddr[index] << 2;
                Some((start, start + 4))
            }
            _ => {
                let trailing_ones = self.pmpaddr[index].trailing_ones().min(53);
                let size = 1u64 << (trailing_ones + 3);
                let low_mask = if trailing_ones == 0 {
                    0
                } else {
                    (1u64 << trailing_ones) - 1
                };
                let start = (self.pmpaddr[index] & !low_mask) << 2;
                Some((start, start + size))
            }
        }
    }

    /// Writes a value to a nonzero integer register; x0 remains hardwired to zero.
    fn write_register(&mut self, index: usize, value: u64) {
        if index != 0 {
            self.registers[index] = value;
        }
    }

    /// Invalidates this hart's reservation when a write touches its reservation set.
    fn invalidate_reservation(&mut self, address: u64, _width: usize) {
        if self
            .reservation
            .is_some_and(|reservation| address / 16 == reservation.address / 16)
        {
            self.reservation = None;
        }
    }

    /// Invalidates this hart's reservation after a write from another hart.
    pub(crate) fn invalidate_reservation_from_write(&mut self, address: u64, width: usize) {
        self.invalidate_reservation(address, width);
    }

    /// Clears the reservation when callers directly mutate shared RAM.
    pub(crate) fn clear_reservation(&mut self) {
        self.reservation = None;
    }

    fn read_pmpcfg(&self, first: usize) -> u64 {
        (0..8).fold(0, |value, offset| {
            value | ((self.pmpcfg[first + offset] as u64) << (offset * 8))
        })
    }

    fn write_pmpcfg(&mut self, first: usize, value: u64) {
        for offset in 0..8 {
            let index = first + offset;
            if self.pmpcfg[index] & 0x80 != 0 {
                continue;
            }
            let mut cfg = ((value >> (offset * 8)) & 0xff) as u8;
            cfg &= 0x9f;
            if cfg & 0b10 != 0 && cfg & 0b01 == 0 {
                cfg &= !0b10;
            }
            self.pmpcfg[index] = cfg;
        }
    }

    fn write_pmpaddr(&mut self, index: usize, value: u64) {
        let locked_tor_next = index + 1 < self.pmpcfg.len()
            && self.pmpcfg[index + 1] & 0x80 != 0
            && (self.pmpcfg[index + 1] >> 3) & 3 == 1;
        if self.pmpcfg[index] & 0x80 == 0 && !locked_tor_next {
            self.pmpaddr[index] = value & ((1u64 << 54) - 1);
        }
    }
}

const SSTATUS_MASK: u64 = (1 << 1) | (1 << 5) | (1 << 8) | (1 << 18) | (1 << 19);
const MSTATUS_WRITABLE_MASK: u64 =
    SSTATUS_MASK | (1 << 3) | (1 << 7) | (3 << 11) | (1 << 17) | (1 << 20) | (1 << 21) | (1 << 22);
const MEDELEG_MASK: u64 = 0xB3FF;
const MIDELEG_MASK: u64 = (1 << 1) | (1 << 5) | (1 << 9);
const MISA_VALUE: u64 = (2u64 << 62) | (1 << 8) | (1 << 12) | (1 << 0) | (1 << 2);

fn is_supported_csr(address: usize) -> bool {
    matches!(
        address,
        0x100
            | 0x104..=0x106
            | 0x140..=0x144
            | 0x180
            | 0x300..=0x306
            | 0x340..=0x344
            | 0x3a0
            | 0x3a2
            | 0x3b0..=0x3bf
            | 0xf11..=0xf14
    )
}

fn normalize_tvec(value: u64) -> u64 {
    let mode = value & 3;
    (value & !3) | if mode <= 1 { mode } else { 0 }
}

fn set_status_bit(status: u64, bit: u32, enabled: bool) -> u64 {
    if enabled {
        status | (1 << bit)
    } else {
        status & !(1 << bit)
    }
}

fn privilege_from_bits(bits: u64) -> PrivilegeMode {
    match bits {
        0 => PrivilegeMode::User,
        1 => PrivilegeMode::Supervisor,
        _ => PrivilegeMode::Machine,
    }
}

fn is_canonical(address: u64, mode: PagingMode) -> bool {
    let sign_bit = mode.canonical_bits() - 1;
    let upper = (address as i64) >> sign_bit;
    upper == 0 || upper == -1
}

fn combine_superpage_ppn(ppn: u64, vpn: u64, level: u8) -> u64 {
    let lower_bits = 9 * level as u32;
    if lower_bits == 0 {
        ppn
    } else {
        let lower_mask = (1u64 << lower_bits) - 1;
        (ppn & !lower_mask) | (vpn & lower_mask)
    }
}

fn translation_permits(
    read: bool,
    write: bool,
    execute: bool,
    user_page: bool,
    access: AccessKind,
    privilege: PrivilegeMode,
    mstatus: u64,
) -> bool {
    let user_permission = match privilege {
        PrivilegeMode::User => user_page,
        PrivilegeMode::Supervisor if user_page => {
            access != AccessKind::InstructionFetch && mstatus & (1 << 18) != 0
        }
        PrivilegeMode::Supervisor => true,
        PrivilegeMode::Machine => true,
    };
    if !user_permission {
        return false;
    }
    match access {
        AccessKind::InstructionFetch => execute,
        AccessKind::Load => read || (execute && mstatus & (1 << 19) != 0),
        AccessKind::Store => write,
        AccessKind::StoreConditional => write,
        AccessKind::Atomic => read && write,
        AccessKind::PageTableRead | AccessKind::PageTableWrite => false,
    }
}

fn page_fault(access: AccessKind, address: u64) -> Trap {
    match access {
        AccessKind::InstructionFetch => Trap::InstructionPageFault { address },
        AccessKind::Load => Trap::LoadPageFault { address },
        AccessKind::Store | AccessKind::StoreConditional | AccessKind::Atomic => {
            Trap::StorePageFault { address }
        }
        AccessKind::PageTableRead => Trap::LoadPageFault { address },
        AccessKind::PageTableWrite => Trap::StorePageFault { address },
    }
}

fn access_fault(access: AccessKind, address: u64) -> Trap {
    match access {
        AccessKind::InstructionFetch => Trap::InstructionAccessFault { pc: address },
        AccessKind::Load | AccessKind::PageTableRead => Trap::LoadAccessFault { address },
        AccessKind::Store
        | AccessKind::StoreConditional
        | AccessKind::Atomic
        | AccessKind::PageTableWrite => Trap::StoreAccessFault { address },
    }
}

fn exception_cause(trap: Trap, mode: PrivilegeMode) -> (u64, u64) {
    match trap {
        Trap::InstructionAddressMisaligned { pc } => (0, pc),
        Trap::InstructionAccessFault { pc } => (1, pc),
        Trap::IllegalInstruction { instruction } => (2, instruction as u64),
        Trap::Breakpoint => (3, 0),
        Trap::LoadAddressMisaligned { address } => (4, address),
        Trap::LoadAccessFault { address } => (5, address),
        Trap::StoreAddressMisaligned { address } => (6, address),
        Trap::StoreAccessFault { address } => (7, address),
        Trap::EnvironmentCall => (
            match mode {
                PrivilegeMode::User => 8,
                PrivilegeMode::Supervisor => 9,
                PrivilegeMode::Machine => 11,
            },
            0,
        ),
        Trap::InstructionPageFault { address } => (12, address),
        Trap::LoadPageFault { address } => (13, address),
        Trap::StorePageFault { address } => (15, address),
    }
}

/// Computes the new value for an RV64A AMO.W or AMO.D operation.
fn atomic_result(operation: u32, old: u64, operand: u64, width: usize) -> Option<u64> {
    let mask = if width == 4 {
        u32::MAX as u64
    } else {
        u64::MAX
    };
    let old = old & mask;
    let operand = operand & mask;
    let result = match operation {
        0b00000 => old.wrapping_add(operand), // AMOADD
        0b00001 => operand,                   // AMOSWAP
        0b00100 => old ^ operand,             // AMOXOR
        0b01000 => old | operand,             // AMOOR
        0b01100 => old & operand,             // AMOAND
        0b10000 if width == 4 => ((old as u32 as i32).min(operand as u32 as i32)) as u32 as u64, // AMOMIN.W
        0b10000 => ((old as i64).min(operand as i64)) as u64, // AMOMIN.D
        0b10100 if width == 4 => ((old as u32 as i32).max(operand as u32 as i32)) as u32 as u64, // AMOMAX.W
        0b10100 => ((old as i64).max(operand as i64)) as u64, // AMOMAX.D
        0b11000 => old.min(operand),                          // AMOMINU
        0b11100 => old.max(operand),                          // AMOMAXU
        _ => return None,
    };
    Some(result & mask)
}

/// Constructs the illegal-instruction trap for an unsupported encoding.
fn illegal(instruction: u32) -> Trap {
    Trap::IllegalInstruction { instruction }
}

/// Sign-extends the low `bits` bits of `value` to the full 64-bit register width.
fn sign_extend(value: u64, bits: u32) -> u64 {
    ((value << (64 - bits)) as i64 >> (64 - bits)) as u64
}

/// Extracts and sign-extends the I-type immediate from an instruction.
fn i_immediate(instruction: u32) -> u64 {
    sign_extend((instruction >> 20) as u64, 12)
}

/// Extracts and sign-extends the S-type immediate from an instruction.
fn s_immediate(instruction: u32) -> u64 {
    let value = (((instruction >> 25) & 0x7f) << 5) | ((instruction >> 7) & 0x1f);
    sign_extend(value as u64, 12)
}

/// Extracts and sign-extends the B-type branch offset from an instruction.
fn b_immediate(instruction: u32) -> u64 {
    let value = (((instruction >> 31) & 1) << 12)
        | (((instruction >> 7) & 1) << 11)
        | (((instruction >> 25) & 0x3f) << 5)
        | (((instruction >> 8) & 0xf) << 1);
    sign_extend(value as u64, 13)
}

/// Extracts and sign-extends the J-type jump offset from an instruction.
fn j_immediate(instruction: u32) -> u64 {
    let value = (((instruction >> 31) & 1) << 20)
        | (((instruction >> 12) & 0xff) << 12)
        | (((instruction >> 20) & 1) << 11)
        | (((instruction >> 21) & 0x3ff) << 1);
    sign_extend(value as u64, 21)
}

/// Decodes an integer compressed instruction into its RV32/64I equivalent.
///
/// Encodings that are reserved for the integer-only RV64C profile return
/// `None`; architectural hints are translated to no-effect base instructions.
fn compressed_to_standard(instruction: u16) -> Option<u32> {
    let quadrant = instruction & 3;
    let funct3 = (instruction >> 13) & 7;
    let rd = ((instruction >> 7) & 0x1f) as u32;
    let rs2 = ((instruction >> 2) & 0x1f) as u32;
    let compact_rd = 8 + ((instruction >> 2) & 7) as u32;
    let compact_rs1 = 8 + ((instruction >> 7) & 7) as u32;
    let imm6 = sign_extend(
        ((((instruction >> 12) & 1) << 5) | ((instruction >> 2) & 0x1f)) as u64,
        6,
    );

    match (quadrant, funct3) {
        (0, 0) => {
            let immediate = ((((instruction >> 7) & 0xf) as u64) << 6)
                | ((((instruction >> 11) & 3) as u64) << 4)
                | ((((instruction >> 5) & 1) as u64) << 3)
                | ((((instruction >> 6) & 1) as u64) << 2);
            (immediate != 0).then(|| encode_i(0x13, compact_rd, 0, 2, immediate))
        } // C.ADDI4SPN
        (0, 2) | (0, 6) => {
            let immediate = ((((instruction >> 5) & 1) as u64) << 6)
                | ((((instruction >> 10) & 7) as u64) << 3)
                | ((((instruction >> 6) & 1) as u64) << 2);
            let (opcode, funct) = if funct3 == 2 { (0x03, 2) } else { (0x23, 2) };
            if funct3 == 2 {
                Some(encode_i(opcode, compact_rd, funct, compact_rs1, immediate))
            } else {
                Some(encode_s(opcode, funct, compact_rs1, compact_rd, immediate))
            }
        } // C.LW/C.SW
        (0, 3) | (0, 7) => {
            let immediate = ((((instruction >> 5) & 3) as u64) << 6)
                | ((((instruction >> 10) & 7) as u64) << 3);
            let (opcode, funct) = if funct3 == 3 { (0x03, 3) } else { (0x23, 3) };
            if funct3 == 3 {
                Some(encode_i(opcode, compact_rd, funct, compact_rs1, immediate))
            } else {
                Some(encode_s(opcode, funct, compact_rs1, compact_rd, immediate))
            }
        } // C.LD/C.SD
        (1, 0) => Some(encode_i(0x13, rd, 0, rd, imm6)), // C.ADDI
        (1, 1) if rd != 0 => Some(encode_i(0x1b, rd, 0, rd, imm6)), // C.ADDIW
        (1, 2) => Some(encode_i(0x13, rd, 0, 0, imm6)),  // C.LI
        (1, 3) if rd == 2 => {
            let immediate = ((((instruction >> 12) & 1) as u64) << 9)
                | ((((instruction >> 6) & 1) as u64) << 4)
                | ((((instruction >> 5) & 1) as u64) << 6)
                | ((((instruction >> 3) & 3) as u64) << 7)
                | ((((instruction >> 2) & 1) as u64) << 5);
            let immediate = sign_extend(immediate, 10);
            (immediate != 0).then(|| encode_i(0x13, 2, 0, 2, immediate))
        } // C.ADDI16SP
        (1, 3) if rd != 0 => {
            let immediate = sign_extend(
                ((((instruction >> 12) & 1) << 5) | ((instruction >> 2) & 0x1f)) as u64,
                6,
            );
            (immediate != 0).then(|| encode_u(rd, (immediate as u32) & 0xfffff))
        } // C.LUI
        (1, 4) => decode_compressed_alu(instruction),
        (1, 5) => {
            let immediate = ((((instruction >> 12) & 1) as u64) << 11)
                | ((((instruction >> 11) & 1) as u64) << 4)
                | ((((instruction >> 9) & 3) as u64) << 8)
                | ((((instruction >> 8) & 1) as u64) << 10)
                | ((((instruction >> 7) & 1) as u64) << 6)
                | ((((instruction >> 6) & 1) as u64) << 7)
                | ((((instruction >> 3) & 7) as u64) << 1)
                | ((((instruction >> 2) & 1) as u64) << 5);
            Some(encode_j(0, sign_extend(immediate, 12)))
        } // C.J
        (1, 6) | (1, 7) => {
            let immediate = ((((instruction >> 12) & 1) as u64) << 8)
                | ((((instruction >> 10) & 3) as u64) << 3)
                | ((((instruction >> 5) & 3) as u64) << 6)
                | ((((instruction >> 3) & 3) as u64) << 1)
                | ((((instruction >> 2) & 1) as u64) << 5);
            let funct = if funct3 == 6 { 0 } else { 1 };
            Some(encode_b(funct, compact_rs1, 0, sign_extend(immediate, 9)))
        } // C.BEQZ/C.BNEZ
        (2, 0) => {
            let shift = (((instruction >> 12) & 1) << 5) | ((instruction >> 2) & 0x1f);
            Some(encode_i(0x13, rd, 1, rd, shift as u64))
        } // C.SLLI
        (2, 2) if rd != 0 => {
            let immediate = ((((instruction >> 12) & 1) as u64) << 5)
                | ((((instruction >> 4) & 7) as u64) << 2)
                | ((((instruction >> 2) & 3) as u64) << 6);
            Some(encode_i(0x03, rd, 2, 2, immediate))
        } // C.LWSP
        (2, 3) if rd != 0 => {
            let immediate = ((((instruction >> 12) & 1) as u64) << 5)
                | ((((instruction >> 5) & 3) as u64) << 3)
                | ((((instruction >> 2) & 7) as u64) << 6);
            Some(encode_i(0x03, rd, 3, 2, immediate))
        } // C.LDSP
        (2, 4) => decode_compressed_register(instruction, rd, rs2),
        (2, 6) => {
            let immediate = ((((instruction >> 9) & 0xf) as u64) << 2)
                | ((((instruction >> 7) & 3) as u64) << 6);
            Some(encode_s(0x23, 2, 2, rs2, immediate))
        } // C.SWSP
        (2, 7) => {
            let immediate = ((((instruction >> 10) & 7) as u64) << 3)
                | ((((instruction >> 7) & 7) as u64) << 6);
            Some(encode_s(0x23, 3, 2, rs2, immediate))
        } // C.SDSP
        _ => None,
    }
}

/// Decodes the compact-register ALU operations in the C quadrant-one format.
fn decode_compressed_alu(instruction: u16) -> Option<u32> {
    let rd = 8 + ((instruction >> 7) & 7) as u32;
    let rs2 = 8 + ((instruction >> 2) & 7) as u32;
    let high = (instruction >> 12) & 1;
    let subop = (instruction >> 10) & 3;
    if subop != 3 {
        let shift_or_imm = if subop == 2 {
            sign_extend(
                ((((instruction >> 12) & 1) << 5) | ((instruction >> 2) & 0x1f)) as u64,
                6,
            )
        } else {
            ((((instruction >> 12) & 1) << 5) | ((instruction >> 2) & 0x1f)) as u64
        };
        let funct3 = match subop {
            0 => 5, // C.SRLI
            1 => 5, // C.SRAI
            2 => 7, // C.ANDI
            _ => unreachable!(),
        };
        let immediate = if subop == 1 {
            shift_or_imm | 0x400
        } else {
            shift_or_imm
        };
        return Some(encode_i(0x13, rd, funct3, rd, immediate));
    }

    let operation = (instruction >> 5) & 3;
    match (high, operation) {
        (0, 0) => Some(encode_r(0x33, rd, 0, rd, rs2, 0x20)), // C.SUB
        (0, 1) => Some(encode_r(0x33, rd, 4, rd, rs2, 0)),    // C.XOR
        (0, 2) => Some(encode_r(0x33, rd, 6, rd, rs2, 0)),    // C.OR
        (0, 3) => Some(encode_r(0x33, rd, 7, rd, rs2, 0)),    // C.AND
        (1, 0) => Some(encode_r(0x3b, rd, 0, rd, rs2, 0x20)), // C.SUBW
        (1, 1) => Some(encode_r(0x3b, rd, 0, rd, rs2, 0)),    // C.ADDW
        _ => None,
    }
}

/// Decodes C.JR, C.MV, C.EBREAK, C.JALR, and C.ADD.
fn decode_compressed_register(instruction: u16, rd: u32, rs2: u32) -> Option<u32> {
    let high = (instruction >> 12) & 1 != 0;
    match (high, rs2 == 0, rd == 0) {
        (false, true, false) => Some(encode_i(0x67, 0, 0, rd, 0)), // C.JR
        (false, false, _) => Some(encode_r(0x33, rd, 0, 0, rs2, 0)), // C.MV
        (true, true, true) => Some(0x0010_0073),                   // C.EBREAK
        (true, true, false) => Some(encode_i(0x67, 1, 0, rd, 0)),  // C.JALR
        (true, false, _) => Some(encode_r(0x33, rd, 0, rd, rs2, 0)), // C.ADD
        _ => None,
    }
}

/// Encodes an I-type instruction using a 12-bit immediate.
fn encode_i(opcode: u32, rd: u32, funct3: u32, rs1: u32, immediate: u64) -> u32 {
    (((immediate as u32) & 0xfff) << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode
}

/// Encodes an R-type instruction.
fn encode_r(opcode: u32, rd: u32, funct3: u32, rs1: u32, rs2: u32, funct7: u32) -> u32 {
    (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode
}

/// Encodes an S-type instruction using a 12-bit immediate.
fn encode_s(opcode: u32, funct3: u32, rs1: u32, rs2: u32, immediate: u64) -> u32 {
    let immediate = immediate as u32 & 0xfff;
    ((immediate >> 5) << 25)
        | (rs2 << 20)
        | (rs1 << 15)
        | (funct3 << 12)
        | ((immediate & 0x1f) << 7)
        | opcode
}

/// Encodes a B-type instruction using a 13-bit signed offset.
fn encode_b(funct3: u32, rs1: u32, rs2: u32, immediate: u64) -> u32 {
    let immediate = immediate as u32 & 0x1fff;
    (((immediate >> 12) & 1) << 31)
        | (((immediate >> 5) & 0x3f) << 25)
        | (rs2 << 20)
        | (rs1 << 15)
        | (funct3 << 12)
        | (((immediate >> 1) & 0xf) << 8)
        | (((immediate >> 11) & 1) << 7)
        | 0x63
}

/// Encodes a J-type instruction using a 21-bit signed offset.
fn encode_j(rd: u32, immediate: u64) -> u32 {
    let immediate = immediate as u32 & 0x1f_ffff;
    (((immediate >> 20) & 1) << 31)
        | (((immediate >> 1) & 0x3ff) << 21)
        | (((immediate >> 11) & 1) << 20)
        | (((immediate >> 12) & 0xff) << 12)
        | (rd << 7)
        | 0x6f
}

/// Encodes a U-type instruction using its 20-bit immediate field.
fn encode_u(rd: u32, immediate: u32) -> u32 {
    ((immediate & 0xfffff) << 12) | (rd << 7) | 0x37
}

/// Performs signed 64-bit division with the RISC-V divide-by-zero and overflow results.
fn signed_div(lhs: u64, rhs: u64) -> u64 {
    let lhs = lhs as i64;
    let rhs = rhs as i64;
    if rhs == 0 {
        u64::MAX
    } else if lhs == i64::MIN && rhs == -1 {
        lhs as u64
    } else {
        (lhs / rhs) as u64
    }
}

/// Performs unsigned 64-bit division with the RISC-V divide-by-zero result.
fn unsigned_div(lhs: u64, rhs: u64) -> u64 {
    lhs.checked_div(rhs).unwrap_or(u64::MAX)
}

/// Performs signed 64-bit remainder with the RISC-V divide-by-zero result.
fn signed_rem(lhs: u64, rhs: u64) -> u64 {
    let lhs = lhs as i64;
    let rhs = rhs as i64;
    if rhs == 0 {
        lhs as u64
    } else if lhs == i64::MIN && rhs == -1 {
        0
    } else {
        (lhs % rhs) as u64
    }
}

/// Performs unsigned 64-bit remainder with the RISC-V divide-by-zero result.
fn unsigned_rem(lhs: u64, rhs: u64) -> u64 {
    if rhs == 0 { lhs } else { lhs % rhs }
}

/// Performs signed 32-bit division with RISC-V word-operation edge semantics.
fn signed_div32(lhs: u32, rhs: u32) -> u32 {
    let lhs = lhs as i32;
    let rhs = rhs as i32;
    if rhs == 0 {
        u32::MAX
    } else if lhs == i32::MIN && rhs == -1 {
        lhs as u32
    } else {
        (lhs / rhs) as u32
    }
}

/// Performs signed 32-bit remainder with RISC-V word-operation edge semantics.
fn signed_rem32(lhs: u32, rhs: u32) -> u32 {
    let lhs = lhs as i32;
    let rhs = rhs as i32;
    if rhs == 0 {
        lhs as u32
    } else if lhs == i32::MIN && rhs == -1 {
        0
    } else {
        (lhs % rhs) as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Encodes the fields shared by I-type instructions in the test programs.
    fn encode_i(opcode: u32, rd: u32, funct3: u32, rs1: u32, immediate: u32) -> u32 {
        (immediate << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode
    }

    /// Encodes an R-type instruction for the test programs.
    fn encode_r(opcode: u32, rd: u32, funct3: u32, rs1: u32, rs2: u32, funct7: u32) -> u32 {
        (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode
    }

    /// Encodes an S-type store instruction for the test programs.
    fn encode_s(opcode: u32, funct3: u32, rs1: u32, rs2: u32, immediate: u32) -> u32 {
        ((immediate >> 5) << 25)
            | (rs2 << 20)
            | (rs1 << 15)
            | (funct3 << 12)
            | ((immediate & 0x1f) << 7)
            | opcode
    }

    /// Encodes a B-type branch instruction for the test programs.
    fn encode_b(funct3: u32, rs1: u32, rs2: u32, immediate: u32) -> u32 {
        (((immediate >> 12) & 1) << 31)
            | (((immediate >> 5) & 0x3f) << 25)
            | (rs2 << 20)
            | (rs1 << 15)
            | (funct3 << 12)
            | (((immediate >> 1) & 0xf) << 8)
            | (((immediate >> 11) & 1) << 7)
            | 0x63
    }

    /// Writes a 32-bit instruction to test memory in little-endian order.
    fn put_instruction(memory: &mut [u8], pc: usize, instruction: u32) {
        memory[pc..pc + 4].copy_from_slice(&instruction.to_le_bytes());
    }

    /// Verifies arithmetic execution, PC advancement, and the x0 invariant.
    #[test]
    fn executes_arithmetic_and_preserves_x0() {
        let mut hart = Hart::new(7);
        let mut memory = [0; 16];
        put_instruction(&mut memory, 0, encode_i(0x13, 1, 0, 0, 42)); // ADDI x1,x0,42
        put_instruction(&mut memory, 4, encode_r(0x33, 2, 0, 1, 1, 0)); // ADD x2,x1,x1
        put_instruction(&mut memory, 8, encode_i(0x13, 0, 0, 2, 1)); // ADDI x0,x2,1

        for _ in 0..3 {
            hart.step(&mut memory).unwrap();
        }
        assert_eq!(hart.id(), 7);
        assert_eq!(hart.register(0), Some(0));
        assert_eq!(hart.register(1), Some(42));
        assert_eq!(hart.register(2), Some(84));
        assert_eq!(hart.pc(), 12);
    }

    /// Verifies little-endian stores and signed versus unsigned halfword loads.
    #[test]
    fn loads_and_stores_little_endian_values() {
        let mut hart = Hart::new(0);
        let mut memory = [0; 32];
        hart.set_register(1, 16);
        hart.set_register(2, 0x80ff);
        put_instruction(&mut memory, 0, encode_s(0x23, 1, 1, 2, 0)); // SH x2,0(x1)
        put_instruction(&mut memory, 4, encode_i(0x03, 3, 1, 1, 0)); // LH x3,0(x1)
        put_instruction(&mut memory, 8, encode_i(0x03, 4, 5, 1, 0)); // LHU x4,0(x1)

        for _ in 0..3 {
            hart.step(&mut memory).unwrap();
        }
        assert_eq!(&memory[16..18], &[0xff, 0x80]);
        assert_eq!(hart.register(3), Some((-32513i64) as u64));
        assert_eq!(hart.register(4), Some(0x80ff));
    }

    /// Verifies CSRRS returns the previous CSR value and sets requested bits.
    #[test]
    fn csr_set_reads_old_value_and_updates_csr() {
        let mut hart = Hart::new(0);
        let mut memory = [0; 4];
        hart.set_register(1, 1 << 5);
        hart.set_csr(0x300, 1 << 3);
        put_instruction(&mut memory, 0, encode_i(0x73, 2, 2, 1, 0x300)); // CSRRS x2,mstatus,x1

        hart.step(&mut memory).unwrap();
        assert_eq!(hart.register(2), Some((2 << 32) | (2 << 34) | (1 << 3)));
        assert_eq!(
            hart.csr(0x300),
            Some((2 << 32) | (2 << 34) | (1 << 3) | (1 << 5))
        );
    }

    /// Verifies a misaligned load traps without advancing the PC.
    #[test]
    fn faults_on_misaligned_load_without_advancing_pc() {
        let mut hart = Hart::new(0);
        let mut memory = [0; 8];
        hart.set_register(1, 1);
        put_instruction(&mut memory, 0, encode_i(0x03, 2, 2, 1, 0)); // LW x2,0(x1)

        assert_eq!(
            hart.step(&mut memory),
            Err(Trap::LoadAddressMisaligned { address: 1 })
        );
        assert_eq!(hart.pc(), 0);
    }

    /// Verifies reserved shift-immediate encodings trap as illegal instructions.
    #[test]
    fn rejects_reserved_shift_encoding() {
        let mut hart = Hart::new(0);
        let mut memory = [0; 4];
        put_instruction(&mut memory, 0, encode_i(0x13, 1, 1, 0, (1 << 6) | 1));

        assert_eq!(
            hart.step(&mut memory),
            Err(Trap::IllegalInstruction {
                instruction: u32::from_le_bytes(memory)
            })
        );
    }

    /// Verifies word results are sign-extended and taken branches skip instructions.
    #[test]
    fn word_results_are_sign_extended_and_branches_update_pc() {
        let mut hart = Hart::new(0);
        let mut memory = [0; 16];
        hart.set_register(1, 0x8000_0000);
        put_instruction(&mut memory, 0, encode_i(0x1b, 2, 0, 1, 0)); // ADDIW x2,x1,0
        put_instruction(&mut memory, 4, encode_b(1, 2, 1, 8)); // BNE x2,x1,+8
        put_instruction(&mut memory, 8, encode_i(0x13, 3, 0, 0, 1)); // skipped
        put_instruction(&mut memory, 12, encode_i(0x13, 4, 0, 0, 7));

        hart.step(&mut memory).unwrap();
        hart.step(&mut memory).unwrap();
        hart.step(&mut memory).unwrap();

        assert_eq!(hart.register(2), Some(0xffff_ffff_8000_0000));
        assert_eq!(hart.register(3), Some(0));
        assert_eq!(hart.register(4), Some(7));
        assert_eq!(hart.pc(), 16);
    }

    /// Verifies a misaligned jump target traps before writing the link register.
    #[test]
    fn halfword_aligned_jump_target_is_allowed() {
        let mut hart = Hart::new(0);
        let mut memory = [0; 8];
        let jal_to_two = (1 << 21) | (1 << 7) | 0x6f;
        put_instruction(&mut memory, 0, jal_to_two);

        hart.step(&mut memory).unwrap();
        assert_eq!(hart.register(1), Some(4));
        assert_eq!(hart.pc(), 2);
    }

    /// Verifies compressed and standard instructions can share a halfword-aligned stream.
    #[test]
    fn executes_compressed_then_standard_instruction() {
        let mut hart = Hart::new(0);
        let mut memory = [0; 8];
        hart.set_register(8, 5);
        let c_addi_x8_1 = (8 << 7) | (1 << 2) | 1;
        memory[0..2].copy_from_slice(&(c_addi_x8_1 as u16).to_le_bytes());
        put_instruction(&mut memory, 2, encode_i(0x13, 9, 0, 8, 2));

        hart.step(&mut memory).unwrap();
        assert_eq!(hart.pc(), 2);
        hart.step(&mut memory).unwrap();

        assert_eq!(hart.register(8), Some(6));
        assert_eq!(hart.register(9), Some(8));
        assert_eq!(hart.pc(), 6);
    }

    /// Verifies compressed stack stores and direct jumps use decoded offsets.
    #[test]
    fn executes_compressed_stack_store_and_jump() {
        let mut hart = Hart::new(0);
        let mut memory = [0; 24];
        hart.set_register(2, 16);
        hart.set_register(1, 0xdead_beef);
        let c_swsp_x1_4 = (6 << 13) | (1 << 9) | (1 << 2) | 2;
        let c_j_plus4 = (5 << 13) | (1 << 4) | 1;
        memory[0..2].copy_from_slice(&(c_swsp_x1_4 as u16).to_le_bytes());
        memory[2..4].copy_from_slice(&(c_j_plus4 as u16).to_le_bytes());
        put_instruction(&mut memory, 6, encode_i(0x13, 3, 0, 0, 9));

        hart.step(&mut memory).unwrap();
        hart.step(&mut memory).unwrap();
        hart.step(&mut memory).unwrap();

        assert_eq!(&memory[20..24], &0xdead_beefu32.to_le_bytes());
        assert_eq!(hart.register(3), Some(9));
        assert_eq!(hart.pc(), 10);
    }

    /// Verifies C.LUI places and sign-extends its upper-immediate field correctly.
    #[test]
    fn executes_compressed_lui() {
        let mut hart = Hart::new(0);
        let mut memory = [0; 2];
        let c_lui_x8_1 = (3 << 13) | (8 << 7) | (1 << 2) | 1;
        memory.copy_from_slice(&(c_lui_x8_1 as u16).to_le_bytes());

        hart.step(&mut memory).unwrap();

        assert_eq!(hart.register(8), Some(0x1000));
        assert_eq!(hart.pc(), 2);
    }

    /// Verifies FENCE.I is accepted as a no-op for the unified byte-slice memory.
    #[test]
    fn executes_fence_i() {
        let mut hart = Hart::new(0);
        let mut memory = [0; 4];
        put_instruction(&mut memory, 0, 0x0000_100f);

        hart.step(&mut memory).unwrap();

        assert_eq!(hart.pc(), 4);
    }

    /// Verifies M-extension division-by-zero and signed high-product results.
    #[test]
    fn executes_m_extension_edge_cases() {
        let mut hart = Hart::new(0);
        let mut memory = [0; 12];
        hart.set_register(1, 0x8000_0000_0000_0000);
        hart.set_register(2, 0);
        put_instruction(&mut memory, 0, encode_r(0x33, 3, 4, 1, 2, 1)); // DIV
        put_instruction(&mut memory, 4, encode_r(0x33, 4, 6, 1, 2, 1)); // REM
        hart.set_register(5, 2);
        put_instruction(&mut memory, 8, encode_r(0x33, 6, 1, 1, 5, 1)); // MULH

        for _ in 0..3 {
            hart.step(&mut memory).unwrap();
        }

        assert_eq!(hart.register(3), Some(u64::MAX));
        assert_eq!(hart.register(4), Some(0x8000_0000_0000_0000));
        assert_eq!(hart.register(6), Some(u64::MAX));
    }

    /// Verifies all defined AMO arithmetic and bitwise result functions.
    #[test]
    fn computes_all_amo_variants_for_word_and_doubleword() {
        let word_cases = [
            (0b00000, 0x8000_0001), // AMOADD.W
            (0b00001, 1),           // AMOSWAP.W
            (0b00100, 0x8000_0001), // AMOXOR.W
            (0b01000, 0x8000_0001), // AMOOR.W
            (0b01100, 0),           // AMOAND.W
            (0b10000, 0x8000_0000), // AMOMIN.W
            (0b10100, 1),           // AMOMAX.W
            (0b11000, 1),           // AMOMINU.W
            (0b11100, 0x8000_0000), // AMOMAXU.W
        ];
        let doubleword_cases = [
            (0b00000, 0x8000_0000_0000_0001), // AMOADD.D
            (0b00001, 1),                     // AMOSWAP.D
            (0b00100, 0x8000_0000_0000_0001), // AMOXOR.D
            (0b01000, 0x8000_0000_0000_0001), // AMOOR.D
            (0b01100, 0),                     // AMOAND.D
            (0b10000, 0x8000_0000_0000_0000), // AMOMIN.D
            (0b10100, 1),                     // AMOMAX.D
            (0b11000, 1),                     // AMOMINU.D
            (0b11100, 0x8000_0000_0000_0000), // AMOMAXU.D
        ];

        for (operation, expected) in word_cases {
            assert_eq!(atomic_result(operation, 0x8000_0000, 1, 4), Some(expected));
        }
        for (operation, expected) in doubleword_cases {
            assert_eq!(
                atomic_result(operation, 0x8000_0000_0000_0000, 1, 8),
                Some(expected)
            );
        }
        assert_eq!(atomic_result(0b00010, 0, 1, 4), None);
    }

    /// Verifies ASID-scoped fences preserve global and unrelated translations.
    #[test]
    fn sfence_vma_respects_asid_and_global_scope() {
        fn entry(asid: u16, global: bool) -> TlbEntry {
            TlbEntry {
                mode: PagingMode::Sv39,
                asid,
                root_ppn: 1,
                vpn: 4,
                ppn: 8,
                level: 0,
                read: true,
                write: false,
                execute: true,
                user: false,
                global,
                pte_address: PhysicalAddress(0x3000),
                pte_value: 0,
            }
        }

        let mut hart = Hart::new(0);
        hart.tlb = vec![entry(1, false), entry(2, false), entry(1, true)];

        hart.sfence_vma(None, Some(2));
        assert_eq!(hart.tlb.len(), 2);
        assert!(
            hart.tlb
                .iter()
                .any(|entry| entry.asid == 1 && !entry.global)
        );
        assert!(hart.tlb.iter().any(|entry| entry.global));

        hart.sfence_vma(None, Some(1));
        assert_eq!(hart.tlb.len(), 1);
        assert!(hart.tlb[0].global);

        hart.sfence_vma(None, None);
        assert!(hart.tlb.is_empty());
    }

    /// Verifies U mode cannot access a machine-level CSR.
    #[test]
    fn user_csr_privilege_violation_enters_machine_trap() {
        let mut hart = Hart::new(0);
        let mut memory = [0; 4];
        put_instruction(&mut memory, 0, 0x3000_10f3); // CSRRW x1,mstatus,x0
        hart.set_privilege_mode(PrivilegeMode::User);
        hart.set_csr(0x3b0, 1);
        hart.set_csr(0x3a0, 0x0f);

        assert_eq!(
            hart.step(&mut memory),
            Err(Trap::IllegalInstruction {
                instruction: 0x3000_10f3
            })
        );
        assert_eq!(hart.privilege_mode(), PrivilegeMode::Machine);
        assert_eq!(hart.csr(0x342), Some(2));
        assert_eq!(hart.csr(0x343), Some(0x3000_10f3));
    }

    #[test]
    fn execute_trigger_enters_debug_mode_before_fetch() {
        let mut hart = Hart::new(0);
        let mut memory = [0; 4];
        put_instruction(&mut memory, 0, 0x02a0_0093);
        let mcontrol = (2u64 << 60) | (1 << 12) | (1 << 6) | (1 << 2);
        assert!(hart.debug_write_csr(0x7a1, mcontrol));
        assert!(hart.debug_write_csr(0x7a2, 0));

        assert_eq!(hart.step(&mut memory), Err(Trap::Breakpoint));
        assert!(hart.is_debug_halted());
        assert_eq!(hart.debug_read_csr(0x7b1), Some(0));
        assert_eq!(hart.register(1), Some(0));
    }

    #[test]
    fn exception_action_trigger_raises_breakpoint_without_debug_entry() {
        let mut hart = Hart::new(0);
        let mut memory = [0; 4];
        put_instruction(&mut memory, 0, 0x02a0_0093);
        let mcontrol = (2u64 << 60) | (1 << 6) | (1 << 2);
        assert!(hart.debug_write_csr(0x7a1, mcontrol));
        assert!(hart.debug_write_csr(0x7a2, 0));

        assert_eq!(hart.step(&mut memory), Err(Trap::Breakpoint));
        assert!(!hart.is_debug_halted());
        assert_eq!(hart.csr(0x342), Some(3));
    }

    #[test]
    fn mcontrol_supports_napot_and_ordered_address_matches() {
        for (match_mode, trigger_address) in [(1, 3), (2, 0), (3, 1)] {
            let mut hart = Hart::new(0);
            let mut memory = [0; 4];
            put_instruction(&mut memory, 0, 0x02a0_0093);
            let mcontrol = (2u64 << 60) | (1 << 12) | (1 << 6) | (1 << 2) | (match_mode << 7);
            assert!(hart.debug_write_csr(0x7a1, mcontrol));
            assert!(hart.debug_write_csr(0x7a2, trigger_address));

            assert_eq!(hart.step(&mut memory), Err(Trap::Breakpoint));
            assert!(hart.is_debug_halted());
        }

        let mut hart = Hart::new(0);
        let mut memory = [0; 4];
        put_instruction(&mut memory, 0, 0x02a0_0093);
        let mcontrol = (2u64 << 60) | (1 << 12) | (1 << 6) | (1 << 2) | (2 << 7);
        assert!(hart.debug_write_csr(0x7a1, mcontrol));
        assert!(hart.debug_write_csr(0x7a2, 1));
        assert_eq!(hart.step(&mut memory), Ok(()));
        assert_eq!(hart.register(1), Some(42));
    }

    #[test]
    fn napot_ignores_one_more_bit_than_tdata2_trailing_ones() {
        let mut hart = Hart::new(0);
        let mcontrol = (2u64 << 60) | (1 << 12) | (1 << 6) | (1 << 2) | (1 << 7);
        assert!(hart.debug_write_csr(0x7a1, mcontrol));
        assert!(hart.debug_write_csr(0x7a2, 3));

        assert!(hart.trigger_action(7, true, false, false).is_some());
        assert!(hart.trigger_action(8, true, false, false).is_none());
    }

    #[test]
    fn timing_after_execute_trigger_fires_after_instruction_retirement() {
        let mut hart = Hart::new(0);
        let mut memory = [0; 4];
        put_instruction(&mut memory, 0, 0x02a0_0093);
        let mcontrol = (2u64 << 60) | (1 << 18) | (1 << 12) | (1 << 6) | (1 << 2);
        assert!(hart.debug_write_csr(0x7a1, mcontrol));
        assert!(hart.debug_write_csr(0x7a2, 0));

        assert_eq!(hart.step(&mut memory), Ok(()));
        assert!(hart.is_debug_halted());
        assert_eq!(hart.register(1), Some(42));
        assert_eq!(hart.debug_read_csr(0x7b1), Some(4));
        assert_eq!((hart.debug_read_csr(0x7b0).unwrap() >> 6) & 7, 2);
    }

    #[test]
    fn timing_after_load_trigger_fires_after_successful_load() {
        let mut hart = Hart::new(0);
        let mut memory = [0; 68];
        put_instruction(&mut memory, 0, encode_i(0x03, 2, 2, 1, 0));
        memory[64..68].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        hart.set_register(1, 64);
        let mcontrol = (2u64 << 60) | (1 << 18) | (1 << 12) | (1 << 6) | 1;
        assert!(hart.debug_write_csr(0x7a1, mcontrol));
        assert!(hart.debug_write_csr(0x7a2, 64));

        assert_eq!(hart.step(&mut memory), Ok(()));
        assert!(hart.is_debug_halted());
        assert_eq!(hart.register(2), Some(0x1234_5678));
        assert_eq!(hart.debug_read_csr(0x7b1), Some(4));
    }

    #[test]
    fn chained_triggers_require_all_matches_and_equal_timing() {
        let mut hart = Hart::new(0);
        let first = (2u64 << 60) | (1 << 11) | (1 << 6) | (1 << 2);
        let second = (2u64 << 60) | (1 << 12) | (1 << 6) | (1 << 2);
        assert!(hart.debug_write_csr(0x7a1, first));
        assert!(hart.debug_write_csr(0x7a2, 0));
        assert!(hart.debug_write_csr(0x7a0, 1));
        assert!(hart.debug_write_csr(0x7a1, second));
        assert!(hart.debug_write_csr(0x7a2, 0));

        assert_eq!(
            hart.trigger_action(0, true, false, false)
                .map(|matched| matched.action),
            Some(TriggerAction::DebugMode)
        );

        assert!(hart.debug_write_csr(0x7a1, second | (1 << 18)));
        assert!(hart.trigger_action(0, true, false, false).is_none());

        assert!(hart.debug_write_csr(0x7a1, second));
        assert!(hart.debug_write_csr(0x7a2, 4));
        assert!(hart.trigger_action(0, true, false, false).is_none());
    }

    #[test]
    fn machine_mode_trigger_access_respects_dmode_and_action_constraints() {
        let mut hart = Hart::new(0);
        let action_debug = (2u64 << 60) | (1 << 12) | (1 << 6) | (1 << 2);

        assert!(hart.set_csr(0x7a1, action_debug));
        let tdata1 = hart.csr(0x7a1).unwrap();
        assert_eq!((tdata1 >> 12) & 0xf, 0);
        assert_eq!(tdata1 & (1 << 59), 0);

        assert!(hart.debug_write_csr(0x7a1, action_debug));
        assert_ne!(hart.debug_read_csr(0x7a1).unwrap() & (1 << 59), 0);
        assert_eq!(hart.csr(0x7a2), None);
        assert!(!hart.set_csr(0x7a2, 8));
        assert_eq!(hart.csr(0x7a4), Some(1 << 2));

        hart.set_privilege_mode(PrivilegeMode::User);
        assert_eq!(hart.csr(0x7a0), None);
        assert!(!hart.set_csr(0x7a0, 0));
    }

    #[test]
    fn machine_mode_can_configure_basic_triggers_and_zero_disables_them() {
        let mut hart = Hart::new(0);
        let mcontrol = (2u64 << 60) | (1 << 6) | (1 << 2);
        assert!(hart.set_csr(0x7a1, mcontrol));
        assert!(hart.set_csr(0x7a2, 0));
        assert!(hart.trigger_action(0, true, false, false).is_some());

        assert!(hart.set_csr(0x7a1, 0));
        assert_eq!(hart.csr(0x7a1), Some(2 << 60));
        assert!(hart.trigger_action(0, true, false, false).is_none());
    }

    #[test]
    fn debug_mprv_translation_is_controlled_by_dcsr_mprven() {
        let mut hart = Hart::new(0);
        let mut memory = [0; 16];
        hart.debug_mode = true;
        hart.csrs[0x180] = (8 << 60) | 1;
        hart.csrs[0x300] = 1 << 17;

        assert_eq!(
            hart.translate_address(
                VirtualAddress(0x1000),
                4,
                AccessKind::Load,
                &mut SliceMemory::new(&mut memory),
            ),
            Ok(PhysicalAddress(0x1000))
        );

        hart.dcsr |= 1 << 4;
        assert_eq!(
            hart.translate_address(
                VirtualAddress(0x1000),
                4,
                AccessKind::Load,
                &mut SliceMemory::new(&mut memory),
            ),
            Err(Trap::LoadAccessFault { address: 0x1000 })
        );
    }

    #[test]
    fn load_trigger_enters_debug_mode_before_read() {
        let mut hart = Hart::new(0);
        let mut memory = [0; 68];
        put_instruction(&mut memory, 0, encode_i(0x03, 2, 2, 1, 0));
        memory[64..68].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        hart.set_register(1, 64);
        let mcontrol = (2u64 << 60) | (1 << 12) | (1 << 6) | 1;
        assert!(hart.debug_write_csr(0x7a1, mcontrol));
        assert!(hart.debug_write_csr(0x7a2, 64));

        assert_eq!(hart.step(&mut memory), Err(Trap::Breakpoint));
        assert!(hart.is_debug_halted());
        assert_eq!(hart.register(2), Some(0));
    }

    #[test]
    fn debug_trigger_selection_and_dcsr_warl_fields_are_bounded() {
        let mut hart = Hart::new(0);
        assert!(hart.debug_write_csr(0x7a0, 99));
        assert_eq!(hart.debug_read_csr(0x7a1), Some(0));
        assert!(hart.debug_write_csr(0x7a1, u64::MAX));
        assert_eq!(hart.debug_read_csr(0x7a1), Some(0));

        assert!(hart.debug_write_csr(0x7a0, 0));
        assert_eq!(hart.debug_read_csr(0x7a1), Some(2 << 60));
        assert!(hart.debug_write_csr(0x7b0, 2));
        assert_eq!(hart.debug_read_csr(0x7b0).unwrap() & 3, 0);
        assert_eq!(hart.debug_read_csr(0x7b0).unwrap() >> 28, 4);
    }
}
