use crate::hart::{Hart, Trap};
use crate::memory::FlatMemory;
use std::fmt;

/// Errors returned by the machine-level hart scheduler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MachineError {
    DuplicateHartId { id: u64 },
    UnknownHartId { id: u64 },
    NoHarts,
    DebugProgramHartNotHalted { id: u64 },
    DebugProgramInstructionLimit { id: u64 },
    HartTrap { id: u64, trap: Trap },
}

impl fmt::Display for MachineError {
    /// Formats the machine error and any associated hart or trap information.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for MachineError {}

/// A deterministic RV64 machine containing harts that share one flat RAM.
///
/// Each call to [`Machine::step`] executes one instruction from the next hart
/// in insertion order. All harts use the same memory buffer, so stores made by
/// one hart are visible to later harts. Harts are interleaved sequentially;
/// this type does not provide host-thread concurrency, mapped devices, or a
/// dynamic memory map. Harts apply PMP and virtual-memory checks to accesses.
/// Atomic instructions are serialized as part of the selected hart's step.
pub struct Machine {
    harts: Vec<Hart>,
    memory: FlatMemory,
    next_hart: usize,
}

impl Machine {
    /// Creates a machine with `memory_size` zero-initialized bytes and no harts.
    pub fn new(memory_size: usize) -> Self {
        Self {
            harts: Vec::new(),
            memory: FlatMemory::new(memory_size),
            next_hart: 0,
        }
    }

    /// Adds a zero-initialized hart with the given unique identifier.
    ///
    /// Returns [`MachineError::DuplicateHartId`] if a hart with `id` already
    /// belongs to this machine.
    pub fn add_hart(&mut self, id: u64) -> Result<(), MachineError> {
        if self.harts.iter().any(|hart| hart.id() == id) {
            return Err(MachineError::DuplicateHartId { id });
        }
        self.harts.push(Hart::new(id));
        Ok(())
    }

    /// Returns the hart with the given identifier, if it belongs to this machine.
    pub fn hart(&self, id: u64) -> Option<&Hart> {
        self.harts.iter().find(|hart| hart.id() == id)
    }

    /// Returns mutable access to the hart with the given identifier.
    pub fn hart_mut(&mut self, id: u64) -> Option<&mut Hart> {
        self.harts.iter_mut().find(|hart| hart.id() == id)
    }

    /// Returns the number of harts in insertion order.
    pub fn hart_count(&self) -> usize {
        self.harts.len()
    }

    pub(crate) fn hart_id_for_index(&self, index: usize) -> Option<u64> {
        self.harts.get(index).map(Hart::id)
    }

    /// Returns a read-only view of the machine's shared RAM.
    pub fn memory(&self) -> &[u8] {
        self.memory.as_slice()
    }

    /// Returns mutable access to shared RAM, for loading programs and data.
    ///
    /// Existing LR reservations are cleared because writes through this view
    /// cannot be observed individually by the machine.
    pub fn memory_mut(&mut self) -> &mut [u8] {
        for hart in &mut self.harts {
            hart.clear_reservation();
        }
        self.memory.as_mut_slice()
    }

    /// Executes one instruction from the next hart in round-robin order.
    ///
    /// The scheduler advances to the following hart after each attempt,
    /// including when the selected hart traps. Architectural exceptions enter
    /// the hart's configured trap handler and are also returned to the caller.
    pub fn step(&mut self) -> Result<u64, MachineError> {
        if self.harts.is_empty() {
            return Err(MachineError::NoHarts);
        }

        let index = self.next_hart;
        self.next_hart = (index + 1) % self.harts.len();
        let id = self.harts[index].id();
        let result = self.harts[index].step_with_write(&mut self.memory);
        let writes = self.harts[index].take_memory_writes();
        for write in writes {
            for hart in &mut self.harts {
                hart.invalidate_reservation_from_write(write.address, write.width);
            }
        }
        match result {
            Ok(()) => Ok(id),
            Err(trap) => Err(MachineError::HartTrap { id, trap }),
        }
    }

    /// Executes one instruction from a selected hart, independently of the scheduler.
    pub fn step_hart(&mut self, id: u64) -> Result<(), MachineError> {
        let Some(index) = self.harts.iter().position(|hart| hart.id() == id) else {
            return Err(MachineError::UnknownHartId { id });
        };
        let result = self.harts[index].step_with_write(&mut self.memory);
        let writes = self.harts[index].take_memory_writes();
        for write in writes {
            for hart in &mut self.harts {
                hart.invalidate_reservation_from_write(write.address, write.width);
            }
        }
        result.map_err(|trap| MachineError::HartTrap { id, trap })
    }

    /// Executes a program-buffer image while its selected hart is halted in debug mode.
    ///
    /// The image runs from a private program-buffer overlay. An `EBREAK` ends
    /// the program; execution is otherwise bounded by the supplied limit.
    pub(crate) fn execute_debug_program(
        &mut self,
        id: u64,
        program: &[u32],
        instruction_limit: usize,
    ) -> Result<(), MachineError> {
        let Some(index) = self.harts.iter().position(|hart| hart.id() == id) else {
            return Err(MachineError::UnknownHartId { id });
        };
        if !self.harts[index].begin_debug_program(0xffff_ffff_ffff_f000, program) {
            return Err(MachineError::DebugProgramHartNotHalted { id });
        }

        let mut result = Err(MachineError::DebugProgramInstructionLimit { id });
        for _ in 0..instruction_limit {
            let step = self.harts[index].debug_program_step(&mut self.memory);
            let writes = self.harts[index].take_memory_writes();
            for write in writes {
                for hart in &mut self.harts {
                    hart.invalidate_reservation_from_write(write.address, write.width);
                }
            }
            match step {
                Ok(true) => continue,
                Ok(false) => {
                    result = Ok(());
                    break;
                }
                Err(trap) => {
                    result = Err(MachineError::HartTrap { id, trap });
                    break;
                }
            }
        }
        self.harts[index].finish_debug_program();
        result
    }

    pub(crate) fn debug_halt_hart(&mut self, id: u64, cause: u64) -> Result<(), MachineError> {
        let Some(hart) = self.hart_mut(id) else {
            return Err(MachineError::UnknownHartId { id });
        };
        hart.enter_debug_mode(cause);
        Ok(())
    }

    pub(crate) fn debug_resume_hart(&mut self, id: u64) -> Result<bool, MachineError> {
        let Some(hart) = self.hart_mut(id) else {
            return Err(MachineError::UnknownHartId { id });
        };
        Ok(hart.resume_debug_mode())
    }

    pub(crate) fn reset_hart(&mut self, id: u64) -> Result<(), MachineError> {
        let Some(index) = self.harts.iter().position(|hart| hart.id() == id) else {
            return Err(MachineError::UnknownHartId { id });
        };
        self.harts[index] = Hart::new(id);
        Ok(())
    }

    pub(crate) fn reset_harts(&mut self) {
        for hart in &mut self.harts {
            *hart = Hart::new(hart.id());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Encodes a store-word instruction for the shared-memory test.
    fn sw(rs1: u32, rs2: u32, immediate: u32) -> u32 {
        ((immediate >> 5) << 25)
            | (rs2 << 20)
            | (rs1 << 15)
            | (2 << 12)
            | ((immediate & 0x1f) << 7)
            | 0x23
    }

    /// Encodes a load-word instruction for the shared-memory test.
    fn lw(rd: u32, rs1: u32, immediate: u32) -> u32 {
        (immediate << 20) | (rs1 << 15) | (2 << 12) | (rd << 7) | 0x03
    }

    /// Encodes an RV64A instruction for the shared-memory tests.
    fn atomic(funct5: u32, rd: u32, rs1: u32, rs2: u32, funct3: u32) -> u32 {
        (funct5 << 27) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | 0x2f
    }

    /// Writes a 32-bit instruction to shared RAM in little-endian order.
    fn put_instruction(memory: &mut [u8], address: usize, instruction: u32) {
        memory[address..address + 4].copy_from_slice(&instruction.to_le_bytes());
    }

    /// Writes a page-table entry as a little-endian 64-bit value.
    fn put_pte(memory: &mut [u8], address: usize, pte: u64) {
        memory[address..address + 8].copy_from_slice(&pte.to_le_bytes());
    }

    /// Creates a three-, four-, or five-level mapping in the test RAM.
    fn map_page(
        memory: &mut [u8],
        levels: u32,
        virtual_address: u64,
        physical_page: u64,
        flags: u64,
    ) {
        let mut table_ppn = 1u64;
        for level in (1..levels).rev() {
            let index = (virtual_address >> (12 + 9 * level)) & 0x1ff;
            let next_ppn = table_ppn + 1;
            put_pte(
                memory,
                (table_ppn << 12) as usize + (index as usize * 8),
                (next_ppn << 10) | 1,
            );
            table_ppn = next_ppn;
        }
        let index = (virtual_address >> 12) & 0x1ff;
        put_pte(
            memory,
            (table_ppn << 12) as usize + (index as usize * 8),
            (physical_page << 10) | flags,
        );
    }

    /// Allows all R/W/X accesses in the test RAM using one TOR PMP entry.
    fn allow_test_ram(hart: &mut Hart, size: usize) {
        hart.set_csr(0x3b0, (size as u64) >> 2);
        hart.set_csr(0x3a0, 0x0f);
    }

    /// Verifies that a store by one hart is visible to the next scheduled hart.
    #[test]
    fn harts_observe_each_others_memory_writes() {
        let mut machine = Machine::new(80);
        machine.add_hart(10).unwrap();
        machine.add_hart(20).unwrap();

        {
            let memory = machine.memory_mut();
            put_instruction(memory, 0, sw(1, 2, 0));
            put_instruction(memory, 16, lw(3, 1, 0));
        }
        {
            let hart = machine.hart_mut(10).unwrap();
            hart.set_register(1, 64);
            hart.set_register(2, 0x1234_5678);
        }
        {
            let hart = machine.hart_mut(20).unwrap();
            hart.set_pc(16);
            hart.set_register(1, 64);
        }

        assert_eq!(machine.step(), Ok(10));
        assert_eq!(machine.step(), Ok(20));
        assert_eq!(machine.hart(20).unwrap().register(3), Some(0x1234_5678));
        assert_eq!(
            u32::from_le_bytes(machine.memory()[64..68].try_into().unwrap()),
            0x1234_5678
        );
    }

    /// Verifies duplicate IDs and stepping an empty machine return explicit errors.
    #[test]
    fn validates_harts_and_empty_scheduler() {
        let mut machine = Machine::new(4);
        assert_eq!(machine.step(), Err(MachineError::NoHarts));
        machine.add_hart(1).unwrap();
        assert_eq!(
            machine.add_hart(1),
            Err(MachineError::DuplicateHartId { id: 1 })
        );
    }

    /// Verifies a trap is reported with its hart ID and scheduling continues.
    #[test]
    fn reports_traps_and_advances_round_robin_cursor() {
        let mut machine = Machine::new(8);
        machine.add_hart(1).unwrap();
        machine.add_hart(2).unwrap();
        machine.memory_mut()[0..4].copy_from_slice(&0x0000_0073u32.to_le_bytes());
        machine.memory_mut()[4..8].copy_from_slice(&0x0000_0013u32.to_le_bytes());
        machine.hart_mut(2).unwrap().set_pc(4);

        assert_eq!(
            machine.step(),
            Err(MachineError::HartTrap {
                id: 1,
                trap: Trap::EnvironmentCall
            })
        );
        assert_eq!(machine.step(), Ok(2));
    }

    /// Verifies LR.W followed by SC.W atomically replaces the reserved word.
    #[test]
    fn lr_sc_word_succeeds_without_intervening_write() {
        let mut machine = Machine::new(80);
        machine.add_hart(0).unwrap();
        {
            let memory = machine.memory_mut();
            put_instruction(memory, 0, atomic(0b00010, 3, 1, 0, 2)); // LR.W
            put_instruction(memory, 4, atomic(0b00011, 4, 1, 2, 2)); // SC.W
            memory[64..68].copy_from_slice(&7u32.to_le_bytes());
        }
        {
            let hart = machine.hart_mut(0).unwrap();
            hart.set_register(1, 64);
            hart.set_register(2, 99);
        }

        assert_eq!(machine.step(), Ok(0));
        assert_eq!(machine.hart(0).unwrap().register(3), Some(7));
        assert_eq!(machine.step(), Ok(0));

        assert_eq!(machine.hart(0).unwrap().register(4), Some(0));
        assert_eq!(
            u32::from_le_bytes(machine.memory()[64..68].try_into().unwrap()),
            99
        );
    }

    /// Verifies LR.D and SC.D reserve and update a doubleword.
    #[test]
    fn lr_sc_doubleword_succeeds() {
        let mut machine = Machine::new(80);
        machine.add_hart(0).unwrap();
        {
            let memory = machine.memory_mut();
            put_instruction(memory, 0, atomic(0b00010, 3, 1, 0, 3)); // LR.D
            put_instruction(memory, 4, atomic(0b00011, 4, 1, 2, 3)); // SC.D
            memory[64..72].copy_from_slice(&7u64.to_le_bytes());
        }
        {
            let hart = machine.hart_mut(0).unwrap();
            hart.set_register(1, 64);
            hart.set_register(2, 99);
        }

        assert_eq!(machine.step(), Ok(0));
        assert_eq!(machine.step(), Ok(0));

        assert_eq!(machine.hart(0).unwrap().register(3), Some(7));
        assert_eq!(machine.hart(0).unwrap().register(4), Some(0));
        assert_eq!(
            u64::from_le_bytes(machine.memory()[64..72].try_into().unwrap()),
            99
        );
    }

    /// Verifies a write by another hart invalidates a reservation in its granule.
    #[test]
    fn other_hart_store_invalidates_lr_sc_reservation() {
        let mut machine = Machine::new(96);
        machine.add_hart(0).unwrap();
        machine.add_hart(1).unwrap();
        {
            let memory = machine.memory_mut();
            put_instruction(memory, 0, atomic(0b00010, 3, 1, 0, 2)); // LR.W
            put_instruction(memory, 4, atomic(0b00011, 4, 1, 2, 2)); // SC.W
            put_instruction(memory, 16, sw(1, 2, 0)); // SW to same reservation granule
            memory[64..68].copy_from_slice(&7u32.to_le_bytes());
        }
        {
            let hart = machine.hart_mut(0).unwrap();
            hart.set_register(1, 64);
            hart.set_register(2, 99);
        }
        {
            let hart = machine.hart_mut(1).unwrap();
            hart.set_pc(16);
            hart.set_register(1, 68);
            hart.set_register(2, 123);
        }

        assert_eq!(machine.step(), Ok(0)); // LR
        assert_eq!(machine.step(), Ok(1)); // conflicting store
        assert_eq!(machine.step(), Ok(0)); // SC fails

        assert_eq!(machine.hart(0).unwrap().register(4), Some(1));
        assert_eq!(
            u32::from_le_bytes(machine.memory()[64..68].try_into().unwrap()),
            7
        );
        assert_eq!(
            u32::from_le_bytes(machine.memory()[68..72].try_into().unwrap()),
            123
        );
    }

    /// Verifies direct shared-RAM mutation invalidates outstanding reservations.
    #[test]
    fn external_memory_mutation_invalidates_lr_reservation() {
        let mut machine = Machine::new(80);
        machine.add_hart(0).unwrap();
        {
            let memory = machine.memory_mut();
            put_instruction(memory, 0, atomic(0b00010, 3, 1, 0, 2)); // LR.W
            put_instruction(memory, 4, atomic(0b00011, 4, 1, 2, 2)); // SC.W
            memory[64..68].copy_from_slice(&7u32.to_le_bytes());
        }
        {
            let hart = machine.hart_mut(0).unwrap();
            hart.set_register(1, 64);
            hart.set_register(2, 99);
        }

        assert_eq!(machine.step(), Ok(0));
        machine.memory_mut()[64] = 8;
        assert_eq!(machine.step(), Ok(0));

        assert_eq!(machine.hart(0).unwrap().register(4), Some(1));
        assert_eq!(machine.memory()[64], 8);
    }

    /// Verifies AMOADD.W returns the old sign-extended value and stores the sum.
    #[test]
    fn amoadd_word_returns_old_value_and_updates_memory() {
        let mut machine = Machine::new(80);
        machine.add_hart(0).unwrap();
        {
            let memory = machine.memory_mut();
            put_instruction(memory, 0, atomic(0b00000, 3, 1, 2, 2)); // AMOADD.W
            memory[64..68].copy_from_slice(&0x8000_0000u32.to_le_bytes());
        }
        {
            let hart = machine.hart_mut(0).unwrap();
            hart.set_register(1, 64);
            hart.set_register(2, 5);
        }

        assert_eq!(machine.step(), Ok(0));
        assert_eq!(
            machine.hart(0).unwrap().register(3),
            Some(0xffff_ffff_8000_0000)
        );
        assert_eq!(
            u32::from_le_bytes(machine.memory()[64..68].try_into().unwrap()),
            0x8000_0005
        );
    }

    /// Verifies signed AMOMIN.D and that AMO writes invalidate prior reservations.
    #[test]
    fn amo_min_doubleword_invalidates_lr_reservation() {
        let mut machine = Machine::new(80);
        machine.add_hart(0).unwrap();
        {
            let memory = machine.memory_mut();
            put_instruction(memory, 0, atomic(0b00010, 3, 1, 0, 3)); // LR.D
            put_instruction(
                memory,
                4,
                atomic(0b10000, 4, 1, 2, 3) | (3 << 25), // AMOMIN.D aqrl
            );
            put_instruction(memory, 8, atomic(0b00011, 5, 1, 2, 3)); // SC.D
            memory[64..72].copy_from_slice(&u64::MAX.to_le_bytes());
        }
        {
            let hart = machine.hart_mut(0).unwrap();
            hart.set_register(1, 64);
            hart.set_register(2, 0x8000_0000_0000_0000);
        }

        for _ in 0..3 {
            assert_eq!(machine.step(), Ok(0));
        }

        assert_eq!(machine.hart(0).unwrap().register(3), Some(u64::MAX));
        assert_eq!(machine.hart(0).unwrap().register(4), Some(u64::MAX));
        assert_eq!(machine.hart(0).unwrap().register(5), Some(1));
        assert_eq!(
            u64::from_le_bytes(machine.memory()[64..72].try_into().unwrap()),
            0x8000_0000_0000_0000
        );
    }

    /// Verifies invalid SC and LR/SC alignment faults.
    #[test]
    fn failed_sc_and_misaligned_lr_are_reported() {
        let mut machine = Machine::new(16);
        machine.add_hart(0).unwrap();
        {
            let memory = machine.memory_mut();
            put_instruction(memory, 0, atomic(0b00011, 3, 1, 2, 2)); // SC.W without LR
            put_instruction(memory, 4, atomic(0b00010, 3, 1, 0, 2)); // LR.W
        }
        machine.hart_mut(0).unwrap().set_register(1, 8);

        assert_eq!(machine.step(), Ok(0));
        assert_eq!(machine.hart(0).unwrap().register(3), Some(1));
        machine.hart_mut(0).unwrap().set_register(1, 1);
        assert_eq!(
            machine.step(),
            Err(MachineError::HartTrap {
                id: 0,
                trap: Trap::LoadAddressMisaligned { address: 1 }
            })
        );
    }

    /// Verifies Sv39, Sv48, and Sv57 translate instruction fetches.
    #[test]
    fn translates_fetches_in_all_rv64_sv_modes() {
        for (satp_mode, levels) in [(8u64, 3u32), (9, 4), (10, 5)] {
            let mut machine = Machine::new(0x1_0000);
            machine.add_hart(0).unwrap();
            {
                let memory = machine.memory_mut();
                map_page(memory, levels, 0x4000, 8, 0b0100_1011); // V,R,X,A
                put_instruction(memory, 0x8000, 0x0070_0293); // ADDI x5,x0,7
            }
            {
                let hart = machine.hart_mut(0).unwrap();
                allow_test_ram(hart, 0x1_0000);
                hart.set_csr(0x180, (satp_mode << 60) | 1);
                hart.set_privilege_mode(crate::hart::PrivilegeMode::Supervisor);
                hart.set_pc(0x4000);
            }

            assert_eq!(machine.step(), Ok(0));
            assert_eq!(machine.hart(0).unwrap().pc(), 0x4004);
        }
    }

    /// Verifies S-mode cannot read a U page unless SUM is enabled and reports stval.
    #[test]
    fn supervisor_user_page_violation_becomes_page_fault() {
        let mut machine = Machine::new(0x1_0000);
        machine.add_hart(0).unwrap();
        {
            let memory = machine.memory_mut();
            map_page(memory, 3, 0x4000, 8, 0b0100_1011); // supervisor executable
            map_page(memory, 3, 0x5000, 9, 0b0101_0111); // user readable/writable
            put_instruction(memory, 0x8000, lw(2, 1, 0));
            memory[0x9000] = 0x5a;
        }
        {
            let hart = machine.hart_mut(0).unwrap();
            allow_test_ram(hart, 0x1_0000);
            hart.set_csr(0x180, (8 << 60) | 1);
            hart.set_privilege_mode(crate::hart::PrivilegeMode::Supervisor);
            hart.set_register(1, 0x5000);
            hart.set_pc(0x4000);
        }

        assert_eq!(
            machine.step(),
            Err(MachineError::HartTrap {
                id: 0,
                trap: Trap::LoadPageFault { address: 0x5000 }
            })
        );
        assert_eq!(machine.hart(0).unwrap().csr(0x342), Some(13));
        assert_eq!(machine.hart(0).unwrap().csr(0x343), Some(0x5000));
    }

    /// Verifies SFENCE.VMA invalidates a cached translation after a PTE remap.
    #[test]
    fn sfence_vma_flushes_cached_translation() {
        let mut machine = Machine::new(0x1_0000);
        machine.add_hart(0).unwrap();
        {
            let memory = machine.memory_mut();
            map_page(memory, 3, 0x4000, 8, 0b0100_1011);
            put_instruction(memory, 0x8000, 0x0070_0293); // ADDI x5,x0,7
            put_instruction(memory, 0x8004, 0x1200_0073); // SFENCE.VMA x0,x0
            put_instruction(memory, 0x9000, 0x0090_0293); // ADDI x5,x0,9
        }
        {
            let hart = machine.hart_mut(0).unwrap();
            allow_test_ram(hart, 0x1_0000);
            hart.set_csr(0x180, (8 << 60) | 1);
            hart.set_privilege_mode(crate::hart::PrivilegeMode::Supervisor);
            hart.set_pc(0x4000);
        }
        assert_eq!(machine.step(), Ok(0));
        assert_eq!(machine.step(), Ok(0));
        assert_eq!(machine.hart(0).unwrap().register(5), Some(7));

        let leaf_pte_address = 0x3000 + 4 * 8;
        put_pte(
            machine.memory_mut(),
            leaf_pte_address,
            (9 << 10) | 0b0100_1011,
        );
        machine.hart_mut(0).unwrap().set_pc(0x4000);
        assert_eq!(machine.step(), Ok(0));
        assert_eq!(machine.hart(0).unwrap().register(5), Some(9));
    }

    /// Verifies a TLB hit on a load still updates the PTE dirty bit for a store.
    #[test]
    fn sets_pte_accessed_and_dirty_bits_on_tlb_hits() {
        let mut machine = Machine::new(0x1_0000);
        machine.add_hart(0).unwrap();
        let data_pte_address = 0x3000 + 5 * 8;
        {
            let memory = machine.memory_mut();
            map_page(memory, 3, 0x4000, 8, 0b0100_1011);
            map_page(memory, 3, 0x5000, 9, 0b0000_0111); // V,R,W; A/D start clear
            put_instruction(memory, 0x8000, lw(3, 1, 0));
            put_instruction(memory, 0x8004, sw(1, 2, 0));
            memory[0x9000..0x9004].copy_from_slice(&12u32.to_le_bytes());
        }
        {
            let hart = machine.hart_mut(0).unwrap();
            allow_test_ram(hart, 0x1_0000);
            hart.set_csr(0x180, (8 << 60) | 1);
            hart.set_privilege_mode(crate::hart::PrivilegeMode::Supervisor);
            hart.set_register(1, 0x5000);
            hart.set_register(2, 20);
            hart.set_pc(0x4000);
        }

        assert_eq!(machine.step(), Ok(0));
        let after_load = u64::from_le_bytes(
            machine.memory()[data_pte_address..data_pte_address + 8]
                .try_into()
                .unwrap(),
        );
        assert_ne!(after_load & (1 << 6), 0);
        assert_eq!(after_load & (1 << 7), 0);

        assert_eq!(machine.step(), Ok(0));
        let after_store = u64::from_le_bytes(
            machine.memory()[data_pte_address..data_pte_address + 8]
                .try_into()
                .unwrap(),
        );
        assert_ne!(after_store & (1 << 7), 0);
        assert_eq!(
            u32::from_le_bytes(machine.memory()[0x9000..0x9004].try_into().unwrap()),
            20
        );
    }

    /// Verifies a misaligned superpage PPN is rejected as a page fault.
    #[test]
    fn rejects_misaligned_sv39_superpage() {
        let mut machine = Machine::new(0x1_0000);
        machine.add_hart(0).unwrap();
        {
            let memory = machine.memory_mut();
            // A level-two leaf must have its lower 18 PPN bits clear.
            put_pte(memory, 0x1000, (1 << 10) | 0b0100_1011);
        }
        {
            let hart = machine.hart_mut(0).unwrap();
            allow_test_ram(hart, 0x1_0000);
            hart.set_csr(0x180, (8 << 60) | 1);
            hart.set_privilege_mode(crate::hart::PrivilegeMode::Supervisor);
            hart.set_pc(0x4000);
        }

        assert_eq!(
            machine.step(),
            Err(MachineError::HartTrap {
                id: 0,
                trap: Trap::InstructionPageFault { address: 0x4000 }
            })
        );
        assert_eq!(machine.hart(0).unwrap().csr(0x342), Some(12));
        assert_eq!(machine.hart(0).unwrap().csr(0x343), Some(0x4000));
    }

    /// Verifies noncanonical addresses trap before accessing the page tables.
    #[test]
    fn rejects_noncanonical_sv39_address() {
        let mut machine = Machine::new(0x1_0000);
        machine.add_hart(0).unwrap();
        let address = 1u64 << 39;
        {
            let hart = machine.hart_mut(0).unwrap();
            hart.set_csr(0x180, (8 << 60) | 1);
            hart.set_privilege_mode(crate::hart::PrivilegeMode::Supervisor);
            hart.set_pc(address);
        }

        assert_eq!(
            machine.step(),
            Err(MachineError::HartTrap {
                id: 0,
                trap: Trap::InstructionPageFault { address }
            })
        );
        assert_eq!(machine.hart(0).unwrap().csr(0x343), Some(address));
    }

    /// Verifies PMP denial is reported as an access fault, not a page fault.
    #[test]
    fn pmp_denial_on_translated_fetch_is_access_fault() {
        let mut machine = Machine::new(0x1_0000);
        machine.add_hart(0).unwrap();
        {
            let memory = machine.memory_mut();
            map_page(memory, 3, 0x4000, 8, 0b0100_1011); // executable PTE
            put_instruction(memory, 0x8000, 0x0070_0293);
        }
        {
            let hart = machine.hart_mut(0).unwrap();
            hart.set_csr(0x3b0, 0x1_0000 >> 2);
            hart.set_csr(0x3a0, 0x0b); // TOR, read/write, no execute
            hart.set_csr(0x180, (8 << 60) | 1);
            hart.set_privilege_mode(crate::hart::PrivilegeMode::Supervisor);
            hart.set_pc(0x4000);
        }

        assert_eq!(
            machine.step(),
            Err(MachineError::HartTrap {
                id: 0,
                trap: Trap::InstructionAccessFault { pc: 0x4000 }
            })
        );
        assert_eq!(machine.hart(0).unwrap().csr(0x342), Some(1));
    }

    /// Verifies a delegated U-mode ECALL enters S mode and SRET returns to U.
    #[test]
    fn delegated_user_ecall_and_sret() {
        let mut machine = Machine::new(0x1000);
        machine.add_hart(0).unwrap();
        {
            let memory = machine.memory_mut();
            put_instruction(memory, 0, 0x0000_0073); // ECALL
            put_instruction(memory, 0x100, 0x1020_0073); // SRET
        }
        {
            let hart = machine.hart_mut(0).unwrap();
            allow_test_ram(hart, 0x1000);
            hart.set_csr(0x302, 1 << 8); // Delegate U-mode ECALL
            hart.set_csr(0x105, 0x100);
            hart.set_privilege_mode(crate::hart::PrivilegeMode::User);
        }

        assert_eq!(
            machine.step(),
            Err(MachineError::HartTrap {
                id: 0,
                trap: Trap::EnvironmentCall
            })
        );
        let hart = machine.hart(0).unwrap();
        assert_eq!(
            hart.privilege_mode(),
            crate::hart::PrivilegeMode::Supervisor
        );
        assert_eq!(hart.pc(), 0x100);
        assert_eq!(hart.csr(0x142), Some(8));
        assert_eq!(hart.csr(0x141), Some(0));

        assert_eq!(machine.step(), Ok(0));
        let hart = machine.hart(0).unwrap();
        assert_eq!(hart.privilege_mode(), crate::hart::PrivilegeMode::User);
        assert_eq!(hart.pc(), 0);
    }

    /// Verifies MRET restores the privilege and interrupt-enable stack.
    #[test]
    fn mret_restores_supervisor_state() {
        let mut machine = Machine::new(16);
        machine.add_hart(0).unwrap();
        machine.memory_mut()[0..4].copy_from_slice(&0x3020_0073u32.to_le_bytes());
        {
            let hart = machine.hart_mut(0).unwrap();
            hart.set_csr(0x341, 8);
            hart.set_csr(0x300, (1 << 11) | (1 << 7));
        }

        assert_eq!(machine.step(), Ok(0));
        let hart = machine.hart(0).unwrap();
        assert_eq!(
            hart.privilege_mode(),
            crate::hart::PrivilegeMode::Supervisor
        );
        assert_eq!(hart.pc(), 8);
        assert_ne!(hart.csr(0x300).unwrap() & (1 << 3), 0);
        assert_eq!(hart.csr(0x300).unwrap() & (3 << 11), 0);
        assert_ne!(hart.csr(0x300).unwrap() & (1 << 7), 0);
    }
}
