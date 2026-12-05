use crate::hart::{PrivilegeMode, Trap};
use crate::machine::{Machine, MachineError};
use std::fmt;

pub mod module;
pub mod transport;

/// Errors while using the host-side debug controls.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DebugError {
    UnknownHart { id: u64 },
    InvalidRegister { index: usize },
    InvalidCsr { address: u16 },
    MemoryOutOfRange { address: u64, width: usize },
    Machine(MachineError),
}

impl fmt::Display for DebugError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for DebugError {}

/// The result of running a hart under host-side debug control.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DebugStop {
    InstructionLimit,
    Trap(Trap),
}

/// A separate host-side inspection and stepping interface for one hart.
pub struct DebugSession<'a> {
    machine: &'a mut Machine,
    hart_id: u64,
}

impl Machine {
    /// Creates a host debug session for an existing hart.
    pub fn debug_session(&mut self, hart_id: u64) -> Result<DebugSession<'_>, DebugError> {
        if self.hart(hart_id).is_none() {
            return Err(DebugError::UnknownHart { id: hart_id });
        }
        Ok(DebugSession {
            machine: self,
            hart_id,
        })
    }
}

impl DebugSession<'_> {
    /// Returns the selected hart's program counter.
    pub fn pc(&self) -> u64 {
        self.machine
            .hart(self.hart_id)
            .expect("debug session hart remains present")
            .pc()
    }

    /// Sets the selected hart's program counter.
    pub fn set_pc(&mut self, pc: u64) {
        self.machine
            .hart_mut(self.hart_id)
            .expect("debug session hart remains present")
            .set_pc(pc);
    }

    /// Returns a general-purpose register value.
    pub fn register(&self, index: usize) -> Result<u64, DebugError> {
        self.machine
            .hart(self.hart_id)
            .and_then(|hart| hart.register(index))
            .ok_or(DebugError::InvalidRegister { index })
    }

    /// Changes a general-purpose register value.
    pub fn set_register(&mut self, index: usize, value: u64) -> Result<(), DebugError> {
        if !self
            .machine
            .hart_mut(self.hart_id)
            .expect("debug session hart remains present")
            .set_register(index, value)
        {
            return Err(DebugError::InvalidRegister { index });
        }
        Ok(())
    }

    /// Returns a readable CSR value.
    pub fn csr(&self, address: u16) -> Result<u64, DebugError> {
        self.machine
            .hart(self.hart_id)
            .and_then(|hart| hart.csr(address))
            .ok_or(DebugError::InvalidCsr { address })
    }

    /// Writes a CSR value through the hart's existing CSR validation.
    pub fn set_csr(&mut self, address: u16, value: u64) -> Result<(), DebugError> {
        if !self
            .machine
            .hart_mut(self.hart_id)
            .expect("debug session hart remains present")
            .set_csr(address, value)
        {
            return Err(DebugError::InvalidCsr { address });
        }
        Ok(())
    }

    /// Returns the current privilege mode.
    pub fn privilege_mode(&self) -> PrivilegeMode {
        self.machine
            .hart(self.hart_id)
            .expect("debug session hart remains present")
            .privilege_mode()
    }

    /// Executes one instruction from this hart, independent of scheduler order.
    pub fn step(&mut self) -> Result<(), DebugError> {
        match self.machine.step_hart(self.hart_id) {
            Ok(()) => Ok(()),
            Err(MachineError::HartTrap { trap, .. }) => {
                Err(DebugError::Machine(MachineError::HartTrap {
                    id: self.hart_id,
                    trap,
                }))
            }
            Err(error) => Err(DebugError::Machine(error)),
        }
    }

    /// Runs up to `instruction_limit` instructions and stops at the first trap.
    pub fn run(&mut self, instruction_limit: u64) -> DebugStop {
        for _ in 0..instruction_limit {
            match self.step() {
                Ok(()) => {}
                Err(DebugError::Machine(MachineError::HartTrap { trap, .. })) => {
                    return DebugStop::Trap(trap);
                }
                Err(_) => unreachable!("debug session owns a valid hart"),
            }
        }
        DebugStop::InstructionLimit
    }

    /// Reads up to eight bytes from flat guest RAM in little-endian order.
    pub fn read_memory(&self, address: u64, width: usize) -> Result<u64, DebugError> {
        if !(1..=8).contains(&width) {
            return Err(DebugError::MemoryOutOfRange { address, width });
        }
        let start = usize::try_from(address)
            .map_err(|_| DebugError::MemoryOutOfRange { address, width })?;
        let end = start
            .checked_add(width)
            .ok_or(DebugError::MemoryOutOfRange { address, width })?;
        let bytes = self
            .machine
            .memory()
            .get(start..end)
            .ok_or(DebugError::MemoryOutOfRange { address, width })?;
        Ok(bytes.iter().enumerate().fold(0, |value, (offset, byte)| {
            value | ((*byte as u64) << (offset * 8))
        }))
    }

    /// Writes up to eight bytes to flat guest RAM in little-endian order.
    pub fn write_memory(
        &mut self,
        address: u64,
        width: usize,
        value: u64,
    ) -> Result<(), DebugError> {
        if !(1..=8).contains(&width) {
            return Err(DebugError::MemoryOutOfRange { address, width });
        }
        let start = usize::try_from(address)
            .map_err(|_| DebugError::MemoryOutOfRange { address, width })?;
        let end = start
            .checked_add(width)
            .ok_or(DebugError::MemoryOutOfRange { address, width })?;
        let bytes = self
            .machine
            .memory_mut()
            .get_mut(start..end)
            .ok_or(DebugError::MemoryOutOfRange { address, width })?;
        for (offset, byte) in bytes.iter_mut().enumerate() {
            *byte = (value >> (offset * 8)) as u8;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debug_session_steps_and_inspects_guest_state() {
        let mut machine = Machine::new(16);
        machine.add_hart(7).unwrap();
        machine.memory_mut()[0..4].copy_from_slice(&0x02a0_0093u32.to_le_bytes());

        let mut debug = machine.debug_session(7).unwrap();
        assert_eq!(debug.register(1), Ok(0));
        assert_eq!(debug.read_memory(0, 4), Ok(0x02a0_0093));
        debug.step().unwrap();
        assert_eq!(debug.register(1), Ok(42));
        assert_eq!(debug.pc(), 4);

        debug.write_memory(8, 4, 0x1234_5678).unwrap();
        assert_eq!(debug.read_memory(8, 4), Ok(0x1234_5678));
    }

    #[test]
    fn debug_session_validates_harts_and_memory_ranges() {
        let mut machine = Machine::new(4);
        assert_eq!(
            machine.debug_session(99).err(),
            Some(DebugError::UnknownHart { id: 99 })
        );
        machine.add_hart(0).unwrap();
        let debug = machine.debug_session(0).unwrap();
        assert_eq!(
            debug.read_memory(3, 2),
            Err(DebugError::MemoryOutOfRange {
                address: 3,
                width: 2
            })
        );
    }
}
