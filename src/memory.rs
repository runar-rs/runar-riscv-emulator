/// The kind of physical access requested by a hart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccessKind {
    InstructionFetch,
    Load,
    Store,
    StoreConditional,
    Atomic,
    PageTableRead,
    PageTableWrite,
}

/// A guest physical address, distinct from a virtual address or host index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PhysicalAddress(pub u64);

/// A guest virtual address before translation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VirtualAddress(pub u64);

/// A physical access that could not be completed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryFault {
    pub address: PhysicalAddress,
    pub kind: AccessKind,
}

/// The machine's interface to guest physical memory.
///
/// Implementations must make a write all-or-nothing for the requested width.
/// `read` and `write` are used for CPU operations and page-table walks, so the
/// access kind is available to implementations that provide mapped regions.
pub trait PhysicalMemory {
    fn read(
        &mut self,
        address: PhysicalAddress,
        width: usize,
        kind: AccessKind,
    ) -> Result<u64, MemoryFault>;

    fn write(
        &mut self,
        address: PhysicalAddress,
        width: usize,
        value: u64,
        kind: AccessKind,
    ) -> Result<(), MemoryFault>;

    fn len(&self) -> u64;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Flat zero-based physical RAM used by the current machine.
pub struct FlatMemory {
    bytes: Vec<u8>,
}

impl FlatMemory {
    /// Allocates zero-initialized RAM with the requested byte size.
    pub fn new(size: usize) -> Self {
        Self {
            bytes: vec![0; size],
        }
    }

    /// Returns the RAM bytes for inspection.
    pub fn as_slice(&self) -> &[u8] {
        &self.bytes
    }

    /// Returns mutable RAM bytes for loading images or initializing data.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.bytes
    }
}

impl PhysicalMemory for FlatMemory {
    fn read(
        &mut self,
        address: PhysicalAddress,
        width: usize,
        kind: AccessKind,
    ) -> Result<u64, MemoryFault> {
        read_flat(&self.bytes, address, width).ok_or(MemoryFault { address, kind })
    }

    fn write(
        &mut self,
        address: PhysicalAddress,
        width: usize,
        value: u64,
        kind: AccessKind,
    ) -> Result<(), MemoryFault> {
        let start =
            flat_range(self.bytes.len(), address, width).ok_or(MemoryFault { address, kind })?;
        for offset in 0..width {
            self.bytes[start + offset] = (value >> (offset * 8)) as u8;
        }
        Ok(())
    }

    fn len(&self) -> u64 {
        self.bytes.len() as u64
    }
}

/// Temporary physical-memory adapter for the backwards-compatible Hart API.
pub(crate) struct SliceMemory<'a> {
    bytes: &'a mut [u8],
}

impl<'a> SliceMemory<'a> {
    pub(crate) fn new(bytes: &'a mut [u8]) -> Self {
        Self { bytes }
    }
}

impl PhysicalMemory for SliceMemory<'_> {
    fn read(
        &mut self,
        address: PhysicalAddress,
        width: usize,
        kind: AccessKind,
    ) -> Result<u64, MemoryFault> {
        read_flat(self.bytes, address, width).ok_or(MemoryFault { address, kind })
    }

    fn write(
        &mut self,
        address: PhysicalAddress,
        width: usize,
        value: u64,
        kind: AccessKind,
    ) -> Result<(), MemoryFault> {
        let start =
            flat_range(self.bytes.len(), address, width).ok_or(MemoryFault { address, kind })?;
        for offset in 0..width {
            self.bytes[start + offset] = (value >> (offset * 8)) as u8;
        }
        Ok(())
    }

    fn len(&self) -> u64 {
        self.bytes.len() as u64
    }
}

fn read_flat(bytes: &[u8], address: PhysicalAddress, width: usize) -> Option<u64> {
    let start = flat_range(bytes.len(), address, width)?;
    Some(
        bytes[start..start + width]
            .iter()
            .enumerate()
            .fold(0, |value, (offset, byte)| {
                value | ((*byte as u64) << (offset * 8))
            }),
    )
}

fn flat_range(len: usize, address: PhysicalAddress, width: usize) -> Option<usize> {
    if width == 0 || width > 8 {
        return None;
    }
    let start = usize::try_from(address.0).ok()?;
    let end = start.checked_add(width)?;
    (end <= len).then_some(start)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_memory_uses_little_endian_and_rejects_out_of_range_accesses() {
        let mut memory = FlatMemory::new(8);
        memory
            .write(PhysicalAddress(2), 4, 0x1234_5678, AccessKind::Store)
            .unwrap();
        assert_eq!(
            memory
                .read(PhysicalAddress(2), 4, AccessKind::Load)
                .unwrap(),
            0x1234_5678
        );
        assert_eq!(
            memory.read(PhysicalAddress(7), 2, AccessKind::Load),
            Err(MemoryFault {
                address: PhysicalAddress(7),
                kind: AccessKind::Load
            })
        );
    }
}
