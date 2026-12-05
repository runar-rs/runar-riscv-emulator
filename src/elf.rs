use object::SegmentFlags;
use object::read::{Object, ObjectSegment};
use std::fmt;

/// Errors while validating or loading a guest executable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ElfLoadError {
    Parse(String),
    UnsupportedFormat,
    UnsupportedArchitecture,
    UnsupportedEndianness,
    UnsupportedFileKind,
    SegmentOutsideMemory { address: u64, size: u64 },
    InvalidSegmentSize { file_size: usize, memory_size: u64 },
    EntryOutsideMemory { entry: u64 },
    EntryNotExecutable { entry: u64 },
    MissingLoadableSegment,
}

impl fmt::Display for ElfLoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for ElfLoadError {}

/// Loads a static, little-endian ELF64 RISC-V executable into zero-based RAM.
///
/// Loadable segments are copied to their virtual addresses, with the
/// `p_memsz - p_filesz` tail zeroed. The entry address is returned for setting
/// the initial hart PC. Unsupported images and segments outside `memory` are
/// rejected rather than truncated.
pub fn load_elf_bytes(bytes: &[u8], memory: &mut [u8]) -> Result<u64, ElfLoadError> {
    let file =
        object::File::parse(bytes).map_err(|error| ElfLoadError::Parse(error.to_string()))?;
    if file.format() != object::BinaryFormat::Elf {
        return Err(ElfLoadError::UnsupportedFormat);
    }
    if file.architecture() != object::Architecture::Riscv64 {
        return Err(ElfLoadError::UnsupportedArchitecture);
    }
    if !file.is_little_endian() {
        return Err(ElfLoadError::UnsupportedEndianness);
    }
    if file.kind() != object::ObjectKind::Executable {
        return Err(ElfLoadError::UnsupportedFileKind);
    }

    let entry = file.entry();
    let mut loaded = false;
    let mut entry_executable = false;
    for segment in file.segments() {
        let address = segment.address();
        let memory_size = segment.size();
        if memory_size == 0 {
            continue;
        }
        let data = segment
            .data()
            .map_err(|error| ElfLoadError::Parse(error.to_string()))?;
        if data.len() as u64 > memory_size {
            return Err(ElfLoadError::InvalidSegmentSize {
                file_size: data.len(),
                memory_size,
            });
        }
        let start = usize::try_from(address).ok();
        let size = usize::try_from(memory_size).ok();
        let Some((start, size)) = start.zip(size) else {
            return Err(ElfLoadError::SegmentOutsideMemory {
                address,
                size: memory_size,
            });
        };
        let Some(end) = start.checked_add(size) else {
            return Err(ElfLoadError::SegmentOutsideMemory {
                address,
                size: memory_size,
            });
        };
        if end > memory.len() {
            return Err(ElfLoadError::SegmentOutsideMemory {
                address,
                size: memory_size,
            });
        }
        if address <= entry
            && entry - address < memory_size
            && matches!(segment.flags(), SegmentFlags::Elf { p_flags } if p_flags & 1 != 0)
        {
            entry_executable = true;
        }
        memory[start..start + data.len()].copy_from_slice(data);
        memory[start + data.len()..end].fill(0);
        loaded = true;
    }
    if !loaded {
        return Err(ElfLoadError::MissingLoadableSegment);
    }

    if usize::try_from(entry).map_or(true, |entry| entry >= memory.len()) {
        return Err(ElfLoadError::EntryOutsideMemory { entry });
    }
    if !entry_executable {
        return Err(ElfLoadError::EntryNotExecutable { entry });
    }
    Ok(entry)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_non_elf_input() {
        assert_eq!(
            load_elf_bytes(b"not an elf", &mut [0; 32]),
            Err(ElfLoadError::Parse("Could not read file magic".to_string()))
        );
    }
}
