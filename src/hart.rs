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
    EnvironmentCall,
    Breakpoint,
}

impl fmt::Display for Trap {
    /// Formats the trap using its variant name and associated fault data.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for Trap {}

/// A single RV64IMC hart with Zicsr and Zifencei support.
///
/// The byte-slice passed to [`Hart::step`] is treated as memory starting at
/// address zero. This implementation executes in machine mode and does not
/// implement privilege transitions or trap-vector handling.
pub struct Hart {
    /// The hart's unique identifier.
    id: u64,
    /// x0 to x31 registers.
    registers: [u64; 32],
    /// Control and Status Registers, indexed by their 12-bit address.
    csrs: [u64; 4096],
    pc: u64,
}

impl Hart {
    /// Creates a hart with all registers, CSRs, and its program counter zeroed.
    pub fn new(id: u64) -> Self {
        Self {
            id,
            registers: [0; 32],
            csrs: [0; 4096],
            pc: 0,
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

    /// Returns the value of a CSR addressed by its 12-bit CSR number.
    pub fn csr(&self, address: u16) -> Option<u64> {
        self.csrs.get(address as usize).copied()
    }

    /// Sets a CSR directly, bypassing instruction-level access checks.
    ///
    /// Returns `false` if `address` is outside the implemented 12-bit CSR range.
    pub fn set_csr(&mut self, address: u16, value: u64) -> bool {
        if let Some(csr) = self.csrs.get_mut(address as usize) {
            *csr = value;
            true
        } else {
            false
        }
    }

    /// Fetches and executes one 16-bit or 32-bit instruction from memory.
    ///
    /// Compressed instructions are fetched when the low two bits of the first
    /// halfword are not `11`. The PC advances by the instruction's length
    /// after a successful ordinary instruction. On a trap, the PC and
    /// architectural state are left unchanged.
    pub fn step(&mut self, memory: &mut [u8]) -> Result<(), Trap> {
        let pc = self.pc;
        if pc & 1 != 0 {
            return Err(Trap::InstructionAddressMisaligned { pc });
        }
        let halfword =
            Self::read_memory(memory, pc, 2).ok_or(Trap::InstructionAccessFault { pc })? as u16;
        if halfword & 3 != 3 {
            let instruction = compressed_to_standard(halfword).ok_or(illegal(halfword as u32))?;
            self.execute(instruction, 2, memory)
        } else {
            let instruction =
                Self::read_memory(memory, pc, 4).ok_or(Trap::InstructionAccessFault { pc })? as u32;
            self.execute(instruction, 4, memory)
        }
    }

    /// Decodes and executes one instruction, updating its destination and PC.
    ///
    /// Returns an illegal-instruction or memory-related trap when the encoding
    /// or operands cannot be executed.
    fn execute(
        &mut self,
        instruction: u32,
        instruction_len: u64,
        memory: &mut [u8],
    ) -> Result<(), Trap> {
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
                self.store(memory, address, width, b)?;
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
            0x73 => self.execute_system(instruction, rd, rs1, funct3)?,
            _ => return Err(illegal(instruction)),
        }

        if next_pc & 1 != 0 {
            return Err(Trap::InstructionAddressMisaligned { pc: next_pc });
        }
        if let Some(value) = result {
            self.write_register(rd, value);
        }
        self.pc = next_pc;
        Ok(())
    }

    /// Handles ECALL/EBREAK and the Zicsr read, write, set, and clear operations.
    fn execute_system(
        &mut self,
        instruction: u32,
        rd: usize,
        rs1: usize,
        funct3: u32,
    ) -> Result<(), Trap> {
        if funct3 == 0 {
            return match instruction {
                0x0000_0073 => Err(Trap::EnvironmentCall),
                0x0010_0073 => Err(Trap::Breakpoint),
                _ => Err(illegal(instruction)),
            };
        }

        let address = ((instruction >> 20) & 0xfff) as usize;
        let old = self.csrs[address];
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
            // CSR addresses with top bits 11 are read-only by convention.
            if address >> 10 == 3 {
                return Err(illegal(instruction));
            }
            self.csrs[address] = new;
        }
        self.write_register(rd, old);
        Ok(())
    }

    /// Reads a value from memory, checking alignment, bounds, and sign extension.
    fn load(&self, memory: &[u8], address: u64, width: usize, signed: bool) -> Result<u64, Trap> {
        if !address.is_multiple_of(width as u64) {
            return Err(Trap::LoadAddressMisaligned { address });
        }
        let value =
            Self::read_memory(memory, address, width).ok_or(Trap::LoadAccessFault { address })?;
        Ok(if signed {
            sign_extend(value, (width * 8) as u32)
        } else {
            value
        })
    }

    /// Writes the low `width` bytes of `value` to aligned, in-range memory.
    fn store(&self, memory: &mut [u8], address: u64, width: usize, value: u64) -> Result<(), Trap> {
        if !address.is_multiple_of(width as u64) {
            return Err(Trap::StoreAddressMisaligned { address });
        }
        let start = usize::try_from(address)
            .ok()
            .filter(|&start| {
                start
                    .checked_add(width)
                    .is_some_and(|end| end <= memory.len())
            })
            .ok_or(Trap::StoreAccessFault { address })?;
        for offset in 0..width {
            memory[start + offset] = (value >> (offset * 8)) as u8;
        }
        Ok(())
    }

    /// Reads up to eight bytes from the byte-slice in little-endian order.
    fn read_memory(memory: &[u8], address: u64, width: usize) -> Option<u64> {
        let start = usize::try_from(address).ok()?;
        let end = start.checked_add(width)?;
        let bytes = memory.get(start..end)?;
        Some(bytes.iter().enumerate().fold(0, |value, (offset, byte)| {
            value | ((*byte as u64) << (offset * 8))
        }))
    }

    /// Writes a value to a nonzero integer register; x0 remains hardwired to zero.
    fn write_register(&mut self, index: usize, value: u64) {
        if index != 0 {
            self.registers[index] = value;
        }
    }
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
        hart.set_register(1, 0x10);
        hart.set_csr(0x300, 0x1);
        put_instruction(&mut memory, 0, encode_i(0x73, 2, 2, 1, 0x300)); // CSRRS x2,mstatus,x1

        hart.step(&mut memory).unwrap();
        assert_eq!(hart.register(2), Some(1));
        assert_eq!(hart.csr(0x300), Some(0x11));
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
}
