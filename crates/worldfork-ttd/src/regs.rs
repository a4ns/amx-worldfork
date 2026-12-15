//! AArch64 EL1 architectural register file, GDB RSP hex codec, and `target.xml`.
//!
//! Matches standard `aarch64` GDB Remote Serial Protocol (`org.gnu.gdb.aarch64.core`):
//! - Registers `0..=30`: `x0..=x30` (`u64`, little-endian, 8 bytes / 16 hex digits each)
//! - Register `31`: active `sp` (`SP_EL1` when `PSTATE.SP == 1` (EL1h), else `SP_EL0`, 8 bytes)
//! - Register `32`: `pc` (`u64`, little-endian, 8 bytes)
//! - Register `33`: `cpsr` / `pstate` (`u32`, little-endian, 4 bytes / 8 hex digits)
//!
//! Total GDB `g` register packet payload = `33 * 8 + 4 = 268` bytes (`536` hex chars).

use core::fmt;
use kvm_m2::{
    KVM_REG_ARM_CORE, KVM_REG_ARM64, KVM_REG_SIZE_U64, arm64_sys_reg, is_amx_quiescent,
};

/// `PSR_MODE_EL1h | PSR_D_BIT | PSR_A_BIT | PSR_I_BIT | PSR_F_BIT` (`0x3c5`).
///
/// Bare-metal EL1h (active stack pointer = `SP_EL1`) with async interrupts and
/// EL1 debug exceptions masked (EL2/KVM `MDCR_EL2.TDE=1` still intercepts debug).
pub const PSTATE_EL1H_DAIF: u64 = 0x3c5;

/// `PSTATE.SP` bit (`bit 0`): `1` selects `SP_EL1` (EL1h), `0` selects `SP_EL0` (EL1t).
pub const PSTATE_SP_BIT: u64 = 1;

/// Number of general-purpose 64-bit registers (`x0..=x30`).
pub const NUM_GPRS: usize = 31;

/// GDB register index for active stack pointer (`sp`).
pub const GDB_REG_SP: u32 = 31;
/// GDB register index for program counter (`pc`).
pub const GDB_REG_PC: u32 = 32;
/// GDB register index for 32-bit `cpsr` / `pstate`.
pub const GDB_REG_CPSR: u32 = 33;
/// Total core registers exposed in GDB `g`/`G` packets (`x0..=x30`, `sp`, `pc`, `cpsr`).
pub const GDB_CORE_REG_COUNT: u32 = 34;

/// Exact byte length of an AArch64 GDB `g`/`G` core register payload (`268` bytes).
pub const GDB_G_PACKET_BYTES: usize = 33 * 8 + 4;
/// Exact ASCII hex character length of an AArch64 GDB `g`/`G` payload (`536` hex chars).
pub const GDB_G_PACKET_HEX_LEN: usize = GDB_G_PACKET_BYTES * 2;

/// Construct a 64-bit `KVM_REG_ARM_CORE` `ONE_REG` ID from a `u32` word offset inside
/// `struct kvm_regs`.
#[must_use]
pub const fn kvm_reg_arm64_core(u32_offset: u64) -> u64 {
    KVM_REG_ARM64 | KVM_REG_SIZE_U64 | KVM_REG_ARM_CORE | (u32_offset & 0xffff)
}

/// 64-bit `KVM_REG_ARM_CORE` ID for general-purpose register `X0..=X30`.
#[must_use]
pub const fn kvm_reg_arm64_core_x(reg: u64) -> u64 {
    assert!(reg <= 30, "ARM64 general-purpose register index must be 0..=30");
    kvm_reg_arm64_core(reg * 2)
}

/// `KVM_REG_ARM_CORE` ID for `regs.sp` (`SP_EL0`, `u32` offset `62`).
pub const KVM_REG_ARM64_CORE_SP_EL0: u64 = kvm_reg_arm64_core(62);
/// `KVM_REG_ARM_CORE` ID for `regs.pc` (`PC`, `u32` offset `64`).
pub const KVM_REG_ARM64_CORE_PC: u64 = kvm_reg_arm64_core(64);
/// `KVM_REG_ARM_CORE` ID for `regs.pstate` (`PSTATE`, `u32` offset `66`).
pub const KVM_REG_ARM64_CORE_PSTATE: u64 = kvm_reg_arm64_core(66);
/// `KVM_REG_ARM_CORE` ID for `sp_el1` (`SP_EL1`, `u32` offset `68`).
pub const KVM_REG_ARM64_CORE_SP_EL1: u64 = kvm_reg_arm64_core(68);
/// `KVM_REG_ARM_CORE` ID for `elr_el1` (`ELR_EL1`, `u32` offset `70`).
pub const KVM_REG_ARM64_CORE_ELR_EL1: u64 = kvm_reg_arm64_core(70);
/// `KVM_REG_ARM_CORE` ID for `spsr[KVM_SPSR_EL1]` (`SPSR_EL1`, `u32` offset `72`).
pub const KVM_REG_ARM64_CORE_SPSR_EL1: u64 = kvm_reg_arm64_core(72);

/// `ID_AA64DFR0_EL1` KVM `ONE_REG` ID (`op0=3, op1=0, crn=0, crm=5, op2=0`).
pub const KVM_REG_ARM64_ID_AA64DFR0_EL1: u64 = arm64_sys_reg(3, 0, 0, 5, 0);

const _: () = {
    assert!(GDB_G_PACKET_BYTES == 268);
    assert!(GDB_G_PACKET_HEX_LEN == 536);
    assert!(KVM_REG_ARM64_CORE_SP_EL0 == 0x6030_0000_0010_003e);
    assert!(KVM_REG_ARM64_CORE_PC == 0x6030_0000_0010_0040);
    assert!(KVM_REG_ARM64_CORE_PSTATE == 0x6030_0000_0010_0042);
    assert!(KVM_REG_ARM64_CORE_SP_EL1 == 0x6030_0000_0010_0044);
    assert!(KVM_REG_ARM64_CORE_ELR_EL1 == 0x6030_0000_0010_0046);
    assert!(KVM_REG_ARM64_CORE_SPSR_EL1 == 0x6030_0000_0010_0048);
    assert!(KVM_REG_ARM64_ID_AA64DFR0_EL1 == 0x6030_0000_0013_c028);
};

/// Canonical GDB `target.xml` describing the cooperative EL1 AArch64 register file.
pub const AARCH64_TARGET_XML: &str = concat!(
    "<?xml version=\"1.0\"?>\n",
    "<!DOCTYPE target SYSTEM \"gdb-target.dtd\">\n",
    "<target version=\"1.0\">\n",
    "  <architecture>aarch64</architecture>\n",
    "  <feature name=\"org.gnu.gdb.aarch64.core\">\n",
    "    <reg name=\"x0\" bitsize=\"64\" regnum=\"0\"/>\n",
    "    <reg name=\"x1\" bitsize=\"64\"/>\n",
    "    <reg name=\"x2\" bitsize=\"64\"/>\n",
    "    <reg name=\"x3\" bitsize=\"64\"/>\n",
    "    <reg name=\"x4\" bitsize=\"64\"/>\n",
    "    <reg name=\"x5\" bitsize=\"64\"/>\n",
    "    <reg name=\"x6\" bitsize=\"64\"/>\n",
    "    <reg name=\"x7\" bitsize=\"64\"/>\n",
    "    <reg name=\"x8\" bitsize=\"64\"/>\n",
    "    <reg name=\"x9\" bitsize=\"64\"/>\n",
    "    <reg name=\"x10\" bitsize=\"64\"/>\n",
    "    <reg name=\"x11\" bitsize=\"64\"/>\n",
    "    <reg name=\"x12\" bitsize=\"64\"/>\n",
    "    <reg name=\"x13\" bitsize=\"64\"/>\n",
    "    <reg name=\"x14\" bitsize=\"64\"/>\n",
    "    <reg name=\"x15\" bitsize=\"64\"/>\n",
    "    <reg name=\"x16\" bitsize=\"64\"/>\n",
    "    <reg name=\"x17\" bitsize=\"64\"/>\n",
    "    <reg name=\"x18\" bitsize=\"64\"/>\n",
    "    <reg name=\"x19\" bitsize=\"64\"/>\n",
    "    <reg name=\"x20\" bitsize=\"64\"/>\n",
    "    <reg name=\"x21\" bitsize=\"64\"/>\n",
    "    <reg name=\"x22\" bitsize=\"64\"/>\n",
    "    <reg name=\"x23\" bitsize=\"64\"/>\n",
    "    <reg name=\"x24\" bitsize=\"64\"/>\n",
    "    <reg name=\"x25\" bitsize=\"64\"/>\n",
    "    <reg name=\"x26\" bitsize=\"64\"/>\n",
    "    <reg name=\"x27\" bitsize=\"64\"/>\n",
    "    <reg name=\"x28\" bitsize=\"64\"/>\n",
    "    <reg name=\"x29\" bitsize=\"64\"/>\n",
    "    <reg name=\"x30\" bitsize=\"64\"/>\n",
    "    <reg name=\"sp\" bitsize=\"64\" type=\"data_ptr\"/>\n",
    "    <reg name=\"pc\" bitsize=\"64\" type=\"code_ptr\"/>\n",
    "    <reg name=\"cpsr\" bitsize=\"32\"/>\n",
    "  </feature>\n",
    "</target>\n",
);

/// Errors decoding or writing AArch64 GDB register payloads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegError {
    InvalidPayloadLength { expected: usize, actual: usize },
    UnknownRegister { regno: u32 },
    InvalidRegisterWidth { regno: u32, expected: usize, actual: usize },
}

impl fmt::Display for RegError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidPayloadLength { expected, actual } => {
                write!(f, "invalid GDB register payload length: expected {expected} B, got {actual} B")
            }
            Self::UnknownRegister { regno } => write!(f, "unknown AArch64 GDB register index {regno}"),
            Self::InvalidRegisterWidth {
                regno,
                expected,
                actual,
            } => write!(
                f,
                "invalid width for register {regno}: expected {expected} B, got {actual} B"
            ),
        }
    }
}

impl std::error::Error for RegError {}

/// Complete AArch64 EL1 architectural register snapshot for CoW checkpoint & rewind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Arm64Regs {
    /// General-purpose registers `X0..=X30`.
    pub x: [u64; NUM_GPRS],
    /// `SP_EL0` stack pointer.
    pub sp_el0: u64,
    /// `SP_EL1` stack pointer (active in EL1h).
    pub sp_el1: u64,
    /// Current instruction pointer (`PC`).
    pub pc: u64,
    /// Architectural `PSTATE` / `CPSR`.
    pub pstate: u64,
    /// Exception Link Register `ELR_EL1`.
    pub elr_el1: u64,
    /// Saved Program Status Register `SPSR_EL1`.
    pub spsr_el1: u64,
    /// Apple M2 `SYS_IMP_APL_AMX_STATE_T` value (bit 0 MUST be 0 at checkpoints).
    pub amx_state_t: u64,
    /// Deterministic virtual timer counter snapshot (`CNTVCT_EL0`).
    pub cntvct_el0: u64,
}

impl Default for Arm64Regs {
    fn default() -> Self {
        Self {
            x: [0; NUM_GPRS],
            sp_el0: 0,
            sp_el1: 0,
            pc: 0,
            pstate: PSTATE_EL1H_DAIF,
            elr_el1: 0,
            spsr_el1: 0,
            amx_state_t: 0,
            cntvct_el0: 0,
        }
    }
}

impl Arm64Regs {
    /// Construct initial bare-metal EL1h register state at `(entry_pc, stack_top)`.
    #[must_use]
    pub const fn new_el1h(entry_pc: u64, stack_top: u64) -> Self {
        Self {
            x: [0; NUM_GPRS],
            sp_el0: stack_top,
            sp_el1: stack_top,
            pc: entry_pc,
            pstate: PSTATE_EL1H_DAIF,
            elr_el1: 0,
            spsr_el1: 0,
            amx_state_t: 0,
            cntvct_el0: 0,
        }
    }

    /// Returns `true` iff Apple AMX state is quiescent (`SYS_IMP_APL_AMX_STATE_T & 1 == 0`),
    /// satisfying the mandatory cooperative checkpoint barrier on stock `linux-aurora 7.3`.
    #[inline]
    #[must_use]
    pub const fn is_amx_quiescent(&self) -> bool {
        is_amx_quiescent(self.amx_state_t)
    }

    /// Returns the currently selected stack pointer (`SP_EL1` for EL1h, `SP_EL0` for EL1t).
    #[inline]
    #[must_use]
    pub const fn active_sp(&self) -> u64 {
        if (self.pstate & PSTATE_SP_BIT) != 0 {
            self.sp_el1
        } else {
            self.sp_el0
        }
    }

    /// Updates the currently selected stack pointer (`SP_EL1` for EL1h, `SP_EL0` for EL1t).
    #[inline]
    pub const fn set_active_sp(&mut self, value: u64) {
        if (self.pstate & PSTATE_SP_BIT) != 0 {
            self.sp_el1 = value;
        } else {
            self.sp_el0 = value;
        }
    }

    /// Serialize core registers into the exact 268-byte little-endian GDB `g` buffer.
    #[must_use]
    pub fn to_gdb_g_bytes(&self) -> [u8; GDB_G_PACKET_BYTES] {
        let mut out = [0u8; GDB_G_PACKET_BYTES];
        for (idx, &val) in self.x.iter().enumerate() {
            let off = idx * 8;
            out[off..off + 8].copy_from_slice(&val.to_le_bytes());
        }
        out[31 * 8..32 * 8].copy_from_slice(&self.active_sp().to_le_bytes());
        out[32 * 8..33 * 8].copy_from_slice(&self.pc.to_le_bytes());
        let cpsr = (self.pstate & 0xffff_ffff) as u32;
        out[33 * 8..33 * 8 + 4].copy_from_slice(&cpsr.to_le_bytes());
        out
    }

    /// Deserialize the 268-byte little-endian GDB `G` buffer into this register state.
    pub fn apply_gdb_g_bytes(&mut self, bytes: &[u8]) -> Result<(), RegError> {
        if bytes.len() != GDB_G_PACKET_BYTES {
            return Err(RegError::InvalidPayloadLength {
                expected: GDB_G_PACKET_BYTES,
                actual: bytes.len(),
            });
        }
        for (idx, slot) in self.x.iter_mut().enumerate() {
            let off = idx * 8;
            let mut buf = [0u8; 8];
            buf.copy_from_slice(&bytes[off..off + 8]);
            *slot = u64::from_le_bytes(buf);
        }
        let mut cpsr_buf = [0u8; 4];
        cpsr_buf.copy_from_slice(&bytes[33 * 8..33 * 8 + 4]);
        let cpsr = u64::from(u32::from_le_bytes(cpsr_buf));
        self.pstate = (self.pstate & !0xffff_ffff) | cpsr;

        let mut sp_buf = [0u8; 8];
        sp_buf.copy_from_slice(&bytes[31 * 8..32 * 8]);
        self.set_active_sp(u64::from_le_bytes(sp_buf));

        let mut pc_buf = [0u8; 8];
        pc_buf.copy_from_slice(&bytes[32 * 8..33 * 8]);
        self.pc = u64::from_le_bytes(pc_buf);
        Ok(())
    }

    /// Read one GDB register (`p<n>`) as little-endian bytes (`8 B` for `0..=32`, `4 B` for `33`).
    #[must_use]
    pub fn read_gdb_reg(&self, regno: u32) -> Option<Vec<u8>> {
        match regno {
            0..=30 => Some(self.x[regno as usize].to_le_bytes().to_vec()),
            GDB_REG_SP => Some(self.active_sp().to_le_bytes().to_vec()),
            GDB_REG_PC => Some(self.pc.to_le_bytes().to_vec()),
            GDB_REG_CPSR => Some(((self.pstate & 0xffff_ffff) as u32).to_le_bytes().to_vec()),
            _ => None,
        }
    }

    /// Write one GDB register (`P<n>=<val>`) from little-endian bytes.
    pub fn write_gdb_reg(&mut self, regno: u32, le_bytes: &[u8]) -> Result<(), RegError> {
        match regno {
            0..=30 => {
                let arr: [u8; 8] = le_bytes.try_into().map_err(|_| RegError::InvalidRegisterWidth {
                    regno,
                    expected: 8,
                    actual: le_bytes.len(),
                })?;
                self.x[regno as usize] = u64::from_le_bytes(arr);
                Ok(())
            }
            GDB_REG_SP => {
                let arr: [u8; 8] = le_bytes.try_into().map_err(|_| RegError::InvalidRegisterWidth {
                    regno,
                    expected: 8,
                    actual: le_bytes.len(),
                })?;
                self.set_active_sp(u64::from_le_bytes(arr));
                Ok(())
            }
            GDB_REG_PC => {
                let arr: [u8; 8] = le_bytes.try_into().map_err(|_| RegError::InvalidRegisterWidth {
                    regno,
                    expected: 8,
                    actual: le_bytes.len(),
                })?;
                self.pc = u64::from_le_bytes(arr);
                Ok(())
            }
            GDB_REG_CPSR => {
                let arr: [u8; 4] = le_bytes.try_into().map_err(|_| RegError::InvalidRegisterWidth {
                    regno,
                    expected: 4,
                    actual: le_bytes.len(),
                })?;
                let cpsr = u64::from(u32::from_le_bytes(arr));
                self.pstate = (self.pstate & !0xffff_ffff) | cpsr;
                Ok(())
            }
            _ => Err(RegError::UnknownRegister { regno }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gdb_g_packet_round_trip_and_el1h_sp_selection() {
        let mut regs = Arm64Regs::new_el1h(0x4000_0000, 0x4000_8000);
        for (i, slot) in regs.x.iter_mut().enumerate() {
            *slot = 0x1111_0000_0000_0000 + (i as u64);
        }
        regs.sp_el0 = 0x4000_7000;
        regs.sp_el1 = 0x4000_8000;
        regs.pc = 0x4000_0024;
        regs.pstate = PSTATE_EL1H_DAIF;

        let raw = regs.to_gdb_g_bytes();
        assert_eq!(raw.len(), GDB_G_PACKET_BYTES);

        let mut decoded = Arm64Regs::default();
        decoded.apply_gdb_g_bytes(&raw).expect("decode g packet");
        assert_eq!(decoded.x, regs.x);
        assert_eq!(decoded.sp_el1, 0x4000_8000);
        assert_eq!(decoded.pc, 0x4000_0024);
        assert_eq!(decoded.pstate, PSTATE_EL1H_DAIF);

        // Single register read/write for x5, sp, pc, cpsr.
        assert_eq!(
            decoded.read_gdb_reg(5).expect("x5"),
            0x1111_0000_0000_0005u64.to_le_bytes()
        );
        assert_eq!(
            decoded.read_gdb_reg(GDB_REG_CPSR).expect("cpsr"),
            (PSTATE_EL1H_DAIF as u32).to_le_bytes()
        );
        decoded
            .write_gdb_reg(GDB_REG_PC, &0x4000_0040u64.to_le_bytes())
            .expect("write pc");
        assert_eq!(decoded.pc, 0x4000_0040);

        // Reject invalid lengths and unknown indices.
        assert!(matches!(
            decoded.apply_gdb_g_bytes(&raw[..16]),
            Err(RegError::InvalidPayloadLength { .. })
        ));
        assert!(decoded.read_gdb_reg(99).is_none());
        assert_eq!(
            decoded.write_gdb_reg(99, &[0; 8]),
            Err(RegError::UnknownRegister { regno: 99 })
        );
        assert!(matches!(
            decoded.write_gdb_reg(GDB_REG_CPSR, &[0; 8]),
            Err(RegError::InvalidRegisterWidth { .. })
        ));
    }

    #[test]
    fn amx_quiescence_check_tracks_bit0() {
        let mut regs = Arm64Regs::default();
        assert!(regs.is_amx_quiescent());
        regs.amx_state_t = 1;
        assert!(!regs.is_amx_quiescent());
        regs.amx_state_t = 0x10;
        assert!(regs.is_amx_quiescent());
    }
}
