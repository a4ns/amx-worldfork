//! ARMv8-A Hardware Breakpoint/Watchpoint (`DBGBCR`/`DBGWCR`) Encoder & KVM Debug Exit Decoder.
//!
//! Verified on live Apple Silicon M2 (`T8112` / `linux-aurora 7.3`):
//! - `ID_AA64DFR0_EL1 = 0x0000_0000_1030_5009` (`DebugVer = 9`, **`BRPs = 6`**, **`WRPs = 4`**).
//! - `KVM_CAP_SET_GUEST_DEBUG = 1` (`KVM_GUESTDBG_ENABLE | KVM_GUESTDBG_SINGLESTEP |
//!   KVM_GUESTDBG_USE_SW_BP | KVM_GUESTDBG_USE_HW`).
//! - Hardware watchpoint traps are **precise before-execution** exits (`EC = 0x34` / `0x35`,
//!   `WnR = (hsr >> 6) & 1`, faulting guest address in `kvm_debug_exit_arch::far`, `PC` at the
//!   offending load/store instruction).

use core::fmt;
use kvm_m2::{
    KVM_ARM_MAX_DBG_REGS, KVM_GUESTDBG_ENABLE, KVM_GUESTDBG_SINGLESTEP, KVM_GUESTDBG_USE_HW,
    KVM_GUESTDBG_USE_SW_BP, KvmDebugExitArch, KvmGuestDebug,
};

/// Verified Apple M2 (`T8112`) hardware breakpoint slot count (`ID_AA64DFR0_EL1.BRPs + 1`).
pub const M2_HW_BRP_COUNT: usize = 6;

/// Verified Apple M2 (`T8112`) hardware watchpoint slot count (`ID_AA64DFR0_EL1.WRPs + 1`).
pub const M2_HW_WRP_COUNT: usize = 4;

/// Canonical AArch64 software breakpoint instruction (`BRK #0` = `0xD420_0000`).
pub const AARCH64_BRK0_INSN: u32 = 0xD420_0000;

/// Little-endian 4-byte encoding of [`AARCH64_BRK0_INSN`].
pub const AARCH64_BRK0_BYTES: [u8; 4] = AARCH64_BRK0_INSN.to_le_bytes();

// ============================================================================
// ARMv8-A `DBGBCR<n>_EL1` & `DBGWCR<n>_EL1` bitfield constants
// ============================================================================

/// Breakpoint/Watchpoint Enable bit (`bit 0`).
pub const DBG_CTRL_ENABLE: u64 = 1;
/// `PMC` / `PAC` bits `[2:1]`: match both EL1 and EL0 (`0b11`).
pub const DBG_CTRL_EL1_EL0: u64 = 0b11 << 1;
/// `DBGBCR` Byte Address Select (`bits [8:5]`): all 4 bytes of a 32-bit AArch64 instruction.
pub const DBGBCR_BAS_ALL4: u64 = 0b1111 << 5;
/// `DBGWCR` Load/Store Control (`bits [4:3]`): Load (read watchpoint `Z3`).
pub const DBGWCR_LSC_LOAD: u64 = 0b01 << 3;
/// `DBGWCR` Load/Store Control (`bits [4:3]`): Store (write watchpoint `Z2`).
pub const DBGWCR_LSC_STORE: u64 = 0b10 << 3;
/// `DBGWCR` Load/Store Control (`bits [4:3]`): Load or Store (access watchpoint `Z4`).
pub const DBGWCR_LSC_BOTH: u64 = 0b11 << 3;
/// `DBGWCR` Byte Address Select shift (`bits [12:5]`).
pub const DBGWCR_BAS_SHIFT: u32 = 5;
/// `DBGWCR` Address Mask shift (`bits [28:24]`, 5-bit field `0..=31`).
pub const DBGWCR_MASK_SHIFT: u32 = 24;

// ============================================================================
// ARMv8-A `ESR_EL2` (`kvm_debug_exit_arch::hsr`) Exception Classes
// ============================================================================

/// `EC` shift in 32-bit `ESR_EL2` / `hsr`.
pub const ESR_EC_SHIFT: u32 = 26;
/// `EC` 6-bit mask.
pub const ESR_EC_MASK: u32 = 0x3f;
/// Hardware breakpoint from lower EL (EL1 guest -> EL2 KVM).
pub const ESR_EC_BREAKPT_LOWER: u32 = 0x30;
/// Hardware breakpoint from current EL.
pub const ESR_EC_BREAKPT_CURR: u32 = 0x31;
/// Software single-step from lower EL (EL1 guest -> EL2 KVM).
pub const ESR_EC_SOFTSTP_LOWER: u32 = 0x32;
/// Software single-step from current EL.
pub const ESR_EC_SOFTSTP_CURR: u32 = 0x33;
/// Hardware watchpoint from lower EL (EL1 guest -> EL2 KVM).
pub const ESR_EC_WATCHPT_LOWER: u32 = 0x34;
/// Hardware watchpoint from current EL.
pub const ESR_EC_WATCHPT_CURR: u32 = 0x35;
/// `BRK #imm16` AArch64 software breakpoint trap.
pub const ESR_EC_BRK64: u32 = 0x3c;

/// Watchpoint `ISS.WnR` (`bit 6`): `1` for write/store, `0` for read/load.
pub const ESR_ISS_WNR_BIT: u32 = 1 << 6;
/// Watchpoint `ISS.CM` (`bit 8`): `1` for cache maintenance instruction.
pub const ESR_ISS_CM_BIT: u32 = 1 << 8;

/// Hardware debug capability summary decoded from `ID_AA64DFR0_EL1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HwDebugCaps {
    /// ARMv8 Debug architecture version (`ID_AA64DFR0_EL1[3:0]`; `9` on M2).
    pub debug_ver: u8,
    /// Number of hardware breakpoint register pairs (`1..=16`; `6` on M2).
    pub brps: usize,
    /// Number of hardware watchpoint register pairs (`1..=16`; `4` on M2).
    pub wrps: usize,
}

impl HwDebugCaps {
    /// Apple Silicon M2 (`T8112`) verified defaults (`DebugVer=9, BRPs=6, WRPs=4`).
    #[must_use]
    pub const fn apple_m2_default() -> Self {
        Self {
            debug_ver: 9,
            brps: M2_HW_BRP_COUNT,
            wrps: M2_HW_WRP_COUNT,
        }
    }

    /// Decode `BRPs`, `WRPs`, and `DebugVer` directly from ARM64 `ID_AA64DFR0_EL1`.
    #[must_use]
    pub const fn from_id_aa64dfr0(dfr0: u64) -> Self {
        let debug_ver = (dfr0 & 0xf) as u8;
        let brps = (((dfr0 >> 12) & 0xf) as usize) + 1;
        let wrps = (((dfr0 >> 20) & 0xf) as usize) + 1;
        let brps = if brps > KVM_ARM_MAX_DBG_REGS {
            KVM_ARM_MAX_DBG_REGS
        } else {
            brps
        };
        let wrps = if wrps > KVM_ARM_MAX_DBG_REGS {
            KVM_ARM_MAX_DBG_REGS
        } else {
            wrps
        };
        Self {
            debug_ver,
            brps,
            wrps,
        }
    }
}

impl Default for HwDebugCaps {
    fn default() -> Self {
        Self::apple_m2_default()
    }
}

/// GDB RSP breakpoint / watchpoint type (`Z0`..`Z4` / `z0`..`z4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum BreakpointKind {
    /// `Z0` / `z0`: Software breakpoint (`BRK #0`).
    Software,
    /// `Z1` / `z1`: Hardware execution breakpoint (`DBGBCR`/`DBGBVR`).
    Hardware,
    /// `Z2` / `z2`: Hardware write watchpoint (`DBGWCR` `LSC = 0b10`).
    WriteWatch,
    /// `Z3` / `z3`: Hardware read watchpoint (`DBGWCR` `LSC = 0b01`).
    ReadWatch,
    /// `Z4` / `z4`: Hardware access (read/write) watchpoint (`DBGWCR` `LSC = 0b11`).
    AccessWatch,
}

impl BreakpointKind {
    /// Parse GDB RSP `Z<type>` / `z<type>` numeric discriminator (`0..=4`).
    #[must_use]
    pub const fn from_rsp_type(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::Software),
            1 => Some(Self::Hardware),
            2 => Some(Self::WriteWatch),
            3 => Some(Self::ReadWatch),
            4 => Some(Self::AccessWatch),
            _ => None,
        }
    }

    /// Convert back to GDB RSP numeric discriminator (`0..=4`).
    #[must_use]
    pub const fn to_rsp_type(self) -> u8 {
        match self {
            Self::Software => 0,
            Self::Hardware => 1,
            Self::WriteWatch => 2,
            Self::ReadWatch => 3,
            Self::AccessWatch => 4,
        }
    }

    /// Returns `true` if this is any watchpoint variant (`Z2`, `Z3`, or `Z4`).
    #[must_use]
    pub const fn is_watchpoint(self) -> bool {
        matches!(self, Self::WriteWatch | Self::ReadWatch | Self::AccessWatch)
    }
}

/// Hardware watchpoint access direction (`Z2`, `Z3`, `Z4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum WatchKind {
    /// Trigger on memory store (`Z2`).
    Write,
    /// Trigger on memory load (`Z3`).
    Read,
    /// Trigger on memory load or store (`Z4`).
    Access,
}

impl WatchKind {
    /// Returns `true` if an access of direction `is_write` matches this watchpoint kind.
    #[inline]
    #[must_use]
    pub const fn matches_access(self, is_write: bool) -> bool {
        match self {
            Self::Write => is_write,
            Self::Read => !is_write,
            Self::Access => true,
        }
    }

    /// Encode `DBGWCR<n>_EL1.LSC` bits `[4:3]`.
    #[inline]
    #[must_use]
    pub const fn dbgwcr_lsc(self) -> u64 {
        match self {
            Self::Read => DBGWCR_LSC_LOAD,
            Self::Write => DBGWCR_LSC_STORE,
            Self::Access => DBGWCR_LSC_BOTH,
        }
    }

    /// GDB RSP stop-reply key (`"watch"`, `"rwatch"`, or `"awatch"`).
    #[inline]
    #[must_use]
    pub const fn gdb_stop_key(self) -> &'static str {
        match self {
            Self::Write => "watch",
            Self::Read => "rwatch",
            Self::Access => "awatch",
        }
    }
}

/// Logical hardware watchpoint descriptor with exact `[addr, addr + len)` byte bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct WatchpointSpec {
    pub addr: u64,
    pub len: u64,
    pub kind: WatchKind,
}

impl WatchpointSpec {
    /// Returns `true` iff memory access `[access_addr, access_addr + access_len)`
    /// overlaps this watchpoint and matches `is_write`.
    #[inline]
    #[must_use]
    pub const fn matches_range(&self, access_addr: u64, access_len: u64, is_write: bool) -> bool {
        if !self.kind.matches_access(is_write) || self.len == 0 || access_len == 0 {
            return false;
        }
        let wp_end = self.addr.saturating_add(self.len);
        let acc_end = access_addr.saturating_add(access_len);
        self.addr < acc_end && access_addr < wp_end
    }

    /// Returns `true` iff a single faulting address `far` lies within `[addr, addr + len)`
    /// and matches `is_write`.
    #[inline]
    #[must_use]
    pub const fn matches_fault(&self, far: u64, is_write: bool) -> bool {
        self.matches_range(far, 1, is_write)
    }
}

/// Encoded ARMv8-A hardware breakpoint register pair (`DBGBCR`, `DBGBVR`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncodedHwBreakpoint {
    pub bcr: u64,
    pub bvr: u64,
}

/// Encoded ARMv8-A hardware watchpoint register pair (`DBGWCR`, `DBGWVR`) plus
/// the actual covered hardware span `[hw_base, hw_base + hw_span)` (which may be
/// wider than the logical `[addr, addr + len)` when `MASK > 0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncodedHwWatchpoint {
    pub wcr: u64,
    pub wvr: u64,
    pub hw_base: u64,
    pub hw_span: u64,
}

/// Errors encoding hardware breakpoints or watchpoints into ARMv8-A debug registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HwDebugError {
    UnalignedInstructionAddr { addr: u64 },
    ZeroWatchpointLength,
    WatchpointRangeOverflow { addr: u64, len: u64 },
    WatchpointSpanTooLarge { addr: u64, len: u64 },
    BreakpointSlotsExhausted { limit: usize },
    WatchpointSlotsExhausted { limit: usize },
}

impl fmt::Display for HwDebugError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::UnalignedInstructionAddr { addr } => {
                write!(f, "AArch64 instruction breakpoint 0x{addr:x} is not 4-byte aligned")
            }
            Self::ZeroWatchpointLength => write!(f, "hardware watchpoint length must be non-zero"),
            Self::WatchpointRangeOverflow { addr, len } => {
                write!(f, "watchpoint range 0x{addr:x} + 0x{len:x} overflows u64")
            }
            Self::WatchpointSpanTooLarge { addr, len } => {
                write!(
                    f,
                    "watchpoint range [0x{addr:x}..+0x{len:x}] exceeds ARMv8 2 GiB DBGWCR MASK limit"
                )
            }
            Self::BreakpointSlotsExhausted { limit } => {
                write!(f, "all {limit} ARM64 hardware breakpoint (BRP) slots are in use")
            }
            Self::WatchpointSlotsExhausted { limit } => {
                write!(f, "all {limit} ARM64 hardware watchpoint (WRP) slots are in use")
            }
        }
    }
}

impl std::error::Error for HwDebugError {}

/// Encode a 4-byte-aligned AArch64 EL1/EL0 instruction address into `(DBGBCR, DBGBVR)`.
pub fn encode_hw_breakpoint(addr: u64) -> Result<EncodedHwBreakpoint, HwDebugError> {
    if (addr & 0x3) != 0 {
        return Err(HwDebugError::UnalignedInstructionAddr { addr });
    }
    let bcr = DBG_CTRL_ENABLE | DBG_CTRL_EL1_EL0 | DBGBCR_BAS_ALL4;
    Ok(EncodedHwBreakpoint { bcr, bvr: addr })
}

/// Encode `[spec.addr, spec.addr + spec.len)` into an ARMv8-A `(DBGWCR, DBGWVR)` pair.
///
/// - When `[addr, addr + len)` fits inside a single 8-byte-aligned doubleword, uses exact
///   byte-level `BAS` (`bits [12:5]`) with `MASK = 0`.
/// - When the range exceeds 8 bytes or straddles an 8-byte boundary, computes the smallest
///   naturally aligned power-of-two `MASK` (`3..=31`, up to `2 GiB`) with `BAS = 0xff`.
///   False-positive accesses inside the widened power-of-two window are filtered out by
///   [`WatchpointSpec::matches_fault`].
pub fn encode_hw_watchpoint(spec: WatchpointSpec) -> Result<EncodedHwWatchpoint, HwDebugError> {
    if spec.len == 0 {
        return Err(HwDebugError::ZeroWatchpointLength);
    }
    let end = spec
        .addr
        .checked_add(spec.len)
        .ok_or(HwDebugError::WatchpointRangeOverflow {
            addr: spec.addr,
            len: spec.len,
        })?;
    let last = end - 1;

    let offset_in_dw = spec.addr & 7;
    if spec.len <= 8 && (offset_in_dw + spec.len) <= 8 {
        let aligned_base = spec.addr & !7;
        let bas_mask = if spec.len == 8 {
            0xffu64
        } else {
            ((1u64 << spec.len) - 1) << offset_in_dw
        };
        let wcr = DBG_CTRL_ENABLE
            | DBG_CTRL_EL1_EL0
            | spec.kind.dbgwcr_lsc()
            | (bas_mask << DBGWCR_BAS_SHIFT);
        return Ok(EncodedHwWatchpoint {
            wcr,
            wvr: aligned_base,
            hw_base: aligned_base,
            hw_span: 8,
        });
    }

    // Power-of-two MASK path: find smallest shift k in 3..=31 such that
    // `(addr >> k) == (last >> k)`.
    let diff = spec.addr ^ last;
    let leading_same = diff.leading_zeros();
    let needed_bits = (64 - leading_same).max(3);
    if needed_bits > 31 {
        return Err(HwDebugError::WatchpointSpanTooLarge {
            addr: spec.addr,
            len: spec.len,
        });
    }
    let span = 1u64 << needed_bits;
    let hw_base = spec.addr & !(span - 1);
    let wcr = DBG_CTRL_ENABLE
        | DBG_CTRL_EL1_EL0
        | spec.kind.dbgwcr_lsc()
        | (0xffu64 << DBGWCR_BAS_SHIFT)
        | (u64::from(needed_bits) << DBGWCR_MASK_SHIFT);

    Ok(EncodedHwWatchpoint {
        wcr,
        wvr: hw_base,
        hw_base,
        hw_span: span,
    })
}

/// Complete active debug register plan compiled for a single `KVM_RUN` / simulator execution.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DebugRegPlan {
    pub sw_breakpoints: Vec<u64>,
    pub hw_breakpoints: Vec<u64>,
    pub hw_watchpoints: Vec<WatchpointSpec>,
}

impl DebugRegPlan {
    /// Returns `true` if any software breakpoint, hardware breakpoint, or watchpoint is armed.
    #[must_use]
    pub fn has_any_traps(&self) -> bool {
        !self.sw_breakpoints.is_empty()
            || !self.hw_breakpoints.is_empty()
            || !self.hw_watchpoints.is_empty()
    }

    /// Returns `true` if any hardware breakpoint or watchpoint is armed.
    #[must_use]
    pub fn has_hw_traps(&self) -> bool {
        !self.hw_breakpoints.is_empty() || !self.hw_watchpoints.is_empty()
    }

    /// Compile this plan into an exact `#[repr(C)]` [`KvmGuestDebug`] struct respecting `caps`.
    pub fn to_kvm_guest_debug(
        &self,
        single_step: bool,
        caps: HwDebugCaps,
    ) -> Result<KvmGuestDebug, HwDebugError> {
        let max_brps = caps.brps.min(KVM_ARM_MAX_DBG_REGS);
        let max_wrps = caps.wrps.min(KVM_ARM_MAX_DBG_REGS);

        if self.hw_breakpoints.len() > max_brps {
            return Err(HwDebugError::BreakpointSlotsExhausted { limit: max_brps });
        }
        if self.hw_watchpoints.len() > max_wrps {
            return Err(HwDebugError::WatchpointSlotsExhausted { limit: max_wrps });
        }

        let mut dbg = KvmGuestDebug::default();
        let enable_sw_bp = !self.sw_breakpoints.is_empty();
        let enable_hw = !self.hw_breakpoints.is_empty() || !self.hw_watchpoints.is_empty();

        if single_step || enable_sw_bp || enable_hw {
            dbg.control |= KVM_GUESTDBG_ENABLE;
        }
        if single_step {
            dbg.control |= KVM_GUESTDBG_SINGLESTEP;
        }
        if enable_sw_bp {
            dbg.control |= KVM_GUESTDBG_USE_SW_BP;
        }
        if enable_hw {
            dbg.control |= KVM_GUESTDBG_USE_HW;
        }

        for (slot, &addr) in self.hw_breakpoints.iter().enumerate() {
            let enc = encode_hw_breakpoint(addr)?;
            dbg.arch.dbg_bcr[slot] = enc.bcr;
            dbg.arch.dbg_bvr[slot] = enc.bvr;
        }
        for (slot, &wp) in self.hw_watchpoints.iter().enumerate() {
            let enc = encode_hw_watchpoint(wp)?;
            dbg.arch.dbg_wcr[slot] = enc.wcr;
            dbg.arch.dbg_wvr[slot] = enc.wvr;
        }

        Ok(dbg)
    }

    /// Match a faulting watchpoint address + direction against exact logical watchpoint bounds.
    #[must_use]
    pub fn match_watchpoint_fault(&self, far: u64, is_write: bool) -> Option<WatchpointSpec> {
        self.hw_watchpoints
            .iter()
            .copied()
            .find(|wp| wp.matches_fault(far, is_write))
    }
}

/// Decoded ARM64 `KVM_EXIT_DEBUG` (`kvm_debug_exit_arch`) exception reason.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodedDebugExit {
    /// Hardware single-step (`EC = 0x32` / `0x33`) retired 1 instruction.
    SingleStep,
    /// Hardware execution breakpoint (`EC = 0x30` / `0x31`).
    HwBreakpoint,
    /// Hardware data watchpoint (`EC = 0x34` / `0x35`).
    HwWatchpoint {
        far: u64,
        is_write: bool,
        is_cache_maint: bool,
    },
    /// Software `BRK #imm16` breakpoint (`EC = 0x3C`).
    SwBreak { imm16: u16 },
    /// Unrecognized `ESR_EL2` debug exception class.
    Unknown { ec: u32, hsr: u32, far: u64 },
}

/// Decode ARM64 `struct kvm_debug_exit_arch` (`hsr`, `far`) into a typed [`DecodedDebugExit`].
#[must_use]
pub const fn decode_kvm_debug_exit(arch: KvmDebugExitArch) -> DecodedDebugExit {
    let ec = (arch.hsr >> ESR_EC_SHIFT) & ESR_EC_MASK;
    match ec {
        ESR_EC_SOFTSTP_LOWER | ESR_EC_SOFTSTP_CURR => DecodedDebugExit::SingleStep,
        ESR_EC_BREAKPT_LOWER | ESR_EC_BREAKPT_CURR => DecodedDebugExit::HwBreakpoint,
        ESR_EC_WATCHPT_LOWER | ESR_EC_WATCHPT_CURR => DecodedDebugExit::HwWatchpoint {
            far: arch.far,
            is_write: (arch.hsr & ESR_ISS_WNR_BIT) != 0,
            is_cache_maint: (arch.hsr & ESR_ISS_CM_BIT) != 0,
        },
        ESR_EC_BRK64 => DecodedDebugExit::SwBreak {
            imm16: (arch.hsr & 0xffff) as u16,
        },
        _ => DecodedDebugExit::Unknown {
            ec,
            hsr: arch.hsr,
            far: arch.far,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_live_m2_id_aa64dfr0() {
        // Exact live value read from Apple Silicon M2 (T8112) on linux-aurora 7.3.
        let caps = HwDebugCaps::from_id_aa64dfr0(0x0000_0000_1030_5009);
        assert_eq!(caps.debug_ver, 9);
        assert_eq!(caps.brps, 6);
        assert_eq!(caps.wrps, 4);
        assert_eq!(caps, HwDebugCaps::apple_m2_default());
    }

    #[test]
    fn encode_watchpoint_exact_bas_and_power_of_two_mask() {
        // 8-byte aligned write watchpoint at 0x4000_4000 -> BAS=0xff, MASK=0, WCR=0x1ff7.
        let wp8 = encode_hw_watchpoint(WatchpointSpec {
            addr: 0x4000_4000,
            len: 8,
            kind: WatchKind::Write,
        })
        .expect("8B wp");
        assert_eq!(wp8.wvr, 0x4000_4000);
        assert_eq!(wp8.wcr, 0x1ff7);
        assert_eq!(wp8.hw_span, 8);

        // 2-byte read watchpoint at offset +3 within doubleword -> BAS = 0b0001_1000 = 0x18.
        let wp2 = encode_hw_watchpoint(WatchpointSpec {
            addr: 0x4000_4003,
            len: 2,
            kind: WatchKind::Read,
        })
        .expect("2B wp");
        assert_eq!(wp2.wvr, 0x4000_4000);
        assert_eq!((wp2.wcr >> DBGWCR_BAS_SHIFT) & 0xff, 0b0001_1000);
        assert_eq!(wp2.wcr & DBGWCR_LSC_BOTH, DBGWCR_LSC_LOAD);
        assert_eq!((wp2.wcr >> DBGWCR_MASK_SHIFT) & 0x1f, 0);

        // 16-byte access watchpoint -> MASK=4 (16B), BAS=0xff.
        let wp16 = encode_hw_watchpoint(WatchpointSpec {
            addr: 0x4000_4010,
            len: 16,
            kind: WatchKind::Access,
        })
        .expect("16B wp");
        assert_eq!(wp16.wvr, 0x4000_4010);
        assert_eq!(wp16.hw_span, 16);
        assert_eq!((wp16.wcr >> DBGWCR_BAS_SHIFT) & 0xff, 0xff);
        assert_eq!((wp16.wcr >> DBGWCR_MASK_SHIFT) & 0x1f, 4);
        assert_eq!(wp16.wcr & DBGWCR_LSC_BOTH, DBGWCR_LSC_BOTH);

        // Unaligned straddling 8B boundary (0x4000_4006..0x4000_400a) -> MASK=4, base=0x4000_4000.
        let wp_straddle = encode_hw_watchpoint(WatchpointSpec {
            addr: 0x4000_4006,
            len: 4,
            kind: WatchKind::Write,
        })
        .expect("straddle wp");
        assert_eq!(wp_straddle.wvr, 0x4000_4000);
        assert_eq!(wp_straddle.hw_span, 16);
        assert_eq!((wp_straddle.wcr >> DBGWCR_MASK_SHIFT) & 0x1f, 4);

        // Reject zero length and overflow.
        assert_eq!(
            encode_hw_watchpoint(WatchpointSpec {
                addr: 0x4000_4000,
                len: 0,
                kind: WatchKind::Write,
            }),
            Err(HwDebugError::ZeroWatchpointLength)
        );
        assert!(matches!(
            encode_hw_watchpoint(WatchpointSpec {
                addr: u64::MAX - 2,
                len: 8,
                kind: WatchKind::Write,
            }),
            Err(HwDebugError::WatchpointRangeOverflow { .. })
        ));
    }

    #[test]
    fn debug_plan_enforces_m2_brp_wrp_limits_and_decodes_esr_exits() {
        let caps = HwDebugCaps::apple_m2_default();
        let mut plan = DebugRegPlan::default();
        for i in 0..4 {
            plan.hw_watchpoints.push(WatchpointSpec {
                addr: 0x4000_4000 + i * 8,
                len: 8,
                kind: WatchKind::Write,
            });
        }
        let dbg = plan
            .to_kvm_guest_debug(false, caps)
            .expect("4 M2 watchpoints fit");
        assert_eq!(dbg.control, KVM_GUESTDBG_ENABLE | KVM_GUESTDBG_USE_HW);
        assert_eq!(dbg.arch.dbg_wvr[3], 0x4000_4018);

        // 5th watchpoint must fail on M2 (WRPs = 4).
        plan.hw_watchpoints.push(WatchpointSpec {
            addr: 0x4000_4020,
            len: 8,
            kind: WatchKind::Write,
        });
        assert_eq!(
            plan.to_kvm_guest_debug(false, caps),
            Err(HwDebugError::WatchpointSlotsExhausted { limit: 4 })
        );

        // Decode live ESR_EL2 values observed on Apple M2 /dev/kvm.
        assert_eq!(
            decode_kvm_debug_exit(KvmDebugExitArch {
                hsr: 0xcb00_0022,
                hsr_high: 0,
                far: 0,
            }),
            DecodedDebugExit::SingleStep
        );
        assert_eq!(
            decode_kvm_debug_exit(KvmDebugExitArch {
                hsr: (ESR_EC_WATCHPT_LOWER << ESR_EC_SHIFT) | ESR_ISS_WNR_BIT | 0x22,
                hsr_high: 0,
                far: 0x4000_4000,
            }),
            DecodedDebugExit::HwWatchpoint {
                far: 0x4000_4000,
                is_write: true,
                is_cache_maint: false,
            }
        );
        assert_eq!(
            decode_kvm_debug_exit(KvmDebugExitArch {
                hsr: ESR_EC_BREAKPT_LOWER << ESR_EC_SHIFT,
                hsr_high: 0,
                far: 0x4000_0010,
            }),
            DecodedDebugExit::HwBreakpoint
        );
        assert_eq!(
            decode_kvm_debug_exit(KvmDebugExitArch {
                hsr: (ESR_EC_BRK64 << ESR_EC_SHIFT) | 0x0042,
                hsr_high: 0,
                far: 0,
            }),
            DecodedDebugExit::SwBreak { imm16: 0x0042 }
        );
    }
}
