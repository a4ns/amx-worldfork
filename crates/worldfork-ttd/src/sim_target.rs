//! Deterministic in-process AArch64 EL1 cooperative target for fast offline TTD verification.
//!
//! Executes genuine AArch64 machine-code instructions directly from [`GuestMemoryArena`]
//! (matching the exact bare-metal EL1 ISA subset used on Apple M2 `/dev/kvm`), including:
//! - `ADR`, `ADD` (imm12 / imm12 lsl #12), `SUB` (imm12), `MOVZ`, `MOVK`, `ORR` (reg), `AND` (bit 0)
//! - `LDR` / `STR` (64-bit unsigned offset, 32-bit unsigned offset) with precise before-execution
//!   hardware watchpoint trapping (`Z2` write, `Z3` read, `Z4` access) and `16 KiB` CoW `DirtyBitmap` tracking
//! - `B`, `CBZ`, `CBNZ`, `TBZ` (bit 0), `NOP`, `RET`
//! - Apple AMX quiescence instructions: `MRS Xt, SYS_IMP_APL_AMX_STATE_T`, `AMX_SET`, `AMX_CLR`
//! - Cooperative checkpoint yield `HVC #imm16` (reporting `X0` as SMCCC function ID) and `BRK #imm16`
//!
//! Because `SimEl1Target` executes raw AArch64 instruction words, the exact same EL1 test
//! payloads run identically under `SimEl1Target` and live Apple M2 [`crate::KvmEl1Target`].

use cow_fork::{DirtyBitmap, GuestMemoryArena, IPA_COW_RAM_BASE, PAGE_SIZE};
use kvm_m2::{AMX_CLR_INSN, AMX_SET_INSN, SYS_IMP_APL_AMX_STATE_T};

use crate::engine::{RunMode, TargetStepOutcome, TargetStop, TtdError, TtdTarget};
use crate::hw_debug::{DebugRegPlan, HwDebugCaps, WatchpointSpec};
use crate::regs::Arm64Regs;
use crate::rsp::GDB_SIG_SEGV;

/// Canonical 64-bit Fast OEM SMCCC function ID for cooperative EL1 checkpoint yields.
pub const TTD_COOP_HVC_FUNC_ID: u32 = 0xC300_0001;

/// `NOP` instruction encoding (`0xD503_201F`).
pub const AARCH64_NOP_INSN: u32 = 0xD503_201F;

// ============================================================================
// Hand-assembled AArch64 instruction helpers (shared by simulator & KVM tests)
// ============================================================================

/// Encode `ADR Xd, .+imm21_bytes`.
#[must_use]
pub const fn insn_adr(rd: u32, imm21_bytes: i32) -> u32 {
    let imm = (imm21_bytes as u32) & 0x001f_ffff;
    let immlo = imm & 0x3;
    let immhi = (imm >> 2) & 0x7_ffff;
    0x1000_0000 | (immlo << 29) | (immhi << 5) | (rd & 0x1f)
}

/// Encode `ADD Xd, Xn, #imm12` (`Rd`/`Rn` = 31 means `SP`).
#[must_use]
pub const fn insn_add_imm12(rd: u32, rn: u32, imm12: u32) -> u32 {
    0x9100_0000 | ((imm12 & 0xfff) << 10) | ((rn & 0x1f) << 5) | (rd & 0x1f)
}

/// Encode `ADD Xd, Xn, #imm12, LSL #12`.
#[must_use]
pub const fn insn_add_imm12_lsl12(rd: u32, rn: u32, imm12: u32) -> u32 {
    0x9140_0000 | ((imm12 & 0xfff) << 10) | ((rn & 0x1f) << 5) | (rd & 0x1f)
}

/// Encode `SUB Xd, Xn, #imm12`.
#[must_use]
pub const fn insn_sub_imm12(rd: u32, rn: u32, imm12: u32) -> u32 {
    0xd100_0000 | ((imm12 & 0xfff) << 10) | ((rn & 0x1f) << 5) | (rd & 0x1f)
}

/// Encode `MOVZ Xd, #imm16, LSL #(hw * 16)`.
#[must_use]
pub const fn insn_movz(rd: u32, imm16: u16, hw: u32) -> u32 {
    0xd280_0000 | ((hw & 0x3) << 21) | ((imm16 as u32) << 5) | (rd & 0x1f)
}

/// Encode `MOVK Xd, #imm16, LSL #(hw * 16)`.
#[must_use]
pub const fn insn_movk(rd: u32, imm16: u16, hw: u32) -> u32 {
    0xf280_0000 | ((hw & 0x3) << 21) | ((imm16 as u32) << 5) | (rd & 0x1f)
}

/// Encode `STR Xt, [Xn, #byte_offset]` (`byte_offset` must be 8-byte aligned).
#[must_use]
pub const fn insn_str_uoff64(rt: u32, rn: u32, byte_offset: u32) -> u32 {
    assert!((byte_offset & 7) == 0, "64-bit STR offset must be 8-byte aligned");
    let imm12 = (byte_offset >> 3) & 0xfff;
    0xf900_0000 | (imm12 << 10) | ((rn & 0x1f) << 5) | (rt & 0x1f)
}

/// Encode `LDR Xt, [Xn, #byte_offset]` (`byte_offset` must be 8-byte aligned).
#[must_use]
pub const fn insn_ldr_uoff64(rt: u32, rn: u32, byte_offset: u32) -> u32 {
    assert!((byte_offset & 7) == 0, "64-bit LDR offset must be 8-byte aligned");
    let imm12 = (byte_offset >> 3) & 0xfff;
    0xf940_0000 | (imm12 << 10) | ((rn & 0x1f) << 5) | (rt & 0x1f)
}

/// Encode `STR Wt, [Xn, #byte_offset]` (`byte_offset` must be 4-byte aligned).
#[must_use]
pub const fn insn_str_uoff32(rt: u32, rn: u32, byte_offset: u32) -> u32 {
    assert!((byte_offset & 3) == 0, "32-bit STR offset must be 4-byte aligned");
    let imm12 = (byte_offset >> 2) & 0xfff;
    0xb900_0000 | (imm12 << 10) | ((rn & 0x1f) << 5) | (rt & 0x1f)
}

/// Encode `LDR Wt, [Xn, #byte_offset]` (`byte_offset` must be 4-byte aligned).
#[must_use]
pub const fn insn_ldr_uoff32(rt: u32, rn: u32, byte_offset: u32) -> u32 {
    assert!((byte_offset & 3) == 0, "32-bit LDR offset must be 4-byte aligned");
    let imm12 = (byte_offset >> 2) & 0xfff;
    0xb940_0000 | (imm12 << 10) | ((rn & 0x1f) << 5) | (rt & 0x1f)
}

/// Encode `ORR Xd, Xn, Xm` (`Rn = 31` is `XZR`, i.e., `MOV Xd, Xm`).
#[must_use]
pub const fn insn_orr_reg(rd: u32, rn: u32, rm: u32) -> u32 {
    0xaa00_0000 | ((rm & 0x1f) << 16) | ((rn & 0x1f) << 5) | (rd & 0x1f)
}

/// Encode `AND Xd, Xn, #1`.
#[must_use]
pub const fn insn_and_bit0(rd: u32, rn: u32) -> u32 {
    0x9240_0000 | ((rn & 0x1f) << 5) | (rd & 0x1f)
}

/// Encode `MRS Xt, sysreg`.
#[must_use]
pub const fn insn_mrs(rt: u32, sysreg: u32) -> u32 {
    0xd520_0000 | (sysreg & 0x001f_ffe0) | (rt & 0x1f)
}

/// Encode `TBZ Wt, #0, rel_insns`.
#[must_use]
pub const fn insn_tbz_bit0(rt: u32, rel_insns: i32) -> u32 {
    let imm14 = (rel_insns as u32) & 0x3fff;
    0x3600_0000 | (imm14 << 5) | (rt & 0x1f)
}

/// Encode `CBZ Xt, rel_insns`.
#[must_use]
pub const fn insn_cbz64(rt: u32, rel_insns: i32) -> u32 {
    let imm19 = (rel_insns as u32) & 0x7_ffff;
    0xb400_0000 | (imm19 << 5) | (rt & 0x1f)
}

/// Encode `CBNZ Xt, rel_insns`.
#[must_use]
pub const fn insn_cbnz64(rt: u32, rel_insns: i32) -> u32 {
    let imm19 = (rel_insns as u32) & 0x7_ffff;
    0xb500_0000 | (imm19 << 5) | (rt & 0x1f)
}

/// Encode unconditional branch `B rel_insns`.
#[must_use]
pub const fn insn_b(rel_insns: i32) -> u32 {
    0x1400_0000 | ((rel_insns as u32) & 0x03ff_ffff)
}

/// Encode `HVC #imm16`.
#[must_use]
pub const fn insn_hvc(imm16: u16) -> u32 {
    0xd400_0002 | ((imm16 as u32) << 5)
}

/// Encode `BRK #imm16`.
#[must_use]
pub const fn insn_brk(imm16: u16) -> u32 {
    0xd420_0000 | ((imm16 as u32) << 5)
}

/// Pack a slice of AArch64 instruction words into little-endian bytes.
#[must_use]
pub fn encode_insns_le(insns: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(insns.len() * 4);
    for &w in insns {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

/// Deterministic in-process AArch64 EL1 cooperative target backed by [`GuestMemoryArena`].
#[derive(Debug)]
pub struct SimEl1Target {
    arena: GuestMemoryArena,
    regs: Arm64Regs,
    caps: HwDebugCaps,
}

impl SimEl1Target {
    /// Allocate a `ram_pages`-page (`16 KiB`/page) CoW arena at `0x4000_0000`, load `program`
    /// at Page 0, and initialize EL1h registers (`PC = 0x4000_0000`, `SP_EL1 = 0x4000_8000`).
    pub fn from_program(ram_pages: usize, program: &[u32]) -> Result<Self, TtdError> {
        let mut arena = GuestMemoryArena::new(ram_pages * PAGE_SIZE)?;
        let code = encode_insns_le(program);
        arena.cow_ram_mut().write_bytes(0, &code)?;
        let regs = Arm64Regs::new_el1h(IPA_COW_RAM_BASE, IPA_COW_RAM_BASE + 2 * PAGE_SIZE as u64);
        Ok(Self {
            arena,
            regs,
            caps: HwDebugCaps::apple_m2_default(),
        })
    }

    /// Construct directly from an existing [`GuestMemoryArena`] and initial [`Arm64Regs`].
    #[must_use]
    pub fn new(arena: GuestMemoryArena, regs: Arm64Regs, caps: HwDebugCaps) -> Self {
        Self { arena, regs, caps }
    }

    #[inline]
    fn read_gpr_or_zr(&self, idx: u32) -> u64 {
        if idx == 31 {
            0
        } else {
            self.regs.x[idx as usize]
        }
    }

    #[inline]
    fn read_gpr_or_sp(&self, idx: u32) -> u64 {
        if idx == 31 {
            self.regs.active_sp()
        } else {
            self.regs.x[idx as usize]
        }
    }

    #[inline]
    fn write_gpr_or_zr(&mut self, idx: u32, val: u64) {
        if idx < 31 {
            self.regs.x[idx as usize] = val;
        }
    }

    #[inline]
    fn write_gpr_or_sp(&mut self, idx: u32, val: u64) {
        if idx == 31 {
            self.regs.set_active_sp(val);
        } else {
            self.regs.x[idx as usize] = val;
        }
    }

    fn fetch_u32(&self, pc: u64) -> Option<u32> {
        let bytes = self.arena.resolve_guest_read(pc, 4).ok()?;
        Some(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn check_watchpoints(
        watchpoints: &[WatchpointSpec],
        addr: u64,
        len: u64,
        is_write: bool,
    ) -> Option<u64> {
        for wp in watchpoints {
            if wp.matches_range(addr, len, is_write) {
                // Report the first overlapping byte address as architectural FAR.
                return Some(addr.max(wp.addr));
            }
        }
        None
    }

    fn execute_one(&mut self, debug_plan: &DebugRegPlan) -> Result<Option<TargetStop>, TtdError> {
        let pc = self.regs.pc;

        // 1. Hardware & software execution breakpoints trigger BEFORE instruction retires.
        if debug_plan.hw_breakpoints.contains(&pc) {
            return Ok(Some(TargetStop::HwBreak));
        }
        if debug_plan.sw_breakpoints.contains(&pc) {
            return Ok(Some(TargetStop::SwBreak));
        }

        let Some(word) = self.fetch_u32(pc) else {
            return Ok(Some(TargetStop::Fault(GDB_SIG_SEGV)));
        };

        // 2. Embedded BRK #imm16 instruction.
        if (word & 0xffe0_001f) == 0xd420_0000 {
            return Ok(Some(TargetStop::SwBreak));
        }

        // 3. NOP (`0xD503_201F`).
        if word == AARCH64_NOP_INSN {
            self.regs.pc = pc.wrapping_add(4);
            self.regs.cntvct_el0 = self.regs.cntvct_el0.wrapping_add(1);
            return Ok(None);
        }

        // 4. Apple AMX_SET / AMX_CLR.
        if word == AMX_SET_INSN {
            self.regs.amx_state_t |= 1;
            self.regs.pc = pc.wrapping_add(4);
            self.regs.cntvct_el0 = self.regs.cntvct_el0.wrapping_add(1);
            return Ok(None);
        }
        if word == AMX_CLR_INSN {
            self.regs.amx_state_t &= !1;
            self.regs.pc = pc.wrapping_add(4);
            self.regs.cntvct_el0 = self.regs.cntvct_el0.wrapping_add(1);
            return Ok(None);
        }

        // 5. MRS Xt, SYS_IMP_APL_AMX_STATE_T.
        if (word & !0x1f) == (0xd520_0000 | (SYS_IMP_APL_AMX_STATE_T & 0x001f_ffe0)) {
            let rt = word & 0x1f;
            self.write_gpr_or_zr(rt, self.regs.amx_state_t);
            self.regs.pc = pc.wrapping_add(4);
            self.regs.cntvct_el0 = self.regs.cntvct_el0.wrapping_add(1);
            return Ok(None);
        }

        // 6. HVC #imm16 (cooperative checkpoint yield).
        if (word & 0xffe0_001f) == 0xd400_0002 {
            let func_id = self.regs.x[0];
            self.regs.x[0] = 0; // SMCCC success return status.
            self.regs.pc = pc.wrapping_add(4);
            self.regs.cntvct_el0 = self.regs.cntvct_el0.wrapping_add(1);
            return Ok(Some(TargetStop::CooperativeYield { func_id }));
        }

        // 7. ADR Xd, .+imm21.
        if (word & 0x9f00_0000) == 0x1000_0000 {
            let rd = word & 0x1f;
            let immlo = (word >> 29) & 0x3;
            let immhi = (word >> 5) & 0x7_ffff;
            let raw = (immhi << 2) | immlo;
            let signed = ((raw as i32) << 11) >> 11;
            self.write_gpr_or_zr(rd, pc.wrapping_add(signed as i64 as u64));
            self.regs.pc = pc.wrapping_add(4);
            self.regs.cntvct_el0 = self.regs.cntvct_el0.wrapping_add(1);
            return Ok(None);
        }

        // 8. ADD (immediate 64-bit, shift 0 or 12).
        if (word & 0xff80_0000) == 0x9100_0000 {
            let rd = word & 0x1f;
            let rn = (word >> 5) & 0x1f;
            let imm12 = u64::from((word >> 10) & 0xfff);
            let shift = if ((word >> 22) & 1) != 0 { 12 } else { 0 };
            let val = self.read_gpr_or_sp(rn).wrapping_add(imm12 << shift);
            self.write_gpr_or_sp(rd, val);
            self.regs.pc = pc.wrapping_add(4);
            self.regs.cntvct_el0 = self.regs.cntvct_el0.wrapping_add(1);
            return Ok(None);
        }

        // 9. SUB (immediate 64-bit, shift 0 or 12).
        if (word & 0xff80_0000) == 0xd100_0000 {
            let rd = word & 0x1f;
            let rn = (word >> 5) & 0x1f;
            let imm12 = u64::from((word >> 10) & 0xfff);
            let shift = if ((word >> 22) & 1) != 0 { 12 } else { 0 };
            let val = self.read_gpr_or_sp(rn).wrapping_sub(imm12 << shift);
            self.write_gpr_or_sp(rd, val);
            self.regs.pc = pc.wrapping_add(4);
            self.regs.cntvct_el0 = self.regs.cntvct_el0.wrapping_add(1);
            return Ok(None);
        }

        // 10. MOVZ Xd, #imm16, LSL #(hw * 16).
        if (word & 0xff80_0000) == 0xd280_0000 {
            let rd = word & 0x1f;
            let imm16 = u64::from((word >> 5) & 0xffff);
            let hw = (word >> 21) & 0x3;
            self.write_gpr_or_zr(rd, imm16 << (hw * 16));
            self.regs.pc = pc.wrapping_add(4);
            self.regs.cntvct_el0 = self.regs.cntvct_el0.wrapping_add(1);
            return Ok(None);
        }

        // 11. MOVK Xd, #imm16, LSL #(hw * 16).
        if (word & 0xff80_0000) == 0xf280_0000 {
            let rd = word & 0x1f;
            let imm16 = u64::from((word >> 5) & 0xffff);
            let hw = (word >> 21) & 0x3;
            let shift = hw * 16;
            let cleared = self.read_gpr_or_zr(rd) & !(0xffffu64 << shift);
            self.write_gpr_or_zr(rd, cleared | (imm16 << shift));
            self.regs.pc = pc.wrapping_add(4);
            self.regs.cntvct_el0 = self.regs.cntvct_el0.wrapping_add(1);
            return Ok(None);
        }

        // 12. ORR Xd, Xn, Xm (unshifted 64-bit register).
        if (word & 0xffe0_fc00) == 0xaa00_0000 {
            let rd = word & 0x1f;
            let rn = (word >> 5) & 0x1f;
            let rm = (word >> 16) & 0x1f;
            let val = self.read_gpr_or_zr(rn) | self.read_gpr_or_zr(rm);
            self.write_gpr_or_zr(rd, val);
            self.regs.pc = pc.wrapping_add(4);
            self.regs.cntvct_el0 = self.regs.cntvct_el0.wrapping_add(1);
            return Ok(None);
        }

        // 13. AND Xd, Xn, #1.
        if (word & 0xffff_fc00) == 0x9240_0000 {
            let rd = word & 0x1f;
            let rn = (word >> 5) & 0x1f;
            let val = self.read_gpr_or_zr(rn) & 1;
            self.write_gpr_or_zr(rd, val);
            self.regs.pc = pc.wrapping_add(4);
            self.regs.cntvct_el0 = self.regs.cntvct_el0.wrapping_add(1);
            return Ok(None);
        }

        // 14. STR Xt, [Xn, #uoff64] (with precise before-execution hardware watchpoint check!).
        if (word & 0xffc0_0000) == 0xf900_0000 {
            let rt = word & 0x1f;
            let rn = (word >> 5) & 0x1f;
            let imm12 = u64::from((word >> 10) & 0xfff);
            let addr = self.read_gpr_or_sp(rn).wrapping_add(imm12 << 3);
            if let Some(far) = Self::check_watchpoints(&debug_plan.hw_watchpoints, addr, 8, true) {
                return Ok(Some(TargetStop::HwWatchpoint { far, is_write: true }));
            }
            let val = self.read_gpr_or_zr(rt).to_le_bytes();
            if self.arena.resolve_guest_write(addr, &val).is_err() {
                return Ok(Some(TargetStop::Fault(GDB_SIG_SEGV)));
            }
            self.regs.pc = pc.wrapping_add(4);
            self.regs.cntvct_el0 = self.regs.cntvct_el0.wrapping_add(1);
            return Ok(None);
        }

        // 15. LDR Xt, [Xn, #uoff64] (with precise before-execution read/access watchpoint check!).
        if (word & 0xffc0_0000) == 0xf940_0000 {
            let rt = word & 0x1f;
            let rn = (word >> 5) & 0x1f;
            let imm12 = u64::from((word >> 10) & 0xfff);
            let addr = self.read_gpr_or_sp(rn).wrapping_add(imm12 << 3);
            if let Some(far) = Self::check_watchpoints(&debug_plan.hw_watchpoints, addr, 8, false) {
                return Ok(Some(TargetStop::HwWatchpoint {
                    far,
                    is_write: false,
                }));
            }
            let Ok(bytes) = self.arena.resolve_guest_read(addr, 8) else {
                return Ok(Some(TargetStop::Fault(GDB_SIG_SEGV)));
            };
            let mut arr = [0u8; 8];
            arr.copy_from_slice(bytes);
            self.write_gpr_or_zr(rt, u64::from_le_bytes(arr));
            self.regs.pc = pc.wrapping_add(4);
            self.regs.cntvct_el0 = self.regs.cntvct_el0.wrapping_add(1);
            return Ok(None);
        }

        // 16. STR Wt, [Xn, #uoff32].
        if (word & 0xffc0_0000) == 0xb900_0000 {
            let rt = word & 0x1f;
            let rn = (word >> 5) & 0x1f;
            let imm12 = u64::from((word >> 10) & 0xfff);
            let addr = self.read_gpr_or_sp(rn).wrapping_add(imm12 << 2);
            if let Some(far) = Self::check_watchpoints(&debug_plan.hw_watchpoints, addr, 4, true) {
                return Ok(Some(TargetStop::HwWatchpoint { far, is_write: true }));
            }
            let val = (self.read_gpr_or_zr(rt) as u32).to_le_bytes();
            if self.arena.resolve_guest_write(addr, &val).is_err() {
                return Ok(Some(TargetStop::Fault(GDB_SIG_SEGV)));
            }
            self.regs.pc = pc.wrapping_add(4);
            self.regs.cntvct_el0 = self.regs.cntvct_el0.wrapping_add(1);
            return Ok(None);
        }

        // 17. LDR Wt, [Xn, #uoff32].
        if (word & 0xffc0_0000) == 0xb940_0000 {
            let rt = word & 0x1f;
            let rn = (word >> 5) & 0x1f;
            let imm12 = u64::from((word >> 10) & 0xfff);
            let addr = self.read_gpr_or_sp(rn).wrapping_add(imm12 << 2);
            if let Some(far) = Self::check_watchpoints(&debug_plan.hw_watchpoints, addr, 4, false) {
                return Ok(Some(TargetStop::HwWatchpoint {
                    far,
                    is_write: false,
                }));
            }
            let Ok(bytes) = self.arena.resolve_guest_read(addr, 4) else {
                return Ok(Some(TargetStop::Fault(GDB_SIG_SEGV)));
            };
            let mut arr = [0u8; 4];
            arr.copy_from_slice(bytes);
            self.write_gpr_or_zr(rt, u64::from(u32::from_le_bytes(arr)));
            self.regs.pc = pc.wrapping_add(4);
            self.regs.cntvct_el0 = self.regs.cntvct_el0.wrapping_add(1);
            return Ok(None);
        }

        // 18. TBZ Wt, #0, rel_insns.
        if (word & 0xfff8_0000) == 0x3600_0000 {
            let rt = word & 0x1f;
            let imm14 = (word >> 5) & 0x3fff;
            let rel = ((imm14 as i32) << 18) >> 18;
            if (self.read_gpr_or_zr(rt) & 1) == 0 {
                self.regs.pc = pc.wrapping_add((i64::from(rel) * 4) as u64);
            } else {
                self.regs.pc = pc.wrapping_add(4);
            }
            self.regs.cntvct_el0 = self.regs.cntvct_el0.wrapping_add(1);
            return Ok(None);
        }

        // 19. CBZ / CBNZ Xt, rel_insns.
        if (word & 0xfe00_0000) == 0xb400_0000 {
            let is_nz = ((word >> 24) & 1) != 0;
            let rt = word & 0x1f;
            let imm19 = (word >> 5) & 0x7_ffff;
            let rel = ((imm19 as i32) << 13) >> 13;
            let val = self.read_gpr_or_zr(rt);
            let taken = if is_nz { val != 0 } else { val == 0 };
            self.regs.pc = if taken {
                pc.wrapping_add((i64::from(rel) * 4) as u64)
            } else {
                pc.wrapping_add(4)
            };
            self.regs.cntvct_el0 = self.regs.cntvct_el0.wrapping_add(1);
            return Ok(None);
        }

        // 20. Unconditional B rel_insns.
        if (word & 0xfc00_0000) == 0x1400_0000 {
            let imm26 = word & 0x03ff_ffff;
            let rel = ((imm26 as i32) << 6) >> 6;
            self.regs.pc = pc.wrapping_add((i64::from(rel) * 4) as u64);
            self.regs.cntvct_el0 = self.regs.cntvct_el0.wrapping_add(1);
            return Ok(None);
        }

        // 21. RET (default X30 = 0xD65F_03C0) -> clean guest exit.
        if word == 0xd65f_03c0 {
            return Ok(Some(TargetStop::Exited(0)));
        }

        Err(TtdError::Backend(format!(
            "SimEl1Target unsupported AArch64 opcode 0x{word:08x} at pc=0x{pc:x}"
        )))
    }
}

impl TtdTarget for SimEl1Target {
    fn hw_debug_caps(&self) -> HwDebugCaps {
        self.caps
    }

    fn arena(&self) -> &GuestMemoryArena {
        &self.arena
    }

    fn arena_mut(&mut self) -> &mut GuestMemoryArena {
        &mut self.arena
    }

    fn read_regs(&mut self) -> Result<Arm64Regs, TtdError> {
        Ok(self.regs)
    }

    fn write_regs(&mut self, regs: &Arm64Regs) -> Result<(), TtdError> {
        self.regs = *regs;
        Ok(())
    }

    fn sync_dirty_log(&mut self) -> Result<DirtyBitmap, TtdError> {
        Ok(*self.arena.cow_ram().dirty_bitmap())
    }

    fn sync_after_rewind(&mut self, _restored_pages: &DirtyBitmap) -> Result<(), TtdError> {
        Ok(())
    }

    fn run_steps(
        &mut self,
        mode: RunMode,
        max_steps: u64,
        debug_plan: &DebugRegPlan,
    ) -> Result<TargetStepOutcome, TtdError> {
        let limit = match mode {
            RunMode::SingleStep => 1,
            RunMode::Continue => max_steps,
        };
        let mut retired = 0u64;
        while retired < limit {
            match self.execute_one(debug_plan)? {
                None => {
                    retired += 1;
                }
                Some(TargetStop::CooperativeYield { func_id }) => {
                    retired += 1;
                    return Ok(TargetStepOutcome {
                        steps_retired: retired,
                        stop: TargetStop::CooperativeYield { func_id },
                    });
                }
                Some(stop) => {
                    // Breakpoints, watchpoints, faults, and RET halt before incrementing tick.
                    return Ok(TargetStepOutcome {
                        steps_retired: retired,
                        stop,
                    });
                }
            }
        }
        Ok(TargetStepOutcome {
            steps_retired: retired,
            stop: match mode {
                RunMode::SingleStep => TargetStop::SingleStep,
                RunMode::Continue => TargetStop::StepLimit,
            },
        })
    }
}
