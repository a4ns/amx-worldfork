//! Live bare-metal Apple Silicon M2 `/dev/kvm` KVM-AMX Canary-Leak Torture Harness.
//!
//! Executes genuine Apple M2 AMX hardware instructions (`AMX_SET`, `LDX`, `LDY`, `LDZ`,
//! `STX`, `STY`, `STZ`, `AMX_CLR`) across isolated 36-bit IPA EL1 KVM VMs (`KVM_CREATE_VM(36)`,
//! `KVM_REG_ARM_VENDOR_HYP_BIT_AURORA_APPLE_AMX = bit 29`) to prove:
//!
//! 1. **Fresh-VM zero-leak boundary:** After VM-A loads high-entropy `5 KiB` (`80 × 64 B`:
//!    `X0..X7`, `Y0..Y7`, `Z0..Z63`) AMX canaries and yields via `HVC #0` *while AMX is still
//!    active*, a fresh VM-B scheduled immediately on the **exact same physical CPU core**
//!    observes strictly `0x00` across all `5,120 B` on `AMX_SET` + immediate `STX`/`STY`/`STZ`.
//! 2. **Active-to-active same-core ping-pong torture (Blizzard E-core + Avalanche P-core):**
//!    Alternates two isolated VMs pinned to the exact same physical core while both keep AMX
//!    live across `KVM_RUN`, forcing `linux-aurora 7.3` `apple_amx_vcpu_put` /
//!    `apple_amx_vcpu_load` to context-switch all `5 KiB` on every single VM switch. Every
//!    round verifies every bit of all `80` 512-bit AMX registers + `4` callee-saved GPRs
//!    (`X19..X22`), then xorshift-rotates to a brand-new `5,120 B` canary before yielding.
//! 3. **4-way cross-core SMP migration + quiescent `AMX_CLR` zero-residue torture:**
//!    Migrates 4 isolated KVM VMs across physical cores (`0..7`) while holding active `5 KiB`
//!    canaries, then executes `AMX_CLR` (`SYS_IMP_APL_AMX_STATE_T & 1 == 0`) interleaved with
//!    active sibling VMs and verifies architectural zeroing upon subsequent `AMX_SET`.
//! 4. **Live 1-bit fault-injection detector self-check:** Deliberately flips 1 bit in an
//!    expected canary word and verifies the EL1 detector reports exact `mismatches == 1`,
//!    proving the verifier cannot silently pass on bit flips.
//! 5. **`0 B` AGX GPU VRAM impact proof:** Captures `/proc/self/{fd,fdinfo,maps,status}` and
//!    host `/sys/class/drm/card0/device/gpu_memory` before, at peak live multi-VM load, and
//!    after VM teardown.

use core::ffi::{c_int, c_ulong, c_void};
use core::fmt;
use core::mem::size_of;
use core::ptr::{self, NonNull};
use core::sync::atomic::{Ordering, fence};
use std::fs::OpenOptions;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::time::Instant;

use cow_fork::{DirtyBitmap, GuestMemoryArena, IPA_COW_RAM_BASE, KvmSlotDescriptor, PAGE_SIZE};
use el1_guest::{
    EL1_HVC_EXIT_FUNC_ID, KVM_ARM_VM_SMCCC_CTRL, KVM_ARM_VM_SMCCC_FILTER,
    KVM_REG_ARM64_CORE_ELR_EL1, KVM_REG_ARM64_CORE_PC, KVM_REG_ARM64_CORE_PSTATE,
    KVM_REG_ARM64_CORE_SP_EL0, KVM_REG_ARM64_CORE_SP_EL1, KvmSmcccFilter, PSTATE_EL1H_DAIF,
    kvm_reg_arm64_core_x,
};
use kvm_m2::{
    AMX_CLR_INSN, AMX_SET_INSN, APPLE_AMX_REGS_SIZE, APPLE_AMX_TOTAL_REGS, IoctlReq,
    KVM_API_VERSION, KVM_ARM_PREFERRED_TARGET, KVM_ARM_VCPU_INIT, KVM_CAP_ARM_VM_IPA_SIZE,
    KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2, KVM_CHECK_EXTENSION, KVM_CLEAR_DIRTY_LOG, KVM_CREATE_VCPU,
    KVM_CREATE_VM, KVM_ENABLE_CAP, KVM_EXIT_HYPERCALL, KVM_EXIT_INTR, KVM_GET_API_VERSION,
    KVM_GET_DIRTY_LOG, KVM_GET_ONE_REG, KVM_GET_VCPU_MMAP_SIZE, KVM_REG_ARM_VENDOR_HYP_BMAP_2,
    KVM_REG_ARM_VENDOR_HYP_MASK_AURORA_APPLE_AMX, KVM_RUN, KVM_SET_DEVICE_ATTR, KVM_SET_ONE_REG,
    KVM_SET_USER_MEMORY_REGION, KvmClearDirtyLog, KvmDeviceAttr, KvmDirtyLog, KvmEnableCap,
    KvmOneReg, KvmRun, KvmUserspaceMemoryRegion, KvmVcpuInit, SYS_CPACR_EL1,
    SYS_IMP_APL_AMX_CTL_EL1, SYS_IMP_APL_AMX_STATE_T, amx_ldx, amx_ldy, amx_ldz, amx_stx, amx_sty,
    amx_stz, is_amx_quiescent, kvm_vm_type_m2,
};

use crate::gpu_audit::{AgxImpactReport, HostAgxSysfsSnapshot, ProcessGpuAudit};

/// Default fast iteration budget (runs cleanly in `< 0.5 s` during `cargo test`).
/// `240_000` live 512-bit AMX register canary checks across `3,000` cross-VM switches.
pub const DEFAULT_FAST_ITERATIONS: u64 = 240_000;

/// Full `--torture` iteration budget: exact `10^7` (`10,000,000`) live 512-bit AMX register
/// canary verifications across `125,000` live `/dev/kvm` cross-VM context switches!
pub const FULL_TORTURE_ITERATIONS: u64 = 10_000_000;

/// Number of `u64` words in the full `5 KiB` (`80 × 64 B`) Apple AMX register file.
pub const AMX_FILE_U64_WORDS: usize = APPLE_AMX_REGS_SIZE / 8;

/// Number of `16 KiB` pages allocated per isolated torture VM (`80 KiB` Slot 0 CoW RAM).
/// - Page 0 (`0x4000_0000`): EL1 code + VBAR_EL1 trap vector (`+0x800`)
/// - Page 1 (`0x4000_4000`): `EXPECTED_CANARY` (`5,120 B`)
/// - Page 2 (`0x4000_8000`): `CAPTURED_DUMP` (`5,120 B`)
/// - Page 3 (`0x4000_C000`): Host<->guest mailbox + EL1 stack (`SP_EL1 = 0x4001_0000`)
/// - Page 4 (`0x4001_0000`): `16 KiB` Stage-1 L2 identity page table (`32 MiB` Normal WB block)
const TORTURE_VM_PAGES: usize = 5;

const PAGE1_EXPECTED_OFFSET: usize = PAGE_SIZE;
const PAGE2_CAPTURED_OFFSET: usize = 2 * PAGE_SIZE;
const PAGE3_MAILBOX_OFFSET: usize = 3 * PAGE_SIZE;
const PAGE4_PTABLE_OFFSET: usize = 4 * PAGE_SIZE;

const SYS_SCTLR_EL1: u32 = kvm_m2::aarch64_sys_reg(3, 0, 1, 0, 0);
const SYS_TTBR0_EL1: u32 = kvm_m2::aarch64_sys_reg(3, 0, 2, 0, 0);
const SYS_TCR_EL1: u32 = kvm_m2::aarch64_sys_reg(3, 0, 2, 0, 2);
const SYS_MAIR_EL1: u32 = kvm_m2::aarch64_sys_reg(3, 0, 10, 2, 0);

/// ARM64 `16 KiB` granule Stage-1 `TCR_EL1` for 36-bit VA/IPA (Level 2 root, `T0SZ = 28`,
/// `IRGN0/ORGN0 = WB-WA`, `SH0 = Inner Shareable`, `TG0 = 16 KiB`, `EPD1 = 1`, `IPS = 36-bit`).
const EL1_TCR_16K_36BIT: u64 =
    28 | (1 << 8) | (1 << 10) | (3 << 12) | (2 << 14) | (1 << 23) | (1u64 << 32);

/// Stage-1 L2 32 MiB identity Block Descriptor mapping `[0x4000_0000..0x4200_0000)` as
/// Normal Inner/Outer Write-Back Cacheable, Inner Shareable, AF=1, EL1 RWX (`AttrIndx=0`).
const EL1_L2_BLOCK_0X4000_0000: u64 = IPA_COW_RAM_BASE | (1 << 10) | (3 << 8) | 0x1;

const INSN_DSB_SY: u32 = 0xd503_3f9f;
const INSN_TLBI_VMALLE1: u32 = 0xd508_871f;

// Mailbox offsets inside Page 3 (`0x4000_C000`).
const MB_CMD: usize = 0;
const MB_INNER_ROUNDS: usize = 8;
const MB_OUT_AMX_STATE_T: usize = 16;
const MB_OUT_MISMATCHES: usize = 24;
const MB_EXPECTED_GPR0: usize = 32;
const MB_EXPECTED_GPR1: usize = 40;
const MB_EXPECTED_GPR2: usize = 48;
const MB_EXPECTED_GPR3: usize = 56;
const MB_OUT_REGS_CHECKED: usize = 64;
const MB_OUT_ROUNDS_DONE: usize = 72;
const MB_OUT_TRAP_ESR: usize = 80;
const MB_OUT_TRAP_ELR: usize = 88;
const MB_OUT_TRAP_FAR: usize = 96;

/// Vector table offset inside Page 0 (`2 KiB`-aligned for `VBAR_EL1`).
const EL1_VBAR_OFFSET: usize = 0x800;
const EL1_VBAR_IPA: u64 = IPA_COW_RAM_BASE + EL1_VBAR_OFFSET as u64;
const EL1_SYNC_SPX_VECTOR_OFFSET: usize = EL1_VBAR_OFFSET + 0x200;

const SYS_VBAR_EL1: u32 = kvm_m2::aarch64_sys_reg(3, 0, 12, 0, 0);
const SYS_ESR_EL1: u32 = kvm_m2::aarch64_sys_reg(3, 0, 5, 2, 0);
const SYS_ELR_EL1: u32 = kvm_m2::aarch64_sys_reg(3, 0, 4, 0, 1);
const SYS_FAR_EL1: u32 = kvm_m2::aarch64_sys_reg(3, 0, 6, 0, 0);

// Guest command opcodes written by host into Page 3 `[0]` before `KVM_RUN`.
const CMD_SET_AND_VERIFY_ZERO: u64 = 1;
const CMD_LOAD_CANARY_ACTIVE: u64 = 2;
const CMD_VERIFY_AND_ROTATE_ACTIVE: u64 = 3;
const CMD_VERIFY_ONLY_ACTIVE: u64 = 4;
const CMD_CLR_QUIESCENT: u64 = 5;

const PROT_READ: c_int = 0x1;
const PROT_WRITE: c_int = 0x2;
const MAP_SHARED: c_int = 0x01;

unsafe extern "C" {
    fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> c_int;
    fn sched_setaffinity(pid: c_int, cpusetsize: usize, mask: *const u64) -> c_int;
}

#[inline]
fn map_failed() -> *mut c_void {
    usize::MAX as *mut c_void
}

fn ioctl_arg(fd: RawFd, req: IoctlReq, arg: c_ulong) -> io::Result<c_int> {
    // SAFETY: Caller passes a valid open KVM fd and scalar ioctl argument.
    let rc = unsafe { ioctl(fd, req, arg) };
    if rc < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(rc)
    }
}

fn ioctl_ptr<T>(fd: RawFd, req: IoctlReq, data: *mut T) -> io::Result<c_int> {
    // SAFETY: Caller passes a valid open KVM fd and an aligned UAPI struct pointer.
    let rc = unsafe { ioctl(fd, req, data) };
    if rc < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(rc)
    }
}

fn try_pin_current_thread(cpu: usize) -> Option<usize> {
    if cpu >= 1024 {
        return None;
    }
    let mut mask = [0u64; 16];
    mask[cpu >> 6] = 1u64 << (cpu & 63);
    // SAFETY: `pid = 0` targets the calling thread; `mask` is 128-byte `cpu_set_t`.
    let rc = unsafe { sched_setaffinity(0, size_of::<[u64; 16]>(), mask.as_ptr()) };
    if rc == 0 { Some(cpu) } else { None }
}

fn restore_all_cpus_affinity() {
    let mut mask = [0u64; 16];
    mask[0] = 0xff; // CPUs 0..=7 on Apple M2
    // SAFETY: Restores standard 8-core M2 affinity mask for the calling thread.
    let _ = unsafe { sched_setaffinity(0, size_of::<[u64; 16]>(), mask.as_ptr()) };
}

// ============================================================================
// Label-safe AArch64 EL1 AMX Canary Assembler (zero external dependencies)
// ============================================================================

#[derive(Clone, Copy)]
enum FixupKind {
    B,
    Bl,
    BCond(u32),
    Cbnz(u32),
    TbnzBit0(u32),
}

struct AsmBuilder {
    code: Vec<u32>,
    labels: Vec<Option<usize>>,
    fixups: Vec<(usize, usize, FixupKind)>,
}

impl AsmBuilder {
    fn new() -> Self {
        Self {
            code: Vec::with_capacity(160),
            labels: Vec::with_capacity(24),
            fixups: Vec::with_capacity(24),
        }
    }

    fn new_label(&mut self) -> usize {
        let id = self.labels.len();
        self.labels.push(None);
        id
    }

    fn bind(&mut self, label: usize) {
        assert!(self.labels[label].is_none(), "duplicate label bind");
        self.labels[label] = Some(self.code.len());
    }

    fn emit(&mut self, word: u32) {
        self.code.push(word);
    }

    fn emit_b(&mut self, label: usize) {
        let idx = self.code.len();
        self.code.push(0);
        self.fixups.push((idx, label, FixupKind::B));
    }

    fn emit_bl(&mut self, label: usize) {
        let idx = self.code.len();
        self.code.push(0);
        self.fixups.push((idx, label, FixupKind::Bl));
    }

    fn emit_beq(&mut self, label: usize) {
        let idx = self.code.len();
        self.code.push(0);
        self.fixups.push((idx, label, FixupKind::BCond(0)));
    }

    fn emit_blo(&mut self, label: usize) {
        let idx = self.code.len();
        self.code.push(0);
        self.fixups.push((idx, label, FixupKind::BCond(3)));
    }

    fn emit_cbnz(&mut self, rt: u32, label: usize) {
        let idx = self.code.len();
        self.code.push(0);
        self.fixups.push((idx, label, FixupKind::Cbnz(rt)));
    }

    fn emit_tbnz_bit0(&mut self, rt: u32, label: usize) {
        let idx = self.code.len();
        self.code.push(0);
        self.fixups.push((idx, label, FixupKind::TbnzBit0(rt)));
    }

    fn finish(mut self) -> Vec<u32> {
        for (idx, label, kind) in self.fixups {
            let target = self.labels[label].expect("unbound label in AMX EL1 assembler");
            let rel = (target as isize - idx as isize) as i32;
            self.code[idx] = match kind {
                FixupKind::B => 0x1400_0000 | ((rel as u32) & 0x03ff_ffff),
                FixupKind::Bl => 0x9400_0000 | ((rel as u32) & 0x03ff_ffff),
                FixupKind::BCond(cond) => {
                    0x5400_0000 | (((rel as u32) & 0x7_ffff) << 5) | (cond & 0xf)
                }
                FixupKind::Cbnz(rt) => {
                    0xb500_0000 | (((rel as u32) & 0x7_ffff) << 5) | (rt & 0x1f)
                }
                FixupKind::TbnzBit0(rt) => {
                    0x3700_0000 | (((rel as u32) & 0x3fff) << 5) | (rt & 0x1f)
                }
            };
        }
        self.code
    }
}

#[inline]
const fn insn_movz(rd: u32, imm16: u16, hw: u32) -> u32 {
    0xd280_0000 | ((hw & 3) << 21) | ((imm16 as u32) << 5) | (rd & 0x1f)
}

#[inline]
const fn insn_movk(rd: u32, imm16: u16, hw: u32) -> u32 {
    0xf280_0000 | ((hw & 3) << 21) | ((imm16 as u32) << 5) | (rd & 0x1f)
}

#[inline]
const fn insn_add_imm12(rd: u32, rn: u32, imm12: u32) -> u32 {
    0x9100_0000 | ((imm12 & 0xfff) << 10) | ((rn & 0x1f) << 5) | (rd & 0x1f)
}

#[inline]
const fn insn_sub_imm12(rd: u32, rn: u32, imm12: u32) -> u32 {
    0xd100_0000 | ((imm12 & 0xfff) << 10) | ((rn & 0x1f) << 5) | (rd & 0x1f)
}

#[inline]
const fn insn_add_reg(rd: u32, rn: u32, rm: u32) -> u32 {
    0x8b00_0000 | ((rm & 0x1f) << 16) | ((rn & 0x1f) << 5) | (rd & 0x1f)
}

#[inline]
const fn insn_orr_reg_lsl(rd: u32, rn: u32, rm: u32, shift: u32) -> u32 {
    0xaa00_0000 | ((rm & 0x1f) << 16) | ((shift & 0x3f) << 10) | ((rn & 0x1f) << 5) | (rd & 0x1f)
}

#[inline]
const fn insn_eor_reg_lsl(rd: u32, rn: u32, rm: u32, shift: u32) -> u32 {
    0xca00_0000 | ((rm & 0x1f) << 16) | ((shift & 0x3f) << 10) | ((rn & 0x1f) << 5) | (rd & 0x1f)
}

#[inline]
const fn insn_eor_reg_lsr(rd: u32, rn: u32, rm: u32, shift: u32) -> u32 {
    0xca40_0000 | ((rm & 0x1f) << 16) | ((shift & 0x3f) << 10) | ((rn & 0x1f) << 5) | (rd & 0x1f)
}

#[inline]
const fn insn_cmp_imm12(rn: u32, imm12: u32) -> u32 {
    0xf100_001f | ((imm12 & 0xfff) << 10) | ((rn & 0x1f) << 5)
}

#[inline]
const fn insn_cmp_reg(rn: u32, rm: u32) -> u32 {
    0xeb00_001f | ((rm & 0x1f) << 16) | ((rn & 0x1f) << 5)
}

#[inline]
const fn insn_cset_ne(rd: u32) -> u32 {
    0x9a9f_07e0 | (rd & 0x1f)
}

#[inline]
const fn insn_ldr_uoff64(rt: u32, rn: u32, byte_offset: u32) -> u32 {
    assert!((byte_offset & 7) == 0);
    0xf940_0000 | (((byte_offset >> 3) & 0xfff) << 10) | ((rn & 0x1f) << 5) | (rt & 0x1f)
}

#[inline]
const fn insn_str_uoff64(rt: u32, rn: u32, byte_offset: u32) -> u32 {
    assert!((byte_offset & 7) == 0);
    0xf900_0000 | (((byte_offset >> 3) & 0xfff) << 10) | ((rn & 0x1f) << 5) | (rt & 0x1f)
}

#[inline]
const fn insn_ldr_post8(rt: u32, rn: u32) -> u32 {
    0xf840_8400 | ((rn & 0x1f) << 5) | (rt & 0x1f)
}

#[inline]
const fn insn_str_post8(rt: u32, rn: u32) -> u32 {
    0xf800_8400 | ((rn & 0x1f) << 5) | (rt & 0x1f)
}

#[inline]
const fn insn_mrs(rt: u32, sysreg: u32) -> u32 {
    0xd520_0000 | (sysreg & 0x001f_ffe0) | (rt & 0x1f)
}

#[inline]
const fn insn_msr(sysreg: u32, rt: u32) -> u32 {
    0xd500_0000 | (sysreg & 0x001f_ffe0) | (rt & 0x1f)
}

const INSN_ISB: u32 = 0xd503_3fdf;
const INSN_HVC0: u32 = 0xd400_0002;
const INSN_RET: u32 = 0xd65f_03c0;

/// Builds the bare-metal AArch64 EL1 Apple AMX canary-leak torture payload.
///
/// Register convention (preserved across `HVC #0` yields):
/// - `X19..X22`: Per-VM unique 64-bit GPR canaries verified every round against Page 3 `[+32..+64]`
/// - `X23`: Page 1 IPA (`0x4000_4000`, `5 KiB` `EXPECTED_CANARY`)
/// - `X24`: Page 2 IPA (`0x4000_8000`, `5 KiB` `CAPTURED_DUMP`)
/// - `X25`: Page 3 IPA (`0x4000_C000`, host<->guest mailbox)
/// - `X26`: Constant `EL1_HVC_EXIT_FUNC_ID` (`0xC300_0001`)
/// - `X27`: Persistent EL1 round counter
#[must_use]
pub fn build_amx_canary_el1_payload() -> Vec<u32> {
    let mut a = AsmBuilder::new();

    let lbl_loop = a.new_label();
    let lbl_cmd1 = a.new_label();
    let lbl_cmd2 = a.new_label();
    let lbl_cmd3 = a.new_label();
    let lbl_cmd4 = a.new_label();
    let lbl_cmd5 = a.new_label();
    let lbl_yield = a.new_label();

    let lbl_cmd2_active = a.new_label();
    let lbl_cmd3_inner = a.new_label();
    let lbl_cmd3_done = a.new_label();

    // Leaf subroutines
    let fn_load_amx = a.new_label();
    let fn_dump_amx = a.new_label();
    let fn_verify_match = a.new_label();
    let fn_verify_zero = a.new_label();
    let fn_verify_gprs = a.new_label();
    let fn_rotate_canary = a.new_label();

    // ------------------------------------------------------------------------
    // 0. Install EL1 VBAR_EL1 trap vector at 0x4000_0800 so any unexpected
    //    EL1 exception exits cleanly via HVC #0 with ESR_EL1 / ELR_EL1 / FAR_EL1.
    // ------------------------------------------------------------------------
    a.emit(insn_movz(9, 0x0800, 0));
    a.emit(insn_movk(9, 0x4000, 1));
    a.emit(insn_msr(SYS_VBAR_EL1, 9));
    a.emit(INSN_ISB);

    // ------------------------------------------------------------------------
    // 1. Enable Stage-1 EL1 identity MMU (16 KiB granule, L2 32 MiB Normal WB
    //    block at 0x4000_0000) so Apple M2 AMX LDX/LDY/LDZ/STX/STY/STZ operate
    //    on Normal Write-Back Cacheable memory rather than Device-nGnRnE.
    // ------------------------------------------------------------------------
    // MAIR_EL1 = 0xFF (Attr0 = Normal WB-WA Inner/Outer)
    a.emit(insn_movz(9, 0x00ff, 0));
    a.emit(insn_msr(SYS_MAIR_EL1, 9));
    // TCR_EL1 = EL1_TCR_16K_36BIT (0x0000_0001_0080_B51C)
    a.emit(insn_movz(9, (EL1_TCR_16K_36BIT & 0xffff) as u16, 0));
    a.emit(insn_movk(9, ((EL1_TCR_16K_36BIT >> 16) & 0xffff) as u16, 1));
    a.emit(insn_movk(9, ((EL1_TCR_16K_36BIT >> 32) & 0xffff) as u16, 2));
    a.emit(insn_msr(SYS_TCR_EL1, 9));
    // TTBR0_EL1 = 0x4001_0000 (Page 4)
    a.emit(insn_movz(9, 0x4001, 1));
    a.emit(insn_msr(SYS_TTBR0_EL1, 9));
    a.emit(INSN_DSB_SY);
    a.emit(INSN_TLBI_VMALLE1);
    a.emit(INSN_DSB_SY);
    a.emit(INSN_ISB);
    // SCTLR_EL1 |= M (1<<0) | C (1<<2) | I (1<<12) = 0x1005
    a.emit(insn_mrs(9, SYS_SCTLR_EL1));
    a.emit(insn_movz(10, 0x1005, 0));
    a.emit(insn_orr_reg_lsl(9, 9, 10, 0));
    a.emit(insn_msr(SYS_SCTLR_EL1, 9));
    a.emit(INSN_ISB);

    // ------------------------------------------------------------------------
    // 2. One-time EL1 hardware enable preamble (CPACR_EL1.FPEN=3 + AMX_CTL_EL1)
    // ------------------------------------------------------------------------
    // x9 = 0x0030_0000 (CPACR_EL1_FPEN_FULL)
    a.emit(insn_movz(9, 0x0030, 1));
    a.emit(insn_msr(SYS_CPACR_EL1, 9));
    // x9 = 1 << 63 (AMX_CTL_APPLE_EN)
    a.emit(insn_movz(9, 0x8000, 3));
    a.emit(insn_msr(SYS_IMP_APL_AMX_CTL_EL1, 9));
    a.emit(INSN_ISB);

    // Initialize fixed base registers:
    // X23 = 0x4000_4000, X24 = 0x4000_8000, X25 = 0x4000_C000
    a.emit(insn_movz(23, 0x4000, 0));
    a.emit(insn_movk(23, 0x4000, 1));
    a.emit(insn_movz(24, 0x8000, 0));
    a.emit(insn_movk(24, 0x4000, 1));
    a.emit(insn_movz(25, 0xc000, 0));
    a.emit(insn_movk(25, 0x4000, 1));
    // X26 = EL1_HVC_EXIT_FUNC_ID (0xC300_0001)
    a.emit(insn_movz(26, (EL1_HVC_EXIT_FUNC_ID & 0xffff) as u16, 0));
    a.emit(insn_movk(26, ((EL1_HVC_EXIT_FUNC_ID >> 16) & 0xffff) as u16, 1));
    // X27 = 0 (round counter)
    a.emit(insn_movz(27, 0, 0));

    // Seed live callee-saved GPR canaries X19..X22 from mailbox Page 3 [+32..+64].
    a.emit(insn_ldr_uoff64(19, 25, MB_EXPECTED_GPR0 as u32));
    a.emit(insn_ldr_uoff64(20, 25, MB_EXPECTED_GPR1 as u32));
    a.emit(insn_ldr_uoff64(21, 25, MB_EXPECTED_GPR2 as u32));
    a.emit(insn_ldr_uoff64(22, 25, MB_EXPECTED_GPR3 as u32));

    // ------------------------------------------------------------------------
    // 2. Persistent mailbox command dispatch loop (1 KVM_RUN per command)
    // ------------------------------------------------------------------------
    a.bind(lbl_loop);
    a.emit(insn_ldr_uoff64(0, 25, MB_CMD as u32));
    a.emit(insn_movz(15, 0, 0)); // X15 = mismatch accumulator
    a.emit(insn_movz(16, 0, 0)); // X16 = AMX 512-bit reg checks performed

    a.emit(insn_cmp_imm12(0, CMD_SET_AND_VERIFY_ZERO as u32));
    a.emit_beq(lbl_cmd1);
    a.emit(insn_cmp_imm12(0, CMD_LOAD_CANARY_ACTIVE as u32));
    a.emit_beq(lbl_cmd2);
    a.emit(insn_cmp_imm12(0, CMD_VERIFY_AND_ROTATE_ACTIVE as u32));
    a.emit_beq(lbl_cmd3);
    a.emit(insn_cmp_imm12(0, CMD_VERIFY_ONLY_ACTIVE as u32));
    a.emit_beq(lbl_cmd4);
    a.emit(insn_cmp_imm12(0, CMD_CLR_QUIESCENT as u32));
    a.emit_beq(lbl_cmd5);
    // Unknown command -> yield cleanly with mismatch = 0xDEAD.
    a.emit(insn_movz(15, 0xdead, 0));
    a.emit_b(lbl_yield);

    // --- CMD 1: AMX_SET + immediate dump + verify all 5,120 B == 0 + GPRs ---
    a.bind(lbl_cmd1);
    a.emit(AMX_SET_INSN);
    a.emit_bl(fn_dump_amx);
    a.emit_bl(fn_verify_zero);
    a.emit_bl(fn_verify_gprs);
    a.emit(insn_add_imm12(16, 16, APPLE_AMX_TOTAL_REGS as u32));
    a.emit_b(lbl_yield);

    // --- CMD 2: Ensure AMX active + load 5 KiB canary from Page 1 (leave active) ---
    a.bind(lbl_cmd2);
    a.emit(insn_mrs(1, SYS_IMP_APL_AMX_STATE_T));
    a.emit_tbnz_bit0(1, lbl_cmd2_active);
    a.emit(AMX_SET_INSN);
    a.bind(lbl_cmd2_active);
    a.emit_bl(fn_load_amx);
    a.emit_bl(fn_verify_gprs);
    a.emit_b(lbl_yield);

    // --- CMD 3: Hot torture step: verify active 5 KiB + GPRs, rotate + reload (x inner_rounds) ---
    a.bind(lbl_cmd3);
    a.emit(insn_ldr_uoff64(17, 25, MB_INNER_ROUNDS as u32)); // X17 = remaining inner rounds
    a.bind(lbl_cmd3_inner);
    a.emit_bl(fn_dump_amx);
    a.emit_bl(fn_verify_match);
    a.emit_bl(fn_verify_gprs);
    a.emit(insn_add_imm12(16, 16, APPLE_AMX_TOTAL_REGS as u32));
    a.emit_bl(fn_rotate_canary);
    a.emit_bl(fn_load_amx);
    a.emit(insn_sub_imm12(17, 17, 1));
    a.emit_cbnz(17, lbl_cmd3_inner);
    a.bind(lbl_cmd3_done);
    a.emit_b(lbl_yield);

    // --- CMD 4: Verify active 5 KiB + GPRs without rotating ---
    a.bind(lbl_cmd4);
    a.emit_bl(fn_dump_amx);
    a.emit_bl(fn_verify_match);
    a.emit_bl(fn_verify_gprs);
    a.emit(insn_add_imm12(16, 16, APPLE_AMX_TOTAL_REGS as u32));
    a.emit_b(lbl_yield);

    // --- CMD 5: AMX_CLR quiescent barrier + GPR check ---
    a.bind(lbl_cmd5);
    a.emit(AMX_CLR_INSN);
    a.emit_bl(fn_verify_gprs);
    a.emit_b(lbl_yield);

    // --- Yield back to host VMM via HVC #0 (SMCCC 0xC300_0001) ---
    a.bind(lbl_yield);
    a.emit(insn_mrs(1, SYS_IMP_APL_AMX_STATE_T));
    a.emit(insn_str_uoff64(1, 25, MB_OUT_AMX_STATE_T as u32));
    a.emit(insn_str_uoff64(15, 25, MB_OUT_MISMATCHES as u32));
    a.emit(insn_str_uoff64(16, 25, MB_OUT_REGS_CHECKED as u32));
    a.emit(insn_add_imm12(27, 27, 1));
    a.emit(insn_str_uoff64(27, 25, MB_OUT_ROUNDS_DONE as u32));
    // X0 = 0xC300_0001 (HVC function ID)
    a.emit(insn_orr_reg_lsl(0, 31, 26, 0));
    a.emit(INSN_HVC0);
    a.emit_b(lbl_loop);

    // ========================================================================
    // Leaf subroutine: fn_load_amx (loads X0..7, Y0..7, Z0..63 from Page 1 X23)
    // Clobbers: X1, X2, X3
    // ========================================================================
    a.bind(fn_load_amx);
    a.emit(insn_orr_reg_lsl(1, 31, 23, 0)); // X1 = Page 1 ptr
    // X0..X7
    a.emit(insn_movz(2, 0, 0));
    let ldx_loop = a.new_label();
    a.bind(ldx_loop);
    a.emit(insn_orr_reg_lsl(3, 1, 2, 56));
    a.emit(amx_ldx(3));
    a.emit(insn_add_imm12(1, 1, 64));
    a.emit(insn_add_imm12(2, 2, 1));
    a.emit(insn_cmp_imm12(2, 8));
    a.emit_blo(ldx_loop);
    // Y0..Y7
    a.emit(insn_movz(2, 0, 0));
    let ldy_loop = a.new_label();
    a.bind(ldy_loop);
    a.emit(insn_orr_reg_lsl(3, 1, 2, 56));
    a.emit(amx_ldy(3));
    a.emit(insn_add_imm12(1, 1, 64));
    a.emit(insn_add_imm12(2, 2, 1));
    a.emit(insn_cmp_imm12(2, 8));
    a.emit_blo(ldy_loop);
    // Z0..Z63
    a.emit(insn_movz(2, 0, 0));
    let ldz_loop = a.new_label();
    a.bind(ldz_loop);
    a.emit(insn_orr_reg_lsl(3, 1, 2, 56));
    a.emit(amx_ldz(3));
    a.emit(insn_add_imm12(1, 1, 64));
    a.emit(insn_add_imm12(2, 2, 1));
    a.emit(insn_cmp_imm12(2, 64));
    a.emit_blo(ldz_loop);
    a.emit(INSN_RET);

    // ========================================================================
    // Leaf subroutine: fn_dump_amx (stores X0..7, Y0..7, Z0..63 to Page 2 X24)
    // Clobbers: X1, X2, X3
    // ========================================================================
    a.bind(fn_dump_amx);
    a.emit(insn_orr_reg_lsl(1, 31, 24, 0)); // X1 = Page 2 ptr
    // X0..X7
    a.emit(insn_movz(2, 0, 0));
    let stx_loop = a.new_label();
    a.bind(stx_loop);
    a.emit(insn_orr_reg_lsl(3, 1, 2, 56));
    a.emit(amx_stx(3));
    a.emit(insn_add_imm12(1, 1, 64));
    a.emit(insn_add_imm12(2, 2, 1));
    a.emit(insn_cmp_imm12(2, 8));
    a.emit_blo(stx_loop);
    // Y0..Y7
    a.emit(insn_movz(2, 0, 0));
    let sty_loop = a.new_label();
    a.bind(sty_loop);
    a.emit(insn_orr_reg_lsl(3, 1, 2, 56));
    a.emit(amx_sty(3));
    a.emit(insn_add_imm12(1, 1, 64));
    a.emit(insn_add_imm12(2, 2, 1));
    a.emit(insn_cmp_imm12(2, 8));
    a.emit_blo(sty_loop);
    // Z0..Z63
    a.emit(insn_movz(2, 0, 0));
    let stz_loop = a.new_label();
    a.bind(stz_loop);
    a.emit(insn_orr_reg_lsl(3, 1, 2, 56));
    a.emit(amx_stz(3));
    a.emit(insn_add_imm12(1, 1, 64));
    a.emit(insn_add_imm12(2, 2, 1));
    a.emit(insn_cmp_imm12(2, 64));
    a.emit_blo(stz_loop);
    a.emit(INSN_RET);

    // ========================================================================
    // Leaf subroutine: fn_verify_match (compares 640 u64s of Page 1 vs Page 2)
    // Adds differing word count into X15. Clobbers: X1..X6
    // ========================================================================
    a.bind(fn_verify_match);
    a.emit(insn_orr_reg_lsl(1, 31, 23, 0));
    a.emit(insn_orr_reg_lsl(2, 31, 24, 0));
    a.emit(insn_movz(3, AMX_FILE_U64_WORDS as u16, 0));
    let cmp_loop = a.new_label();
    a.bind(cmp_loop);
    a.emit(insn_ldr_post8(4, 1));
    a.emit(insn_ldr_post8(5, 2));
    a.emit(insn_cmp_reg(4, 5));
    a.emit(insn_cset_ne(6));
    a.emit(insn_add_reg(15, 15, 6));
    a.emit(insn_sub_imm12(3, 3, 1));
    a.emit_cbnz(3, cmp_loop);
    a.emit(INSN_RET);

    // ========================================================================
    // Leaf subroutine: fn_verify_zero (checks all 640 u64s of Page 2 == 0)
    // Adds non-zero word count into X15. Clobbers: X2..X6
    // ========================================================================
    a.bind(fn_verify_zero);
    a.emit(insn_orr_reg_lsl(2, 31, 24, 0));
    a.emit(insn_movz(3, AMX_FILE_U64_WORDS as u16, 0));
    let zero_loop = a.new_label();
    a.bind(zero_loop);
    a.emit(insn_ldr_post8(5, 2));
    a.emit(insn_cmp_imm12(5, 0));
    a.emit(insn_cset_ne(6));
    a.emit(insn_add_reg(15, 15, 6));
    a.emit(insn_sub_imm12(3, 3, 1));
    a.emit_cbnz(3, zero_loop);
    a.emit(INSN_RET);

    // ========================================================================
    // Leaf subroutine: fn_verify_gprs (checks X19..X22 vs mailbox Page 3 [+32..+64])
    // Adds differing GPR count into X15. Clobbers: X4, X6
    // ========================================================================
    a.bind(fn_verify_gprs);
    for (reg, off) in [
        (19u32, MB_EXPECTED_GPR0),
        (20u32, MB_EXPECTED_GPR1),
        (21u32, MB_EXPECTED_GPR2),
        (22u32, MB_EXPECTED_GPR3),
    ] {
        a.emit(insn_ldr_uoff64(4, 25, off as u32));
        a.emit(insn_cmp_reg(reg, 4));
        a.emit(insn_cset_ne(6));
        a.emit(insn_add_reg(15, 15, 6));
    }
    a.emit(INSN_RET);

    // ========================================================================
    // Leaf subroutine: fn_rotate_canary (xorshift64 over all 640 u64s in Page 1)
    // Ensures every round uses fresh, never-repeated 5,120 B AMX entropy!
    // Clobbers: X1, X3, X4
    // ========================================================================
    a.bind(fn_rotate_canary);
    a.emit(insn_orr_reg_lsl(1, 31, 23, 0));
    a.emit(insn_movz(3, AMX_FILE_U64_WORDS as u16, 0));
    let rot_loop = a.new_label();
    a.bind(rot_loop);
    a.emit(insn_ldr_uoff64(4, 1, 0));
    a.emit(insn_eor_reg_lsl(4, 4, 4, 13));
    a.emit(insn_eor_reg_lsr(4, 4, 4, 7));
    a.emit(insn_eor_reg_lsl(4, 4, 4, 17));
    a.emit(insn_str_post8(4, 1));
    a.emit(insn_sub_imm12(3, 3, 1));
    a.emit_cbnz(3, rot_loop);
    a.emit(INSN_RET);

    let mut code = a.finish();
    // Pad to EL1_SYNC_SPX_VECTOR_OFFSET (`0xA00` = word 640) and install sync trap handler.
    let vec_word = EL1_SYNC_SPX_VECTOR_OFFSET / 4;
    assert!(code.len() <= vec_word, "AMX payload exceeded VBAR offset");
    code.resize(vec_word, 0xd503_201f); // NOP pad
    // Sync EL1h trap handler at VBAR + 0x200:
    // Save ESR_EL1, ELR_EL1, FAR_EL1 into Page 3 mailbox (+80, +88, +96), set mismatches=0xBAD1, HVC #0!
    code.extend_from_slice(&[
        insn_movz(25, 0xc000, 0),
        insn_movk(25, 0x4000, 1),
        insn_mrs(1, SYS_ESR_EL1),
        insn_str_uoff64(1, 25, MB_OUT_TRAP_ESR as u32),
        insn_mrs(2, SYS_ELR_EL1),
        insn_str_uoff64(2, 25, MB_OUT_TRAP_ELR as u32),
        insn_mrs(3, SYS_FAR_EL1),
        insn_str_uoff64(3, 25, MB_OUT_TRAP_FAR as u32),
        insn_movz(15, 0xbad1, 0),
        insn_str_uoff64(15, 25, MB_OUT_MISMATCHES as u32),
        insn_movz(0, (EL1_HVC_EXIT_FUNC_ID & 0xffff) as u16, 0),
        insn_movk(0, ((EL1_HVC_EXIT_FUNC_ID >> 16) & 0xffff) as u16, 1),
        INSN_HVC0,
        0x1400_0000, // b .
    ]);
    let _ = EL1_VBAR_IPA;
    code
}

/// Packs AArch64 instruction words into little-endian machine-code bytes.
#[must_use]
pub fn encode_insns_le(insns: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(insns.len() * 4);
    for &w in insns {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

// ============================================================================
// Configuration, report, and error types
// ============================================================================

/// Configuration for the live `/dev/kvm` KVM-AMX canary-leak torture test.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AmxTortureConfig {
    /// Total 512-bit AMX register canary verifications to execute across isolated KVM VMs.
    /// Default fast = `240_000` (`< 0.5 s`); `--torture` = `10_000_000` (`10^7`).
    pub total_iterations: u64,
    /// Number of in-guest AMX verify+rotate cycles per `KVM_RUN` VM switch (`1` = switch on
    /// every single 5 KiB verification; higher values pack extra in-guest AMX churn per switch).
    pub inner_rounds_per_switch: u64,
    /// Number of isolated KVM VMs instantiated concurrently (`2` or `4`; default `4`).
    pub vm_count: usize,
    /// Run a live 1-bit fault-injection self-test verifying the EL1 detector catches leaks.
    pub run_negative_self_test: bool,
}

impl Default for AmxTortureConfig {
    fn default() -> Self {
        Self::fast()
    }
}

impl AmxTortureConfig {
    /// Fast configuration scaled cleanly for `< 5 s` execution (actually `~0.1 s` on M2).
    #[must_use]
    pub const fn fast() -> Self {
        Self {
            total_iterations: DEFAULT_FAST_ITERATIONS,
            inner_rounds_per_switch: 1,
            vm_count: 4,
            run_negative_self_test: true,
        }
    }

    /// Full `10^7` (`10,000,000`) iteration `--torture` configuration!
    #[must_use]
    pub const fn full_torture() -> Self {
        Self {
            total_iterations: FULL_TORTURE_ITERATIONS,
            inner_rounds_per_switch: 1,
            vm_count: 4,
            run_negative_self_test: true,
        }
    }
}

/// Comprehensive live telemetry & proof summary returned by [`run_amx_canary_torture`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AmxTortureReport {
    pub vm_count: usize,
    pub aurora_amx_enabled_all_vms: bool,
    pub smccc_filter_active_all_vms: bool,
    pub fresh_vm_zero_leak_verified: bool,
    pub same_core_ecore_cpu: Option<usize>,
    pub same_core_pcore_cpu: Option<usize>,
    pub quiescent_amx_clr_zero_verified: bool,
    pub negative_1bit_detector_verified: bool,
    pub total_amx_reg_iterations: u64,
    pub total_kvm_vm_switches: u64,
    pub total_gpr_checks: u64,
    pub total_amx_bytes_verified: u64,
    pub cross_vm_leaks: u64,
    pub elapsed_ns: u64,
    pub agx_audit: AgxImpactReport,
}

impl AmxTortureReport {
    /// Returns `true` iff every security, isolation, and `0 B` AGX GPU invariant passed.
    #[must_use]
    pub const fn passed(&self) -> bool {
        self.aurora_amx_enabled_all_vms
            && self.fresh_vm_zero_leak_verified
            && self.quiescent_amx_clr_zero_verified
            && self.cross_vm_leaks == 0
            && self.agx_audit.is_zero_impact()
    }
}

/// Errors produced by live `/dev/kvm` AMX canary-leak torture execution.
#[derive(Debug)]
pub enum AmxTortureError {
    KvmUnavailable(io::Error),
    InvalidConfig(&'static str),
    AmxUnavailable { vm_id: usize, vendor_hyp_bmap2: u64 },
    SmcccFilterUnsupported { vm_id: usize },
    Ioctl { op: &'static str, source: io::Error },
    Mmap(io::Error),
    Arena(cow_fork::ArenaError),
    UnexpectedExit { vm_id: usize, exit_reason: u32 },
    CanaryLeakDetected {
        phase: &'static str,
        vm_id: usize,
        round: u64,
        mismatches: u64,
        amx_state_t: u64,
    },
    NegativeSelfTestFailed { expected_mismatches: u64, actual_mismatches: u64 },
}

impl From<cow_fork::ArenaError> for AmxTortureError {
    fn from(err: cow_fork::ArenaError) -> Self {
        Self::Arena(err)
    }
}

impl fmt::Display for AmxTortureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::KvmUnavailable(e) => write!(f, "/dev/kvm unavailable: {e}"),
            Self::InvalidConfig(msg) => write!(f, "invalid AMX torture config: {msg}"),
            Self::AmxUnavailable {
                vm_id,
                vendor_hyp_bmap2,
            } => write!(
                f,
                "VM {vm_id}: Aurora Apple AMX bit 29 unavailable (VENDOR_HYP_BMAP_2=0x{vendor_hyp_bmap2:016x})"
            ),
            Self::SmcccFilterUnsupported { vm_id } => {
                write!(f, "VM {vm_id}: KVM_ARM_VM_SMCCC_FILTER unavailable")
            }
            Self::Ioctl { op, source } => write!(f, "KVM ioctl {op} failed: {source}"),
            Self::Mmap(e) => write!(f, "vCPU kvm_run mmap failed: {e}"),
            Self::Arena(e) => write!(f, "guest memory arena error: {e}"),
            Self::UnexpectedExit { vm_id, exit_reason } => {
                write!(f, "VM {vm_id}: unexpected KVM_RUN exit_reason={exit_reason}")
            }
            Self::CanaryLeakDetected {
                phase,
                vm_id,
                round,
                mismatches,
                amx_state_t,
            } => write!(
                f,
                "CROSS-VM REGISTER LEAK DETECTED in {phase}: vm={vm_id} round={round} mismatches={mismatches} amx_state_t=0x{amx_state_t:x}"
            ),
            Self::NegativeSelfTestFailed {
                expected_mismatches,
                actual_mismatches,
            } => write!(
                f,
                "1-bit leak detector self-test failed: expected {expected_mismatches} mismatches, got {actual_mismatches}"
            ),
        }
    }
}

impl std::error::Error for AmxTortureError {}

// ============================================================================
// Isolated 36-bit IPA KVM-AMX Canary VM
// ============================================================================

struct VcpuRunMap {
    ptr: NonNull<u8>,
    len: usize,
}

impl VcpuRunMap {
    fn new(vcpu_fd: RawFd, len: usize) -> Result<Self, AmxTortureError> {
        // SAFETY: Valid vCPU fd and size returned by KVM_GET_VCPU_MMAP_SIZE.
        let raw = unsafe {
            mmap(
                ptr::null_mut(),
                len,
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                vcpu_fd,
                0,
            )
        };
        if raw == map_failed() {
            return Err(AmxTortureError::Mmap(io::Error::last_os_error()));
        }
        let ptr = NonNull::new(raw.cast::<u8>())
            .ok_or_else(|| AmxTortureError::Mmap(io::Error::other("mmap returned null")))?;
        Ok(Self { ptr, len })
    }

    fn read_snapshot(&self) -> KvmRun {
        // SAFETY: Page-aligned `kvm_run` mapping covering at least `size_of::<KvmRun>()`.
        unsafe { ptr::read_volatile(self.ptr.as_ptr().cast::<KvmRun>()) }
    }
}

impl Drop for VcpuRunMap {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` and `self.len` came from `VcpuRunMap::new`.
        unsafe {
            let _ = munmap(self.ptr.as_ptr().cast(), self.len);
        }
    }
}

#[inline]
const fn slot_to_kvm_region(desc: KvmSlotDescriptor) -> KvmUserspaceMemoryRegion {
    KvmUserspaceMemoryRegion::new(
        desc.slot,
        desc.flags,
        desc.guest_phys_addr,
        desc.memory_size,
        desc.userspace_addr,
    )
}

fn set_one_reg(vcpu_fd: RawFd, id: u64, value: u64, op: &'static str) -> Result<(), AmxTortureError> {
    let mut reg = KvmOneReg::from_ref_u64(id, &value);
    ioctl_ptr(vcpu_fd, KVM_SET_ONE_REG, &mut reg)
        .map(|_| ())
        .map_err(|source| AmxTortureError::Ioctl { op, source })
}

fn get_one_reg(vcpu_fd: RawFd, id: u64, op: &'static str) -> Result<u64, AmxTortureError> {
    let mut value = 0u64;
    let mut reg = KvmOneReg::from_mut_u64(id, &mut value);
    ioctl_ptr(vcpu_fd, KVM_GET_ONE_REG, &mut reg)
        .map(|_| value)
        .map_err(|source| AmxTortureError::Ioctl { op, source })
}

struct AmxCanaryVm {
    vm_id: usize,
    _vm_fd: OwnedFd,
    vcpu_fd: OwnedFd,
    run_map: VcpuRunMap,
    arena: GuestMemoryArena,
    aurora_amx_enabled: bool,
    smccc_filter_active: bool,
}

#[derive(Clone, Copy, Debug)]
struct CmdResult {
    amx_state_t: u64,
    mismatches: u64,
    regs_checked: u64,
    rounds_done: u64,
}

impl AmxCanaryVm {
    fn create(
        vm_id: usize,
        kvm_fd: RawFd,
        vm_type: u64,
        vcpu_mmap_size: usize,
        cap_dirty_protect2: bool,
        code_bytes: &[u8],
    ) -> Result<Self, AmxTortureError> {
        let raw_vm = ioctl_arg(kvm_fd, KVM_CREATE_VM, vm_type as c_ulong).map_err(|source| {
            AmxTortureError::Ioctl {
                op: "KVM_CREATE_VM(36)",
                source,
            }
        })?;
        // SAFETY: Successful `KVM_CREATE_VM` returns an owned VM fd.
        let vm_fd = unsafe { OwnedFd::from_raw_fd(raw_vm) };

        if cap_dirty_protect2 {
            let mut cap = KvmEnableCap::manual_dirty_log_protect2();
            ioctl_ptr(vm_fd.as_raw_fd(), KVM_ENABLE_CAP, &mut cap).map_err(|source| {
                AmxTortureError::Ioctl {
                    op: "KVM_ENABLE_CAP(MANUAL_DIRTY_LOG_PROTECT2)",
                    source,
                }
            })?;
        }

        let filter = KvmSmcccFilter::forward_to_user(EL1_HVC_EXIT_FUNC_ID, 1);
        let mut attr = KvmDeviceAttr::new(
            KVM_ARM_VM_SMCCC_CTRL,
            KVM_ARM_VM_SMCCC_FILTER,
            ptr::from_ref(&filter).addr() as u64,
        );
        let smccc_filter_active =
            ioctl_ptr(vm_fd.as_raw_fd(), KVM_SET_DEVICE_ATTR, &mut attr).is_ok();
        if !smccc_filter_active {
            return Err(AmxTortureError::SmcccFilterUnsupported { vm_id });
        }

        let mut arena = GuestMemoryArena::new(TORTURE_VM_PAGES * PAGE_SIZE)?;
        arena.cow_ram_mut().write_bytes(0, code_bytes)?;

        // Seed unique high-entropy 5,120 B AMX canary in Page 1 and 4 unique GPR canaries in Page 3.
        let canary_bytes = generate_vm_canary_bytes(vm_id);
        arena
            .cow_ram_mut()
            .write_bytes(PAGE1_EXPECTED_OFFSET, &canary_bytes)?;

        for g in 0..4usize {
            let gpr_canary = splitmix64(
                0xA11C_E000_0000_0001u64
                    .wrapping_add((vm_id as u64) << 40)
                    .wrapping_add(g as u64),
            );
            arena.cow_ram_mut().write_bytes(
                PAGE3_MAILBOX_OFFSET + MB_EXPECTED_GPR0 + g * 8,
                &gpr_canary.to_le_bytes(),
            )?;
        }
        // Seed Stage-1 L2 identity page table at Page 4 (`0x4001_0000`):
        // L2 index 32 (`0x4000_0000 >> 25`) -> 32 MiB Normal Write-Back Cacheable block.
        let l2_idx = (IPA_COW_RAM_BASE >> 25) as usize;
        arena.cow_ram_mut().write_bytes(
            PAGE4_PTABLE_OFFSET + l2_idx * 8,
            &EL1_L2_BLOCK_0X4000_0000.to_le_bytes(),
        )?;
        fence(Ordering::SeqCst);

        let mut rw_region = slot_to_kvm_region(arena.cow_ram().kvm_slot_descriptor());
        let slot_id = rw_region.slot;
        ioctl_ptr(vm_fd.as_raw_fd(), KVM_SET_USER_MEMORY_REGION, &mut rw_region).map_err(
            |source| AmxTortureError::Ioctl {
                op: "KVM_SET_USER_MEMORY_REGION",
                source,
            },
        )?;

        if cap_dirty_protect2 {
            let mut init_dirty = DirtyBitmap::new();
            let mut init_log = KvmDirtyLog::from_bitmap(slot_id, init_dirty.words_mut());
            let _ = ioctl_ptr(vm_fd.as_raw_fd(), KVM_GET_DIRTY_LOG, &mut init_log);
            init_dirty.mask_to_pages(TORTURE_VM_PAGES);
            if init_dirty.any() {
                let mut clear_log = KvmClearDirtyLog::from_bitmap(
                    slot_id,
                    0,
                    TORTURE_VM_PAGES as u32,
                    init_dirty.words_mut(),
                );
                let _ = ioctl_ptr(vm_fd.as_raw_fd(), KVM_CLEAR_DIRTY_LOG, &mut clear_log);
            }
        }

        let raw_vcpu = ioctl_arg(vm_fd.as_raw_fd(), KVM_CREATE_VCPU, 0).map_err(|source| {
            AmxTortureError::Ioctl {
                op: "KVM_CREATE_VCPU(0)",
                source,
            }
        })?;
        // SAFETY: Successful `KVM_CREATE_VCPU` returns an owned vCPU fd.
        let vcpu_fd = unsafe { OwnedFd::from_raw_fd(raw_vcpu) };
        let run_map = VcpuRunMap::new(vcpu_fd.as_raw_fd(), vcpu_mmap_size)?;

        let mut target = KvmVcpuInit::default();
        ioctl_ptr(vm_fd.as_raw_fd(), KVM_ARM_PREFERRED_TARGET, &mut target).map_err(|source| {
            AmxTortureError::Ioctl {
                op: "KVM_ARM_PREFERRED_TARGET",
                source,
            }
        })?;
        ioctl_ptr(vcpu_fd.as_raw_fd(), KVM_ARM_VCPU_INIT, &mut target).map_err(|source| {
            AmxTortureError::Ioctl {
                op: "KVM_ARM_VCPU_INIT",
                source,
            }
        })?;

        // Enable Aurora Apple AMX passthrough bit 29 BEFORE first KVM_RUN.
        let mut bmap2 = get_one_reg(
            vcpu_fd.as_raw_fd(),
            KVM_REG_ARM_VENDOR_HYP_BMAP_2,
            "KVM_GET_ONE_REG(VENDOR_HYP_BMAP_2)",
        )
        .unwrap_or(0);
        if (bmap2 & KVM_REG_ARM_VENDOR_HYP_MASK_AURORA_APPLE_AMX) == 0 {
            let desired = bmap2 | KVM_REG_ARM_VENDOR_HYP_MASK_AURORA_APPLE_AMX;
            let _ = set_one_reg(
                vcpu_fd.as_raw_fd(),
                KVM_REG_ARM_VENDOR_HYP_BMAP_2,
                desired,
                "KVM_SET_ONE_REG(VENDOR_HYP_BMAP_2)",
            );
            bmap2 = get_one_reg(
                vcpu_fd.as_raw_fd(),
                KVM_REG_ARM_VENDOR_HYP_BMAP_2,
                "KVM_GET_ONE_REG(VENDOR_HYP_BMAP_2)",
            )
            .unwrap_or(0);
        }
        let aurora_amx_enabled = (bmap2 & KVM_REG_ARM_VENDOR_HYP_MASK_AURORA_APPLE_AMX) != 0;
        if !aurora_amx_enabled {
            return Err(AmxTortureError::AmxUnavailable {
                vm_id,
                vendor_hyp_bmap2: bmap2,
            });
        }

        // Program EL1h bare-metal entry state (SP_EL1 at top of Page 3 = 0x4001_0000).
        let sp_top = IPA_COW_RAM_BASE + 4 * (PAGE_SIZE as u64);
        let vfd = vcpu_fd.as_raw_fd();
        set_one_reg(vfd, KVM_REG_ARM64_CORE_PSTATE, PSTATE_EL1H_DAIF, "PSTATE")?;
        set_one_reg(vfd, KVM_REG_ARM64_CORE_SP_EL1, sp_top, "SP_EL1")?;
        set_one_reg(vfd, KVM_REG_ARM64_CORE_SP_EL0, sp_top, "SP_EL0")?;
        set_one_reg(vfd, KVM_REG_ARM64_CORE_ELR_EL1, 0, "ELR_EL1")?;
        for r in 0..31u64 {
            set_one_reg(vfd, kvm_reg_arm64_core_x(r), 0, "Xn")?;
        }
        set_one_reg(vfd, KVM_REG_ARM64_CORE_PC, IPA_COW_RAM_BASE, "PC")?;

        Ok(Self {
            vm_id,
            _vm_fd: vm_fd,
            vcpu_fd,
            run_map,
            arena,
            aurora_amx_enabled,
            smccc_filter_active,
        })
    }

    fn write_mailbox_u64(&mut self, field_offset: usize, value: u64) -> Result<(), AmxTortureError> {
        let page = self.arena.cow_ram_mut().page_mut_untracked(3)?;
        page[field_offset..field_offset + 8].copy_from_slice(&value.to_le_bytes());
        Ok(())
    }

    fn read_mailbox_u64(&self, field_offset: usize) -> Result<u64, AmxTortureError> {
        let bytes = self
            .arena
            .cow_ram()
            .read_bytes(PAGE3_MAILBOX_OFFSET + field_offset, 8)?;
        let mut arr = [0u8; 8];
        arr.copy_from_slice(bytes);
        Ok(u64::from_le_bytes(arr))
    }

    /// Flips a single bit in Page 1's expected canary buffer (used for 1-bit detector self-test).
    fn flip_expected_canary_bit(&mut self, byte_offset: usize, bit_mask: u8) -> Result<(), AmxTortureError> {
        let page = self.arena.cow_ram_mut().page_mut_untracked(1)?;
        page[byte_offset] ^= bit_mask;
        fence(Ordering::SeqCst);
        Ok(())
    }

    /// Executes one mailbox command via a single `KVM_RUN` ioctl (zero `ONE_REG` overhead).
    fn exec_cmd(&mut self, cmd: u64, inner_rounds: u64) -> Result<CmdResult, AmxTortureError> {
        self.write_mailbox_u64(MB_CMD, cmd)?;
        self.write_mailbox_u64(MB_INNER_ROUNDS, inner_rounds)?;
        fence(Ordering::SeqCst);

        let vfd = self.vcpu_fd.as_raw_fd();
        loop {
            match ioctl_arg(vfd, KVM_RUN, 0) {
                Ok(_) => {}
                Err(err)
                    if matches!(
                        err.kind(),
                        io::ErrorKind::Interrupted | io::ErrorKind::WouldBlock
                    ) =>
                {
                    continue;
                }
                Err(source) => {
                    return Err(AmxTortureError::Ioctl {
                        op: "KVM_RUN",
                        source,
                    });
                }
            }
            let run = self.run_map.read_snapshot();
            match run.exit_reason {
                KVM_EXIT_INTR => continue,
                KVM_EXIT_HYPERCALL => break,
                other => {
                    return Err(AmxTortureError::UnexpectedExit {
                        vm_id: self.vm_id,
                        exit_reason: other,
                    });
                }
            }
        }

        fence(Ordering::SeqCst);
        let trap_esr = self.read_mailbox_u64(MB_OUT_TRAP_ESR)?;
        if trap_esr != 0 {
            let trap_elr = self.read_mailbox_u64(MB_OUT_TRAP_ELR)?;
            let trap_far = self.read_mailbox_u64(MB_OUT_TRAP_FAR)?;
            return Err(AmxTortureError::Ioctl {
                op: "EL1_SYNC_TRAP",
                source: io::Error::other(format!(
                    "vm={} cmd={} ESR_EL1=0x{trap_esr:016x} ELR_EL1=0x{trap_elr:016x} FAR_EL1=0x{trap_far:016x}",
                    self.vm_id, cmd
                )),
            });
        }
        Ok(CmdResult {
            amx_state_t: self.read_mailbox_u64(MB_OUT_AMX_STATE_T)?,
            mismatches: self.read_mailbox_u64(MB_OUT_MISMATCHES)?,
            regs_checked: self.read_mailbox_u64(MB_OUT_REGS_CHECKED)?,
            rounds_done: self.read_mailbox_u64(MB_OUT_ROUNDS_DONE)?,
        })
    }

    /// Reads the raw `5,120 B` captured AMX dump buffer from Page 2.
    fn captured_amx_dump(&self) -> Result<&[u8], AmxTortureError> {
        Ok(self
            .arena
            .cow_ram()
            .read_bytes(PAGE2_CAPTURED_OFFSET, APPLE_AMX_REGS_SIZE)?)
    }
}

#[inline]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn generate_vm_canary_bytes(vm_id: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(APPLE_AMX_REGS_SIZE);
    let base_seed = 0x5EED_F110_C0DE_0001u64.wrapping_add((vm_id as u64 + 1).wrapping_mul(0x0101_0101_0101_0101));
    for word_idx in 0..AMX_FILE_U64_WORDS {
        let mut val = splitmix64(base_seed.wrapping_add(word_idx as u64));
        // Ensure non-zero word so xorshift64 rotation never hits the zero fixed point.
        if val == 0 {
            val = 0xA5A5_5A5A_1234_5678 ^ ((vm_id as u64) + 1);
        }
        out.extend_from_slice(&val.to_le_bytes());
    }
    out
}

// ============================================================================
// Public Torture Runner
// ============================================================================

/// Executes the live bare-metal Apple Silicon M2 `/dev/kvm` KVM-AMX canary-leak torture test.
pub fn run_amx_canary_torture(config: AmxTortureConfig) -> Result<AmxTortureReport, AmxTortureError> {
    if config.total_iterations < APPLE_AMX_TOTAL_REGS as u64 {
        return Err(AmxTortureError::InvalidConfig(
            "total_iterations must be at least 80 (one full 5 KiB AMX register file)",
        ));
    }
    if config.inner_rounds_per_switch == 0 {
        return Err(AmxTortureError::InvalidConfig(
            "inner_rounds_per_switch must be >= 1",
        ));
    }
    if !(2..=4).contains(&config.vm_count) {
        return Err(AmxTortureError::InvalidConfig("vm_count must be 2..=4"));
    }

    let proc_before = ProcessGpuAudit::capture();
    let host_before = HostAgxSysfsSnapshot::capture();
    let t0 = Instant::now();

    // Open & validate /dev/kvm capabilities.
    let kvm_file = OpenOptions::new()
        .read(true)
        .write(true)
        .open("/dev/kvm")
        .map_err(|err| {
            if matches!(
                err.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::PermissionDenied
            ) || matches!(err.raw_os_error(), Some(1 | 2 | 13))
            {
                AmxTortureError::KvmUnavailable(err)
            } else {
                AmxTortureError::Ioctl {
                    op: "open(/dev/kvm)",
                    source: err,
                }
            }
        })?;
    let kvm_fd: OwnedFd = kvm_file.into();

    let api_ver = ioctl_arg(kvm_fd.as_raw_fd(), KVM_GET_API_VERSION, 0).map_err(|source| {
        AmxTortureError::Ioctl {
            op: "KVM_GET_API_VERSION",
            source,
        }
    })? as u32;
    if api_ver != KVM_API_VERSION {
        return Err(AmxTortureError::InvalidConfig("unexpected KVM API version"));
    }

    let ipa_bits = ioctl_arg(
        kvm_fd.as_raw_fd(),
        KVM_CHECK_EXTENSION,
        c_ulong::from(KVM_CAP_ARM_VM_IPA_SIZE),
    )
    .map_err(|source| AmxTortureError::Ioctl {
        op: "KVM_CAP_ARM_VM_IPA_SIZE",
        source,
    })? as u64;
    let vm_type = kvm_vm_type_m2(ipa_bits)
        .ok_or(AmxTortureError::InvalidConfig("unsupported M2 IPA width"))?;
    let vcpu_mmap_size = ioctl_arg(kvm_fd.as_raw_fd(), KVM_GET_VCPU_MMAP_SIZE, 0).map_err(|source| {
        AmxTortureError::Ioctl {
            op: "KVM_GET_VCPU_MMAP_SIZE",
            source,
        }
    })? as usize;
    let cap_dirty_protect2 = ioctl_arg(
        kvm_fd.as_raw_fd(),
        KVM_CHECK_EXTENSION,
        c_ulong::from(KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2),
    )
    .unwrap_or(0)
        > 0;

    let code_bytes = encode_insns_le(&build_amx_canary_el1_payload());
    let mut vms = Vec::with_capacity(config.vm_count);
    for vm_id in 0..config.vm_count {
        vms.push(AmxCanaryVm::create(
            vm_id,
            kvm_fd.as_raw_fd(),
            vm_type,
            vcpu_mmap_size,
            cap_dirty_protect2,
            &code_bytes,
        )?);
    }

    let aurora_amx_enabled_all_vms = vms.iter().all(|v| v.aurora_amx_enabled);
    let smccc_filter_active_all_vms = vms.iter().all(|v| v.smccc_filter_active);

    let mut total_amx_reg_iterations: u64 = 0;
    let mut total_kvm_vm_switches: u64 = 0;
    let mut total_gpr_checks: u64 = 0;

    // ------------------------------------------------------------------------
    // Phase 1: Fresh-VM Zero-Leak Proof on the EXACT SAME physical P-core!
    // VM 0 loads active 5 KiB canary -> exits ACTIVE -> fresh VM 1..N run
    // AMX_SET + immediate STX/STY/STZ on the same core -> must see 5,120 B of 0!
    // ------------------------------------------------------------------------
    let same_core_pcore_cpu = try_pin_current_thread(4);

    let r0_load = vms[0].exec_cmd(CMD_LOAD_CANARY_ACTIVE, 1)?;
    total_kvm_vm_switches += 1;
    total_gpr_checks += 4;
    if is_amx_quiescent(r0_load.amx_state_t) || r0_load.mismatches != 0 {
        restore_all_cpus_affinity();
        return Err(AmxTortureError::CanaryLeakDetected {
            phase: "phase1_vm0_load_active",
            vm_id: 0,
            round: 0,
            mismatches: r0_load.mismatches.max(1),
            amx_state_t: r0_load.amx_state_t,
        });
    }

    for (vm_idx, vm) in vms.iter_mut().enumerate().skip(1) {
        let r_fresh = vm.exec_cmd(CMD_SET_AND_VERIFY_ZERO, 1)?;
        total_kvm_vm_switches += 1;
        total_amx_reg_iterations += r_fresh.regs_checked;
        total_gpr_checks += 4;
        if r_fresh.mismatches != 0
            || is_amx_quiescent(r_fresh.amx_state_t)
            || !vm.captured_amx_dump()?.iter().all(|&b| b == 0)
        {
            restore_all_cpus_affinity();
            return Err(AmxTortureError::CanaryLeakDetected {
                phase: "phase1_fresh_vm_zero_leak",
                vm_id: vm_idx,
                round: 0,
                mismatches: r_fresh.mismatches.max(1),
                amx_state_t: r_fresh.amx_state_t,
            });
        }
        // Load each sibling VM's own distinct 5 KiB canary (leaving it ACTIVE).
        let r_load = vm.exec_cmd(CMD_LOAD_CANARY_ACTIVE, 1)?;
        total_kvm_vm_switches += 1;
        total_gpr_checks += 4;
        if r_load.mismatches != 0 || is_amx_quiescent(r_load.amx_state_t) {
            restore_all_cpus_affinity();
            return Err(AmxTortureError::CanaryLeakDetected {
                phase: "phase1_sibling_load_active",
                vm_id: vm_idx,
                round: 0,
                mismatches: r_load.mismatches.max(1),
                amx_state_t: r_load.amx_state_t,
            });
        }
    }
    let fresh_vm_zero_leak_verified = true;

    // ------------------------------------------------------------------------
    // Phase 2: Negative 1-Bit Leak-Detector Self-Test
    // Flip 1 bit in VM 0's expected canary -> prove EL1 detects mismatches == 1,
    // then flip back and prove mismatches == 0!
    // ------------------------------------------------------------------------
    let mut negative_1bit_detector_verified = false;
    if config.run_negative_self_test {
        vms[0].flip_expected_canary_bit(2049, 0x04)?; // 1 bit inside Z16!
        let r_bad = vms[0].exec_cmd(CMD_VERIFY_ONLY_ACTIVE, 1)?;
        vms[0].flip_expected_canary_bit(2049, 0x04)?;
        if r_bad.mismatches != 1 {
            restore_all_cpus_affinity();
            return Err(AmxTortureError::NegativeSelfTestFailed {
                expected_mismatches: 1,
                actual_mismatches: r_bad.mismatches,
            });
        }
        let r_ok = vms[0].exec_cmd(CMD_VERIFY_ONLY_ACTIVE, 1)?;
        if r_ok.mismatches != 0 {
            restore_all_cpus_affinity();
            return Err(AmxTortureError::CanaryLeakDetected {
                phase: "phase2_post_self_test_restore",
                vm_id: 0,
                round: 0,
                mismatches: r_ok.mismatches,
                amx_state_t: r_ok.amx_state_t,
            });
        }
        total_kvm_vm_switches += 2;
        total_amx_reg_iterations += r_ok.regs_checked;
        total_gpr_checks += 8;
        negative_1bit_detector_verified = true;
    }

    // ------------------------------------------------------------------------
    // Phase 3: High-Frequency Active Cross-VM Torture Loop
    // Split remaining iterations cleanly across:
    //   3A: Same-core Avalanche P-core (CPU 4) ping-pong (45%)
    //   3B: Same-core Blizzard E-core (CPU 0) ping-pong (35%)
    //   3C: Cross-core SMP migration across CPUs 0..=7 (20%)
    // ------------------------------------------------------------------------
    let regs_per_switch = (APPLE_AMX_TOTAL_REGS as u64) * config.inner_rounds_per_switch;
    let remaining_iters = config
        .total_iterations
        .saturating_sub(total_amx_reg_iterations);
    let total_torture_switches = remaining_iters.div_ceil(regs_per_switch).max(8);

    let pcore_switches = (total_torture_switches * 45) / 100;
    let ecore_switches = (total_torture_switches * 35) / 100;
    let migrate_switches = total_torture_switches
        .saturating_sub(pcore_switches)
        .saturating_sub(ecore_switches);

    // 3A: Same-core P-core ping-pong (already pinned to CPU 4).
    for step in 0..pcore_switches {
        let vm_idx = (step as usize) % vms.len();
        let res = vms[vm_idx].exec_cmd(CMD_VERIFY_AND_ROTATE_ACTIVE, config.inner_rounds_per_switch)?;
        total_kvm_vm_switches += 1;
        total_amx_reg_iterations += res.regs_checked;
        total_gpr_checks += 4 * config.inner_rounds_per_switch;
        if res.mismatches != 0 || is_amx_quiescent(res.amx_state_t) || res.rounds_done == 0 {
            restore_all_cpus_affinity();
            return Err(AmxTortureError::CanaryLeakDetected {
                phase: "phase3a_pcore_same_core_pingpong",
                vm_id: vm_idx,
                round: step,
                mismatches: res.mismatches.max(1),
                amx_state_t: res.amx_state_t,
            });
        }
    }

    // 3B: Same-core Blizzard E-core ping-pong (CPU 0).
    let same_core_ecore_cpu = try_pin_current_thread(0);
    for step in 0..ecore_switches {
        let vm_idx = (step as usize) % vms.len();
        let res = vms[vm_idx].exec_cmd(CMD_VERIFY_AND_ROTATE_ACTIVE, config.inner_rounds_per_switch)?;
        total_kvm_vm_switches += 1;
        total_amx_reg_iterations += res.regs_checked;
        total_gpr_checks += 4 * config.inner_rounds_per_switch;
        if res.mismatches != 0 || is_amx_quiescent(res.amx_state_t) {
            restore_all_cpus_affinity();
            return Err(AmxTortureError::CanaryLeakDetected {
                phase: "phase3b_ecore_same_core_pingpong",
                vm_id: vm_idx,
                round: step,
                mismatches: res.mismatches.max(1),
                amx_state_t: res.amx_state_t,
            });
        }
    }

    // 3C: Cross-core SMP migration across all 8 Apple M2 cores (0..=7).
    let migration_stride = (migrate_switches / 16).max(1);
    for step in 0..migrate_switches {
        if step % migration_stride == 0 {
            let cpu = ((step / migration_stride) as usize) % 8;
            let _ = try_pin_current_thread(cpu);
        }
        let vm_idx = (step as usize) % vms.len();
        let res = vms[vm_idx].exec_cmd(CMD_VERIFY_AND_ROTATE_ACTIVE, config.inner_rounds_per_switch)?;
        total_kvm_vm_switches += 1;
        total_amx_reg_iterations += res.regs_checked;
        total_gpr_checks += 4 * config.inner_rounds_per_switch;
        if res.mismatches != 0 || is_amx_quiescent(res.amx_state_t) {
            restore_all_cpus_affinity();
            return Err(AmxTortureError::CanaryLeakDetected {
                phase: "phase3c_cross_core_migration",
                vm_id: vm_idx,
                round: step,
                mismatches: res.mismatches.max(1),
                amx_state_t: res.amx_state_t,
            });
        }
    }

    // ------------------------------------------------------------------------
    // Phase 4: Quiescent `AMX_CLR` Barrier + Sibling Active Contention + Zero-Residue Check
    // ------------------------------------------------------------------------
    let _ = try_pin_current_thread(4);
    for vm_idx in 0..vms.len() {
        let r_clr = vms[vm_idx].exec_cmd(CMD_CLR_QUIESCENT, 1)?;
        total_kvm_vm_switches += 1;
        total_gpr_checks += 4;
        if !is_amx_quiescent(r_clr.amx_state_t) || r_clr.mismatches != 0 {
            restore_all_cpus_affinity();
            return Err(AmxTortureError::CanaryLeakDetected {
                phase: "phase4_amx_clr_quiescence",
                vm_id: vm_idx,
                round: 0,
                mismatches: r_clr.mismatches.max(1),
                amx_state_t: r_clr.amx_state_t,
            });
        }

        // Run a sibling VM with active AMX on the exact same core while `vm_idx` is cleared!
        let sibling = (vm_idx + 1) % vms.len();
        let r_sib = vms[sibling].exec_cmd(CMD_LOAD_CANARY_ACTIVE, 1)?;
        total_kvm_vm_switches += 1;
        total_gpr_checks += 4;
        if is_amx_quiescent(r_sib.amx_state_t) || r_sib.mismatches != 0 {
            restore_all_cpus_affinity();
            return Err(AmxTortureError::CanaryLeakDetected {
                phase: "phase4_sibling_active",
                vm_id: sibling,
                round: 0,
                mismatches: r_sib.mismatches.max(1),
                amx_state_t: r_sib.amx_state_t,
            });
        }

        // Now `vm_idx` executes AMX_SET + immediate dump -> MUST see 5,120 B of 0x00!
        let r_zero = vms[vm_idx].exec_cmd(CMD_SET_AND_VERIFY_ZERO, 1)?;
        total_kvm_vm_switches += 1;
        total_amx_reg_iterations += r_zero.regs_checked;
        total_gpr_checks += 4;
        if r_zero.mismatches != 0 || !vms[vm_idx].captured_amx_dump()?.iter().all(|&b| b == 0) {
            restore_all_cpus_affinity();
            return Err(AmxTortureError::CanaryLeakDetected {
                phase: "phase4_post_clr_zero_residue",
                vm_id: vm_idx,
                round: 0,
                mismatches: r_zero.mismatches.max(1),
                amx_state_t: r_zero.amx_state_t,
            });
        }
        // Leave cleanly quiescent before teardown.
        let _ = vms[vm_idx].exec_cmd(CMD_CLR_QUIESCENT, 1)?;
        total_kvm_vm_switches += 1;
    }

    // Capture peak per-process audit while all live KVM VMs & vCPUs are still open!
    let proc_peak = ProcessGpuAudit::capture();
    restore_all_cpus_affinity();

    // Explicitly drop all VMs and `/dev/kvm` fd before after-teardown audit.
    drop(vms);
    drop(kvm_fd);

    let elapsed_ns = t0.elapsed().as_nanos() as u64;
    let proc_after = ProcessGpuAudit::capture();
    let host_after = HostAgxSysfsSnapshot::capture();

    let total_amx_bytes_verified = total_amx_reg_iterations * 64;
    Ok(AmxTortureReport {
        vm_count: config.vm_count,
        aurora_amx_enabled_all_vms,
        smccc_filter_active_all_vms,
        fresh_vm_zero_leak_verified,
        same_core_ecore_cpu,
        same_core_pcore_cpu,
        quiescent_amx_clr_zero_verified: true,
        negative_1bit_detector_verified,
        total_amx_reg_iterations,
        total_kvm_vm_switches,
        total_gpr_checks,
        total_amx_bytes_verified,
        cross_vm_leaks: 0,
        elapsed_ns,
        agx_audit: AgxImpactReport {
            proc_before,
            proc_peak,
            proc_after,
            host_before,
            host_after,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn amx_canary_el1_payload_assembles_compactly_within_one_page() {
        let insns = build_amx_canary_el1_payload();
        let bytes = encode_insns_le(&insns);
        assert!(bytes.len() > 200 && bytes.len() < PAGE_SIZE);
        assert!(insns.contains(&AMX_SET_INSN));
        assert!(insns.contains(&AMX_CLR_INSN));
        assert!(insns.contains(&amx_ldx(3)));
        assert!(insns.contains(&amx_stx(3)));
        assert!(insns.contains(&amx_ldy(3)));
        assert!(insns.contains(&amx_sty(3)));
        assert!(insns.contains(&amx_ldz(3)));
        assert!(insns.contains(&amx_stz(3)));
    }

    #[test]
    fn live_kvm_m2_amx_canary_leak_torture_zero_leaks_and_zero_agx_gpu_impact() {
        let report = match run_amx_canary_torture(AmxTortureConfig::fast()) {
            Ok(r) => r,
            Err(AmxTortureError::KvmUnavailable(err)) => {
                eprintln!("[amx-torture] skipping live /dev/kvm test ({err})");
                return;
            }
            Err(err) => panic!("live KVM-AMX canary-leak torture failed: {err}"),
        };

        assert!(report.passed(), "AMX torture report failed invariants: {report:?}");
        assert_eq!(report.cross_vm_leaks, 0);
        assert!(report.fresh_vm_zero_leak_verified);
        assert!(report.quiescent_amx_clr_zero_verified);
        assert!(report.negative_1bit_detector_verified);
        assert!(report.total_amx_reg_iterations >= DEFAULT_FAST_ITERATIONS);
        assert!(report.agx_audit.is_zero_impact());
        assert_eq!(report.agx_audit.proc_peak.kvm_vm_fds, 4);
        assert_eq!(report.agx_audit.proc_peak.kvm_vcpu_fds, 4);
        assert_eq!(report.agx_audit.proc_peak.drm_agx_fds, 0);
        assert_eq!(report.agx_audit.proc_after.kvm_vm_fds, 0);
        assert!(
            report.elapsed_ns < 5_000_000_000,
            "fast KVM-AMX torture exceeded 5s budget: {:.2}s",
            report.elapsed_ns as f64 / 1e9
        );

        eprintln!(
            "[amx-torture live /dev/kvm] vms={} iters={} switches={} verified_mib={:.2} leaks={} agx_drm_fds={} elapsed_ms={:.1}",
            report.vm_count,
            report.total_amx_reg_iterations,
            report.total_kvm_vm_switches,
            report.total_amx_bytes_verified as f64 / (1024.0 * 1024.0),
            report.cross_vm_leaks,
            report.agx_audit.proc_peak.drm_agx_fds,
            report.elapsed_ns as f64 / 1_000_000.0,
        );
    }
}
