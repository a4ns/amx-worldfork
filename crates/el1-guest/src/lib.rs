//! Minimal bare-metal AArch64 EL1 micro-payload (`100 B < 128 B`) and live
//! Apple Silicon M2 `/dev/kvm` vCPU runner + `<100 us` CoW rewind proof.
//!
//! # Architecture (Stock `linux-aurora 7.3` on Apple M2 `J415`)
//!
//! 1. **Hand-assembled EL1 bare-metal payload ([`EL1_MICRO_GUEST_PAYLOAD`]):**
//!    `25` AArch64 instructions (`100 B < 128 B`, zero relocations, zero external
//!    crates, position-independent relative to Page 0 entry IPA):
//!    - Computes Page 1 (`+16 KiB`) and Page 2 (`+32 KiB`) bases via `ADR` + `ADD`.
//!    - Writes deterministic 64-bit magic patterns to Page 1 `[0]`, exercises the
//!      active EL1 stack pointer (`SP_EL1` set via `KVM_SET_ONE_REG`) at Page 1
//!      top (`SP - 16`), and writes a distinct Page 2 magic at Page 2 `[0]`,
//!      dirtying **exact** `16 KiB` pages `{1, 2}` while keeping Page 0 (code)
//!      and Pages `3..N` clean.
//!    - Checks Apple AMX state quiescence (`MRS X1, SYS_IMP_APL_AMX_STATE_T`),
//!      conditionally issues `AMX_CLR` (`0x0020_1221`) if bit `0` is set, re-reads
//!      `SYS_IMP_APL_AMX_STATE_T`, stores the observed register to Page 2 `[8]`,
//!      and folds bit `0` into the exit sentinel.
//!    - Issues `HVC #0` (`EL1_HVC_EXIT_FUNC_ID = 0xC300_0001`, 64-bit Fast OEM
//!      SMCCC call) exiting via `KVM_EXIT_HYPERCALL` when `KVM_ARM_VM_SMCCC_FILTER`
//!      is enabled, or falls directly through to an 8-byte `STR X5, [X4]` MMIO
//!      write at [`EL1_EXIT_MMIO_IPA`] (`0x00F0_0000`, `ISV=1`) exiting via
//!      `KVM_EXIT_MMIO`, followed by `B _start` for clean repeatable multi-cycle
//!      vCPU execution.
//! 2. **Live `/dev/kvm` vCPU runner ([`El1MicroVm`] / [`run_el1_micro_guest`]):**
//!    - `KVM_CREATE_VM(36)` (mandatory 36-bit IPA on M2),
//!      `KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2 (= 3)`,
//!      `KVM_SET_USER_MEMORY_REGION` (`KVM_MEM_LOG_DIRTY_PAGES`, `16 KiB` aligned),
//!      `KVM_CREATE_VCPU(0)`, `KVM_ARM_PREFERRED_TARGET` + `KVM_ARM_VCPU_INIT`,
//!      Aurora AMX bit `29` check on `KVM_REG_ARM_VENDOR_HYP_BMAP_2`,
//!      `KVM_SET_ONE_REG` (`PSTATE = EL1h|DAIF`, `PC`, `SP_EL1`, `SP_EL0`),
//!      live `KVM_RUN`, live `KVM_GET_DIRTY_LOG` directly into
//!      `cow_fork::DirtyBitmap`, in-place `SnapshotTree::rewind_in_place` in
//!      `<100 us`, and `KVM_CLEAR_DIRTY_LOG` re-arming.
//! 3. **4-way parallel `q-cell` CoW fork pool ([`pool`]):**
//!    - Pre-warms 4 isolated 36-bit IPA KVM VMs sharing zero-copy `KVM_MEM_READONLY`
//!      weights/code slabs (`0 B` duplicated RAM) with `<4 ms` dirty-bitmap selective
//!      rewind and persistent per-cell worker threads.

pub mod pool;

pub use pool::{
    BranchPatch, CellExit, CellRewindReport, CellRunReport, CellSlotAudit, CowForkPool,
    CowForkPoolConfig, DEFAULT_MAX_RUN_ITERS, Fork4BatchReport, ForkAndRun4Report, HIVE_CODE_IPA,
    HIVE_DEFAULT_STACK_TOP_IPA, HIVE_EL1_PAYLOAD, HIVE_EL1_PAYLOAD_BYTES, HIVE_RO_FAULT_IPA,
    HIVE_RO_FAULT_OFFSET, HIVE_RO_VIOLATION_PAYLOAD, HIVE_RO_VIOLATION_PAYLOAD_BYTES,
    HIVE_WEIGHTS_DATA_IPA, KvmCell, POOL_WAYS, PoolAffinity, PoolError, PoolMemoryAudit,
    Run4BatchReport, VcpuSnapshot, build_hive_readonly_slab, expected_hive_tag,
    hive_payload_le_bytes, hive_ro_violation_le_bytes,
};

use core::ffi::{c_int, c_ulong, c_void};
use core::fmt;
use core::mem::{align_of, size_of};
use core::ptr::{self, NonNull};
use core::sync::atomic::{Ordering, fence};
use std::fs::OpenOptions;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::time::Instant;

use cow_fork::{
    ArenaError, DirtyBitmap, GuestMemoryArena, IPA_COW_RAM_BASE, KvmSlotDescriptor, MAX_COW_PAGES,
    PAGE_SIZE, RewindStats, SnapshotError, SnapshotTree,
};
use kvm_m2::{
    AMX_CLR_INSN, IoctlReq, KVM_API_VERSION, KVM_ARM_PREFERRED_TARGET, KVM_ARM_VCPU_INIT,
    KVM_CAP_ARM_VM_IPA_SIZE, KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2, KVM_CHECK_EXTENSION,
    KVM_CLEAR_DIRTY_LOG, KVM_CREATE_VCPU, KVM_CREATE_VM, KVM_ENABLE_CAP, KVM_EXIT_ARM_NISV,
    KVM_EXIT_FAIL_ENTRY, KVM_EXIT_HYPERCALL, KVM_EXIT_INTERNAL_ERROR, KVM_EXIT_INTR,
    KVM_EXIT_MEMORY_FAULT, KVM_EXIT_MMIO, KVM_EXIT_SYSTEM_EVENT, KVM_GET_API_VERSION,
    KVM_GET_DIRTY_LOG, KVM_GET_ONE_REG, KVM_GET_VCPU_MMAP_SIZE, KVM_REG_ARM_CORE,
    KVM_REG_ARM_VENDOR_HYP_BMAP_2, KVM_REG_ARM_VENDOR_HYP_MASK_AURORA_APPLE_AMX, KVM_REG_ARM64,
    KVM_REG_SIZE_U64, KVM_RUN, KVM_SET_DEVICE_ATTR, KVM_SET_ONE_REG, KVM_SET_USER_MEMORY_REGION,
    KvmClearDirtyLog, KvmDeviceAttr, KvmDirtyLog, KvmEnableCap, KvmOneReg, KvmRun,
    KvmUserspaceMemoryRegion, KvmVcpuInit, SYS_IMP_APL_AMX_STATE_T, is_amx_quiescent,
    kvm_vm_type_m2,
};

// ============================================================================
// POSIX syscall bindings (zero external crates)
// ============================================================================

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
}

#[inline]
fn map_failed() -> *mut c_void {
    usize::MAX as *mut c_void
}

fn ioctl_arg(fd: RawFd, req: IoctlReq, arg: c_ulong) -> io::Result<c_int> {
    // SAFETY: Caller passes a valid open KVM fd and a scalar ioctl argument.
    let rc = unsafe { ioctl(fd, req, arg) };
    if rc < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(rc)
    }
}

fn ioctl_ptr<T>(fd: RawFd, req: IoctlReq, data: *mut T) -> io::Result<c_int> {
    // SAFETY: Caller passes a valid open KVM fd and a properly aligned pointer
    // matching the Linux ARM64 KVM UAPI layout for `req`.
    let rc = unsafe { ioctl(fd, req, data) };
    if rc < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(rc)
    }
}

// ============================================================================
// ARM64 KVM core register IDs & SMCCC filter UAPI (`uapi/asm/kvm.h`)
// ============================================================================

/// Construct a 64-bit `KVM_REG_ARM_CORE` `ONE_REG` ID from a `u32` offset inside
/// `struct kvm_regs` (`offsetof(struct kvm_regs, field) / sizeof(u32)`).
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

/// `KVM_REG_ARM_CORE` ID for `regs.sp` (`SP_EL0`, byte offset `248`, `u32` idx `62`).
pub const KVM_REG_ARM64_CORE_SP_EL0: u64 = kvm_reg_arm64_core(62);
/// `KVM_REG_ARM_CORE` ID for `regs.pc` (`PC`, byte offset `256`, `u32` idx `64`).
pub const KVM_REG_ARM64_CORE_PC: u64 = kvm_reg_arm64_core(64);
/// `KVM_REG_ARM_CORE` ID for `regs.pstate` (`PSTATE`, byte offset `264`, `u32` idx `66`).
pub const KVM_REG_ARM64_CORE_PSTATE: u64 = kvm_reg_arm64_core(66);
/// `KVM_REG_ARM_CORE` ID for `sp_el1` (`SP_EL1`, byte offset `272`, `u32` idx `68`).
pub const KVM_REG_ARM64_CORE_SP_EL1: u64 = kvm_reg_arm64_core(68);
/// `KVM_REG_ARM_CORE` ID for `elr_el1` (`ELR_EL1`, byte offset `280`, `u32` idx `70`).
pub const KVM_REG_ARM64_CORE_ELR_EL1: u64 = kvm_reg_arm64_core(70);

/// `PSR_MODE_EL1h | PSR_D_BIT | PSR_A_BIT | PSR_I_BIT | PSR_F_BIT` (`0x3c5`).
///
/// Selects bare-metal EL1h (active stack pointer = `SP_EL1`) with all async
/// interrupts and debug exceptions masked.
pub const PSTATE_EL1H_DAIF: u64 = 0x3c5;

/// VM-fd device-control group for ARM64 SMCCC hypercall filtering (`uapi/asm/kvm.h`).
pub const KVM_ARM_VM_SMCCC_CTRL: u32 = 0;
/// Attribute ID for installing an SMCCC filter range on `vm_fd`.
pub const KVM_ARM_VM_SMCCC_FILTER: u64 = 0;
/// Forward matching `HVC` SMCCC calls to host userspace as `KVM_EXIT_HYPERCALL`.
pub const KVM_SMCCC_FILTER_FWD_TO_USER: u8 = 2;

/// Exact `#[repr(C)]` match for ARM64 `struct kvm_smccc_filter` (`24 B`, align `4`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvmSmcccFilter {
    pub base: u32,
    pub nr_functions: u32,
    pub action: u8,
    pub pad: [u8; 15],
}

impl KvmSmcccFilter {
    /// Construct a zero-padded `KvmSmcccFilter` forwarding `nr_functions` from `base`.
    #[must_use]
    pub const fn forward_to_user(base: u32, nr_functions: u32) -> Self {
        Self {
            base,
            nr_functions,
            action: KVM_SMCCC_FILTER_FWD_TO_USER,
            pad: [0; 15],
        }
    }
}

// ============================================================================
// Guest IPA layout, magic sentinels & hand-assembled AArch64 EL1 micro-payload
// ============================================================================

/// Canonical guest entry IPA (Page 0 of Slot 0 CoW RAM: `0x4000_0000`).
pub const EL1_ENTRY_IPA: u64 = IPA_COW_RAM_BASE;

/// First page dirtied by the EL1 micro-guest (Page 1: golden base + EL1 stack).
pub const EL1_DIRTY_PAGE1_INDEX: usize = 1;
/// Second page dirtied by the EL1 micro-guest (Page 2: zero-baseline scratch + AMX log).
pub const EL1_DIRTY_PAGE2_INDEX: usize = 2;

/// Guest IPA of dirty Page 1 (`0x4000_4000`).
pub const EL1_DIRTY_PAGE1_IPA: u64 = EL1_ENTRY_IPA + (PAGE_SIZE as u64);
/// Initial guest `SP_EL1` / `SP_EL0` IPA (`0x4000_8000`, top of Page 1, 16-byte aligned).
pub const EL1_STACK_TOP_IPA: u64 = EL1_ENTRY_IPA + 2 * (PAGE_SIZE as u64);
/// Byte offset inside Page 1 where `sub sp, sp, #16; str x5, [sp]` stores the stack frame.
pub const EL1_STACK_FRAME_OFFSET: usize = PAGE_SIZE - 16;
/// Guest IPA of dirty Page 2 (`0x4000_8000`).
pub const EL1_DIRTY_PAGE2_IPA: u64 = EL1_ENTRY_IPA + 2 * (PAGE_SIZE as u64);

/// Unmapped MMIO exit doorbell IPA inside M2's `0x0000_0000..0x00FF_FFFF` MMIO window.
pub const EL1_EXIT_MMIO_IPA: u64 = 0x00F0_0000;

/// 64-bit Fast OEM SMCCC function ID (`ARM_SMCCC_FAST_CALL | SMC_64 | OWNER_OEM | 1`).
pub const EL1_HVC_EXIT_FUNC_ID: u32 = 0xC300_0001;

/// Deterministic 64-bit magic pattern written by the EL1 guest to Page 1 (`"AMXWF110"`).
///
/// Bit `0` is `0` so the guest can OR `(SYS_IMP_APL_AMX_STATE_T & 1)` directly
/// into bit `0` of the exit sentinel (leaving it exact iff AMX is quiescent).
pub const EL1_MAGIC_PATTERN: u64 = 0x414D_5857_4631_3130;

/// Deterministic 64-bit magic pattern written by the EL1 guest to Page 2 `[0]`.
pub const EL1_MAGIC_PATTERN_PAGE2: u64 = EL1_MAGIC_PATTERN + 0x11;

/// Pre-seeded non-zero sentinel in golden Page 1 `[0]` prior to snapshot capture.
///
/// Proves rewind restores populated golden pages from `PROT_READ` base storage
/// while simultaneously zero-scrubbing Page 2 via `explicit_bzero` + `MADV_DONTNEED`.
pub const EL1_GOLDEN_PAGE1_SENTINEL: u64 = 0x55AA_55AA_F110_CAFE;

/// Default guest CoW RAM size in `16 KiB` pages (`64` pages = `1 MiB`, 1 full bitmap word).
pub const DEFAULT_GUEST_PAGES: usize = 64;

/// Strict `<128 B` micro-payload ceiling.
pub const MAX_PAYLOAD_BYTES: usize = 128;

// Minimal `const fn` AArch64 instruction encoders for the bare-metal EL1 payload.

#[must_use]
const fn insn_adr(rd: u32, imm21_bytes: i32) -> u32 {
    let imm = (imm21_bytes as u32) & 0x001f_ffff;
    let immlo = imm & 0x3;
    let immhi = (imm >> 2) & 0x7_ffff;
    0x1000_0000 | (immlo << 29) | (immhi << 5) | (rd & 0x1f)
}

#[must_use]
const fn insn_add_imm12(rd: u32, rn: u32, imm12: u32) -> u32 {
    0x9100_0000 | ((imm12 & 0xfff) << 10) | ((rn & 0x1f) << 5) | (rd & 0x1f)
}

#[must_use]
const fn insn_add_imm12_lsl12(rd: u32, rn: u32, imm12: u32) -> u32 {
    0x9140_0000 | ((imm12 & 0xfff) << 10) | ((rn & 0x1f) << 5) | (rd & 0x1f)
}

#[must_use]
const fn insn_sub_imm12(rd: u32, rn: u32, imm12: u32) -> u32 {
    0xd100_0000 | ((imm12 & 0xfff) << 10) | ((rn & 0x1f) << 5) | (rd & 0x1f)
}

#[must_use]
const fn insn_movz(rd: u32, imm16: u16, hw: u32) -> u32 {
    0xd280_0000 | ((hw & 0x3) << 21) | ((imm16 as u32) << 5) | (rd & 0x1f)
}

#[must_use]
const fn insn_movk(rd: u32, imm16: u16, hw: u32) -> u32 {
    0xf280_0000 | ((hw & 0x3) << 21) | ((imm16 as u32) << 5) | (rd & 0x1f)
}

#[must_use]
const fn insn_str_uoff64(rt: u32, rn: u32, byte_offset: u32) -> u32 {
    assert!((byte_offset & 7) == 0, "64-bit STR offset must be 8-byte aligned");
    let imm12 = (byte_offset >> 3) & 0xfff;
    0xf900_0000 | (imm12 << 10) | ((rn & 0x1f) << 5) | (rt & 0x1f)
}

#[must_use]
const fn insn_mrs(rt: u32, sysreg: u32) -> u32 {
    0xd520_0000 | (sysreg & 0x001f_ffe0) | (rt & 0x1f)
}

#[must_use]
const fn insn_tbz_bit0(rt: u32, rel_insns: i32) -> u32 {
    let imm14 = (rel_insns as u32) & 0x3fff;
    0x3600_0000 | (imm14 << 5) | (rt & 0x1f)
}

#[must_use]
const fn insn_and_bit0(rd: u32, rn: u32) -> u32 {
    // `AND Xd, Xn, #1` (64-bit logical immediate: sf=1, N=1, immr=0, imms=0).
    0x9240_0000 | ((rn & 0x1f) << 5) | (rd & 0x1f)
}

#[must_use]
const fn insn_orr_reg(rd: u32, rn: u32, rm: u32) -> u32 {
    0xaa00_0000 | ((rm & 0x1f) << 16) | ((rn & 0x1f) << 5) | (rd & 0x1f)
}

#[must_use]
const fn insn_hvc(imm16: u16) -> u32 {
    0xd400_0002 | ((imm16 as u32) << 5)
}

#[must_use]
const fn insn_b(rel_insns: i32) -> u32 {
    0x1400_0000 | ((rel_insns as u32) & 0x03ff_ffff)
}

const EL1_MICRO_GUEST_INSNS: [u32; 25] = [
    // 0x00: adr x10, .+0x4000              (Page 1 base = PC + 16 KiB)
    insn_adr(10, PAGE_SIZE as i32),
    // 0x04: add x11, x10, #4, lsl #12      (Page 2 base = Page 1 + 16 KiB)
    insn_add_imm12_lsl12(11, 10, (PAGE_SIZE >> 12) as u32),
    // 0x08..0x14: x5 = EL1_MAGIC_PATTERN (0x414D_5857_4631_3130)
    insn_movz(5, (EL1_MAGIC_PATTERN & 0xffff) as u16, 0),
    insn_movk(5, ((EL1_MAGIC_PATTERN >> 16) & 0xffff) as u16, 1),
    insn_movk(5, ((EL1_MAGIC_PATTERN >> 32) & 0xffff) as u16, 2),
    insn_movk(5, ((EL1_MAGIC_PATTERN >> 48) & 0xffff) as u16, 3),
    // 0x18: str x5, [x10]                  (dirty Page 1 [0])
    insn_str_uoff64(5, 10, 0),
    // 0x1c: sub sp, sp, #16                (exercise SP_EL1 on top of Page 1)
    insn_sub_imm12(31, 31, 16),
    // 0x20: str x5, [sp]                   (store magic at Page 1 [16368])
    insn_str_uoff64(5, 31, 0),
    // 0x24: add x6, x5, #0x11              (Page 2 magic = EL1_MAGIC_PATTERN_PAGE2)
    insn_add_imm12(6, 5, 0x11),
    // 0x28: str x6, [x11]                  (dirty Page 2 [0])
    insn_str_uoff64(6, 11, 0),
    // 0x2c: mrs x1, S3_4_C15_C1_3          (read SYS_IMP_APL_AMX_STATE_T)
    insn_mrs(1, SYS_IMP_APL_AMX_STATE_T),
    // 0x30: tbz w1, #0, +3 insns (0x3c)    (skip AMX_CLR if already quiescent)
    insn_tbz_bit0(1, 3),
    // 0x34: AMX_CLR (0x0020_1221)          (clear active AMX state if bit 0 == 1)
    AMX_CLR_INSN,
    // 0x38: mrs x1, S3_4_C15_C1_3          (re-read SYS_IMP_APL_AMX_STATE_T)
    insn_mrs(1, SYS_IMP_APL_AMX_STATE_T),
    // 0x3c: str x1, [x11, #8]              (record AMX_STATE_T at Page 2 [8])
    insn_str_uoff64(1, 11, 8),
    // 0x40: and x7, x1, #1                 (extract AMX active bit)
    insn_and_bit0(7, 1),
    // 0x44: orr x5, x5, x7                 (fold quiescence bit into exit sentinel)
    insn_orr_reg(5, 5, 7),
    // 0x48..0x4c: x0 = EL1_HVC_EXIT_FUNC_ID (0xC300_0001)
    insn_movz(0, (EL1_HVC_EXIT_FUNC_ID & 0xffff) as u16, 0),
    insn_movk(0, ((EL1_HVC_EXIT_FUNC_ID >> 16) & 0xffff) as u16, 1),
    // 0x50: mov x2, x5                     (HVC arg1 = exit sentinel)
    insn_orr_reg(2, 31, 5),
    // 0x54: movz x4, #0x00f0, lsl #16      (x4 = EL1_EXIT_MMIO_IPA = 0x00F0_0000)
    insn_movz(4, ((EL1_EXIT_MMIO_IPA >> 16) & 0xffff) as u16, 1),
    // 0x58: hvc #0                         (KVM_EXIT_HYPERCALL if SMCCC filter active)
    insn_hvc(0),
    // 0x5c: str x5, [x4]                   (KVM_EXIT_MMIO fallback, ISV=1, 8-byte write)
    insn_str_uoff64(5, 4, 0),
    // 0x60: b -24 insns (0x00)             (clean loop-back after MMIO completion)
    insn_b(-24),
];

/// Hand-assembled bare-metal AArch64 EL1 micro-payload (`25` instructions = `100 B < 128 B`).
pub const EL1_MICRO_GUEST_PAYLOAD: &[u32] = &EL1_MICRO_GUEST_INSNS;

/// Exact byte length of [`EL1_MICRO_GUEST_PAYLOAD`] (`100` bytes).
pub const EL1_MICRO_GUEST_PAYLOAD_BYTES: usize = EL1_MICRO_GUEST_INSNS.len() * size_of::<u32>();

const _: () = {
    assert!(EL1_MICRO_GUEST_PAYLOAD_BYTES == 100);
    assert!(EL1_MICRO_GUEST_PAYLOAD_BYTES < MAX_PAYLOAD_BYTES);
    assert!((EL1_MAGIC_PATTERN & 1) == 0);
    assert!(size_of::<KvmSmcccFilter>() == 24);
    assert!(align_of::<KvmSmcccFilter>() == 4);
    assert!(KVM_REG_ARM64_CORE_SP_EL0 == 0x6030_0000_0010_003e);
    assert!(KVM_REG_ARM64_CORE_PC == 0x6030_0000_0010_0040);
    assert!(KVM_REG_ARM64_CORE_PSTATE == 0x6030_0000_0010_0042);
    assert!(KVM_REG_ARM64_CORE_SP_EL1 == 0x6030_0000_0010_0044);
    assert!(KVM_REG_ARM64_CORE_ELR_EL1 == 0x6030_0000_0010_0046);
};

/// Serialize [`EL1_MICRO_GUEST_PAYLOAD`] to little-endian machine-code bytes.
#[must_use]
pub fn payload_le_bytes() -> [u8; EL1_MICRO_GUEST_PAYLOAD_BYTES] {
    let mut out = [0u8; EL1_MICRO_GUEST_PAYLOAD_BYTES];
    for (idx, &word) in EL1_MICRO_GUEST_INSNS.iter().enumerate() {
        let base = idx * 4;
        out[base..base + 4].copy_from_slice(&word.to_le_bytes());
    }
    out
}

// ============================================================================
// Public configuration, exit payloads, report & error types
// ============================================================================

/// Preferred guest-to-VMM exit mechanism for [`El1MicroVm`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExitMode {
    /// Install `KVM_ARM_VM_SMCCC_FILTER` (`FWD_TO_USER`) for `0xC300_0001` so
    /// `HVC #0` exits with `KVM_EXIT_HYPERCALL` (falling back cleanly to
    /// `KVM_EXIT_MMIO` if the host kernel declines SMCCC filter setup).
    Hypercall,
    /// Do not install an SMCCC filter: `HVC #0` falls through to the 8-byte
    /// unmapped store at [`EL1_EXIT_MMIO_IPA`], exiting with `KVM_EXIT_MMIO`.
    Mmio,
}

/// Configuration for launching and rewinding [`El1MicroVm`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct El1GuestConfig {
    /// Guest Slot 0 CoW RAM size in `16 KiB` pages (must be `4..=8192`).
    pub ram_pages: usize,
    /// Preferred exit transport (`Hypercall` or `Mmio`).
    pub exit_mode: ExitMode,
    /// If `true`, fail initialization if Aurora AMX bit `29` is absent.
    pub require_amx_feature: bool,
}

impl Default for El1GuestConfig {
    fn default() -> Self {
        Self {
            ram_pages: DEFAULT_GUEST_PAGES,
            exit_mode: ExitMode::Hypercall,
            require_amx_feature: false,
        }
    }
}

/// Decoded clean exit captured from `struct kvm_run`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum El1Exit {
    /// Synchronous `HVC #0` forwarded via `KVM_ARM_VM_SMCCC_FILTER`.
    Hypercall {
        nr: u64,
        amx_state_t: u64,
        magic: u64,
        flags: u64,
    },
    /// Unmapped MMIO store trapped with valid ARM64 syndrome (`ISV = 1`).
    Mmio {
        phys_addr: u64,
        value: u64,
        len: u32,
        is_write: bool,
    },
}

/// End-to-end telemetry & verification record from one live EL1 run + rewind cycle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct El1RunReport {
    pub exit: El1Exit,
    pub smccc_filter_active: bool,
    pub aurora_amx_enabled: bool,
    pub vendor_hyp_bmap2: u64,
    pub observed_page1_magic: u64,
    pub observed_stack_magic: u64,
    pub observed_page2_magic: u64,
    pub observed_amx_state_t: u64,
    pub amx_quiescent: bool,
    pub dirty_bitmap: DirtyBitmap,
    pub dirty_pages: Vec<usize>,
    pub run_elapsed_ns: u64,
    pub rewind_stats: RewindStats,
    pub post_rewind_byte_exact: bool,
}

/// Errors produced by live `/dev/kvm` setup, EL1 execution, or CoW rewind.
#[derive(Debug)]
pub enum El1GuestError {
    InvalidRamPages { pages: usize },
    KvmUnavailable(io::Error),
    UnexpectedApiVersion { actual: u32, expected: u32 },
    UnsupportedIpaSize { actual: u64 },
    AmxFeatureUnavailable { vendor_hyp_bmap2: u64 },
    IoctlFailed { op: &'static str, source: io::Error },
    MmapFailed { source: io::Error },
    VcpuMmapTooSmall { actual: usize, required: usize },
    Arena(ArenaError),
    Snapshot(SnapshotError),
    UnexpectedExit { exit_reason: u32, detail: String },
    RunIterationLimitExceeded { max_iters: usize },
    AmxNotQuiescent { amx_state_t: u64 },
    MagicMismatch { location: &'static str, expected: u64, actual: u64 },
    RewindVerificationFailed,
}

impl From<ArenaError> for El1GuestError {
    fn from(err: ArenaError) -> Self {
        Self::Arena(err)
    }
}

impl From<SnapshotError> for El1GuestError {
    fn from(err: SnapshotError) -> Self {
        Self::Snapshot(err)
    }
}

impl fmt::Display for El1GuestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRamPages { pages } => {
                write!(f, "invalid guest ram_pages={pages} (expected 4..={MAX_COW_PAGES})")
            }
            Self::KvmUnavailable(err) => write!(f, "/dev/kvm unavailable: {err}"),
            Self::UnexpectedApiVersion { actual, expected } => {
                write!(f, "unexpected KVM API version {actual} (expected {expected})")
            }
            Self::UnsupportedIpaSize { actual } => {
                write!(f, "unsupported ARM64 KVM IPA size {actual} for Apple M2 (expected 32..=36)")
            }
            Self::AmxFeatureUnavailable { vendor_hyp_bmap2 } => write!(
                f,
                "Aurora Apple AMX bit 29 unavailable in VENDOR_HYP_BMAP_2=0x{vendor_hyp_bmap2:016x}"
            ),
            Self::IoctlFailed { op, source } => write!(f, "KVM ioctl {op} failed: {source}"),
            Self::MmapFailed { source } => write!(f, "vCPU kvm_run mmap failed: {source}"),
            Self::VcpuMmapTooSmall { actual, required } => {
                write!(f, "vCPU mmap size {actual} < sizeof(KvmRun) ({required})")
            }
            Self::Arena(err) => write!(f, "guest memory arena error: {err}"),
            Self::Snapshot(err) => write!(f, "snapshot/rewind error: {err}"),
            Self::UnexpectedExit {
                exit_reason,
                detail,
            } => write!(f, "unexpected KVM_RUN exit_reason={exit_reason}: {detail}"),
            Self::RunIterationLimitExceeded { max_iters } => {
                write!(f, "KVM_RUN exceeded {max_iters} iterations without guest exit")
            }
            Self::AmxNotQuiescent { amx_state_t } => write!(
                f,
                "EL1 guest violated quiescent AMX barrier: SYS_IMP_APL_AMX_STATE_T=0x{amx_state_t:x}"
            ),
            Self::MagicMismatch {
                location,
                expected,
                actual,
            } => write!(
                f,
                "guest RAM/exit mismatch at {location}: expected 0x{expected:016x}, got 0x{actual:016x}"
            ),
            Self::RewindVerificationFailed => {
                write!(f, "post-rewind guest RAM failed byte-for-byte golden verification")
            }
        }
    }
}

impl std::error::Error for El1GuestError {}

// ============================================================================
// RAII `kvm_run` shared mapping
// ============================================================================

struct VcpuRunMap {
    ptr: NonNull<u8>,
    len: usize,
}

impl VcpuRunMap {
    fn new(vcpu_fd: RawFd, len: usize) -> Result<Self, El1GuestError> {
        let required = size_of::<KvmRun>();
        if len < required {
            return Err(El1GuestError::VcpuMmapTooSmall {
                actual: len,
                required,
            });
        }
        // SAFETY: `vcpu_fd` is a valid open KVM vCPU fd and `len` is the exact
        // size returned by `KVM_GET_VCPU_MMAP_SIZE` with offset 0 and MAP_SHARED.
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
            return Err(El1GuestError::MmapFailed {
                source: io::Error::last_os_error(),
            });
        }
        let ptr = NonNull::new(raw.cast::<u8>()).ok_or_else(|| El1GuestError::MmapFailed {
            source: io::Error::other("mmap returned null pointer"),
        })?;
        Ok(Self { ptr, len })
    }

    fn read_snapshot(&self) -> KvmRun {
        // SAFETY: `self.ptr` is page-aligned (`>= align_of::<KvmRun>()`) and maps
        // at least `size_of::<KvmRun>()` bytes backed by KVM's `struct kvm_run`.
        unsafe { ptr::read_volatile(self.ptr.as_ptr().cast::<KvmRun>()) }
    }
}

impl Drop for VcpuRunMap {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` and `self.len` came directly from `VcpuRunMap::new`.
        unsafe {
            let _ = munmap(self.ptr.as_ptr().cast(), self.len);
        }
    }
}

// ============================================================================
// Live ARM64 EL1 KVM micro-VM handle & runner
// ============================================================================

#[must_use]
const fn slot_to_kvm_region(desc: KvmSlotDescriptor) -> KvmUserspaceMemoryRegion {
    KvmUserspaceMemoryRegion::new(
        desc.slot,
        desc.flags,
        desc.guest_phys_addr,
        desc.memory_size,
        desc.userspace_addr,
    )
}

fn set_one_reg_u64(vcpu_fd: RawFd, id: u64, value: u64, op: &'static str) -> Result<(), El1GuestError> {
    let mut reg = KvmOneReg::from_ref_u64(id, &value);
    ioctl_ptr(vcpu_fd, KVM_SET_ONE_REG, &mut reg)
        .map(|_| ())
        .map_err(|source| El1GuestError::IoctlFailed { op, source })
}

fn get_one_reg_u64(vcpu_fd: RawFd, id: u64, op: &'static str) -> Result<u64, El1GuestError> {
    let mut value: u64 = 0;
    let mut reg = KvmOneReg::from_mut_u64(id, &mut value);
    ioctl_ptr(vcpu_fd, KVM_GET_ONE_REG, &mut reg)
        .map(|_| value)
        .map_err(|source| El1GuestError::IoctlFailed { op, source })
}

fn read_u64_le(arena: &GuestMemoryArena, byte_offset: usize) -> Result<u64, El1GuestError> {
    let bytes = arena.cow_ram().read_bytes(byte_offset, 8)?;
    let mut arr = [0u8; 8];
    arr.copy_from_slice(bytes);
    Ok(u64::from_le_bytes(arr))
}

/// Live bare-metal ARM64 EL1 micro-VM backed by `/dev/kvm` and `cow-fork`.
///
/// Supports single-shot or repeated run-and-rewind cycles on the exact same
/// 36-bit IPA VM, `16 KiB` CoW RAM arena, and vCPU 0 without recreating the VM.
pub struct El1MicroVm {
    _kvm_fd: OwnedFd,
    vm_fd: OwnedFd,
    vcpu_fd: OwnedFd,
    run_map: VcpuRunMap,
    arena: GuestMemoryArena,
    tree: SnapshotTree,
    golden_reference: Vec<u8>,
    slot_id: u32,
    manual_dirty_protect: bool,
    smccc_filter_active: bool,
    aurora_amx_enabled: bool,
    vendor_hyp_bmap2: u64,
    pending_mmio_complete: bool,
}

impl El1MicroVm {
    /// Creates a 36-bit IPA `/dev/kvm` VM, loads [`EL1_MICRO_GUEST_PAYLOAD`] into
    /// Page 0, captures the golden [`SnapshotTree`], registers Slot 0 with
    /// `KVM_MEM_LOG_DIRTY_PAGES`, clears the initial dirty log, and initializes
    /// vCPU 0 with `KVM_ARM_PREFERRED_TARGET` + `KVM_ARM_VCPU_INIT`.
    pub fn new(config: El1GuestConfig) -> Result<Self, El1GuestError> {
        if !(4..=MAX_COW_PAGES).contains(&config.ram_pages) {
            return Err(El1GuestError::InvalidRamPages {
                pages: config.ram_pages,
            });
        }

        // 1. Open /dev/kvm.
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
                    El1GuestError::KvmUnavailable(err)
                } else {
                    El1GuestError::IoctlFailed {
                        op: "open(/dev/kvm)",
                        source: err,
                    }
                }
            })?;
        let kvm_fd: OwnedFd = kvm_file.into();

        // 2. Verify KVM API version 12 & 36-bit M2 IPA width.
        let api_ver = ioctl_arg(kvm_fd.as_raw_fd(), KVM_GET_API_VERSION, 0)
            .map_err(|source| El1GuestError::IoctlFailed {
                op: "KVM_GET_API_VERSION",
                source,
            })? as u32;
        if api_ver != KVM_API_VERSION {
            return Err(El1GuestError::UnexpectedApiVersion {
                actual: api_ver,
                expected: KVM_API_VERSION,
            });
        }

        let ipa_bits = ioctl_arg(
            kvm_fd.as_raw_fd(),
            KVM_CHECK_EXTENSION,
            c_ulong::from(KVM_CAP_ARM_VM_IPA_SIZE),
        )
        .map_err(|source| El1GuestError::IoctlFailed {
            op: "KVM_CHECK_EXTENSION(ARM_VM_IPA_SIZE)",
            source,
        })? as u64;
        let vm_type = kvm_vm_type_m2(ipa_bits)
            .ok_or(El1GuestError::UnsupportedIpaSize { actual: ipa_bits })?;

        let vcpu_mmap_size = ioctl_arg(kvm_fd.as_raw_fd(), KVM_GET_VCPU_MMAP_SIZE, 0)
            .map_err(|source| El1GuestError::IoctlFailed {
                op: "KVM_GET_VCPU_MMAP_SIZE",
                source,
            })? as usize;

        let cap_dirty_protect2 = ioctl_arg(
            kvm_fd.as_raw_fd(),
            KVM_CHECK_EXTENSION,
            c_ulong::from(KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2),
        )
        .unwrap_or(0);

        // 3. Create 36-bit IPA VM: KVM_CREATE_VM(36).
        let raw_vm_fd = ioctl_arg(kvm_fd.as_raw_fd(), KVM_CREATE_VM, vm_type as c_ulong)
            .map_err(|source| El1GuestError::IoctlFailed {
                op: "KVM_CREATE_VM(36)",
                source,
            })?;
        // SAFETY: Successful `KVM_CREATE_VM` returns a newly allocated owned VM fd.
        let vm_fd = unsafe { OwnedFd::from_raw_fd(raw_vm_fd) };

        // 4. Enable KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2 (= 3) when supported.
        let mut manual_dirty_protect = false;
        if cap_dirty_protect2 > 0 {
            let mut cap = KvmEnableCap::manual_dirty_log_protect2();
            ioctl_ptr(vm_fd.as_raw_fd(), KVM_ENABLE_CAP, &mut cap).map_err(|source| {
                El1GuestError::IoctlFailed {
                    op: "KVM_ENABLE_CAP(MANUAL_DIRTY_LOG_PROTECT2)",
                    source,
                }
            })?;
            manual_dirty_protect = true;
        }

        // 5. Optionally configure KVM_ARM_VM_SMCCC_FILTER to forward HVC #0 (0xC300_0001).
        let smccc_filter_active = match config.exit_mode {
            ExitMode::Hypercall => {
                let filter = KvmSmcccFilter::forward_to_user(EL1_HVC_EXIT_FUNC_ID, 1);
                let mut attr = KvmDeviceAttr::new(
                    KVM_ARM_VM_SMCCC_CTRL,
                    KVM_ARM_VM_SMCCC_FILTER,
                    ptr::from_ref(&filter).addr() as u64,
                );
                ioctl_ptr(vm_fd.as_raw_fd(), KVM_SET_DEVICE_ATTR, &mut attr).is_ok()
            }
            ExitMode::Mmio => false,
        };

        // 6. Allocate 16 KiB-aligned GuestMemoryArena, load payload (Page 0) & golden Page 1.
        let mut arena = GuestMemoryArena::new(config.ram_pages * PAGE_SIZE)?;
        let code_bytes = payload_le_bytes();
        arena.cow_ram_mut().write_bytes(0, &code_bytes)?;
        arena.cow_ram_mut().write_bytes(
            EL1_DIRTY_PAGE1_INDEX * PAGE_SIZE,
            &EL1_GOLDEN_PAGE1_SENTINEL.to_le_bytes(),
        )?;
        let golden_reference = arena.cow_ram().as_slice().to_vec();
        let tree = SnapshotTree::from_arena(&mut arena)?;
        fence(Ordering::SeqCst);

        // 7. Register Slot 0 with KVM_MEM_LOG_DIRTY_PAGES.
        let mut rw_region = slot_to_kvm_region(arena.cow_ram().kvm_slot_descriptor());
        debug_assert!(rw_region.is_m2_page_aligned() && rw_region.fits_m2_ipa());
        let slot_id = rw_region.slot;
        ioctl_ptr(vm_fd.as_raw_fd(), KVM_SET_USER_MEMORY_REGION, &mut rw_region).map_err(
            |source| El1GuestError::IoctlFailed {
                op: "KVM_SET_USER_MEMORY_REGION",
                source,
            },
        )?;

        // 8. Drain & clear initial dirty bits so Stage-2 tracks ONLY live guest writes.
        let mut init_dirty = DirtyBitmap::new();
        let mut init_log = KvmDirtyLog::from_bitmap(slot_id, init_dirty.words_mut());
        ioctl_ptr(vm_fd.as_raw_fd(), KVM_GET_DIRTY_LOG, &mut init_log).map_err(|source| {
            El1GuestError::IoctlFailed {
                op: "KVM_GET_DIRTY_LOG(init)",
                source,
            }
        })?;
        init_dirty.mask_to_pages(arena.cow_ram().page_count());
        if manual_dirty_protect && init_dirty.any() {
            let mut clear_log = KvmClearDirtyLog::from_bitmap(
                slot_id,
                0,
                arena.cow_ram().page_count() as u32,
                init_dirty.words_mut(),
            );
            ioctl_ptr(vm_fd.as_raw_fd(), KVM_CLEAR_DIRTY_LOG, &mut clear_log).map_err(|source| {
                El1GuestError::IoctlFailed {
                    op: "KVM_CLEAR_DIRTY_LOG(init)",
                    source,
                }
            })?;
        }

        // 9. Create vCPU 0, map kvm_run, and initialize preferred ARM64 target.
        let raw_vcpu_fd = ioctl_arg(vm_fd.as_raw_fd(), KVM_CREATE_VCPU, 0).map_err(|source| {
            El1GuestError::IoctlFailed {
                op: "KVM_CREATE_VCPU(0)",
                source,
            }
        })?;
        // SAFETY: Successful `KVM_CREATE_VCPU` returns an owned vCPU fd.
        let vcpu_fd = unsafe { OwnedFd::from_raw_fd(raw_vcpu_fd) };
        let run_map = VcpuRunMap::new(vcpu_fd.as_raw_fd(), vcpu_mmap_size)?;

        let mut target = KvmVcpuInit::default();
        ioctl_ptr(vm_fd.as_raw_fd(), KVM_ARM_PREFERRED_TARGET, &mut target).map_err(|source| {
            El1GuestError::IoctlFailed {
                op: "KVM_ARM_PREFERRED_TARGET",
                source,
            }
        })?;
        ioctl_ptr(vcpu_fd.as_raw_fd(), KVM_ARM_VCPU_INIT, &mut target).map_err(|source| {
            El1GuestError::IoctlFailed {
                op: "KVM_ARM_VCPU_INIT",
                source,
            }
        })?;

        // 10. Query (and enable if needed) Aurora Apple AMX bit 29 before first KVM_RUN.
        let mut vendor_hyp_bmap2 = get_one_reg_u64(
            vcpu_fd.as_raw_fd(),
            KVM_REG_ARM_VENDOR_HYP_BMAP_2,
            "KVM_GET_ONE_REG(VENDOR_HYP_BMAP_2)",
        )
        .unwrap_or(0);
        if (vendor_hyp_bmap2 & KVM_REG_ARM_VENDOR_HYP_MASK_AURORA_APPLE_AMX) == 0 {
            let desired = vendor_hyp_bmap2 | KVM_REG_ARM_VENDOR_HYP_MASK_AURORA_APPLE_AMX;
            if set_one_reg_u64(
                vcpu_fd.as_raw_fd(),
                KVM_REG_ARM_VENDOR_HYP_BMAP_2,
                desired,
                "KVM_SET_ONE_REG(VENDOR_HYP_BMAP_2)",
            )
            .is_ok()
            {
                vendor_hyp_bmap2 = get_one_reg_u64(
                    vcpu_fd.as_raw_fd(),
                    KVM_REG_ARM_VENDOR_HYP_BMAP_2,
                    "KVM_GET_ONE_REG(VENDOR_HYP_BMAP_2)",
                )
                .unwrap_or(desired);
            }
        }
        let aurora_amx_enabled =
            (vendor_hyp_bmap2 & KVM_REG_ARM_VENDOR_HYP_MASK_AURORA_APPLE_AMX) != 0;
        if config.require_amx_feature && !aurora_amx_enabled {
            return Err(El1GuestError::AmxFeatureUnavailable { vendor_hyp_bmap2 });
        }

        Ok(Self {
            _kvm_fd: kvm_fd,
            vm_fd,
            vcpu_fd,
            run_map,
            arena,
            tree,
            golden_reference,
            slot_id,
            manual_dirty_protect,
            smccc_filter_active,
            aurora_amx_enabled,
            vendor_hyp_bmap2,
            pending_mmio_complete: false,
        })
    }

    /// Borrow the live guest CoW memory arena.
    #[inline]
    #[must_use]
    pub const fn arena(&self) -> &GuestMemoryArena {
        &self.arena
    }

    /// Borrow the golden [`SnapshotTree`] governing this micro-VM.
    #[inline]
    #[must_use]
    pub const fn snapshot_tree(&self) -> &SnapshotTree {
        &self.tree
    }

    /// Whether `KVM_ARM_VM_SMCCC_FILTER` forwarding is active for `HVC #0`.
    #[inline]
    #[must_use]
    pub const fn smccc_filter_active(&self) -> bool {
        self.smccc_filter_active
    }

    /// Whether `linux-aurora 7.3` Apple AMX passthrough (bit `29`) is active.
    #[inline]
    #[must_use]
    pub const fn aurora_amx_enabled(&self) -> bool {
        self.aurora_amx_enabled
    }

    /// Executes the bare-metal EL1 micro-payload inside `/dev/kvm`, verifies
    /// guest RAM writes + AMX quiescence (`SYS_IMP_APL_AMX_STATE_T & 1 == 0`),
    /// reads live `KVM_GET_DIRTY_LOG` into `cow_fork::DirtyBitmap`, rewinds the
    /// guest RAM in-place back to the golden snapshot, re-arms KVM dirty logging,
    /// and verifies byte-for-byte restoration across the entire arena.
    pub fn run_and_rewind(&mut self) -> Result<El1RunReport, El1GuestError> {
        const MAX_RUN_ITERS: usize = 64;
        let vcpu_fd = self.vcpu_fd.as_raw_fd();

        // Program EL1h PSTATE, SP_EL1, SP_EL0, clean GPRs, and entry PC.
        set_one_reg_u64(
            vcpu_fd,
            KVM_REG_ARM64_CORE_PSTATE,
            PSTATE_EL1H_DAIF,
            "KVM_SET_ONE_REG(PSTATE)",
        )?;
        set_one_reg_u64(
            vcpu_fd,
            KVM_REG_ARM64_CORE_SP_EL1,
            EL1_STACK_TOP_IPA,
            "KVM_SET_ONE_REG(SP_EL1)",
        )?;
        set_one_reg_u64(
            vcpu_fd,
            KVM_REG_ARM64_CORE_SP_EL0,
            EL1_STACK_TOP_IPA,
            "KVM_SET_ONE_REG(SP_EL0)",
        )?;
        for r in [0u64, 1, 2, 5] {
            set_one_reg_u64(vcpu_fd, kvm_reg_arm64_core_x(r), 0, "KVM_SET_ONE_REG(Xn)")?;
        }
        if !self.pending_mmio_complete {
            // Fresh cycle (or post-HVC cycle): jump directly to Page 0 entry IPA.
            // On a post-MMIO cycle, `kvm_handle_mmio_return` advances PC from
            // `0x5c` (`str x5, [x4]`) to `0x60` (`b _start`), cleanly re-entering 0x00.
            set_one_reg_u64(
                vcpu_fd,
                KVM_REG_ARM64_CORE_PC,
                EL1_ENTRY_IPA,
                "KVM_SET_ONE_REG(PC)",
            )?;
        }

        // Execute real EL1 code inside `/dev/kvm`.
        let t_run = Instant::now();
        let mut captured_exit: Option<El1Exit> = None;
        for _ in 0..MAX_RUN_ITERS {
            match ioctl_arg(vcpu_fd, KVM_RUN, 0) {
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
                    return Err(El1GuestError::IoctlFailed {
                        op: "KVM_RUN",
                        source,
                    });
                }
            }

            let run = self.run_map.read_snapshot();
            match run.exit_reason {
                KVM_EXIT_INTR => continue,
                KVM_EXIT_HYPERCALL => {
                    let hc = run.hypercall();
                    self.pending_mmio_complete = false;
                    // On Linux ARM64 KVM (`KVM_SMCCC_FILTER_FWD_TO_USER`), `kvm_run::hypercall`
                    // populates `nr` and `flags`, while SMCCC arguments reside in guest `X1..X6`
                    // and the return status is written back to `X0` via `KVM_SET_ONE_REG`.
                    let amx_state_t = get_one_reg_u64(
                        vcpu_fd,
                        kvm_reg_arm64_core_x(1),
                        "KVM_GET_ONE_REG(X1)",
                    )?;
                    let magic = get_one_reg_u64(
                        vcpu_fd,
                        kvm_reg_arm64_core_x(2),
                        "KVM_GET_ONE_REG(X2)",
                    )?;
                    set_one_reg_u64(
                        vcpu_fd,
                        kvm_reg_arm64_core_x(0),
                        0,
                        "KVM_SET_ONE_REG(X0)",
                    )?;
                    captured_exit = Some(El1Exit::Hypercall {
                        nr: hc.nr,
                        amx_state_t,
                        magic,
                        flags: hc.flags,
                    });
                    break;
                }
                KVM_EXIT_MMIO => {
                    let mmio = run.mmio();
                    self.pending_mmio_complete = true;
                    captured_exit = Some(El1Exit::Mmio {
                        phys_addr: mmio.phys_addr,
                        value: u64::from_le_bytes(mmio.data),
                        len: mmio.len,
                        is_write: mmio.is_write != 0,
                    });
                    break;
                }
                other => {
                    let detail = self.format_unexpected_exit(&run);
                    return Err(El1GuestError::UnexpectedExit {
                        exit_reason: other,
                        detail,
                    });
                }
            }
        }
        let run_elapsed_ns = t_run.elapsed().as_nanos() as u64;

        let exit = captured_exit.ok_or(El1GuestError::RunIterationLimitExceeded {
            max_iters: MAX_RUN_ITERS,
        })?;

        // Verify live guest RAM mutations and AMX quiescence BEFORE rewinding.
        let observed_page1_magic = read_u64_le(&self.arena, EL1_DIRTY_PAGE1_INDEX * PAGE_SIZE)?;
        if observed_page1_magic != EL1_MAGIC_PATTERN {
            return Err(El1GuestError::MagicMismatch {
                location: "page1[0]",
                expected: EL1_MAGIC_PATTERN,
                actual: observed_page1_magic,
            });
        }

        let observed_stack_magic = read_u64_le(
            &self.arena,
            EL1_DIRTY_PAGE1_INDEX * PAGE_SIZE + EL1_STACK_FRAME_OFFSET,
        )?;
        if observed_stack_magic != EL1_MAGIC_PATTERN {
            return Err(El1GuestError::MagicMismatch {
                location: "page1[sp-16]",
                expected: EL1_MAGIC_PATTERN,
                actual: observed_stack_magic,
            });
        }

        let observed_page2_magic = read_u64_le(&self.arena, EL1_DIRTY_PAGE2_INDEX * PAGE_SIZE)?;
        if observed_page2_magic != EL1_MAGIC_PATTERN_PAGE2 {
            return Err(El1GuestError::MagicMismatch {
                location: "page2[0]",
                expected: EL1_MAGIC_PATTERN_PAGE2,
                actual: observed_page2_magic,
            });
        }

        let observed_amx_state_t =
            read_u64_le(&self.arena, EL1_DIRTY_PAGE2_INDEX * PAGE_SIZE + 8)?;
        let amx_quiescent = is_amx_quiescent(observed_amx_state_t);
        if !amx_quiescent {
            return Err(El1GuestError::AmxNotQuiescent {
                amx_state_t: observed_amx_state_t,
            });
        }

        // Validate exit payload carries our deterministic magic & quiescent AMX bit.
        match exit {
            El1Exit::Hypercall {
                nr,
                amx_state_t,
                magic,
                ..
            } => {
                if nr != u64::from(EL1_HVC_EXIT_FUNC_ID) {
                    return Err(El1GuestError::MagicMismatch {
                        location: "hypercall.nr",
                        expected: u64::from(EL1_HVC_EXIT_FUNC_ID),
                        actual: nr,
                    });
                }
                if !is_amx_quiescent(amx_state_t) {
                    return Err(El1GuestError::AmxNotQuiescent { amx_state_t });
                }
                if magic != EL1_MAGIC_PATTERN {
                    return Err(El1GuestError::MagicMismatch {
                        location: "hypercall.x2",
                        expected: EL1_MAGIC_PATTERN,
                        actual: magic,
                    });
                }
            }
            El1Exit::Mmio {
                phys_addr,
                value,
                len,
                is_write,
            } => {
                if phys_addr != EL1_EXIT_MMIO_IPA {
                    return Err(El1GuestError::MagicMismatch {
                        location: "mmio.phys_addr",
                        expected: EL1_EXIT_MMIO_IPA,
                        actual: phys_addr,
                    });
                }
                if !is_write || len != 8 {
                    return Err(El1GuestError::UnexpectedExit {
                        exit_reason: KVM_EXIT_MMIO,
                        detail: format!("expected 8-byte MMIO write, got len={len} is_write={is_write}"),
                    });
                }
                if value != EL1_MAGIC_PATTERN {
                    return Err(El1GuestError::MagicMismatch {
                        location: "mmio.data",
                        expected: EL1_MAGIC_PATTERN,
                        actual: value,
                    });
                }
            }
        }

        // Read live hardware KVM dirty bitmap directly into `cow_fork::DirtyBitmap`.
        let mut dirty_bitmap = DirtyBitmap::new();
        let mut dirty_log = KvmDirtyLog::from_bitmap(self.slot_id, dirty_bitmap.words_mut());
        ioctl_ptr(self.vm_fd.as_raw_fd(), KVM_GET_DIRTY_LOG, &mut dirty_log).map_err(|source| {
            El1GuestError::IoctlFailed {
                op: "KVM_GET_DIRTY_LOG",
                source,
            }
        })?;
        dirty_bitmap.mask_to_pages(self.arena.cow_ram().page_count());
        let dirty_pages: Vec<usize> = dirty_bitmap.iter_dirty().collect();

        // Ingest hardware dirty bitmap and rewind guest RAM in-place (<100 us).
        self.arena.cow_ram_mut().ingest_kvm_dirty_bitmap(&dirty_bitmap);
        let rewind_stats =
            self.tree
                .rewind_in_place(&mut self.arena, self.tree.root(), self.tree.root())?;

        // Re-arm Stage-2 write-protection on the rewound dirty pages.
        if self.manual_dirty_protect && dirty_bitmap.any() {
            let mut clear_mask = dirty_bitmap;
            let mut clear_log = KvmClearDirtyLog::from_bitmap(
                self.slot_id,
                0,
                self.arena.cow_ram().page_count() as u32,
                clear_mask.words_mut(),
            );
            ioctl_ptr(self.vm_fd.as_raw_fd(), KVM_CLEAR_DIRTY_LOG, &mut clear_log).map_err(
                |source| El1GuestError::IoctlFailed {
                    op: "KVM_CLEAR_DIRTY_LOG",
                    source,
                },
            )?;
        }

        // Verify 100% byte-identical restoration across the entire guest RAM slot.
        let post_rewind_byte_exact =
            self.arena.cow_ram().as_slice() == self.golden_reference.as_slice();
        if !post_rewind_byte_exact {
            return Err(El1GuestError::RewindVerificationFailed);
        }

        Ok(El1RunReport {
            exit,
            smccc_filter_active: self.smccc_filter_active,
            aurora_amx_enabled: self.aurora_amx_enabled,
            vendor_hyp_bmap2: self.vendor_hyp_bmap2,
            observed_page1_magic,
            observed_stack_magic,
            observed_page2_magic,
            observed_amx_state_t,
            amx_quiescent,
            dirty_bitmap,
            dirty_pages,
            run_elapsed_ns,
            rewind_stats,
            post_rewind_byte_exact,
        })
    }

    fn format_unexpected_exit(&self, run: &KvmRun) -> String {
        let fd = self.vcpu_fd.as_raw_fd();
        let pc = get_one_reg_u64(fd, KVM_REG_ARM64_CORE_PC, "PC").unwrap_or(u64::MAX);
        let pstate = get_one_reg_u64(fd, KVM_REG_ARM64_CORE_PSTATE, "PSTATE").unwrap_or(u64::MAX);
        let sp_el1 = get_one_reg_u64(fd, KVM_REG_ARM64_CORE_SP_EL1, "SP_EL1").unwrap_or(u64::MAX);
        let elr_el1 = get_one_reg_u64(fd, KVM_REG_ARM64_CORE_ELR_EL1, "ELR_EL1").unwrap_or(u64::MAX);
        let x1 = get_one_reg_u64(fd, kvm_reg_arm64_core_x(1), "X1").unwrap_or(u64::MAX);
        let extra = match run.exit_reason {
            KVM_EXIT_FAIL_ENTRY => {
                let fe = run.fail_entry();
                format!(
                    "fail_entry(reason=0x{:x}, cpu={})",
                    fe.hardware_entry_failure_reason, fe.cpu
                )
            }
            KVM_EXIT_INTERNAL_ERROR => {
                let ie = run.internal();
                format!(
                    "internal(suberror={}, ndata={}, d0=0x{:x})",
                    ie.suberror, ie.ndata, ie.data[0]
                )
            }
            KVM_EXIT_ARM_NISV => {
                let n = run.arm_nisv();
                format!("arm_nisv(esr_iss=0x{:x}, fault_ipa=0x{:x})", n.esr_iss, n.fault_ipa)
            }
            KVM_EXIT_MEMORY_FAULT => {
                let mf = run.memory_fault();
                format!(
                    "memory_fault(flags=0x{:x}, gpa=0x{:x}, size=0x{:x})",
                    mf.flags, mf.gpa, mf.size
                )
            }
            KVM_EXIT_SYSTEM_EVENT => {
                let se = run.system_event();
                format!("system_event(type={}, ndata={})", se.event_type, se.ndata)
            }
            _ => String::from("unclassified"),
        };
        format!(
            "{extra} pc=0x{pc:x} pstate=0x{pstate:x} sp_el1=0x{sp_el1:x} elr_el1=0x{elr_el1:x} x1=0x{x1:x}"
        )
    }
}

/// Runs one end-to-end bare-metal ARM64 EL1 micro-guest inside `/dev/kvm` with
/// default Apple M2 configuration and rewinds guest RAM byte-identically.
pub fn run_el1_micro_guest() -> Result<El1RunReport, El1GuestError> {
    run_el1_micro_guest_with(El1GuestConfig::default())
}

/// Runs one end-to-end bare-metal ARM64 EL1 micro-guest inside `/dev/kvm` with
/// explicit [`El1GuestConfig`] and rewinds guest RAM byte-identically.
pub fn run_el1_micro_guest_with(config: El1GuestConfig) -> Result<El1RunReport, El1GuestError> {
    let mut vm = El1MicroVm::new(config)?;
    vm.run_and_rewind()
}

// ============================================================================
// Unit & Live `/dev/kvm` Hardware Proof Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use kvm_m2::KVM_HYPERCALL_EXIT_SMC;

    #[test]
    fn payload_encoding_matches_exact_aarch64_disassembly_and_sub_128b_budget() {
        assert_eq!(EL1_MICRO_GUEST_PAYLOAD.len(), 25);
        assert_eq!(EL1_MICRO_GUEST_PAYLOAD_BYTES, 100);
        const {
            assert!(EL1_MICRO_GUEST_PAYLOAD_BYTES < MAX_PAYLOAD_BYTES);
        }

        // Verified against GNU `as` + `objdump -dr` on AArch64 (`0` relocations).
        const EXPECTED_WORDS: [u32; 25] = [
            0x1002_000a, // adr   x10, .+0x4000
            0x9140_114b, // add   x11, x10, #0x4, lsl #12
            0xd286_2605, // movz  x5, #0x3130
            0xf2a8_c625, // movk  x5, #0x4631, lsl #16
            0xf2cb_0ae5, // movk  x5, #0x5857, lsl #32
            0xf2e8_29a5, // movk  x5, #0x414d, lsl #48
            0xf900_0145, // str   x5, [x10]
            0xd100_43ff, // sub   sp, sp, #0x10
            0xf900_03e5, // str   x5, [sp]
            0x9100_44a6, // add   x6, x5, #0x11
            0xf900_0166, // str   x6, [x11]
            0xd53c_f161, // mrs   x1, s3_4_c15_c1_3 (SYS_IMP_APL_AMX_STATE_T)
            0x3600_0061, // tbz   w1, #0, +12
            0x0020_1221, // AMX_CLR
            0xd53c_f161, // mrs   x1, s3_4_c15_c1_3
            0xf900_0561, // str   x1, [x11, #8]
            0x9240_0027, // and   x7, x1, #0x1
            0xaa07_00a5, // orr   x5, x5, x7
            0xd280_0020, // movz  x0, #0x0001
            0xf2b8_6000, // movk  x0, #0xc300, lsl #16
            0xaa05_03e2, // mov   x2, x5
            0xd2a0_1e04, // movz  x4, #0x00f0, lsl #16
            0xd400_0002, // hvc   #0
            0xf900_0085, // str   x5, [x4]
            0x17ff_ffe8, // b     -96 (0x00)
        ];

        assert_eq!(EL1_MICRO_GUEST_PAYLOAD, &EXPECTED_WORDS);

        let bytes = payload_le_bytes();
        assert_eq!(bytes.len(), 100);
        assert_eq!(&bytes[0..4], &EXPECTED_WORDS[0].to_le_bytes());
        assert_eq!(&bytes[96..100], &EXPECTED_WORDS[24].to_le_bytes());
    }

    #[test]
    fn arm64_core_reg_ids_and_smccc_filter_match_live_uapi() {
        assert_eq!(kvm_reg_arm64_core_x(0), 0x6030_0000_0010_0000);
        assert_eq!(kvm_reg_arm64_core_x(1), 0x6030_0000_0010_0002);
        assert_eq!(kvm_reg_arm64_core_x(5), 0x6030_0000_0010_000a);
        assert_eq!(KVM_REG_ARM64_CORE_SP_EL0, 0x6030_0000_0010_003e);
        assert_eq!(KVM_REG_ARM64_CORE_PC, 0x6030_0000_0010_0040);
        assert_eq!(KVM_REG_ARM64_CORE_PSTATE, 0x6030_0000_0010_0042);
        assert_eq!(KVM_REG_ARM64_CORE_SP_EL1, 0x6030_0000_0010_0044);
        assert_eq!(KVM_REG_ARM64_CORE_ELR_EL1, 0x6030_0000_0010_0046);
        assert_eq!(PSTATE_EL1H_DAIF, 0x3c5);

        let filter = KvmSmcccFilter::forward_to_user(EL1_HVC_EXIT_FUNC_ID, 1);
        assert_eq!(size_of::<KvmSmcccFilter>(), 24);
        assert_eq!(align_of::<KvmSmcccFilter>(), 4);
        assert_eq!(filter.base, 0xC300_0001);
        assert_eq!(filter.nr_functions, 1);
        assert_eq!(filter.action, KVM_SMCCC_FILTER_FWD_TO_USER);
    }

    #[test]
    fn live_kvm_el1_micro_guest_hypercall_dirty_log_and_sub_100us_rewind() {
        let mut vm = match El1MicroVm::new(El1GuestConfig::default()) {
            Ok(vm) => vm,
            Err(El1GuestError::KvmUnavailable(err)) => {
                eprintln!("[el1-guest] skipping live KVM test (/dev/kvm unavailable: {err})");
                return;
            }
            Err(err) => panic!("El1MicroVm::new failed on live /dev/kvm: {err}"),
        };

        // Run 5 back-to-back live KVM execution + dirty-log + in-place rewind cycles
        // on the same 36-bit IPA VM and vCPU 0.
        let mut rewind_samples_ns = Vec::with_capacity(5);
        for cycle in 0..5 {
            let report = vm
                .run_and_rewind()
                .unwrap_or_else(|e| panic!("cycle {cycle} failed: {e}"));

            // Prove exact pages {1, 2} dirtied (Page 0 code page + Pages 3..63 stay clean!).
            assert_eq!(
                report.dirty_pages,
                [EL1_DIRTY_PAGE1_INDEX, EL1_DIRTY_PAGE2_INDEX],
                "cycle {cycle}: expected exact dirty pages [1, 2]"
            );
            assert_eq!(report.dirty_bitmap.count_dirty(), 2);
            assert!(!report.dirty_bitmap.is_set(0), "Page 0 code page must remain clean");

            // Prove EL1 guest wrote magic via both GPA and SP_EL1, and verified AMX quiescence.
            assert_eq!(report.observed_page1_magic, EL1_MAGIC_PATTERN);
            assert_eq!(report.observed_stack_magic, EL1_MAGIC_PATTERN);
            assert_eq!(report.observed_page2_magic, EL1_MAGIC_PATTERN_PAGE2);
            assert!(report.amx_quiescent);
            assert!(is_amx_quiescent(report.observed_amx_state_t));

            // Prove clean HVC #0 hypercall exit (or MMIO fallback if filter unsupported).
            match report.exit {
                El1Exit::Hypercall {
                    nr,
                    amx_state_t,
                    magic,
                    flags,
                } => {
                    assert_eq!(nr, u64::from(EL1_HVC_EXIT_FUNC_ID));
                    assert!(is_amx_quiescent(amx_state_t));
                    assert_eq!(magic, EL1_MAGIC_PATTERN);
                    assert_eq!(flags & KVM_HYPERCALL_EXIT_SMC, 0);
                }
                El1Exit::Mmio {
                    phys_addr,
                    value,
                    len,
                    is_write,
                } => {
                    assert!(!report.smccc_filter_active);
                    assert_eq!(phys_addr, EL1_EXIT_MMIO_IPA);
                    assert_eq!(value, EL1_MAGIC_PATTERN);
                    assert_eq!(len, 8);
                    assert!(is_write);
                }
            }

            // Prove SnapshotTree restored Page 1 from golden base & zero-scrubbed Page 2.
            assert_eq!(report.rewind_stats.dirty_pages_restored, 2);
            assert_eq!(report.rewind_stats.restored_from_base, 1);
            assert_eq!(report.rewind_stats.zero_scrubbed_pages, 1);
            assert_eq!(report.rewind_stats.bytes_copied, PAGE_SIZE);
            assert!(report.post_rewind_byte_exact);

            // Verify golden Page 1 sentinel is intact and Page 2 is zeroed after rewind.
            assert_eq!(
                read_u64_le(vm.arena(), EL1_DIRTY_PAGE1_INDEX * PAGE_SIZE).expect("p1"),
                EL1_GOLDEN_PAGE1_SENTINEL
            );
            assert_eq!(
                read_u64_le(
                    vm.arena(),
                    EL1_DIRTY_PAGE1_INDEX * PAGE_SIZE + EL1_STACK_FRAME_OFFSET
                )
                .expect("p1 stack"),
                0
            );
            assert_eq!(
                read_u64_le(vm.arena(), EL1_DIRTY_PAGE2_INDEX * PAGE_SIZE).expect("p2"),
                0
            );

            eprintln!(
                "[el1-guest live cycle={cycle}] exit={:?} smccc_filter={} aurora_amx={} dirty={:?} run={:.1}us rewind={:.1}us byte_exact={}",
                report.exit,
                report.smccc_filter_active,
                report.aurora_amx_enabled,
                report.dirty_pages,
                report.run_elapsed_ns as f64 / 1_000.0,
                report.rewind_stats.elapsed_ns as f64 / 1_000.0,
                report.post_rewind_byte_exact,
            );
            rewind_samples_ns.push(report.rewind_stats.elapsed_ns);
        }

        rewind_samples_ns.sort_unstable();
        let p50_ns = rewind_samples_ns[rewind_samples_ns.len() / 2];
        let min_ns = rewind_samples_ns[0];
        let max_ns = *rewind_samples_ns.last().expect("samples");
        eprintln!(
            "[el1-guest live summary] 5 cycles: min={:.1}us p50={:.1}us max={:.1}us [budget <100.0us]",
            min_ns as f64 / 1_000.0,
            p50_ns as f64 / 1_000.0,
            max_ns as f64 / 1_000.0,
        );
        assert!(
            p50_ns < 100_000,
            "median live EL1 rewind exceeded 100 us budget: p50={:.1} us (min={:.1} us, max={:.1} us)",
            p50_ns as f64 / 1_000.0,
            min_ns as f64 / 1_000.0,
            max_ns as f64 / 1_000.0,
        );
    }

    #[test]
    fn live_kvm_el1_micro_guest_mmio_exit_and_single_shot_api() {
        // 1. Exercise top-level `run_el1_micro_guest()` convenience entrypoint.
        match run_el1_micro_guest() {
            Ok(report) => {
                assert_eq!(
                    report.dirty_pages,
                    [EL1_DIRTY_PAGE1_INDEX, EL1_DIRTY_PAGE2_INDEX]
                );
                assert!(report.amx_quiescent);
                assert!(report.post_rewind_byte_exact);
            }
            Err(El1GuestError::KvmUnavailable(err)) => {
                eprintln!("[el1-guest] skipping live MMIO test (/dev/kvm unavailable: {err})");
                return;
            }
            Err(err) => panic!("run_el1_micro_guest failed: {err}"),
        }

        // 2. Exercise explicit `ExitMode::Mmio` across 2 cycles (proving `b _start`
        //    loop-back cleanly handles KVM's `kvm_handle_mmio_return` PC advance).
        let mut vm = El1MicroVm::new(El1GuestConfig {
            ram_pages: DEFAULT_GUEST_PAGES,
            exit_mode: ExitMode::Mmio,
            require_amx_feature: false,
        })
        .expect("El1MicroVm(ExitMode::Mmio)");
        assert!(!vm.smccc_filter_active());

        for cycle in 0..2 {
            let report = vm
                .run_and_rewind()
                .unwrap_or_else(|e| panic!("MMIO cycle {cycle} failed: {e}"));
            assert_eq!(
                report.exit,
                El1Exit::Mmio {
                    phys_addr: EL1_EXIT_MMIO_IPA,
                    value: EL1_MAGIC_PATTERN,
                    len: 8,
                    is_write: true,
                }
            );
            assert_eq!(
                report.dirty_pages,
                [EL1_DIRTY_PAGE1_INDEX, EL1_DIRTY_PAGE2_INDEX]
            );
            assert!(report.amx_quiescent);
            assert!(report.post_rewind_byte_exact);
            eprintln!(
                "[el1-guest live MMIO cycle={cycle}] phys=0x{:x} val=0x{:016x} dirty={:?} rewind={:.1}us",
                EL1_EXIT_MMIO_IPA,
                EL1_MAGIC_PATTERN,
                report.dirty_pages,
                report.rewind_stats.elapsed_ns as f64 / 1_000.0,
            );
        }
    }
}
