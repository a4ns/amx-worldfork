//! 4-way parallel `q-cell` KVM CoW fork pool for Apple Silicon M2 (`linux-aurora 7.3`).
//!
//! # Architecture
//!
//! Built directly on stock `linux-aurora 7.3` `/dev/kvm` without `userfaultfd` or
//! custom kernel patches:
//!
//! 1. **4 pre-warmed 36-bit IPA KVM cells ([`KvmCell`]):** Each cell owns an isolated
//!    `KVM_CREATE_VM(36)` VM fd, `vCPU 0`, `mmap`'d `kvm_run`, and a private
//!    `16 KiB`-aligned Slot 0 CoW RAM mapping (`KVM_MEM_LOG_DIRTY_PAGES`, up to `128 MiB`
//!    tracked by a `1 KiB` L1-resident [`DirtyBitmap`]).
//! 2. **Zero-copy `KVM_MEM_READONLY` shared weights & code:** All 4 cells bind the
//!    **exact same** `Arc<ReadOnlyWeightSlab>` (`PROT_READ` host pages + Stage-2
//!    `KVM_MEM_READONLY` Slot 1 at [`IPA_RO_WEIGHTS_BASE`]), achieving **`0 B` duplicated
//!    weight/code RAM** across the 4-way hive and hardware Stage-2 trapping on illegal writes
//!    ([`CellExit::ReadOnlyWriteFault`]).
//! 3. **4-way parallel worker pool ([`CowForkPool`]):** Keeps 4 dedicated worker threads
//!    (optionally pinned to M2's 4 Blizzard E-cores `0..=3` via [`PoolAffinity`]), each
//!    affined to one [`KvmCell`] to eliminate thread-spawn latency and vCPU cross-core
//!    migration overhead while staying `0%` CPU when idle.
//! 4. **Selective `<4 ms` dirty-bitmap fork & rewind:** Uses
//!    `KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2` (`= 3`), `KVM_GET_DIRTY_LOG`, incremental
//!    [`SnapshotTree::rewind_in_place`], `KVM_CLEAR_DIRTY_LOG`, and architectural
//!    [`VcpuSnapshot`] restore so only pages dirtied since the LCA snapshot are touched.

use core::ffi::{c_int, c_ulong, c_void};
use core::fmt;
use core::mem::size_of;
use core::ptr::{self, NonNull};
use core::sync::atomic::{Ordering, fence};
use std::fs::OpenOptions;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, RwLock};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use cow_fork::{
    ArenaError, DirtyBitmap, GuestMemoryArena, IPA_COW_RAM_BASE, IPA_RO_WEIGHTS_BASE,
    KvmSlotDescriptor, MAX_COW_PAGES, MAX_FORK_WAYS, PAGE_SIZE, ReadOnlyWeightSlab, RewindStats,
    SnapshotError, SnapshotId, SnapshotMeta, SnapshotTree,
};
use kvm_m2::{
    AMX_CLR_INSN, IoctlReq, KVM_API_VERSION, KVM_ARM_PREFERRED_TARGET, KVM_ARM_VCPU_INIT,
    KVM_CAP_ARM_VM_IPA_SIZE, KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2, KVM_CAP_READONLY_MEM,
    KVM_CHECK_EXTENSION, KVM_CLEAR_DIRTY_LOG, KVM_CREATE_VCPU, KVM_CREATE_VM, KVM_ENABLE_CAP,
    KVM_EXIT_ARM_NISV, KVM_EXIT_FAIL_ENTRY, KVM_EXIT_HYPERCALL, KVM_EXIT_INTERNAL_ERROR,
    KVM_EXIT_INTR, KVM_EXIT_MEMORY_FAULT, KVM_EXIT_MMIO, KVM_EXIT_SYSTEM_EVENT,
    KVM_GET_API_VERSION, KVM_GET_DIRTY_LOG, KVM_GET_ONE_REG, KVM_GET_VCPU_MMAP_SIZE,
    KVM_REG_ARM_VENDOR_HYP_BMAP_2, KVM_REG_ARM_VENDOR_HYP_MASK_AURORA_APPLE_AMX, KVM_RUN,
    KVM_SET_DEVICE_ATTR, KVM_SET_ONE_REG, KVM_SET_USER_MEMORY_REGION, KvmClearDirtyLog,
    KvmDeviceAttr, KvmDirtyLog, KvmEnableCap, KvmOneReg, KvmRun, KvmUserspaceMemoryRegion,
    KvmVcpuInit, SYS_IMP_APL_AMX_STATE_T, is_amx_quiescent, kvm_vm_type_m2,
};

use crate::{
    EL1_EXIT_MMIO_IPA, EL1_HVC_EXIT_FUNC_ID, ExitMode, KVM_ARM_VM_SMCCC_CTRL,
    KVM_ARM_VM_SMCCC_FILTER, KVM_REG_ARM64_CORE_ELR_EL1, KVM_REG_ARM64_CORE_PC,
    KVM_REG_ARM64_CORE_PSTATE, KVM_REG_ARM64_CORE_SP_EL0, KVM_REG_ARM64_CORE_SP_EL1,
    KvmSmcccFilter, PSTATE_EL1H_DAIF, kvm_reg_arm64_core_x,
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
    fn sched_setaffinity(pid: c_int, cpusetsize: usize, mask: *const u64) -> c_int;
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

/// Best-effort pins the current thread to logical CPU `cpu` using Linux `sched_setaffinity`.
/// Returns `Some(cpu)` on success or `None` if unsupported/denied by the host cpuset.
fn try_pin_current_thread(cpu: usize) -> Option<usize> {
    if cpu >= 1024 {
        return None;
    }
    let mut mask = [0u64; 16];
    mask[cpu >> 6] = 1u64 << (cpu & 63);
    // SAFETY: `pid = 0` targets the calling thread; `mask` is 128 bytes (`cpu_set_t`).
    let rc = unsafe { sched_setaffinity(0, size_of::<[u64; 16]>(), mask.as_ptr()) };
    if rc == 0 { Some(cpu) } else { None }
}

// ============================================================================
// Public Hive constants & verified bare-metal AArch64 EL1 payloads
// ============================================================================

/// Fixed 4-way speculative hive width matching Apple M2's 4 Blizzard E-cores.
pub const POOL_WAYS: usize = MAX_FORK_WAYS;

/// Guest IPA of Page 0 in the shared `KVM_MEM_READONLY` Slot 1 (shared EL1 code page).
pub const HIVE_CODE_IPA: u64 = IPA_RO_WEIGHTS_BASE;

/// Byte offset inside [`HIVE_CODE_IPA`] where [`HIVE_RO_VIOLATION_PAYLOAD`] resides.
pub const HIVE_RO_FAULT_OFFSET: usize = 0x100;

/// Guest IPA of the read-only write-violation probe inside shared `KVM_MEM_READONLY` Slot 1.
pub const HIVE_RO_FAULT_IPA: u64 = HIVE_CODE_IPA + HIVE_RO_FAULT_OFFSET as u64;

/// Guest IPA of Page 1+ in shared `KVM_MEM_READONLY` Slot 1 (shared model weight bytes).
pub const HIVE_WEIGHTS_DATA_IPA: u64 = IPA_RO_WEIGHTS_BASE + PAGE_SIZE as u64;

/// Default stack top for Hive guests inside Slot 0 (`IPA_COW_RAM_BASE + 16 KiB`).
pub const HIVE_DEFAULT_STACK_TOP_IPA: u64 = IPA_COW_RAM_BASE + PAGE_SIZE as u64;

/// Default maximum `KVM_RUN` retry iterations per cell execution.
pub const DEFAULT_MAX_RUN_ITERS: usize = 64;

#[must_use]
const fn insn_ldr_uoff64(rt: u32, rn: u32, byte_offset: u32) -> u32 {
    assert!((byte_offset & 7) == 0, "64-bit LDR offset must be 8-byte aligned");
    let imm12 = (byte_offset >> 3) & 0xfff;
    0xf940_0000 | (imm12 << 10) | ((rn & 0x1f) << 5) | (rt & 0x1f)
}

#[must_use]
const fn insn_str_uoff64(rt: u32, rn: u32, byte_offset: u32) -> u32 {
    assert!((byte_offset & 7) == 0, "64-bit STR offset must be 8-byte aligned");
    let imm12 = (byte_offset >> 3) & 0xfff;
    0xf900_0000 | (imm12 << 10) | ((rn & 0x1f) << 5) | (rt & 0x1f)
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
const fn insn_add_reg(rd: u32, rn: u32, rm: u32) -> u32 {
    0x8b00_0000 | ((rm & 0x1f) << 16) | ((rn & 0x1f) << 5) | (rd & 0x1f)
}

#[must_use]
const fn insn_cmp_reg(rn: u32, rm: u32) -> u32 {
    0xeb00_001f | ((rm & 0x1f) << 16) | ((rn & 0x1f) << 5)
}

#[must_use]
const fn insn_eor_reg_lsl(rd: u32, rn: u32, rm: u32, shift: u32) -> u32 {
    0xca00_0000
        | ((rm & 0x1f) << 16)
        | ((shift & 0x3f) << 10)
        | ((rn & 0x1f) << 5)
        | (rd & 0x1f)
}

#[must_use]
const fn insn_orr_reg(rd: u32, rn: u32, rm: u32) -> u32 {
    0xaa00_0000 | ((rm & 0x1f) << 16) | ((rn & 0x1f) << 5) | (rd & 0x1f)
}

#[must_use]
const fn insn_and_bit0(rd: u32, rn: u32) -> u32 {
    0x9240_0000 | ((rn & 0x1f) << 5) | (rd & 0x1f)
}

#[must_use]
const fn insn_and_clear_bit0(rd: u32, rn: u32) -> u32 {
    // `AND Xd, Xn, #0xfffffffffffffffe` (sf=1, N=1, immr=63, imms=62).
    0x927f_f800 | ((rn & 0x1f) << 5) | (rd & 0x1f)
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
const fn insn_cbz(rt: u32, rel_insns: i32) -> u32 {
    let imm19 = (rel_insns as u32) & 0x7_ffff;
    0xb400_0000 | (imm19 << 5) | (rt & 0x1f)
}

#[must_use]
const fn insn_b_lo(rel_insns: i32) -> u32 {
    let imm19 = (rel_insns as u32) & 0x7_ffff;
    0x5400_0003 | (imm19 << 5)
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
const fn insn_hvc(imm16: u16) -> u32 {
    0xd400_0002 | ((imm16 as u32) << 5)
}

#[must_use]
const fn insn_b(rel_insns: i32) -> u32 {
    0x1400_0000 | ((rel_insns as u32) & 0x03ff_ffff)
}

/// Hand-assembled position-independent AArch64 EL1 Hive micro-workload (`30` insns = `120 B`).
///
/// Designed to execute directly from shared `KVM_MEM_READONLY` Slot 1 ([`HIVE_CODE_IPA`])
/// across all 4 parallel KVM cells simultaneously:
/// - Inputs:
///   - `X0`: speculative `branch_id`
///   - `X1`: `dirty_page_count` (`16 KiB` pages in Slot 0 to mutate; `0` allowed)
///   - `X2`: starting CoW RAM guest IPA (e.g. `IPA_COW_RAM_BASE + start_page * PAGE_SIZE`)
///   - `X3`: shared `KVM_MEM_READONLY` weight address (e.g. [`HIVE_WEIGHTS_DATA_IPA`])
/// - Behavior:
///   - Reads 64-bit shared weight word `W = *(u64*)X3` from `KVM_MEM_READONLY`.
///   - Computes `tag = expected_hive_tag(W, branch_id)` (bit 0 guaranteed `0`).
///   - Mutates exact `16 KiB` pages `0..X1` starting at `X2`, storing `tag + i` at `+0`
///     and `tag ^ i` at `+8` on each page.
///   - Enforces the mandatory Apple AMX quiescent barrier (`SYS_IMP_APL_AMX_STATE_T & 1 == 0`),
///     issuing `AMX_CLR` if active, and folds bit `0` into `tag`.
///   - Exits cleanly via `HVC #0` (`X0 = 0xC300_0001`, `X1 = amx_state_t`, `X2 = tag`,
///     `X3 = dirty_page_count`) or falls through to `STR X5, [0x00F0_0000]` MMIO doorbell.
const HIVE_EL1_INSNS: [u32; 30] = [
    // 0x00: ldr x9, [x3]
    insn_ldr_uoff64(9, 3, 0),
    // 0x04: add x10, x0, #1
    insn_add_imm12(10, 0, 1),
    // 0x08: eor x5, x9, x10
    insn_eor_reg_lsl(5, 9, 10, 0),
    // 0x0c: eor x5, x5, x10, lsl #32
    insn_eor_reg_lsl(5, 5, 10, 32),
    // 0x10: and x5, x5, #~1
    insn_and_clear_bit0(5, 5),
    // 0x14: movz x13, #0
    insn_movz(13, 0, 0),
    // 0x18: mov x14, x2
    insn_orr_reg(14, 31, 2),
    // 0x1c: cbz x1, +9 insns (0x40)
    insn_cbz(1, 9),
    // 0x20 (.Lloop): add x15, x5, x13
    insn_add_reg(15, 5, 13),
    // 0x24: str x15, [x14]
    insn_str_uoff64(15, 14, 0),
    // 0x28: eor x16, x5, x13
    insn_eor_reg_lsl(16, 5, 13, 0),
    // 0x2c: str x16, [x14, #8]
    insn_str_uoff64(16, 14, 8),
    // 0x30: add x14, x14, #4, lsl #12  (+= 16 KiB)
    insn_add_imm12_lsl12(14, 14, (PAGE_SIZE >> 12) as u32),
    // 0x34: add x13, x13, #1
    insn_add_imm12(13, 13, 1),
    // 0x38: cmp x13, x1
    insn_cmp_reg(13, 1),
    // 0x3c: b.lo -7 insns (0x20)
    insn_b_lo(-7),
    // 0x40 (.Lamx): mrs x1, SYS_IMP_APL_AMX_STATE_T
    insn_mrs(1, SYS_IMP_APL_AMX_STATE_T),
    // 0x44: tbz w1, #0, +3 insns (0x50)
    insn_tbz_bit0(1, 3),
    // 0x48: AMX_CLR
    AMX_CLR_INSN,
    // 0x4c: mrs x1, SYS_IMP_APL_AMX_STATE_T
    insn_mrs(1, SYS_IMP_APL_AMX_STATE_T),
    // 0x50 (.Lamx_done): and x7, x1, #1
    insn_and_bit0(7, 1),
    // 0x54: orr x5, x5, x7
    insn_orr_reg(5, 5, 7),
    // 0x58..0x5c: x0 = EL1_HVC_EXIT_FUNC_ID (0xC300_0001)
    insn_movz(0, (EL1_HVC_EXIT_FUNC_ID & 0xffff) as u16, 0),
    insn_movk(0, ((EL1_HVC_EXIT_FUNC_ID >> 16) & 0xffff) as u16, 1),
    // 0x60: mov x2, x5
    insn_orr_reg(2, 31, 5),
    // 0x64: mov x3, x13
    insn_orr_reg(3, 31, 13),
    // 0x68: movz x4, #0x00f0, lsl #16 (EL1_EXIT_MMIO_IPA)
    insn_movz(4, ((EL1_EXIT_MMIO_IPA >> 16) & 0xffff) as u16, 1),
    // 0x6c: hvc #0
    insn_hvc(0),
    // 0x70: str x5, [x4]
    insn_str_uoff64(5, 4, 0),
    // 0x74: b .
    insn_b(0),
];

/// Hand-assembled 4-instruction (`16 B`) payload probing hardware `KVM_MEM_READONLY` write faults.
///
/// Attempts `STR X0, [X3]` into a read-only weight slot, triggering a hardware Stage-2
/// data abort (`KVM_EXIT_MMIO`, `is_write = 1`) classified as [`CellExit::ReadOnlyWriteFault`].
const HIVE_RO_VIOLATION_INSNS: [u32; 4] = [
    // 0x00: str x0, [x3]
    insn_str_uoff64(0, 3, 0),
    // 0x04..0x0c: unreachable HVC fallback if RO protection were absent
    insn_movz(0, (EL1_HVC_EXIT_FUNC_ID & 0xffff) as u16, 0),
    insn_movk(0, ((EL1_HVC_EXIT_FUNC_ID >> 16) & 0xffff) as u16, 1),
    insn_hvc(0),
];

/// Position-independent ARM64 EL1 Hive micro-workload (`30` instructions = `120 B`).
pub const HIVE_EL1_PAYLOAD: &[u32] = &HIVE_EL1_INSNS;

/// Exact byte length of [`HIVE_EL1_PAYLOAD`] (`120` bytes).
pub const HIVE_EL1_PAYLOAD_BYTES: usize = HIVE_EL1_INSNS.len() * size_of::<u32>();

/// Position-independent ARM64 EL1 `KVM_MEM_READONLY` write-violation probe (`4` insns = `16 B`).
pub const HIVE_RO_VIOLATION_PAYLOAD: &[u32] = &HIVE_RO_VIOLATION_INSNS;

/// Exact byte length of [`HIVE_RO_VIOLATION_PAYLOAD`] (`16` bytes).
pub const HIVE_RO_VIOLATION_PAYLOAD_BYTES: usize = HIVE_RO_VIOLATION_INSNS.len() * size_of::<u32>();

const _: () = {
    assert!(HIVE_EL1_PAYLOAD_BYTES == 120);
    assert!(HIVE_RO_VIOLATION_PAYLOAD_BYTES == 16);
    assert!(HIVE_EL1_PAYLOAD_BYTES <= HIVE_RO_FAULT_OFFSET);
    assert!(HIVE_RO_FAULT_OFFSET + HIVE_RO_VIOLATION_PAYLOAD_BYTES <= PAGE_SIZE);
};

/// Serializes [`HIVE_EL1_PAYLOAD`] into little-endian AArch64 instruction bytes.
#[must_use]
pub fn hive_payload_le_bytes() -> [u8; HIVE_EL1_PAYLOAD_BYTES] {
    let mut out = [0u8; HIVE_EL1_PAYLOAD_BYTES];
    for (idx, &word) in HIVE_EL1_INSNS.iter().enumerate() {
        let base = idx * 4;
        out[base..base + 4].copy_from_slice(&word.to_le_bytes());
    }
    out
}

/// Serializes [`HIVE_RO_VIOLATION_PAYLOAD`] into little-endian AArch64 instruction bytes.
#[must_use]
pub fn hive_ro_violation_le_bytes() -> [u8; HIVE_RO_VIOLATION_PAYLOAD_BYTES] {
    let mut out = [0u8; HIVE_RO_VIOLATION_PAYLOAD_BYTES];
    for (idx, &word) in HIVE_RO_VIOLATION_INSNS.iter().enumerate() {
        let base = idx * 4;
        out[base..base + 4].copy_from_slice(&word.to_le_bytes());
    }
    out
}

/// Computes the exact deterministic 64-bit tag produced by [`HIVE_EL1_PAYLOAD`] when
/// given `weight_word` (read from `KVM_MEM_READONLY`) and `branch_id` (passed in `X0`),
/// assuming AMX is quiescent (`bit 0 == 0`).
#[inline]
#[must_use]
pub const fn expected_hive_tag(weight_word: u64, branch_id: u64) -> u64 {
    let step = branch_id.wrapping_add(1);
    ((weight_word ^ step) ^ (step << 32)) & !1u64
}

/// Builds a `16 KiB`-aligned, hardware-`PROT_READ` [`ReadOnlyWeightSlab`] containing:
/// - Page 0 (`0x0000..0x4000`): [`HIVE_EL1_PAYLOAD`] at `+0x000` and
///   [`HIVE_RO_VIOLATION_PAYLOAD`] at `+0x100`
/// - Page 1+ (`0x4000..`): `weights_data` (padded to a `16 KiB` multiple)
///
/// The returned [`Arc`] is bound identically into all 4 KVM cells (`0 B` duplicated RAM).
pub fn build_hive_readonly_slab(weights_data: &[u8]) -> Result<Arc<ReadOnlyWeightSlab>, ArenaError> {
    if weights_data.is_empty() {
        return Err(ArenaError::ZeroSize);
    }
    let data_padded = weights_data.len().next_multiple_of(PAGE_SIZE);
    let total_len = PAGE_SIZE
        .checked_add(data_padded)
        .ok_or(ArenaError::ReadOnlyCapacityExceeded {
            requested: usize::MAX,
            max: cow_fork::MAX_RO_WEIGHT_BYTES,
        })?;
    let mut buf = vec![0u8; total_len];
    let code = hive_payload_le_bytes();
    let fault = hive_ro_violation_le_bytes();
    buf[..code.len()].copy_from_slice(&code);
    buf[HIVE_RO_FAULT_OFFSET..(HIVE_RO_FAULT_OFFSET + fault.len())].copy_from_slice(&fault);
    buf[PAGE_SIZE..(PAGE_SIZE + weights_data.len())].copy_from_slice(weights_data);
    Ok(Arc::new(ReadOnlyWeightSlab::from_bytes(&buf)?))
}

// ============================================================================
// Architectural vCPU state, branch patches, affinity, configuration & reports
// ============================================================================

/// Complete architectural ARM64 EL1 core register checkpoint (`X0..=X30`, `SP_EL0`,
/// `SP_EL1`, `PC`, `PSTATE`, `ELR_EL1`) saved and restored alongside each [`SnapshotId`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VcpuSnapshot {
    pub x: [u64; 31],
    pub sp_el0: u64,
    pub sp_el1: u64,
    pub pc: u64,
    pub pstate: u64,
    pub elr_el1: u64,
}

impl Default for VcpuSnapshot {
    fn default() -> Self {
        Self::el1_default(HIVE_CODE_IPA, HIVE_DEFAULT_STACK_TOP_IPA)
    }
}

impl VcpuSnapshot {
    /// Creates a clean bare-metal `EL1h|DAIF` snapshot at `pc` with stack pointer `sp_el1`.
    #[must_use]
    pub const fn el1_default(pc: u64, sp_el1: u64) -> Self {
        Self {
            x: [0u64; 31],
            sp_el0: sp_el1,
            sp_el1,
            pc,
            pstate: PSTATE_EL1H_DAIF,
            elr_el1: 0,
        }
    }

    /// Creates a snapshot pre-configured to execute [`HIVE_EL1_PAYLOAD`] from
    /// [`HIVE_CODE_IPA`], mutating `dirty_pages` starting at `start_page` in Slot 0.
    #[must_use]
    pub const fn for_hive_branch(branch_id: u64, dirty_pages: usize, start_page: usize) -> Self {
        let mut snap = Self::el1_default(HIVE_CODE_IPA, HIVE_DEFAULT_STACK_TOP_IPA);
        snap.x[0] = branch_id;
        snap.x[1] = dirty_pages as u64;
        snap.x[2] = IPA_COW_RAM_BASE + (start_page as u64) * (PAGE_SIZE as u64);
        snap.x[3] = HIVE_WEIGHTS_DATA_IPA;
        snap
    }

    /// Returns a copy with `patch`'s register overrides applied, validating register indices.
    pub fn apply_patch(&self, patch: &BranchPatch) -> Result<Self, PoolError> {
        let mut next = *self;
        for &(reg, val) in &patch.x_overrides {
            if usize::from(reg) >= next.x.len() {
                return Err(PoolError::InvalidRegisterIndex { reg });
            }
            next.x[usize::from(reg)] = val;
        }
        if let Some(pc) = patch.pc_override {
            next.pc = pc;
        }
        if let Some(sp_el1) = patch.sp_el1_override {
            next.sp_el1 = sp_el1;
            next.sp_el0 = sp_el1;
        }
        Ok(next)
    }
}

/// Per-cell divergence specification applied on top of a forked [`SnapshotId`] before `KVM_RUN`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BranchPatch {
    pub x_overrides: Vec<(u8, u64)>,
    pub pc_override: Option<u64>,
    pub sp_el1_override: Option<u64>,
    pub ram_writes: Vec<(usize, Vec<u8>)>,
}

impl BranchPatch {
    /// Empty patch inheriting the source snapshot's registers and memory verbatim.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            x_overrides: Vec::new(),
            pc_override: None,
            sp_el1_override: None,
            ram_writes: Vec::new(),
        }
    }

    /// Configures a cell to execute [`HIVE_EL1_PAYLOAD`] from [`HIVE_CODE_IPA`] dirtying
    /// `0..dirty_pages` in Slot 0 CoW RAM while reading [`HIVE_WEIGHTS_DATA_IPA`].
    #[must_use]
    pub fn hive(branch_id: u64, dirty_pages: usize) -> Self {
        Self::hive_at(branch_id, dirty_pages, 0)
    }

    /// Configures a cell to execute [`HIVE_EL1_PAYLOAD`] dirtying `[start_page..start_page + dirty_pages)`.
    #[must_use]
    pub fn hive_at(branch_id: u64, dirty_pages: usize, start_page: usize) -> Self {
        let cow_start = IPA_COW_RAM_BASE + (start_page as u64) * (PAGE_SIZE as u64);
        Self {
            x_overrides: vec![
                (0, branch_id),
                (1, dirty_pages as u64),
                (2, cow_start),
                (3, HIVE_WEIGHTS_DATA_IPA),
            ],
            pc_override: Some(HIVE_CODE_IPA),
            sp_el1_override: None,
            ram_writes: Vec::new(),
        }
    }

    /// Configures a cell to execute [`HIVE_RO_VIOLATION_PAYLOAD`] at [`HIVE_RO_FAULT_IPA`],
    /// attempting to write `poison_value` to `target_ro_ipa` inside `KVM_MEM_READONLY`.
    #[must_use]
    pub fn ro_violation(poison_value: u64, target_ro_ipa: u64) -> Self {
        Self {
            x_overrides: vec![(0, poison_value), (3, target_ro_ipa)],
            pc_override: Some(HIVE_RO_FAULT_IPA),
            sp_el1_override: None,
            ram_writes: Vec::new(),
        }
    }

    /// Appends a GPR override (`X0..=X30`).
    #[must_use]
    pub fn with_reg(mut self, reg: u8, val: u64) -> Self {
        self.x_overrides.push((reg, val));
        self
    }

    /// Overrides the branch entry `PC`.
    #[must_use]
    pub const fn with_pc(mut self, pc: u64) -> Self {
        self.pc_override = Some(pc);
        self
    }

    /// Overrides the branch `SP_EL1` / `SP_EL0`.
    #[must_use]
    pub const fn with_sp_el1(mut self, sp_el1: u64) -> Self {
        self.sp_el1_override = Some(sp_el1);
        self
    }

    /// Schedules a host-side byte write into Slot 0 CoW RAM at `byte_offset` before `KVM_RUN`.
    #[must_use]
    pub fn with_ram_write(mut self, byte_offset: usize, bytes: Vec<u8>) -> Self {
        self.ram_writes.push((byte_offset, bytes));
        self
    }
}

/// Logical CPU pinning policy for the 4 persistent `q-cell` worker threads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolAffinity {
    /// Let the Linux scheduler place the 4 worker threads freely.
    Unpinned,
    /// Pin cells `0..=3` to Apple M2's 4 Blizzard E-cores (CPUs `0, 1, 2, 3`).
    BlizzardECores,
    /// Pin cells `0..=3` to Apple M2's 4 Avalanche P-cores (CPUs `4, 5, 6, 7`).
    AvalanchePCores,
    /// Pin cells `0..=3` to explicit logical CPU IDs.
    Custom([usize; POOL_WAYS]),
}

impl PoolAffinity {
    /// Returns the 4 target CPU IDs, or `None` when [`Self::Unpinned`].
    #[inline]
    #[must_use]
    pub const fn cpus(self) -> Option<[usize; POOL_WAYS]> {
        match self {
            Self::Unpinned => None,
            Self::BlizzardECores => Some([0, 1, 2, 3]),
            Self::AvalanchePCores => Some([4, 5, 6, 7]),
            Self::Custom(cpus) => Some(cpus),
        }
    }
}

/// Configuration for creating a 4-way [`CowForkPool`].
#[derive(Clone, Debug)]
pub struct CowForkPoolConfig {
    /// Private Slot 0 CoW RAM size per cell in `16 KiB` pages (`4..=8192`, up to `128 MiB`).
    pub ram_pages: usize,
    /// Preferred guest-to-VMM exit transport (`Hypercall` or `Mmio`).
    pub exit_mode: ExitMode,
    /// If `true`, fail pool creation when Aurora Apple AMX bit `29` is unavailable.
    pub require_amx_feature: bool,
    /// Worker thread CPU pinning policy (gracefully falls back if denied).
    pub affinity: PoolAffinity,
    /// Primary shared `KVM_MEM_READONLY` weights/code slab mapped at Slot 1 (`0x8000_0000`).
    pub weights_slab: Arc<ReadOnlyWeightSlab>,
    /// Optional additional shared `KVM_MEM_READONLY` slabs `(slot_id, guest_phys_addr, slab)`.
    pub extra_readonly_slabs: Vec<(u32, u64, Arc<ReadOnlyWeightSlab>)>,
    /// Optional golden root writes into Slot 0 CoW RAM `(byte_offset, bytes)` captured into `SnapshotId(0)`.
    pub initial_cow_writes: Vec<(usize, Vec<u8>)>,
    /// Architectural vCPU baseline saved for `SnapshotId(0)`.
    pub initial_vcpu: VcpuSnapshot,
    /// Maximum `KVM_RUN` retry iterations per execution before timing out.
    pub max_run_iters: usize,
}

impl CowForkPoolConfig {
    /// Builds a turnkey Hive configuration backed by [`build_hive_readonly_slab`].
    pub fn for_hive(ram_pages: usize, weights_data: &[u8]) -> Result<Self, PoolError> {
        validate_ram_pages(ram_pages)?;
        let weights_slab = build_hive_readonly_slab(weights_data)?;
        Ok(Self {
            ram_pages,
            exit_mode: ExitMode::Hypercall,
            require_amx_feature: false,
            affinity: PoolAffinity::BlizzardECores,
            weights_slab,
            extra_readonly_slabs: Vec::new(),
            initial_cow_writes: Vec::new(),
            initial_vcpu: VcpuSnapshot::for_hive_branch(0, 0, 0),
            max_run_iters: DEFAULT_MAX_RUN_ITERS,
        })
    }

    /// Validates pool configuration invariants prior to touching `/dev/kvm`.
    pub fn validate(&self) -> Result<(), PoolError> {
        validate_ram_pages(self.ram_pages)?;
        if self.max_run_iters == 0 {
            return Err(PoolError::RunIterationLimitExceeded {
                cell_id: 0,
                max_iters: 0,
            });
        }
        Ok(())
    }
}

#[inline]
const fn validate_ram_pages(ram_pages: usize) -> Result<(), PoolError> {
    if ram_pages < 4 || ram_pages > MAX_COW_PAGES {
        return Err(PoolError::InvalidRamPages { pages: ram_pages });
    }
    Ok(())
}

/// Decoded clean exit captured from one [`KvmCell`]'s `struct kvm_run`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CellExit {
    /// Synchronous `HVC #0` forwarded via `KVM_ARM_VM_SMCCC_FILTER`.
    Hypercall {
        nr: u64,
        x1: u64,
        x2: u64,
        x3: u64,
        flags: u64,
    },
    /// Unmapped MMIO access (e.g. exit doorbell at [`EL1_EXIT_MMIO_IPA`]).
    Mmio {
        phys_addr: u64,
        value: u64,
        len: u32,
        is_write: bool,
    },
    /// Hardware Stage-2 write trap targeting a `KVM_MEM_READONLY` weight/code slot.
    ReadOnlyWriteFault { gpa: u64, value: u64, len: u32 },
}

/// Execution & hardware dirty-log report for a single [`KvmCell`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CellRunReport {
    pub cell_id: usize,
    pub snapshot_base: SnapshotId,
    pub exit: CellExit,
    pub amx_quiescent: Option<bool>,
    pub dirty_bitmap: DirtyBitmap,
    pub dirty_pages: Vec<usize>,
    pub exit_vcpu: VcpuSnapshot,
    pub run_elapsed_ns: u64,
    pub dirty_sync_elapsed_ns: u64,
}

/// Rewind / fork materialization report for a single [`KvmCell`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CellRewindReport {
    pub cell_id: usize,
    pub from_snapshot: SnapshotId,
    pub to_snapshot: SnapshotId,
    pub memory_stats: RewindStats,
    pub kvm_cleared_pages: usize,
    pub vcpu_reset_performed: bool,
    pub total_elapsed_ns: u64,
}

/// Aggregate telemetry for a parallel 4-way fork or rewind across all 4 cells.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fork4BatchReport {
    pub target_snapshot: SnapshotId,
    pub cells: [CellRewindReport; POOL_WAYS],
    pub wall_elapsed_ns: u64,
    pub total_dirty_pages_restored: usize,
    pub total_bytes_copied: usize,
}

/// Aggregate telemetry for a parallel 4-way live `/dev/kvm` execution round.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Run4BatchReport {
    pub cells: [CellRunReport; POOL_WAYS],
    pub wall_elapsed_ns: u64,
}

/// Combined telemetry for a fused single-barrier [`CowForkPool::fork_and_run_4way`] round.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ForkAndRun4Report {
    /// Per-cell selective CoW rewind/patch stats (`wall_elapsed_ns` = max worker fork latency).
    pub fork: Fork4BatchReport,
    /// Per-cell live `/dev/kvm` execution & dirty-log stats (`wall_elapsed_ns` = max worker run+sync latency).
    pub run: Run4BatchReport,
    /// End-to-end coordinator wall-clock time spanning the fused 4-way fork + run round-trip.
    pub fused_wall_elapsed_ns: u64,
}

/// Per-cell memory-slot & hardware-capability audit record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CellSlotAudit {
    pub cell_id: usize,
    pub cow_host_addr: u64,
    pub cow_bytes: usize,
    pub readonly_host_addr: u64,
    pub readonly_slot_count: usize,
    pub readonly_bytes: usize,
    pub pinned_cpu: Option<usize>,
    pub manual_dirty_protect: bool,
    pub smccc_filter_active: bool,
    pub aurora_amx_enabled: bool,
    pub current_snapshot: SnapshotId,
}

/// Pool-wide memory sharing & isolation verification summary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PoolMemoryAudit {
    pub cells: [CellSlotAudit; POOL_WAYS],
    pub shared_readonly_zero_copy: bool,
    pub distinct_cow_arenas: bool,
    pub readonly_duplicated_bytes: usize,
}

/// Errors produced by [`KvmCell`] and [`CowForkPool`].
#[derive(Debug)]
pub enum PoolError {
    InvalidRamPages { pages: usize },
    InvalidCellId { cell_id: usize },
    InvalidRegisterIndex { reg: u8 },
    KvmUnavailable(io::Error),
    UnexpectedApiVersion { actual: u32, expected: u32 },
    UnsupportedIpaSize { actual: u64 },
    ReadOnlyMemUnsupported,
    AmxFeatureUnavailable { vendor_hyp_bmap2: u64 },
    IoctlFailed {
        cell_id: Option<usize>,
        op: &'static str,
        source: io::Error,
    },
    MmapFailed { cell_id: usize, source: io::Error },
    VcpuMmapTooSmall { actual: usize, required: usize },
    Arena(ArenaError),
    Snapshot(SnapshotError),
    UnexpectedExit {
        cell_id: usize,
        exit_reason: u32,
        detail: String,
    },
    RunIterationLimitExceeded { cell_id: usize, max_iters: usize },
    WorkerDisconnected { cell_id: usize },
    ThreadSpawnFailed(io::Error),
}

impl From<ArenaError> for PoolError {
    #[inline]
    fn from(err: ArenaError) -> Self {
        Self::Arena(err)
    }
}

impl From<SnapshotError> for PoolError {
    #[inline]
    fn from(err: SnapshotError) -> Self {
        Self::Snapshot(err)
    }
}

impl fmt::Display for PoolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRamPages { pages } => {
                write!(f, "invalid pool ram_pages={pages} (expected 4..={MAX_COW_PAGES})")
            }
            Self::InvalidCellId { cell_id } => {
                write!(f, "invalid q-cell id {cell_id} (expected 0..{POOL_WAYS})")
            }
            Self::InvalidRegisterIndex { reg } => {
                write!(f, "invalid ARM64 GPR index X{reg} (expected 0..=30)")
            }
            Self::KvmUnavailable(err) => write!(f, "/dev/kvm unavailable: {err}"),
            Self::UnexpectedApiVersion { actual, expected } => {
                write!(f, "unexpected KVM API version {actual} (expected {expected})")
            }
            Self::UnsupportedIpaSize { actual } => {
                write!(f, "unsupported ARM64 KVM IPA size {actual} for M2 (expected 32..=36)")
            }
            Self::ReadOnlyMemUnsupported => {
                write!(f, "KVM_CAP_READONLY_MEM is not supported by host kernel")
            }
            Self::AmxFeatureUnavailable { vendor_hyp_bmap2 } => write!(
                f,
                "Aurora Apple AMX bit 29 unavailable in VENDOR_HYP_BMAP_2=0x{vendor_hyp_bmap2:016x}"
            ),
            Self::IoctlFailed {
                cell_id,
                op,
                source,
            } => match cell_id {
                Some(id) => write!(f, "cell {id} KVM ioctl {op} failed: {source}"),
                None => write!(f, "KVM ioctl {op} failed: {source}"),
            },
            Self::MmapFailed { cell_id, source } => {
                write!(f, "cell {cell_id} kvm_run mmap failed: {source}")
            }
            Self::VcpuMmapTooSmall { actual, required } => {
                write!(f, "vCPU mmap size {actual} < sizeof(KvmRun) ({required})")
            }
            Self::Arena(err) => write!(f, "guest memory arena error: {err}"),
            Self::Snapshot(err) => write!(f, "snapshot tree error: {err}"),
            Self::UnexpectedExit {
                cell_id,
                exit_reason,
                detail,
            } => write!(
                f,
                "cell {cell_id} unexpected KVM_RUN exit_reason={exit_reason}: {detail}"
            ),
            Self::RunIterationLimitExceeded { cell_id, max_iters } => {
                write!(f, "cell {cell_id} KVM_RUN exceeded {max_iters} iterations")
            }
            Self::WorkerDisconnected { cell_id } => {
                write!(f, "pool worker thread for cell {cell_id} disconnected unexpectedly")
            }
            Self::ThreadSpawnFailed(err) => write!(f, "failed to spawn pool worker thread: {err}"),
        }
    }
}

impl std::error::Error for PoolError {}

// ============================================================================
// Internal KVM helpers & RAII `kvm_run` mapping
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

#[must_use]
fn classify_mmio_exit(
    readonly_ranges: &[(u64, u64)],
    phys_addr: u64,
    value: u64,
    len: u32,
    is_write: bool,
) -> CellExit {
    if is_write && len > 0 {
        let req_end = phys_addr.saturating_add(u64::from(len));
        for &(start, end) in readonly_ranges {
            if phys_addr < end && start < req_end {
                return CellExit::ReadOnlyWriteFault {
                    gpa: phys_addr,
                    value,
                    len,
                };
            }
        }
    }
    CellExit::Mmio {
        phys_addr,
        value,
        len,
        is_write,
    }
}

fn set_one_reg_u64(
    cell_id: usize,
    vcpu_fd: RawFd,
    id: u64,
    value: u64,
    op: &'static str,
) -> Result<(), PoolError> {
    let mut reg = KvmOneReg::from_ref_u64(id, &value);
    ioctl_ptr(vcpu_fd, KVM_SET_ONE_REG, &mut reg)
        .map(|_| ())
        .map_err(|source| PoolError::IoctlFailed {
            cell_id: Some(cell_id),
            op,
            source,
        })
}

fn get_one_reg_u64(
    cell_id: usize,
    vcpu_fd: RawFd,
    id: u64,
    op: &'static str,
) -> Result<u64, PoolError> {
    let mut value: u64 = 0;
    let mut reg = KvmOneReg::from_mut_u64(id, &mut value);
    ioctl_ptr(vcpu_fd, KVM_GET_ONE_REG, &mut reg)
        .map(|_| value)
        .map_err(|source| PoolError::IoctlFailed {
            cell_id: Some(cell_id),
            op,
            source,
        })
}

struct VcpuRunMap {
    ptr: NonNull<u8>,
    len: usize,
}

// SAFETY: `VcpuRunMap` uniquely owns its `mmap`'d `kvm_run` region and is moved to
// a single worker thread that holds exclusive `&mut KvmCell` access.
unsafe impl Send for VcpuRunMap {}

impl VcpuRunMap {
    fn new(cell_id: usize, vcpu_fd: RawFd, len: usize) -> Result<Self, PoolError> {
        let required = size_of::<KvmRun>();
        if len < required {
            return Err(PoolError::VcpuMmapTooSmall {
                actual: len,
                required,
            });
        }
        // SAFETY: `vcpu_fd` is a valid KVM vCPU fd and `len` came from `KVM_GET_VCPU_MMAP_SIZE`.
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
            return Err(PoolError::MmapFailed {
                cell_id,
                source: io::Error::last_os_error(),
            });
        }
        let ptr = NonNull::new(raw.cast::<u8>()).ok_or_else(|| PoolError::MmapFailed {
            cell_id,
            source: io::Error::other("mmap returned null pointer"),
        })?;
        Ok(Self { ptr, len })
    }

    fn read_snapshot(&self) -> KvmRun {
        // SAFETY: `self.ptr` is page-aligned (`>= align_of::<KvmRun>()`) and covers `size_of::<KvmRun>()`.
        unsafe { ptr::read_volatile(self.ptr.as_ptr().cast::<KvmRun>()) }
    }

    fn set_immediate_exit(&self, value: u8) {
        // SAFETY: Offset `kvm_run_offset::IMMEDIATE_EXIT` (`1`) is within the mapped `kvm_run` header.
        unsafe {
            ptr::write_volatile(
                self.ptr.as_ptr().add(kvm_m2::kvm_run_offset::IMMEDIATE_EXIT),
                value,
            );
        }
    }
}

impl Drop for VcpuRunMap {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` and `self.len` originated from `VcpuRunMap::new`.
        unsafe {
            let _ = munmap(self.ptr.as_ptr().cast(), self.len);
        }
    }
}

/// Validated system-level `/dev/kvm` capabilities shared across all 4 cells.
struct KvmSystemCaps {
    vm_type: u64,
    vcpu_mmap_size: usize,
    cap_dirty_protect2: bool,
}

fn open_and_probe_kvm() -> Result<(OwnedFd, KvmSystemCaps), PoolError> {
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
                PoolError::KvmUnavailable(err)
            } else {
                PoolError::IoctlFailed {
                    cell_id: None,
                    op: "open(/dev/kvm)",
                    source: err,
                }
            }
        })?;
    let kvm_fd: OwnedFd = kvm_file.into();

    let api_ver = ioctl_arg(kvm_fd.as_raw_fd(), KVM_GET_API_VERSION, 0).map_err(|source| {
        PoolError::IoctlFailed {
            cell_id: None,
            op: "KVM_GET_API_VERSION",
            source,
        }
    })? as u32;
    if api_ver != KVM_API_VERSION {
        return Err(PoolError::UnexpectedApiVersion {
            actual: api_ver,
            expected: KVM_API_VERSION,
        });
    }

    let ipa_bits = ioctl_arg(
        kvm_fd.as_raw_fd(),
        KVM_CHECK_EXTENSION,
        c_ulong::from(KVM_CAP_ARM_VM_IPA_SIZE),
    )
    .map_err(|source| PoolError::IoctlFailed {
        cell_id: None,
        op: "KVM_CHECK_EXTENSION(ARM_VM_IPA_SIZE)",
        source,
    })? as u64;
    let vm_type =
        kvm_vm_type_m2(ipa_bits).ok_or(PoolError::UnsupportedIpaSize { actual: ipa_bits })?;

    let cap_readonly = ioctl_arg(
        kvm_fd.as_raw_fd(),
        KVM_CHECK_EXTENSION,
        c_ulong::from(KVM_CAP_READONLY_MEM),
    )
    .unwrap_or(0);
    if cap_readonly <= 0 {
        return Err(PoolError::ReadOnlyMemUnsupported);
    }

    let vcpu_mmap_size =
        ioctl_arg(kvm_fd.as_raw_fd(), KVM_GET_VCPU_MMAP_SIZE, 0).map_err(|source| {
            PoolError::IoctlFailed {
                cell_id: None,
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

    Ok((
        kvm_fd,
        KvmSystemCaps {
            vm_type,
            vcpu_mmap_size,
            cap_dirty_protect2,
        },
    ))
}

// ============================================================================
// Single pre-warmed 36-bit IPA KVM micro-VM cell (`KvmCell`)
// ============================================================================

/// A single pre-warmed bare-metal ARM64 EL1 KVM micro-VM cell (`KVM_CREATE_VM(36)`).
///
/// Owns its private `16 KiB`-aligned Slot 0 CoW RAM (`KVM_MEM_LOG_DIRTY_PAGES`),
/// zero-copy `Arc<ReadOnlyWeightSlab>` Slot 1+ bindings (`KVM_MEM_READONLY`),
/// `KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2` dirty tracking, and vCPU 0 register state.
pub struct KvmCell {
    cell_id: usize,
    vm_fd: OwnedFd,
    vcpu_fd: OwnedFd,
    run_map: VcpuRunMap,
    arena: GuestMemoryArena,
    readonly_ranges: Vec<(u64, u64)>,
    slot_id: u32,
    manual_dirty_protect: bool,
    smccc_filter_active: bool,
    aurora_amx_enabled: bool,
    current_snapshot: SnapshotId,
    kvm_dirty_unacknowledged: DirtyBitmap,
    pending_mmio_complete: bool,
}

impl KvmCell {
    fn create(
        cell_id: usize,
        kvm_fd: RawFd,
        caps: &KvmSystemCaps,
        tree: &SnapshotTree,
        template: &GuestMemoryArena,
        config: &CowForkPoolConfig,
    ) -> Result<Self, PoolError> {
        let initial_vcpu = &config.initial_vcpu;
        let exit_mode = config.exit_mode;
        let require_amx_feature = config.require_amx_feature;
        // 1. Create isolated 36-bit IPA VM (`KVM_CREATE_VM(36)`).
        let raw_vm_fd =
            ioctl_arg(kvm_fd, KVM_CREATE_VM, caps.vm_type as c_ulong).map_err(|source| {
                PoolError::IoctlFailed {
                    cell_id: Some(cell_id),
                    op: "KVM_CREATE_VM(36)",
                    source,
                }
            })?;
        // SAFETY: Successful `KVM_CREATE_VM` returns a newly allocated owned VM fd.
        let vm_fd = unsafe { OwnedFd::from_raw_fd(raw_vm_fd) };

        // 2. Enable `KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2` (`= 3`) when available.
        let mut manual_dirty_protect = false;
        if caps.cap_dirty_protect2 {
            let mut cap = KvmEnableCap::manual_dirty_log_protect2();
            ioctl_ptr(vm_fd.as_raw_fd(), KVM_ENABLE_CAP, &mut cap).map_err(|source| {
                PoolError::IoctlFailed {
                    cell_id: Some(cell_id),
                    op: "KVM_ENABLE_CAP(MANUAL_DIRTY_LOG_PROTECT2)",
                    source,
                }
            })?;
            manual_dirty_protect = true;
        }

        // 3. Configure SMCCC filter for `EL1_HVC_EXIT_FUNC_ID` when `ExitMode::Hypercall`.
        let smccc_filter_active = match exit_mode {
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

        // 4. Materialize private 16 KiB CoW RAM slot + zero-copy Arc RO weight slabs.
        let mut arena = template.clone_shell_sharing_weights()?;
        let _ = tree.materialize_into_zeroed_arena(tree.root(), &mut arena)?;
        fence(Ordering::SeqCst);

        // 5. Register all `KVM_MEM_READONLY` slabs first (identical host VAs across all cells!).
        let mut readonly_ranges = Vec::with_capacity(arena.readonly_slots().len());
        for ro in arena.readonly_slots() {
            let desc = ro.descriptor();
            let mut region = slot_to_kvm_region(desc);
            debug_assert!(region.is_m2_page_aligned() && region.fits_m2_ipa());
            ioctl_ptr(vm_fd.as_raw_fd(), KVM_SET_USER_MEMORY_REGION, &mut region).map_err(
                |source| PoolError::IoctlFailed {
                    cell_id: Some(cell_id),
                    op: "KVM_SET_USER_MEMORY_REGION(KVM_MEM_READONLY)",
                    source,
                },
            )?;
            if let Some(end) = desc.guest_end() {
                readonly_ranges.push((desc.guest_phys_addr, end));
            }
        }

        // 6. Register private Slot 0 CoW RAM (`KVM_MEM_LOG_DIRTY_PAGES`).
        let mut rw_region = slot_to_kvm_region(arena.cow_ram().kvm_slot_descriptor());
        debug_assert!(rw_region.is_m2_page_aligned() && rw_region.fits_m2_ipa());
        let slot_id = rw_region.slot;
        ioctl_ptr(vm_fd.as_raw_fd(), KVM_SET_USER_MEMORY_REGION, &mut rw_region).map_err(
            |source| PoolError::IoctlFailed {
                cell_id: Some(cell_id),
                op: "KVM_SET_USER_MEMORY_REGION(KVM_MEM_LOG_DIRTY_PAGES)",
                source,
            },
        )?;

        // 7. Drain & clear initial dirty bits so Stage-2 write-protects clean pages.
        let mut init_dirty = DirtyBitmap::new();
        let mut init_log = KvmDirtyLog::from_bitmap(slot_id, init_dirty.words_mut());
        ioctl_ptr(vm_fd.as_raw_fd(), KVM_GET_DIRTY_LOG, &mut init_log).map_err(|source| {
            PoolError::IoctlFailed {
                cell_id: Some(cell_id),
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
            ioctl_ptr(vm_fd.as_raw_fd(), KVM_CLEAR_DIRTY_LOG, &mut clear_log).map_err(
                |source| PoolError::IoctlFailed {
                    cell_id: Some(cell_id),
                    op: "KVM_CLEAR_DIRTY_LOG(init)",
                    source,
                },
            )?;
        }

        // 8. Create vCPU 0, map `kvm_run`, and initialize preferred ARM64 target.
        let raw_vcpu_fd = ioctl_arg(vm_fd.as_raw_fd(), KVM_CREATE_VCPU, 0).map_err(|source| {
            PoolError::IoctlFailed {
                cell_id: Some(cell_id),
                op: "KVM_CREATE_VCPU(0)",
                source,
            }
        })?;
        // SAFETY: Successful `KVM_CREATE_VCPU` returns an owned vCPU fd.
        let vcpu_fd = unsafe { OwnedFd::from_raw_fd(raw_vcpu_fd) };
        let run_map = VcpuRunMap::new(cell_id, vcpu_fd.as_raw_fd(), caps.vcpu_mmap_size)?;

        let mut vcpu_target = KvmVcpuInit::default();
        ioctl_ptr(vm_fd.as_raw_fd(), KVM_ARM_PREFERRED_TARGET, &mut vcpu_target).map_err(
            |source| PoolError::IoctlFailed {
                cell_id: Some(cell_id),
                op: "KVM_ARM_PREFERRED_TARGET",
                source,
            },
        )?;
        ioctl_ptr(vcpu_fd.as_raw_fd(), KVM_ARM_VCPU_INIT, &mut vcpu_target).map_err(|source| {
            PoolError::IoctlFailed {
                cell_id: Some(cell_id),
                op: "KVM_ARM_VCPU_INIT",
                source,
            }
        })?;

        // 9. Query / enable Aurora Apple AMX passthrough bit 29 before first `KVM_RUN`.
        let mut vendor_hyp_bmap2 = get_one_reg_u64(
            cell_id,
            vcpu_fd.as_raw_fd(),
            KVM_REG_ARM_VENDOR_HYP_BMAP_2,
            "KVM_GET_ONE_REG(VENDOR_HYP_BMAP_2)",
        )
        .unwrap_or(0);
        if (vendor_hyp_bmap2 & KVM_REG_ARM_VENDOR_HYP_MASK_AURORA_APPLE_AMX) == 0 {
            let desired = vendor_hyp_bmap2 | KVM_REG_ARM_VENDOR_HYP_MASK_AURORA_APPLE_AMX;
            if set_one_reg_u64(
                cell_id,
                vcpu_fd.as_raw_fd(),
                KVM_REG_ARM_VENDOR_HYP_BMAP_2,
                desired,
                "KVM_SET_ONE_REG(VENDOR_HYP_BMAP_2)",
            )
            .is_ok()
            {
                vendor_hyp_bmap2 = get_one_reg_u64(
                    cell_id,
                    vcpu_fd.as_raw_fd(),
                    KVM_REG_ARM_VENDOR_HYP_BMAP_2,
                    "KVM_GET_ONE_REG(VENDOR_HYP_BMAP_2)",
                )
                .unwrap_or(desired);
            }
        }
        let aurora_amx_enabled =
            (vendor_hyp_bmap2 & KVM_REG_ARM_VENDOR_HYP_MASK_AURORA_APPLE_AMX) != 0;
        if require_amx_feature && !aurora_amx_enabled {
            return Err(PoolError::AmxFeatureUnavailable { vendor_hyp_bmap2 });
        }

        let mut cell = Self {
            cell_id,
            vm_fd,
            vcpu_fd,
            run_map,
            arena,
            readonly_ranges,
            slot_id,
            manual_dirty_protect,
            smccc_filter_active,
            aurora_amx_enabled,
            current_snapshot: tree.root(),
            kvm_dirty_unacknowledged: DirtyBitmap::new(),
            pending_mmio_complete: false,
        };
        let _ = cell.restore_vcpu(initial_vcpu)?;
        Ok(cell)
    }

    /// Cell ordinal (`0..4`).
    #[inline]
    #[must_use]
    pub const fn cell_id(&self) -> usize {
        self.cell_id
    }

    /// Borrows this cell's [`GuestMemoryArena`].
    #[inline]
    #[must_use]
    pub const fn arena(&self) -> &GuestMemoryArena {
        &self.arena
    }

    /// Current committed [`SnapshotId`] baseline of this cell.
    #[inline]
    #[must_use]
    pub const fn current_snapshot(&self) -> SnapshotId {
        self.current_snapshot
    }

    /// Builds a memory-slot & hardware capability audit record for this cell.
    #[must_use]
    pub fn slot_audit(&self, pinned_cpu: Option<usize>) -> CellSlotAudit {
        let readonly_host_addr = self
            .arena
            .readonly_slots()
            .first()
            .map_or(0, |ro| ro.descriptor().userspace_addr);
        let readonly_bytes: usize = self
            .arena
            .readonly_slots()
            .iter()
            .map(|ro| ro.descriptor().memory_size as usize)
            .sum();
        CellSlotAudit {
            cell_id: self.cell_id,
            cow_host_addr: self.arena.cow_ram().host_addr(),
            cow_bytes: self.arena.cow_ram().len(),
            readonly_host_addr,
            readonly_slot_count: self.arena.readonly_slots().len(),
            readonly_bytes,
            pinned_cpu,
            manual_dirty_protect: self.manual_dirty_protect,
            smccc_filter_active: self.smccc_filter_active,
            aurora_amx_enabled: self.aurora_amx_enabled,
            current_snapshot: self.current_snapshot,
        }
    }

    fn readonly_host_addrs(&self) -> Vec<u64> {
        self.arena
            .readonly_slots()
            .iter()
            .map(|ro| ro.descriptor().userspace_addr)
            .collect()
    }

    /// Restores full architectural EL1 core registers from `snap`.
    ///
    /// If the previous exit was `KVM_EXIT_MMIO` (leaving kernel `vcpu->mmio_needed = 1`),
    /// drains the pending MMIO completion via a zero-guest-entry `KVM_RUN` with
    /// `kvm_run.immediate_exit = 1` before programming `KVM_SET_ONE_REG`, so KVM clears
    /// `vcpu->mmio_needed` cleanly without spuriously incrementing the restored `PC` by `+4`.
    pub fn restore_vcpu(&mut self, snap: &VcpuSnapshot) -> Result<bool, PoolError> {
        let vcpu_fd = self.vcpu_fd.as_raw_fd();
        let mut reset_performed = false;
        if self.pending_mmio_complete {
            // Drain kernel `vcpu->mmio_needed` via `kvm_handle_mmio_return()` without
            // entering the guest (`kvm_run.immediate_exit = 1` returns `-EINTR` right after).
            self.run_map.set_immediate_exit(1);
            fence(Ordering::SeqCst);
            let drain_res = ioctl_arg(vcpu_fd, KVM_RUN, 0);
            self.run_map.set_immediate_exit(0);
            fence(Ordering::SeqCst);
            match drain_res {
                Ok(_) => {}
                Err(err)
                    if matches!(
                        err.kind(),
                        io::ErrorKind::Interrupted | io::ErrorKind::WouldBlock
                    ) => {}
                Err(source) => {
                    return Err(PoolError::IoctlFailed {
                        cell_id: Some(self.cell_id),
                        op: "KVM_RUN(drain_mmio_immediate_exit)",
                        source,
                    });
                }
            }
            self.pending_mmio_complete = false;
            reset_performed = true;
        }

        set_one_reg_u64(
            self.cell_id,
            vcpu_fd,
            KVM_REG_ARM64_CORE_PSTATE,
            snap.pstate,
            "KVM_SET_ONE_REG(PSTATE)",
        )?;
        set_one_reg_u64(
            self.cell_id,
            vcpu_fd,
            KVM_REG_ARM64_CORE_SP_EL1,
            snap.sp_el1,
            "KVM_SET_ONE_REG(SP_EL1)",
        )?;
        set_one_reg_u64(
            self.cell_id,
            vcpu_fd,
            KVM_REG_ARM64_CORE_SP_EL0,
            snap.sp_el0,
            "KVM_SET_ONE_REG(SP_EL0)",
        )?;
        set_one_reg_u64(
            self.cell_id,
            vcpu_fd,
            KVM_REG_ARM64_CORE_ELR_EL1,
            snap.elr_el1,
            "KVM_SET_ONE_REG(ELR_EL1)",
        )?;
        for (idx, &val) in snap.x.iter().enumerate() {
            set_one_reg_u64(
                self.cell_id,
                vcpu_fd,
                kvm_reg_arm64_core_x(idx as u64),
                val,
                "KVM_SET_ONE_REG(Xn)",
            )?;
        }
        set_one_reg_u64(
            self.cell_id,
            vcpu_fd,
            KVM_REG_ARM64_CORE_PC,
            snap.pc,
            "KVM_SET_ONE_REG(PC)",
        )?;
        Ok(reset_performed)
    }

    /// Captures the full architectural EL1 core register set from KVM.
    pub fn capture_vcpu(&self) -> Result<VcpuSnapshot, PoolError> {
        let vcpu_fd = self.vcpu_fd.as_raw_fd();
        let mut x = [0u64; 31];
        for (idx, slot) in x.iter_mut().enumerate() {
            *slot = get_one_reg_u64(
                self.cell_id,
                vcpu_fd,
                kvm_reg_arm64_core_x(idx as u64),
                "KVM_GET_ONE_REG(Xn)",
            )?;
        }
        let sp_el0 = get_one_reg_u64(
            self.cell_id,
            vcpu_fd,
            KVM_REG_ARM64_CORE_SP_EL0,
            "KVM_GET_ONE_REG(SP_EL0)",
        )?;
        let sp_el1 = get_one_reg_u64(
            self.cell_id,
            vcpu_fd,
            KVM_REG_ARM64_CORE_SP_EL1,
            "KVM_GET_ONE_REG(SP_EL1)",
        )?;
        let pc = get_one_reg_u64(
            self.cell_id,
            vcpu_fd,
            KVM_REG_ARM64_CORE_PC,
            "KVM_GET_ONE_REG(PC)",
        )?;
        let pstate = get_one_reg_u64(
            self.cell_id,
            vcpu_fd,
            KVM_REG_ARM64_CORE_PSTATE,
            "KVM_GET_ONE_REG(PSTATE)",
        )?;
        let elr_el1 = get_one_reg_u64(
            self.cell_id,
            vcpu_fd,
            KVM_REG_ARM64_CORE_ELR_EL1,
            "KVM_GET_ONE_REG(ELR_EL1)",
        )?;
        Ok(VcpuSnapshot {
            x,
            sp_el0,
            sp_el1,
            pc,
            pstate,
            elr_el1,
        })
    }

    /// Applies `patch`'s private CoW RAM writes into Slot 0 (updating the `1 KiB` dirty bitmap).
    pub fn apply_ram_patch(&mut self, patch: &BranchPatch) -> Result<(), PoolError> {
        for (offset, bytes) in &patch.ram_writes {
            self.arena.cow_ram_mut().write_bytes(*offset, bytes)?;
        }
        if !patch.ram_writes.is_empty() {
            fence(Ordering::SeqCst);
        }
        Ok(())
    }

    /// Reads live hardware `KVM_GET_DIRTY_LOG` directly into a `1 KiB` [`DirtyBitmap`],
    /// merges it into the CoW arena's dirty bitmap, and records bits awaiting `KVM_CLEAR_DIRTY_LOG`.
    pub fn sync_dirty_log(&mut self) -> Result<DirtyBitmap, PoolError> {
        let mut kvm_dirty = DirtyBitmap::new();
        let mut dirty_log = KvmDirtyLog::from_bitmap(self.slot_id, kvm_dirty.words_mut());
        ioctl_ptr(self.vm_fd.as_raw_fd(), KVM_GET_DIRTY_LOG, &mut dirty_log).map_err(|source| {
            PoolError::IoctlFailed {
                cell_id: Some(self.cell_id),
                op: "KVM_GET_DIRTY_LOG",
                source,
            }
        })?;
        kvm_dirty.mask_to_pages(self.arena.cow_ram().page_count());
        self.arena.cow_ram_mut().ingest_kvm_dirty_bitmap(&kvm_dirty);
        if self.manual_dirty_protect {
            self.kvm_dirty_unacknowledged.union_with(&kvm_dirty);
        }
        Ok(kvm_dirty)
    }

    /// Re-arms Stage-2 write protection via `KVM_CLEAR_DIRTY_LOG` for all unacknowledged
    /// dirty bits recorded since the last clear, returning the number of cleared pages.
    pub fn clear_pending_kvm_dirty_log(&mut self) -> Result<usize, PoolError> {
        if !self.manual_dirty_protect || self.kvm_dirty_unacknowledged.is_empty() {
            self.kvm_dirty_unacknowledged.clear_all();
            return Ok(0);
        }
        let mut clear_mask = self.kvm_dirty_unacknowledged;
        clear_mask.mask_to_pages(self.arena.cow_ram().page_count());
        let cleared = clear_mask.count_dirty();
        if cleared > 0 {
            let mut clear_log = KvmClearDirtyLog::from_bitmap(
                self.slot_id,
                0,
                self.arena.cow_ram().page_count() as u32,
                clear_mask.words_mut(),
            );
            ioctl_ptr(self.vm_fd.as_raw_fd(), KVM_CLEAR_DIRTY_LOG, &mut clear_log).map_err(
                |source| PoolError::IoctlFailed {
                    cell_id: Some(self.cell_id),
                    op: "KVM_CLEAR_DIRTY_LOG",
                    source,
                },
            )?;
        }
        self.kvm_dirty_unacknowledged.clear_all();
        Ok(cleared)
    }

    /// Executes `KVM_RUN` until a clean `HVC #0`, `MMIO`, or `ReadOnlyWriteFault` exit,
    /// then drains `KVM_GET_DIRTY_LOG` and captures exit registers.
    pub fn run_until_exit(&mut self, max_iters: usize) -> Result<CellRunReport, PoolError> {
        let vcpu_fd = self.vcpu_fd.as_raw_fd();
        let t_run = Instant::now();
        let mut captured_exit: Option<CellExit> = None;

        for _ in 0..max_iters {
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
                    return Err(PoolError::IoctlFailed {
                        cell_id: Some(self.cell_id),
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
                    let x1 = get_one_reg_u64(
                        self.cell_id,
                        vcpu_fd,
                        kvm_reg_arm64_core_x(1),
                        "KVM_GET_ONE_REG(X1)",
                    )?;
                    let x2 = get_one_reg_u64(
                        self.cell_id,
                        vcpu_fd,
                        kvm_reg_arm64_core_x(2),
                        "KVM_GET_ONE_REG(X2)",
                    )?;
                    let x3 = get_one_reg_u64(
                        self.cell_id,
                        vcpu_fd,
                        kvm_reg_arm64_core_x(3),
                        "KVM_GET_ONE_REG(X3)",
                    )?;
                    set_one_reg_u64(
                        self.cell_id,
                        vcpu_fd,
                        kvm_reg_arm64_core_x(0),
                        0,
                        "KVM_SET_ONE_REG(X0)",
                    )?;
                    captured_exit = Some(CellExit::Hypercall {
                        nr: hc.nr,
                        x1,
                        x2,
                        x3,
                        flags: hc.flags,
                    });
                    break;
                }
                KVM_EXIT_MMIO => {
                    let mmio = run.mmio();
                    self.pending_mmio_complete = true;
                    let value = u64::from_le_bytes(mmio.data);
                    captured_exit = Some(classify_mmio_exit(
                        &self.readonly_ranges,
                        mmio.phys_addr,
                        value,
                        mmio.len,
                        mmio.is_write != 0,
                    ));
                    break;
                }
                other => {
                    let detail = self.format_unexpected_exit(&run);
                    return Err(PoolError::UnexpectedExit {
                        cell_id: self.cell_id,
                        exit_reason: other,
                        detail,
                    });
                }
            }
        }
        let run_elapsed_ns = t_run.elapsed().as_nanos() as u64;
        let exit = captured_exit.ok_or(PoolError::RunIterationLimitExceeded {
            cell_id: self.cell_id,
            max_iters,
        })?;

        let t_sync = Instant::now();
        let _kvm_dirty = self.sync_dirty_log()?;
        let dirty_bitmap = *self.arena.cow_ram().dirty_bitmap();
        let dirty_pages: Vec<usize> = dirty_bitmap.iter_dirty().collect();
        let exit_vcpu = self.capture_vcpu()?;
        let dirty_sync_elapsed_ns = t_sync.elapsed().as_nanos() as u64;

        let amx_quiescent = match exit {
            CellExit::Hypercall { nr, x1, .. } if nr == u64::from(EL1_HVC_EXIT_FUNC_ID) => {
                Some(is_amx_quiescent(x1))
            }
            _ => None,
        };

        Ok(CellRunReport {
            cell_id: self.cell_id,
            snapshot_base: self.current_snapshot,
            exit,
            amx_quiescent,
            dirty_bitmap,
            dirty_pages,
            exit_vcpu,
            run_elapsed_ns,
            dirty_sync_elapsed_ns,
        })
    }

    /// Selectively restores ONLY dirty `16 KiB` pages between `(current_snapshot, live_dirty)`
    /// and `target`, re-arms `KVM_CLEAR_DIRTY_LOG`, and restores `vcpu` registers.
    pub fn rewind_to(
        &mut self,
        tree: &SnapshotTree,
        target: SnapshotId,
        vcpu: &VcpuSnapshot,
        patch: Option<&BranchPatch>,
    ) -> Result<CellRewindReport, PoolError> {
        let t0 = Instant::now();
        let from_snapshot = self.current_snapshot;
        let effective_vcpu = match patch {
            Some(p) => vcpu.apply_patch(p)?,
            None => *vcpu,
        };

        // Drain any hardware writes that haven't been ingested yet before computing diff.
        let _ = self.sync_dirty_log()?;

        let memory_stats = tree.rewind_in_place(&mut self.arena, from_snapshot, target)?;
        self.current_snapshot = target;
        fence(Ordering::SeqCst);

        let kvm_cleared_pages = self.clear_pending_kvm_dirty_log()?;
        let vcpu_reset_performed = self.restore_vcpu(&effective_vcpu)?;

        if let Some(p) = patch {
            self.apply_ram_patch(p)?;
        }

        Ok(CellRewindReport {
            cell_id: self.cell_id,
            from_snapshot,
            to_snapshot: target,
            memory_stats,
            kvm_cleared_pages,
            vcpu_reset_performed,
            total_elapsed_ns: t0.elapsed().as_nanos() as u64,
        })
    }

    /// Commits this cell's uncommitted dirty pages as a child snapshot under
    /// `self.current_snapshot`, re-arming `KVM_CLEAR_DIRTY_LOG` on the cell.
    pub fn commit_delta(
        &mut self,
        tree: &mut SnapshotTree,
    ) -> Result<(SnapshotId, VcpuSnapshot), PoolError> {
        let _ = self.sync_dirty_log()?;
        let new_id = tree.capture_delta(self.current_snapshot, &mut self.arena)?;
        let _ = self.clear_pending_kvm_dirty_log()?;
        let vcpu = self.capture_vcpu()?;
        self.current_snapshot = new_id;
        Ok((new_id, vcpu))
    }

    fn format_unexpected_exit(&self, run: &KvmRun) -> String {
        let fd = self.vcpu_fd.as_raw_fd();
        let pc = get_one_reg_u64(self.cell_id, fd, KVM_REG_ARM64_CORE_PC, "PC").unwrap_or(u64::MAX);
        let pstate = get_one_reg_u64(self.cell_id, fd, KVM_REG_ARM64_CORE_PSTATE, "PSTATE")
            .unwrap_or(u64::MAX);
        let sp_el1 = get_one_reg_u64(self.cell_id, fd, KVM_REG_ARM64_CORE_SP_EL1, "SP_EL1")
            .unwrap_or(u64::MAX);
        let elr_el1 = get_one_reg_u64(self.cell_id, fd, KVM_REG_ARM64_CORE_ELR_EL1, "ELR_EL1")
            .unwrap_or(u64::MAX);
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
        format!("{extra} pc=0x{pc:x} pstate=0x{pstate:x} sp_el1=0x{sp_el1:x} elr_el1=0x{elr_el1:x}")
    }
}

// ============================================================================
// Persistent 4-lane parallel worker plumbing (`CowForkPool`)
// ============================================================================

enum WorkerJob {
    Audit,
    Rewind {
        target: SnapshotId,
        vcpu: VcpuSnapshot,
        patch: Option<BranchPatch>,
    },
    Run {
        max_iters: usize,
    },
    ForkAndRun {
        target: SnapshotId,
        vcpu: VcpuSnapshot,
        patch: BranchPatch,
        max_iters: usize,
    },
    CommitDelta,
    ReadCowBytes {
        offset: usize,
        len: usize,
    },
    ReadGuestBytes {
        guest_phys_addr: u64,
        len: usize,
    },
    WriteCowBytes {
        offset: usize,
        data: Vec<u8>,
    },
    DirtyBitmap,
    CaptureVcpu,
}

enum WorkerReply {
    Audit(CellSlotAudit, Vec<u64>),
    Rewind(CellRewindReport),
    Run(CellRunReport),
    ForkAndRun(CellRewindReport, CellRunReport),
    CommitDelta(SnapshotId, VcpuSnapshot),
    Bytes(Vec<u8>),
    Unit,
    DirtyBitmap(DirtyBitmap),
    Vcpu(VcpuSnapshot),
}

struct LaneState {
    job: Option<WorkerJob>,
    reply: Option<Result<WorkerReply, PoolError>>,
    shutdown: bool,
}

struct WorkerLane {
    caller_mu: Mutex<()>,
    state: Mutex<LaneState>,
    wake_worker: Condvar,
    wake_coord: Condvar,
}

struct LaneCallerGuard<'a> {
    lane: &'a WorkerLane,
    _caller_lock: MutexGuard<'a, ()>,
}

impl WorkerLane {
    fn new() -> Self {
        Self {
            caller_mu: Mutex::new(()),
            state: Mutex::new(LaneState {
                job: None,
                reply: None,
                shutdown: false,
            }),
            wake_worker: Condvar::new(),
            wake_coord: Condvar::new(),
        }
    }

    fn acquire_caller(&self) -> LaneCallerGuard<'_> {
        let caller_lock = self.caller_mu.lock().unwrap_or_else(|e| e.into_inner());
        LaneCallerGuard {
            lane: self,
            _caller_lock: caller_lock,
        }
    }

    fn signal_shutdown(&self) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.shutdown = true;
        self.wake_worker.notify_all();
        self.wake_coord.notify_all();
    }
}

impl LaneCallerGuard<'_> {
    fn submit(&mut self, job: WorkerJob) {
        let mut guard = self.lane.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.shutdown {
            guard.job = None;
            guard.reply = None;
            return;
        }
        debug_assert!(
            guard.job.is_none(),
            "caller serialization invariant violated: pending job still present"
        );
        guard.reply = None;
        guard.job = Some(job);
        self.lane.wake_worker.notify_one();
    }

    fn wait_reply(&mut self, cell_id: usize) -> Result<WorkerReply, PoolError> {
        let mut guard = self.lane.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(res) = guard.reply.take() {
                return res;
            }
            if guard.shutdown {
                return Err(PoolError::WorkerDisconnected { cell_id });
            }
            guard = self
                .lane
                .wake_coord
                .wait(guard)
                .unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// Ensures any normal exit or unexpected panic inside `worker_loop` marks the lane
/// shut down and wakes all blocked callers with [`PoolError::WorkerDisconnected`].
struct WorkerExitGuard<'a> {
    lane: &'a WorkerLane,
}

impl Drop for WorkerExitGuard<'_> {
    fn drop(&mut self) {
        let mut guard = self.lane.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.shutdown = true;
        self.lane.wake_coord.notify_all();
    }
}

fn worker_loop(
    mut cell: KvmCell,
    target_cpu: Option<usize>,
    tree: Arc<RwLock<SnapshotTree>>,
    lane: Arc<WorkerLane>,
) {
    let _exit_guard = WorkerExitGuard { lane: &lane };
    let pinned_cpu = target_cpu.and_then(try_pin_current_thread);
    loop {
        let job = {
            let mut guard = lane.state.lock().unwrap_or_else(|e| e.into_inner());
            while guard.job.is_none() && !guard.shutdown {
                guard = lane
                    .wake_worker
                    .wait(guard)
                    .unwrap_or_else(|e| e.into_inner());
            }
            if guard.shutdown {
                return;
            }
            guard.job.take()
        };

        let Some(job) = job else {
            continue;
        };

        let result: Result<WorkerReply, PoolError> = match job {
            WorkerJob::Audit => Ok(WorkerReply::Audit(
                cell.slot_audit(pinned_cpu),
                cell.readonly_host_addrs(),
            )),
            WorkerJob::Rewind {
                target,
                vcpu,
                patch,
            } => {
                let tree_guard = tree.read().unwrap_or_else(|e| e.into_inner());
                cell.rewind_to(&tree_guard, target, &vcpu, patch.as_ref())
                    .map(WorkerReply::Rewind)
            }
            WorkerJob::Run { max_iters } => cell.run_until_exit(max_iters).map(WorkerReply::Run),
            WorkerJob::ForkAndRun {
                target,
                vcpu,
                patch,
                max_iters,
            } => {
                let rewind_res = {
                    let tree_guard = tree.read().unwrap_or_else(|e| e.into_inner());
                    cell.rewind_to(&tree_guard, target, &vcpu, Some(&patch))
                };
                match rewind_res {
                    Ok(rew) => cell
                        .run_until_exit(max_iters)
                        .map(|run| WorkerReply::ForkAndRun(rew, run)),
                    Err(err) => Err(err),
                }
            }
            WorkerJob::CommitDelta => {
                let mut tree_guard = tree.write().unwrap_or_else(|e| e.into_inner());
                cell.commit_delta(&mut tree_guard)
                    .map(|(id, vcpu)| WorkerReply::CommitDelta(id, vcpu))
            }
            WorkerJob::ReadCowBytes { offset, len } => cell
                .arena()
                .cow_ram()
                .read_bytes(offset, len)
                .map(|s| WorkerReply::Bytes(s.to_vec()))
                .map_err(PoolError::from),
            WorkerJob::ReadGuestBytes {
                guest_phys_addr,
                len,
            } => cell
                .arena()
                .resolve_guest_read(guest_phys_addr, len)
                .map(|s| WorkerReply::Bytes(s.to_vec()))
                .map_err(PoolError::from),
            WorkerJob::WriteCowBytes { offset, data } => cell
                .arena
                .cow_ram_mut()
                .write_bytes(offset, &data)
                .map(|()| {
                    fence(Ordering::SeqCst);
                    WorkerReply::Unit
                })
                .map_err(PoolError::from),
            WorkerJob::DirtyBitmap => Ok(WorkerReply::DirtyBitmap(
                *cell.arena().cow_ram().dirty_bitmap(),
            )),
            WorkerJob::CaptureVcpu => cell.capture_vcpu().map(WorkerReply::Vcpu),
        };

        let mut guard = lane.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.reply = Some(result);
        lane.wake_coord.notify_one();
    }
}

/// 4-way parallel `q-cell` KVM CoW fork pool over stock `linux-aurora 7.3` `/dev/kvm`.
///
/// Pre-warms 4 isolated 36-bit IPA KVM VMs sharing `0 B`-duplicated `KVM_MEM_READONLY`
/// weights/code slabs, dispatches fork/run/rewind concurrently across 4 persistent
/// worker threads, and performs selective dirty-bitmap page restoration targeting `<4 ms`.
pub struct CowForkPool {
    _kvm_fd: OwnedFd,
    tree: Arc<RwLock<SnapshotTree>>,
    weights_slab: Arc<ReadOnlyWeightSlab>,
    vcpu_snapshots: Vec<VcpuSnapshot>,
    max_run_iters: usize,
    lanes: [Arc<WorkerLane>; POOL_WAYS],
    workers: Vec<JoinHandle<()>>,
}

impl CowForkPool {
    /// Constructs a pre-warmed 4-way KVM CoW fork pool with 4 dedicated worker threads.
    pub fn new(config: CowForkPoolConfig) -> Result<Self, PoolError> {
        config.validate()?;
        let (kvm_fd, caps) = open_and_probe_kvm()?;

        // Build golden template arena (Slot 0 CoW RAM + Slot 1+ shared KVM_MEM_READONLY slabs).
        let mut template = GuestMemoryArena::new(config.ram_pages * PAGE_SIZE)?;
        template.attach_default_weights(Arc::clone(&config.weights_slab))?;
        for (slot_id, gpa, slab) in &config.extra_readonly_slabs {
            template.attach_readonly_slab(*slot_id, *gpa, Arc::clone(slab))?;
        }
        for (offset, bytes) in &config.initial_cow_writes {
            template.cow_ram_mut().write_bytes(*offset, bytes)?;
        }

        let tree = SnapshotTree::from_arena(&mut template)?;
        let tree_arc = Arc::new(RwLock::new(tree));

        let target_cpus = config.affinity.cpus();
        let mut cells = Vec::with_capacity(POOL_WAYS);
        {
            let tree_guard = tree_arc.read().unwrap_or_else(|e| e.into_inner());
            for cell_id in 0..POOL_WAYS {
                let cell = KvmCell::create(
                    cell_id,
                    kvm_fd.as_raw_fd(),
                    &caps,
                    &tree_guard,
                    &template,
                    &config,
                )?;
                cells.push(cell);
            }
        }

        let lanes: [Arc<WorkerLane>; POOL_WAYS] =
            core::array::from_fn(|_| Arc::new(WorkerLane::new()));
        let mut workers = Vec::with_capacity(POOL_WAYS);

        for (cell_id, cell) in cells.into_iter().enumerate() {
            let lane_clone = Arc::clone(&lanes[cell_id]);
            let tree_clone = Arc::clone(&tree_arc);
            let cpu = target_cpus.map(|c| c[cell_id]);
            let spawn_res = thread::Builder::new()
                .name(format!("qcell-{cell_id}"))
                .spawn(move || worker_loop(cell, cpu, tree_clone, lane_clone));
            match spawn_res {
                Ok(handle) => workers.push(handle),
                Err(err) => {
                    for lane in &lanes {
                        lane.signal_shutdown();
                    }
                    for h in workers {
                        let _ = h.join();
                    }
                    return Err(PoolError::ThreadSpawnFailed(err));
                }
            }
        }

        Ok(Self {
            _kvm_fd: kvm_fd,
            tree: tree_arc,
            weights_slab: config.weights_slab,
            vcpu_snapshots: vec![config.initial_vcpu],
            max_run_iters: config.max_run_iters,
            lanes,
            workers,
        })
    }

    /// Convenience constructor building a 4-way Hive pool backed by [`HIVE_EL1_PAYLOAD`]
    /// and `weights_data` sealed inside a shared `KVM_MEM_READONLY` slab.
    pub fn with_hive_payload(ram_pages: usize, weights_data: &[u8]) -> Result<Self, PoolError> {
        let config = CowForkPoolConfig::for_hive(ram_pages, weights_data)?;
        Self::new(config)
    }

    /// Root golden snapshot ID (`SnapshotId(0)`).
    #[inline]
    #[must_use]
    pub const fn root_snapshot(&self) -> SnapshotId {
        SnapshotId(0)
    }

    /// Total number of snapshots recorded in the pool's [`SnapshotTree`].
    #[must_use]
    pub fn snapshot_count(&self) -> usize {
        self.vcpu_snapshots.len()
    }

    /// Cumulative delta page bytes currently retained in the pool's [`SnapshotTree`].
    #[must_use]
    pub fn snapshot_delta_bytes(&self) -> usize {
        let guard = self.tree.read().unwrap_or_else(|e| e.into_inner());
        guard.total_delta_bytes()
    }

    /// Configures node-count and cumulative delta-byte caps on the pool's [`SnapshotTree`].
    pub fn set_snapshot_limits(&mut self, max_nodes: usize, max_total_delta_bytes: usize) {
        let mut guard = self.tree.write().unwrap_or_else(|e| e.into_inner());
        guard.set_limits(max_nodes, max_total_delta_bytes);
    }

    /// Returns the architectural [`VcpuSnapshot`] stored for `id`.
    pub fn snapshot_vcpu(&self, id: SnapshotId) -> Result<VcpuSnapshot, PoolError> {
        self.vcpu_snapshots
            .get(id.0 as usize)
            .copied()
            .ok_or(PoolError::Snapshot(SnapshotError::InvalidSnapshot(id)))
    }

    /// Returns read-only metadata for snapshot `id` from the pool's [`SnapshotTree`].
    pub fn snapshot_meta(&self, id: SnapshotId) -> Result<SnapshotMeta, PoolError> {
        let guard = self.tree.read().unwrap_or_else(|e| e.into_inner());
        Ok(guard.meta(id)?)
    }

    /// Computes the Lowest Common Ancestor of snapshots `a` and `b` in the pool's [`SnapshotTree`].
    pub fn snapshot_lca(&self, a: SnapshotId, b: SnapshotId) -> Result<SnapshotId, PoolError> {
        let guard = self.tree.read().unwrap_or_else(|e| e.into_inner());
        Ok(guard.lca(a, b)?)
    }

    /// Shared `Arc<ReadOnlyWeightSlab>` bound identically into all 4 KVM cells.
    #[inline]
    #[must_use]
    pub const fn weights_slab(&self) -> &Arc<ReadOnlyWeightSlab> {
        &self.weights_slab
    }

    fn validate_cell_id(cell_id: usize) -> Result<(), PoolError> {
        if cell_id >= POOL_WAYS {
            return Err(PoolError::InvalidCellId { cell_id });
        }
        Ok(())
    }

    fn dispatch_one(&self, cell_id: usize, job: WorkerJob) -> Result<WorkerReply, PoolError> {
        Self::validate_cell_id(cell_id)?;
        let mut guard = self.lanes[cell_id].acquire_caller();
        guard.submit(job);
        guard.wait_reply(cell_id)
    }

    fn dispatch_all(&self, jobs: [WorkerJob; POOL_WAYS]) -> Result<[WorkerReply; POOL_WAYS], PoolError> {
        // Acquire per-lane caller locks in strictly ascending `cell_id` order (`0..POOL_WAYS`)
        // across the entire submit + wait_reply cycle to serialize concurrent `&self` callers
        // without lock-order inversion while keeping all 4 workers running in parallel.
        let mut guards: [LaneCallerGuard<'_>; POOL_WAYS] =
            core::array::from_fn(|cell_id| self.lanes[cell_id].acquire_caller());
        for (guard, job) in guards.iter_mut().zip(jobs) {
            guard.submit(job);
        }
        let mut results: Vec<WorkerReply> = Vec::with_capacity(POOL_WAYS);
        let mut first_err: Option<PoolError> = None;
        for (cell_id, guard) in guards.iter_mut().enumerate() {
            match guard.wait_reply(cell_id) {
                Ok(reply) => results.push(reply),
                Err(err) if first_err.is_none() => first_err = Some(err),
                Err(_) => {}
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        results
            .try_into()
            .map_err(|_| PoolError::WorkerDisconnected { cell_id: 0 })
    }

    /// Audits all 4 cells in parallel, verifying zero-copy `KVM_MEM_READONLY` HVA identity
    /// and pairwise distinct private Slot 0 CoW RAM arenas.
    pub fn audit(&self) -> Result<PoolMemoryAudit, PoolError> {
        let replies = self.dispatch_all([
            WorkerJob::Audit,
            WorkerJob::Audit,
            WorkerJob::Audit,
            WorkerJob::Audit,
        ])?;
        let mut cells_vec = Vec::with_capacity(POOL_WAYS);
        let mut ro_addrs_per_cell = Vec::with_capacity(POOL_WAYS);
        for reply in replies {
            let WorkerReply::Audit(a, ro_addrs) = reply else {
                return Err(PoolError::WorkerDisconnected { cell_id: 0 });
            };
            cells_vec.push(a);
            ro_addrs_per_cell.push(ro_addrs);
        }
        let cells: [CellSlotAudit; POOL_WAYS] = cells_vec
            .try_into()
            .map_err(|_| PoolError::WorkerDisconnected { cell_id: 0 })?;

        let ro0 = &ro_addrs_per_cell[0];
        let shared_readonly_zero_copy = !ro0.is_empty()
            && ro0.iter().all(|&addr| addr != 0)
            && ro_addrs_per_cell.iter().all(|addrs| addrs == ro0)
            && cells
                .iter()
                .all(|c| c.readonly_bytes == cells[0].readonly_bytes);

        let mut distinct_cow_arenas = true;
        for i in 0..POOL_WAYS {
            for j in (i + 1)..POOL_WAYS {
                if cells[i].cow_host_addr == cells[j].cow_host_addr {
                    distinct_cow_arenas = false;
                }
            }
        }
        let readonly_duplicated_bytes = if shared_readonly_zero_copy {
            0
        } else {
            cells.iter().skip(1).map(|c| c.readonly_bytes).sum()
        };

        Ok(PoolMemoryAudit {
            cells,
            shared_readonly_zero_copy,
            distinct_cow_arenas,
            readonly_duplicated_bytes,
        })
    }

    /// Rewinds all 4 cells in parallel back to `target`, copying ONLY dirty `16 KiB` pages
    /// from the minimal LCA diff, re-arming `KVM_CLEAR_DIRTY_LOG`, and restoring vCPU registers.
    pub fn rewind_all_to(&mut self, target: SnapshotId) -> Result<Fork4BatchReport, PoolError> {
        let vcpu = self.snapshot_vcpu(target)?;
        let t0 = Instant::now();
        let jobs = core::array::from_fn(|_| WorkerJob::Rewind {
            target,
            vcpu,
            patch: None,
        });
        let replies = self.dispatch_all(jobs)?;
        let wall_elapsed_ns = t0.elapsed().as_nanos() as u64;
        Self::assemble_fork_report(target, replies, wall_elapsed_ns)
    }

    /// Materializes `source` across all 4 cells in parallel (selective dirty-page restore)
    /// and applies each cell's distinct [`BranchPatch`] (register overrides + RAM patches).
    pub fn fork_4way(
        &mut self,
        source: SnapshotId,
        patches: [BranchPatch; POOL_WAYS],
    ) -> Result<Fork4BatchReport, PoolError> {
        let vcpu = self.snapshot_vcpu(source)?;
        let t0 = Instant::now();
        let jobs = patches.map(|patch| WorkerJob::Rewind {
            target: source,
            vcpu,
            patch: Some(patch),
        });
        let replies = self.dispatch_all(jobs)?;
        let wall_elapsed_ns = t0.elapsed().as_nanos() as u64;
        Self::assemble_fork_report(source, replies, wall_elapsed_ns)
    }

    /// Executes all 4 pre-warmed KVM cells simultaneously on their 4 worker threads,
    /// draining each cell's hardware `KVM_GET_DIRTY_LOG` into its `1 KiB` [`DirtyBitmap`].
    pub fn run_4way(&mut self) -> Result<Run4BatchReport, PoolError> {
        let max_iters = self.max_run_iters;
        let t0 = Instant::now();
        let jobs = core::array::from_fn(|_| WorkerJob::Run { max_iters });
        let replies = self.dispatch_all(jobs)?;
        let wall_elapsed_ns = t0.elapsed().as_nanos() as u64;

        let mut runs = Vec::with_capacity(POOL_WAYS);
        for reply in replies {
            let WorkerReply::Run(r) = reply else {
                return Err(PoolError::WorkerDisconnected { cell_id: 0 });
            };
            runs.push(r);
        }
        let cells: [CellRunReport; POOL_WAYS] = runs
            .try_into()
            .map_err(|_| PoolError::WorkerDisconnected { cell_id: 0 })?;
        Ok(Run4BatchReport {
            cells,
            wall_elapsed_ns,
        })
    }

    /// Fused parallel 4-way fork + live `/dev/kvm` execution in a single worker round-trip:
    /// each cell selectively rewinds to `source`, applies its `BranchPatch`, runs EL1 code,
    /// and drains hardware `KVM_GET_DIRTY_LOG`.
    pub fn fork_and_run_4way(
        &mut self,
        source: SnapshotId,
        patches: [BranchPatch; POOL_WAYS],
    ) -> Result<ForkAndRun4Report, PoolError> {
        let vcpu = self.snapshot_vcpu(source)?;
        let max_iters = self.max_run_iters;
        let t0 = Instant::now();
        let jobs = patches.map(|patch| WorkerJob::ForkAndRun {
            target: source,
            vcpu,
            patch,
            max_iters,
        });
        let replies = self.dispatch_all(jobs)?;
        let fused_wall_elapsed_ns = t0.elapsed().as_nanos() as u64;

        let mut rewinds = Vec::with_capacity(POOL_WAYS);
        let mut runs = Vec::with_capacity(POOL_WAYS);
        for reply in replies {
            let WorkerReply::ForkAndRun(rew, run) = reply else {
                return Err(PoolError::WorkerDisconnected { cell_id: 0 });
            };
            rewinds.push(rew);
            runs.push(run);
        }

        let total_dirty_pages_restored: usize =
            rewinds.iter().map(|c| c.memory_stats.dirty_pages_restored).sum();
        let total_bytes_copied: usize = rewinds.iter().map(|c| c.memory_stats.bytes_copied).sum();
        let fork_max_ns = rewinds
            .iter()
            .map(|c| c.total_elapsed_ns)
            .max()
            .unwrap_or(0);
        let run_max_ns = runs
            .iter()
            .map(|c| c.run_elapsed_ns.saturating_add(c.dirty_sync_elapsed_ns))
            .max()
            .unwrap_or(0);
        let rewind_cells: [CellRewindReport; POOL_WAYS] = rewinds
            .try_into()
            .map_err(|_| PoolError::WorkerDisconnected { cell_id: 0 })?;
        let run_cells: [CellRunReport; POOL_WAYS] = runs
            .try_into()
            .map_err(|_| PoolError::WorkerDisconnected { cell_id: 0 })?;

        let fork = Fork4BatchReport {
            target_snapshot: source,
            cells: rewind_cells,
            wall_elapsed_ns: fork_max_ns,
            total_dirty_pages_restored,
            total_bytes_copied,
        };
        let run = Run4BatchReport {
            cells: run_cells,
            wall_elapsed_ns: run_max_ns,
        };
        Ok(ForkAndRun4Report {
            fork,
            run,
            fused_wall_elapsed_ns,
        })
    }

    /// Promotes a winning cell (`0..4`) by committing its dirty pages + architectural
    /// vCPU state as a new incremental child [`SnapshotId`] in the pool's [`SnapshotTree`].
    ///
    /// Subsequent `fork_4way(new_id, ...)` calls copy `0` pages for the winning cell and
    /// only the minimal LCA dirty-page delta for the other 3 cells.
    pub fn promote_cell(&mut self, cell_id: usize) -> Result<SnapshotId, PoolError> {
        let reply = self.dispatch_one(cell_id, WorkerJob::CommitDelta)?;
        let WorkerReply::CommitDelta(new_id, vcpu) = reply else {
            return Err(PoolError::WorkerDisconnected { cell_id });
        };
        debug_assert_eq!(new_id.0 as usize, self.vcpu_snapshots.len());
        self.vcpu_snapshots.push(vcpu);
        Ok(new_id)
    }

    /// Reads bytes from `cell_id`'s private Slot 0 CoW RAM at `offset`.
    pub fn read_cell_cow_bytes(
        &self,
        cell_id: usize,
        offset: usize,
        len: usize,
    ) -> Result<Vec<u8>, PoolError> {
        let reply = self.dispatch_one(cell_id, WorkerJob::ReadCowBytes { offset, len })?;
        match reply {
            WorkerReply::Bytes(b) => Ok(b),
            _ => Err(PoolError::WorkerDisconnected { cell_id }),
        }
    }

    /// Reads bytes from `cell_id`'s full guest physical address space (Slot 0 CoW RAM or
    /// Slot 1+ `KVM_MEM_READONLY` weight slabs).
    pub fn read_cell_guest_bytes(
        &self,
        cell_id: usize,
        guest_phys_addr: u64,
        len: usize,
    ) -> Result<Vec<u8>, PoolError> {
        let reply = self.dispatch_one(
            cell_id,
            WorkerJob::ReadGuestBytes {
                guest_phys_addr,
                len,
            },
        )?;
        match reply {
            WorkerReply::Bytes(b) => Ok(b),
            _ => Err(PoolError::WorkerDisconnected { cell_id }),
        }
    }

    /// Writes bytes from host userspace into `cell_id`'s Slot 0 CoW RAM (tracking dirty bits).
    pub fn write_cell_cow_bytes(
        &mut self,
        cell_id: usize,
        offset: usize,
        data: &[u8],
    ) -> Result<(), PoolError> {
        let reply = self.dispatch_one(
            cell_id,
            WorkerJob::WriteCowBytes {
                offset,
                data: data.to_vec(),
            },
        )?;
        match reply {
            WorkerReply::Unit => Ok(()),
            _ => Err(PoolError::WorkerDisconnected { cell_id }),
        }
    }

    /// Returns `cell_id`'s current `1 KiB` [`DirtyBitmap`].
    pub fn cell_dirty_bitmap(&self, cell_id: usize) -> Result<DirtyBitmap, PoolError> {
        let reply = self.dispatch_one(cell_id, WorkerJob::DirtyBitmap)?;
        match reply {
            WorkerReply::DirtyBitmap(bm) => Ok(bm),
            _ => Err(PoolError::WorkerDisconnected { cell_id }),
        }
    }

    /// Captures `cell_id`'s live architectural [`VcpuSnapshot`].
    pub fn cell_vcpu_snapshot(&self, cell_id: usize) -> Result<VcpuSnapshot, PoolError> {
        let reply = self.dispatch_one(cell_id, WorkerJob::CaptureVcpu)?;
        match reply {
            WorkerReply::Vcpu(v) => Ok(v),
            _ => Err(PoolError::WorkerDisconnected { cell_id }),
        }
    }

    fn assemble_fork_report(
        target_snapshot: SnapshotId,
        replies: [WorkerReply; POOL_WAYS],
        wall_elapsed_ns: u64,
    ) -> Result<Fork4BatchReport, PoolError> {
        let mut cells_vec = Vec::with_capacity(POOL_WAYS);
        for reply in replies {
            let WorkerReply::Rewind(r) = reply else {
                return Err(PoolError::WorkerDisconnected { cell_id: 0 });
            };
            cells_vec.push(r);
        }
        let total_dirty_pages_restored: usize = cells_vec
            .iter()
            .map(|c| c.memory_stats.dirty_pages_restored)
            .sum();
        let total_bytes_copied: usize = cells_vec
            .iter()
            .map(|c| c.memory_stats.bytes_copied)
            .sum();
        let cells: [CellRewindReport; POOL_WAYS] = cells_vec
            .try_into()
            .map_err(|_| PoolError::WorkerDisconnected { cell_id: 0 })?;
        Ok(Fork4BatchReport {
            target_snapshot,
            cells,
            wall_elapsed_ns,
            total_dirty_pages_restored,
            total_bytes_copied,
        })
    }
}

impl Drop for CowForkPool {
    fn drop(&mut self) {
        for lane in &self.lanes {
            lane.signal_shutdown();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

// ============================================================================
// Comprehensive Unit & Live Bare-Metal M2 `/dev/kvm` Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DEFAULT_GUEST_PAGES;
    use cow_fork::{SLOT_COW_RAM, SLOT_RO_WEIGHTS};

    fn read_u64_le_slice(bytes: &[u8]) -> u64 {
        let mut arr = [0u8; 8];
        arr.copy_from_slice(&bytes[..8]);
        u64::from_le_bytes(arr)
    }

    #[test]
    fn hive_payload_encodings_match_verified_aarch64_disassembly() {
        // Verified against GNU `as` + `objdump -dr` on AArch64 (`0` relocations).
        const EXPECTED_HIVE: [u32; 30] = [
            0xf940_0069, // ldr  x9, [x3]
            0x9100_040a, // add  x10, x0, #0x1
            0xca0a_0125, // eor  x5, x9, x10
            0xca0a_80a5, // eor  x5, x5, x10, lsl #32
            0x927f_f8a5, // and  x5, x5, #0xfffffffffffffffe
            0xd280_000d, // movz x13, #0x0
            0xaa02_03ee, // mov  x14, x2
            0xb400_0121, // cbz  x1, +9 insns (0x40)
            0x8b0d_00af, // add  x15, x5, x13
            0xf900_01cf, // str  x15, [x14]
            0xca0d_00b0, // eor  x16, x5, x13
            0xf900_05d0, // str  x16, [x14, #8]
            0x9140_11ce, // add  x14, x14, #0x4, lsl #12
            0x9100_05ad, // add  x13, x13, #0x1
            0xeb01_01bf, // cmp  x13, x1
            0x54ff_ff23, // b.lo -7 insns (0x20)
            0xd53c_f161, // mrs  x1, s3_4_c15_c1_3
            0x3600_0061, // tbz  w1, #0, +3 insns (0x50)
            0x0020_1221, // AMX_CLR
            0xd53c_f161, // mrs  x1, s3_4_c15_c1_3
            0x9240_0027, // and  x7, x1, #0x1
            0xaa07_00a5, // orr  x5, x5, x7
            0xd280_0020, // movz x0, #0x0001
            0xf2b8_6000, // movk x0, #0xc300, lsl #16
            0xaa05_03e2, // mov  x2, x5
            0xaa0d_03e3, // mov  x3, x13
            0xd2a0_1e04, // movz x4, #0x00f0, lsl #16
            0xd400_0002, // hvc  #0
            0xf900_0085, // str  x5, [x4]
            0x1400_0000, // b    .
        ];
        const EXPECTED_FAULT: [u32; 4] = [
            0xf900_0060, // str  x0, [x3]
            0xd280_0020, // movz x0, #0x0001
            0xf2b8_6000, // movk x0, #0xc300, lsl #16
            0xd400_0002, // hvc  #0
        ];

        assert_eq!(HIVE_EL1_PAYLOAD, &EXPECTED_HIVE);
        assert_eq!(HIVE_RO_VIOLATION_PAYLOAD, &EXPECTED_FAULT);

        let le = hive_payload_le_bytes();
        assert_eq!(&le[0..4], &EXPECTED_HIVE[0].to_le_bytes());
        assert_eq!(&le[116..120], &EXPECTED_HIVE[29].to_le_bytes());

        let fault_le = hive_ro_violation_le_bytes();
        assert_eq!(&fault_le[0..4], &EXPECTED_FAULT[0].to_le_bytes());

        // Tag bit 0 is always 0 and distinct across all 4 branches.
        let w = 0x51A7_BEEF_CAFE_F00Du64;
        let tags: Vec<u64> = (0..4).map(|b| expected_hive_tag(w, b)).collect();
        for &t in &tags {
            assert_eq!(t & 1, 0);
        }
        for i in 0..4 {
            for j in (i + 1)..4 {
                assert_ne!(tags[i], tags[j]);
            }
        }
    }

    #[test]
    fn build_hive_readonly_slab_layout_alignment_and_zero_padding() {
        let mut weights = vec![0u8; PAGE_SIZE + 64];
        let weight_magic: u64 = 0x1122_3344_5566_7788;
        weights[..8].copy_from_slice(&weight_magic.to_le_bytes());
        weights[PAGE_SIZE..PAGE_SIZE + 8].copy_from_slice(&0xDEAD_BEEF_1234_5678u64.to_le_bytes());

        let slab = build_hive_readonly_slab(&weights).expect("hive RO slab");
        assert!((slab.host_addr() as usize).is_multiple_of(PAGE_SIZE));
        assert_eq!(slab.mapped_len(), 3 * PAGE_SIZE);

        let mapped = slab.as_mapped_bytes();
        assert_eq!(&mapped[..HIVE_EL1_PAYLOAD_BYTES], &hive_payload_le_bytes());
        assert_eq!(
            &mapped[HIVE_RO_FAULT_OFFSET..(HIVE_RO_FAULT_OFFSET + HIVE_RO_VIOLATION_PAYLOAD_BYTES)],
            &hive_ro_violation_le_bytes()
        );
        assert_eq!(read_u64_le_slice(&mapped[PAGE_SIZE..]), weight_magic);
        assert!(mapped[(2 * PAGE_SIZE + 64)..].iter().all(|&b| b == 0));

        assert_eq!(
            build_hive_readonly_slab(&[]).unwrap_err(),
            ArenaError::ZeroSize
        );
    }

    #[test]
    fn pool_config_affinity_and_branch_patch_validation() {
        assert_eq!(PoolAffinity::Unpinned.cpus(), None);
        assert_eq!(PoolAffinity::BlizzardECores.cpus(), Some([0, 1, 2, 3]));
        assert_eq!(PoolAffinity::AvalanchePCores.cpus(), Some([4, 5, 6, 7]));
        assert_eq!(
            PoolAffinity::Custom([3, 2, 1, 0]).cpus(),
            Some([3, 2, 1, 0])
        );

        assert!(matches!(
            CowForkPoolConfig::for_hive(3, &[1u8; 64]),
            Err(PoolError::InvalidRamPages { pages: 3 })
        ));
        assert!(matches!(
            CowForkPoolConfig::for_hive(MAX_COW_PAGES + 1, &[1u8; 64]),
            Err(PoolError::InvalidRamPages { pages }) if pages == MAX_COW_PAGES + 1
        ));

        let base = VcpuSnapshot::for_hive_branch(0, 4, 0);
        assert_eq!(base.pc, HIVE_CODE_IPA);
        assert_eq!(base.pstate, PSTATE_EL1H_DAIF);
        assert_eq!(base.x[1], 4);
        assert_eq!(base.x[2], IPA_COW_RAM_BASE);
        assert_eq!(base.x[3], HIVE_WEIGHTS_DATA_IPA);

        let patched = base
            .apply_patch(
                &BranchPatch::hive_at(3, 12, 8)
                    .with_reg(7, 0xABCD)
                    .with_sp_el1(IPA_COW_RAM_BASE + 2 * PAGE_SIZE as u64),
            )
            .expect("apply patch");
        assert_eq!(patched.x[0], 3);
        assert_eq!(patched.x[1], 12);
        assert_eq!(patched.x[2], IPA_COW_RAM_BASE + 8 * PAGE_SIZE as u64);
        assert_eq!(patched.x[7], 0xABCD);
        assert_eq!(patched.sp_el1, IPA_COW_RAM_BASE + 2 * PAGE_SIZE as u64);

        let bad = BranchPatch::empty().with_reg(31, 1);
        assert!(matches!(
            base.apply_patch(&bad),
            Err(PoolError::InvalidRegisterIndex { reg: 31 })
        ));

        let _ = (SLOT_COW_RAM, SLOT_RO_WEIGHTS);
    }

    #[test]
    fn readonly_slot_range_classification_distinguishes_ro_fault_from_mmio() {
        let ranges = [(IPA_RO_WEIGHTS_BASE, IPA_RO_WEIGHTS_BASE + 2 * PAGE_SIZE as u64)];

        // Write inside RO slab -> ReadOnlyWriteFault.
        assert_eq!(
            classify_mmio_exit(&ranges, HIVE_WEIGHTS_DATA_IPA, 0xDEAD, 8, true),
            CellExit::ReadOnlyWriteFault {
                gpa: HIVE_WEIGHTS_DATA_IPA,
                value: 0xDEAD,
                len: 8,
            }
        );

        // Write straddling the end boundary of RO slab -> ReadOnlyWriteFault.
        let last_addr = IPA_RO_WEIGHTS_BASE + 2 * PAGE_SIZE as u64 - 4;
        assert_eq!(
            classify_mmio_exit(&ranges, last_addr, 0xBEEF, 8, true),
            CellExit::ReadOnlyWriteFault {
                gpa: last_addr,
                value: 0xBEEF,
                len: 8,
            }
        );

        // Read from RO range (not a write) -> regular Mmio.
        assert_eq!(
            classify_mmio_exit(&ranges, HIVE_WEIGHTS_DATA_IPA, 0, 8, false),
            CellExit::Mmio {
                phys_addr: HIVE_WEIGHTS_DATA_IPA,
                value: 0,
                len: 8,
                is_write: false,
            }
        );

        // Normal exit doorbell write at EL1_EXIT_MMIO_IPA -> regular Mmio.
        assert_eq!(
            classify_mmio_exit(&ranges, EL1_EXIT_MMIO_IPA, 0x1234, 8, true),
            CellExit::Mmio {
                phys_addr: EL1_EXIT_MMIO_IPA,
                value: 0x1234,
                len: 8,
                is_write: true,
            }
        );

        // Exact exclusive end address (outside RO slab) -> regular Mmio.
        let end_addr = IPA_RO_WEIGHTS_BASE + 2 * PAGE_SIZE as u64;
        assert_eq!(
            classify_mmio_exit(&ranges, end_addr, 0x5678, 8, true),
            CellExit::Mmio {
                phys_addr: end_addr,
                value: 0x5678,
                len: 8,
                is_write: true,
            }
        );
    }

    #[test]
    fn live_kvm_4way_pool_shared_readonly_zero_copy_and_parallel_execution() {
        let weight_magic: u64 = 0xF110_A4C0_9876_5432;
        let mut weights = vec![0x5Au8; 2 * PAGE_SIZE];
        weights[..8].copy_from_slice(&weight_magic.to_le_bytes());

        let mut pool = match CowForkPool::with_hive_payload(DEFAULT_GUEST_PAGES, &weights) {
            Ok(p) => p,
            Err(PoolError::KvmUnavailable(err)) => {
                eprintln!("[cow-pool] skipping live 4-way KVM test (/dev/kvm unavailable: {err})");
                return;
            }
            Err(err) => panic!("CowForkPool::with_hive_payload failed: {err}"),
        };

        // 1. Audit proves 0 B duplicated RO weights and 4 distinct private CoW RAM slots.
        let audit = pool.audit().expect("pool audit");
        assert!(audit.shared_readonly_zero_copy);
        assert!(audit.distinct_cow_arenas);
        assert_eq!(audit.readonly_duplicated_bytes, 0);
        for (i, cell) in audit.cells.iter().enumerate() {
            assert_eq!(cell.cell_id, i);
            assert_eq!(cell.cow_bytes, DEFAULT_GUEST_PAGES * PAGE_SIZE);
            assert_eq!(cell.readonly_bytes, 3 * PAGE_SIZE);
            assert_eq!(cell.current_snapshot, pool.root_snapshot());
        }

        // 2. Run 4 divergent speculative branches in parallel (0, 2, 5, 8 dirty pages).
        let dirty_counts = [0usize, 2, 5, 8];
        let patches: [BranchPatch; POOL_WAYS] =
            core::array::from_fn(|i| BranchPatch::hive(i as u64, dirty_counts[i]));
        let res = pool
            .fork_and_run_4way(pool.root_snapshot(), patches)
            .expect("fork_and_run_4way");
        let (fork_rep, run_rep) = (&res.fork, &res.run);
        assert_eq!(fork_rep.total_dirty_pages_restored, 0);

        for (i, cell_run) in run_rep.cells.iter().enumerate() {
            let expected_tag = expected_hive_tag(weight_magic, i as u64);
            let expected_pages: Vec<usize> = (0..dirty_counts[i]).collect();
            assert_eq!(cell_run.cell_id, i);
            assert_eq!(cell_run.dirty_pages, expected_pages);
            assert_eq!(cell_run.dirty_bitmap.count_dirty(), dirty_counts[i]);

            match cell_run.exit {
                CellExit::Hypercall { nr, x1, x2, x3, .. } => {
                    assert_eq!(nr, u64::from(EL1_HVC_EXIT_FUNC_ID));
                    assert!(is_amx_quiescent(x1));
                    assert_eq!(cell_run.amx_quiescent, Some(true));
                    assert_eq!(x2, expected_tag);
                    assert_eq!(x3, dirty_counts[i] as u64);
                }
                CellExit::Mmio {
                    phys_addr,
                    value,
                    len,
                    is_write,
                } => {
                    assert_eq!(phys_addr, EL1_EXIT_MMIO_IPA);
                    assert_eq!(value, expected_tag);
                    assert_eq!(len, 8);
                    assert!(is_write);
                }
                CellExit::ReadOnlyWriteFault { .. } => {
                    panic!("unexpected ReadOnlyWriteFault on cell {i}");
                }
            }

            // Verify every dirtied 16 KiB page holds exact branch tag & untouched pages stay 0.
            for p in 0..dirty_counts[i] {
                let bytes = pool
                    .read_cell_cow_bytes(i, p * PAGE_SIZE, 16)
                    .expect("read dirty page");
                assert_eq!(read_u64_le_slice(&bytes[0..8]), expected_tag.wrapping_add(p as u64));
                assert_eq!(read_u64_le_slice(&bytes[8..16]), expected_tag ^ (p as u64));
            }
            let clean_page = dirty_counts[i] + 1;
            let clean_bytes = pool
                .read_cell_cow_bytes(i, clean_page * PAGE_SIZE, 16)
                .expect("read clean page");
            assert!(clean_bytes.iter().all(|&b| b == 0));

            // Verify shared RO weight read via guest IPA.
            let ro_bytes = pool
                .read_cell_guest_bytes(i, HIVE_WEIGHTS_DATA_IPA, 8)
                .expect("read RO weights");
            assert_eq!(read_u64_le_slice(&ro_bytes), weight_magic);
        }

        // 3. Rewind all 4 cells selectively in parallel and verify 100% zero restoration.
        let rewind_rep = pool
            .rewind_all_to(pool.root_snapshot())
            .expect("rewind_all_to root");
        assert_eq!(
            rewind_rep.total_dirty_pages_restored,
            dirty_counts.iter().sum::<usize>()
        );
        for (i, rew) in rewind_rep.cells.iter().enumerate() {
            assert_eq!(rew.memory_stats.dirty_pages_restored, dirty_counts[i]);
            assert_eq!(rew.memory_stats.zero_scrubbed_pages, dirty_counts[i]);
            assert_eq!(rew.kvm_cleared_pages, dirty_counts[i]);
            assert!(pool.cell_dirty_bitmap(i).expect("bm").is_empty());
            let page0 = pool
                .read_cell_cow_bytes(i, 0, 16)
                .expect("post-rewind page 0");
            assert!(page0.iter().all(|&b| b == 0));
        }

        eprintln!(
            "[cow-pool live 4-way] shared_ro_dup={}B run_wall={:.1}us rewind_wall={:.1}us restored={} pages",
            audit.readonly_duplicated_bytes,
            run_rep.wall_elapsed_ns as f64 / 1_000.0,
            rewind_rep.wall_elapsed_ns as f64 / 1_000.0,
            rewind_rep.total_dirty_pages_restored,
        );
    }

    #[test]
    fn live_kvm_4way_winner_promotion_multi_generation_fork_and_lca_rewind() {
        let weight_magic: u64 = 0xCAFE_BABE_1020_3040;
        let mut weights = vec![0xA5u8; PAGE_SIZE];
        weights[..8].copy_from_slice(&weight_magic.to_le_bytes());

        let mut cfg = match CowForkPoolConfig::for_hive(64, &weights) {
            Ok(c) => c,
            Err(err) => panic!("config error: {err}"),
        };
        // Seed golden root Page 0 offset +64 with a non-zero sentinel so base restore is exercised.
        let golden_sentinel = 0x55AA_F110_7788_9900u64;
        cfg.initial_cow_writes
            .push((64, golden_sentinel.to_le_bytes().to_vec()));

        let mut pool = match CowForkPool::new(cfg) {
            Ok(p) => p,
            Err(PoolError::KvmUnavailable(err)) => {
                eprintln!("[cow-pool] skipping promotion test (/dev/kvm unavailable: {err})");
                return;
            }
            Err(err) => panic!("CowForkPool::new failed: {err}"),
        };

        // Gen 1: Cells 0..3 dirty disjoint + overlapping ranges under root S0.
        let gen1_patches = [
            BranchPatch::hive_at(10, 3, 0), // pages 0, 1, 2
            BranchPatch::hive_at(11, 2, 4), // pages 4, 5
            BranchPatch::hive_at(12, 4, 0), // pages 0, 1, 2, 3 (WINNER!)
            BranchPatch::hive_at(13, 2, 8), // pages 8, 9
        ];
        let gen1 = pool
            .fork_and_run_4way(pool.root_snapshot(), gen1_patches)
            .expect("gen1");
        assert_eq!(gen1.run.cells[2].dirty_pages, [0, 1, 2, 3]);

        // Promote Cell 2 -> S1!
        let s1 = pool.promote_cell(2).expect("promote cell 2");
        assert_eq!(s1, SnapshotId(1));
        assert_eq!(pool.snapshot_count(), 2);

        // Gen 2: Fork all 4 cells from S1, then dirty disjoint pages [16 + i*4 .. +2].
        let gen2_patches: [BranchPatch; POOL_WAYS] =
            core::array::from_fn(|i| BranchPatch::hive_at(20 + i as u64, 2, 16 + i * 4));
        let fork2 = pool.fork_4way(s1, gen2_patches).expect("fork gen2 from S1");

        // Cell 2 was ALREADY at S1 with clean bitmap -> 0 pages restored!
        assert_eq!(fork2.cells[2].memory_stats.dirty_pages_restored, 0);
        // Cell 0 dirtied {0,1,2} and S1 has {0,1,2,3} -> minimal diff = 4 pages!
        assert_eq!(fork2.cells[0].memory_stats.dirty_pages_restored, 4);
        // Cell 1 dirtied {4,5} and S1 has {0,1,2,3} -> minimal diff = 6 pages (4 delta + 2 scrub)!
        assert_eq!(fork2.cells[1].memory_stats.dirty_pages_restored, 6);
        assert_eq!(fork2.cells[1].memory_stats.restored_from_delta, 4);
        assert_eq!(fork2.cells[1].memory_stats.zero_scrubbed_pages, 2);
        // Cell 3 dirtied {8,9} and S1 has {0,1,2,3} -> minimal diff = 6 pages!
        assert_eq!(fork2.cells[3].memory_stats.dirty_pages_restored, 6);

        // Every cell must now hold Cell 2's S1 winner pages [0..4] byte-identically!
        let winner_tag = expected_hive_tag(weight_magic, 12);
        for cell_id in 0..POOL_WAYS {
            for p in 0..4usize {
                let bytes = pool
                    .read_cell_cow_bytes(cell_id, p * PAGE_SIZE, 16)
                    .expect("verify S1 propagation");
                assert_eq!(
                    read_u64_le_slice(&bytes[0..8]),
                    winner_tag.wrapping_add(p as u64)
                );
            }
            // Cell 1's old pages 4,5 and Cell 3's old pages 8,9 must be zero-scrubbed everywhere.
            assert!(
                pool.read_cell_cow_bytes(cell_id, 4 * PAGE_SIZE, 16)
                    .expect("p4 clean")
                    .iter()
                    .all(|&b| b == 0)
            );
            assert!(
                pool.read_cell_cow_bytes(cell_id, 8 * PAGE_SIZE, 16)
                    .expect("p8 clean")
                    .iter()
                    .all(|&b| b == 0)
            );
        }

        // Execute Gen 2 in parallel, promote Cell 1 -> S2, then multi-hop rewind all to S0!
        let r2 = pool.run_4way().expect("run gen2");
        for (i, c) in r2.cells.iter().enumerate() {
            assert_eq!(c.dirty_pages, [16 + i * 4, 16 + i * 4 + 1]);
        }
        let s2 = pool.promote_cell(1).expect("promote cell 1 -> S2");
        assert_eq!(s2, SnapshotId(2));

        let back_s0 = pool
            .rewind_all_to(pool.root_snapshot())
            .expect("multi-hop rewind to S0");
        // Verify golden root Page 0 sentinel restored & all scratch pages 0 across all 4 cells.
        for cell_id in 0..POOL_WAYS {
            let p0 = pool
                .read_cell_cow_bytes(cell_id, 0, 72)
                .expect("post-S0 page 0");
            assert!(p0[..64].iter().all(|&b| b == 0));
            assert_eq!(read_u64_le_slice(&p0[64..72]), golden_sentinel);
            for p in [1usize, 2, 3, 16, 20, 24, 28] {
                let bytes = pool
                    .read_cell_cow_bytes(cell_id, p * PAGE_SIZE, 16)
                    .expect("zero check");
                assert!(bytes.iter().all(|&b| b == 0));
            }
        }
        eprintln!(
            "[cow-pool promotion] fork_S1={:.1}us rewind_S2_to_S0={:.1}us",
            fork2.wall_elapsed_ns as f64 / 1_000.0,
            back_s0.wall_elapsed_ns as f64 / 1_000.0,
        );
    }

    #[test]
    fn live_kvm_4way_readonly_weights_hardware_write_protection_and_recovery() {
        let weight_magic: u64 = 0x0123_4567_89AB_CDEF;
        let mut weights = vec![0x33u8; PAGE_SIZE];
        weights[..8].copy_from_slice(&weight_magic.to_le_bytes());
        let original_weights = weights.clone();

        let mut pool = match CowForkPool::with_hive_payload(32, &weights) {
            Ok(p) => p,
            Err(PoolError::KvmUnavailable(err)) => {
                eprintln!("[cow-pool] skipping RO protection test (/dev/kvm unavailable: {err})");
                return;
            }
            Err(err) => panic!("pool creation failed: {err}"),
        };

        // Cell 1 tries to overwrite shared KVM_MEM_READONLY weights; cells 0, 2, 3 run normally.
        let poison = 0xDEAD_BEEF_CAFE_BABEu64;
        let patches = [
            BranchPatch::hive(0, 2),
            BranchPatch::ro_violation(poison, HIVE_WEIGHTS_DATA_IPA),
            BranchPatch::hive(2, 2),
            BranchPatch::hive(3, 2),
        ];
        let round1 = pool
            .fork_and_run_4way(pool.root_snapshot(), patches)
            .expect("run with rogue RO write");
        let run1 = &round1.run;

        assert_eq!(
            run1.cells[1].exit,
            CellExit::ReadOnlyWriteFault {
                gpa: HIVE_WEIGHTS_DATA_IPA,
                value: poison,
                len: 8,
            }
        );
        // Shared weights slab must remain 100% intact.
        assert_eq!(
            &pool.weights_slab().as_mapped_bytes()[PAGE_SIZE..(2 * PAGE_SIZE)],
            original_weights.as_slice()
        );
        for i in [0usize, 2, 3] {
            let expected = expected_hive_tag(weight_magic, i as u64);
            match run1.cells[i].exit {
                CellExit::Hypercall { x2, .. } => assert_eq!(x2, expected),
                CellExit::Mmio { value, .. } => assert_eq!(value, expected),
                CellExit::ReadOnlyWriteFault { .. } => panic!("unexpected RO fault on cell {i}"),
            }
        }

        // Rewind all 4 cells (Cell 1 must recover cleanly from pending KVM_EXIT_MMIO without +4 PC skew!).
        let recovery_patches: [BranchPatch; POOL_WAYS] =
            core::array::from_fn(|i| BranchPatch::hive(100 + i as u64, 1));
        let recovery = pool
            .fork_and_run_4way(pool.root_snapshot(), recovery_patches)
            .expect("post-fault recovery run");
        let (fork_rec, run2) = (&recovery.fork, &recovery.run);
        assert!(
            fork_rec.cells[1].vcpu_reset_performed,
            "Cell 1 must drain pending KVM_EXIT_MMIO state after ReadOnlyWriteFault exit"
        );
        for (i, c) in run2.cells.iter().enumerate() {
            let expected = expected_hive_tag(weight_magic, 100 + i as u64);
            match c.exit {
                CellExit::Hypercall { x2, x3, .. } => {
                    assert_eq!(x2, expected);
                    assert_eq!(x3, 1);
                }
                CellExit::Mmio { value, .. } => assert_eq!(value, expected),
                CellExit::ReadOnlyWriteFault { .. } => panic!("cell {i} faulted after recovery"),
            }
            assert_eq!(c.dirty_pages, [0]);
        }
    }

    #[test]
    fn live_kvm_4way_mmio_exit_mode_and_host_ram_patch_integration() {
        let weight_magic: u64 = 0x8877_6655_4433_2211;
        let mut weights = vec![0x11u8; PAGE_SIZE];
        weights[..8].copy_from_slice(&weight_magic.to_le_bytes());

        let mut cfg = CowForkPoolConfig::for_hive(64, &weights).expect("cfg");
        cfg.exit_mode = ExitMode::Mmio;
        let mut pool = match CowForkPool::new(cfg) {
            Ok(p) => p,
            Err(PoolError::KvmUnavailable(err)) => {
                eprintln!("[cow-pool] skipping MMIO mode test (/dev/kvm unavailable: {err})");
                return;
            }
            Err(err) => panic!("CowForkPool(Mmio) failed: {err}"),
        };

        // Run 3 consecutive MMIO-exit cycles + host RAM patch on Page 40!
        for cycle in 0..3u64 {
            let patches: [BranchPatch; POOL_WAYS] = core::array::from_fn(|i| {
                let canary = (0xBEEF_0000u64 | (cycle << 8) | i as u64).to_le_bytes().to_vec();
                BranchPatch::hive(cycle * 10 + i as u64, 3).with_ram_write(40 * PAGE_SIZE, canary)
            });
            let cycle_rep = pool
                .fork_and_run_4way(pool.root_snapshot(), patches)
                .expect("MMIO cycle");
            let (fork_rep, run_rep) = (&cycle_rep.fork, &cycle_rep.run);
            if cycle > 0 {
                assert!(fork_rep.cells.iter().all(|c| c.vcpu_reset_performed));
            }
            for (i, c) in run_rep.cells.iter().enumerate() {
                let expected = expected_hive_tag(weight_magic, cycle * 10 + i as u64);
                assert_eq!(
                    c.exit,
                    CellExit::Mmio {
                        phys_addr: EL1_EXIT_MMIO_IPA,
                        value: expected,
                        len: 8,
                        is_write: true,
                    }
                );
                // Hardware dirty pages [0, 1, 2] merged with host-patched page [40]!
                assert_eq!(c.dirty_pages, [0, 1, 2, 40]);
            }
        }

        // Final rewind must scrub both guest-dirtied [0, 1, 2] and host-patched [40].
        let rew = pool.rewind_all_to(pool.root_snapshot()).expect("final rewind");
        assert_eq!(rew.total_dirty_pages_restored, 4 * 4);
        for i in 0..POOL_WAYS {
            assert!(
                pool.read_cell_cow_bytes(i, 40 * PAGE_SIZE, 16)
                    .expect("p40 zeroed")
                    .iter()
                    .all(|&b| b == 0)
            );
        }
    }

    #[test]
    fn live_kvm_4way_sub_4ms_fork_and_rewind_benchmark_64_dirty_pages() {
        // Full 128 MiB CoW slot (8,192 × 16 KiB pages = exact 1 KiB bitmap) per cell × 4 cells,
        // sharing a 1 MiB KVM_MEM_READONLY weight slab (0 B duplicated RAM)!
        let weight_magic: u64 = 0x414D_5857_4632_3030;
        let mut weights = vec![0x7Au8; 64 * PAGE_SIZE];
        weights[..8].copy_from_slice(&weight_magic.to_le_bytes());

        let mut cfg = CowForkPoolConfig::for_hive(MAX_COW_PAGES, &weights).expect("128 MiB cfg");
        // Seed 32 golden baseline pages per cell so rewind exercises BOTH base memcpy AND MADV_DONTNEED!
        for p in 0..32usize {
            cfg.initial_cow_writes
                .push((p * PAGE_SIZE, (0xAA00_0000u64 + p as u64).to_le_bytes().to_vec()));
        }

        let mut pool = match CowForkPool::new(cfg) {
            Ok(p) => p,
            Err(PoolError::KvmUnavailable(err)) => {
                eprintln!("[cow-pool bench] skipping live benchmark (/dev/kvm unavailable: {err})");
                return;
            }
            Err(err) => panic!("128 MiB CowForkPool::new failed: {err}"),
        };

        let audit = pool.audit().expect("audit");
        assert!(audit.shared_readonly_zero_copy);
        assert_eq!(audit.readonly_duplicated_bytes, 0);

        // Warmup + 8 timed cycles: each of 4 real KVM VMs dirties 64 × 16 KiB = 1 MiB
        // (32 golden baseline pages + 32 zero-baseline scratch pages = 256 pages / 4 MiB total)!
        const DIRTY_PER_CELL: usize = 64;
        let mut rewind_samples_ns = Vec::with_capacity(8);
        let mut run_samples_ns = Vec::with_capacity(8);

        for iter in 0..9usize {
            let patches: [BranchPatch; POOL_WAYS] = core::array::from_fn(|i| {
                BranchPatch::hive((iter * 4 + i) as u64, DIRTY_PER_CELL)
            });
            let fused = pool
                .fork_and_run_4way(pool.root_snapshot(), patches)
                .expect("bench fork_and_run_4way");
            let run_rep = &fused.run;
            for (i, c) in run_rep.cells.iter().enumerate() {
                assert_eq!(c.dirty_pages.len(), DIRTY_PER_CELL);
                let expected = expected_hive_tag(weight_magic, (iter * 4 + i) as u64);
                match c.exit {
                    CellExit::Hypercall { x2, x3, .. } => {
                        assert_eq!(x2, expected);
                        assert_eq!(x3, DIRTY_PER_CELL as u64);
                    }
                    CellExit::Mmio { value, .. } => assert_eq!(value, expected),
                    CellExit::ReadOnlyWriteFault { .. } => panic!("unexpected RO fault"),
                }
            }

            let rew_rep = pool
                .rewind_all_to(pool.root_snapshot())
                .expect("bench rewind_all_to");
            assert_eq!(rew_rep.total_dirty_pages_restored, POOL_WAYS * DIRTY_PER_CELL);
            for c in &rew_rep.cells {
                assert_eq!(c.memory_stats.restored_from_base, 32);
                assert_eq!(c.memory_stats.zero_scrubbed_pages, 32);
                assert_eq!(c.kvm_cleared_pages, DIRTY_PER_CELL);
            }

            if iter > 0 {
                run_samples_ns.push(run_rep.wall_elapsed_ns);
                rewind_samples_ns.push(rew_rep.wall_elapsed_ns);
            }
        }

        // Verify post-rewind golden baseline & zero-scrubbed scratch integrity across all 4 cells.
        for cell_id in 0..POOL_WAYS {
            let g0 = pool.read_cell_cow_bytes(cell_id, 0, 8).expect("g0");
            assert_eq!(read_u64_le_slice(&g0), 0xAA00_0000);
            let s32 = pool
                .read_cell_cow_bytes(cell_id, 32 * PAGE_SIZE, 16)
                .expect("s32");
            assert!(s32.iter().all(|&b| b == 0));
        }

        rewind_samples_ns.sort_unstable();
        run_samples_ns.sort_unstable();
        let rew_min_us = rewind_samples_ns[0] as f64 / 1_000.0;
        let rew_p50_ns = rewind_samples_ns[rewind_samples_ns.len() / 2];
        let rew_p50_us = rew_p50_ns as f64 / 1_000.0;
        let rew_max_us = *rewind_samples_ns.last().expect("max") as f64 / 1_000.0;
        let run_p50_us = run_samples_ns[run_samples_ns.len() / 2] as f64 / 1_000.0;

        eprintln!(
            "[cow-pool live bench] 4x 128 MiB KVM VMs, 64 dirty pages/cell (4 MiB total), 0 B RO dup: run_p50={run_p50_us:.1}us rewind min={rew_min_us:.1}us p50={rew_p50_us:.1}us ({:.3}ms) max={rew_max_us:.1}us [budget <4.000ms]",
            rew_p50_us / 1_000.0,
        );

        assert!(
            rew_p50_ns < 4_000_000,
            "4-way live KVM rewind of 256 dirty pages (4 MiB) exceeded 4 ms budget: p50={rew_p50_us:.1} us (max={rew_max_us:.1} us)"
        );
    }

    #[test]
    fn pool_error_display_and_snapshot_vcpu_helpers() {
        let def = VcpuSnapshot::default();
        assert_eq!(def.pc, HIVE_CODE_IPA);
        assert_eq!(def.sp_el1, HIVE_DEFAULT_STACK_TOP_IPA);
        assert_eq!(def.pstate, PSTATE_EL1H_DAIF);

        let custom = BranchPatch::empty()
            .with_pc(0x4000_0000)
            .with_reg(4, 0x9999)
            .with_ram_write(16, vec![1, 2, 3, 4]);
        let applied = def.apply_patch(&custom).expect("apply custom");
        assert_eq!(applied.pc, 0x4000_0000);
        assert_eq!(applied.x[4], 0x9999);
        assert_eq!(custom.ram_writes.len(), 1);

        // Verify key error Display messages remain non-empty and descriptive.
        let errs = [
            PoolError::InvalidRamPages { pages: 1 },
            PoolError::InvalidCellId { cell_id: 9 },
            PoolError::InvalidRegisterIndex { reg: 31 },
            PoolError::ReadOnlyMemUnsupported,
            PoolError::WorkerDisconnected { cell_id: 2 },
        ];
        for err in &errs {
            assert!(!err.to_string().is_empty());
        }
    }

    #[test]
    fn live_kvm_4way_extra_readonly_slab_metadata_lca_and_bounds_errors() {
        let primary_magic: u64 = 0x1111_2222_3333_4444;
        let mut weights = vec![0x22u8; PAGE_SIZE];
        weights[..8].copy_from_slice(&primary_magic.to_le_bytes());

        // Attach a second shared KVM_MEM_READONLY slab (Slot 2) at 0x9000_0000 (e.g. LoRA adapter).
        let adapter_ipa: u64 = 0x9000_0000;
        let adapter_magic: u64 = 0xAABB_CCDD_EEFF_0010;
        let mut adapter_bytes = vec![0x77u8; PAGE_SIZE];
        adapter_bytes[..8].copy_from_slice(&adapter_magic.to_le_bytes());
        let adapter_slab = Arc::new(ReadOnlyWeightSlab::from_bytes(&adapter_bytes).expect("adapter"));

        let mut cfg = CowForkPoolConfig::for_hive(32, &weights).expect("cfg");
        cfg.affinity = PoolAffinity::AvalanchePCores;
        cfg.extra_readonly_slabs
            .push((2, adapter_ipa, Arc::clone(&adapter_slab)));

        let mut pool = match CowForkPool::new(cfg) {
            Ok(p) => p,
            Err(PoolError::KvmUnavailable(err)) => {
                eprintln!("[cow-pool] skipping extra RO slab test (/dev/kvm unavailable: {err})");
                return;
            }
            Err(err) => panic!("CowForkPool::new(extra RO) failed: {err}"),
        };

        // Audit must verify ALL RO slots (Slot 1 + Slot 2) are shared 0-copy across all 4 cells.
        let audit = pool.audit().expect("audit");
        assert!(audit.shared_readonly_zero_copy);
        assert_eq!(audit.readonly_duplicated_bytes, 0);
        for c in &audit.cells {
            assert_eq!(c.readonly_slot_count, 2);
            assert_eq!(c.readonly_bytes, 3 * PAGE_SIZE);
        }

        // Cell 0 reads from Slot 2 (adapter_ipa), Cell 3 attempts illegal write to Slot 2!
        let patches = [
            BranchPatch::hive(0, 1).with_reg(3, adapter_ipa),
            BranchPatch::hive(1, 1),
            BranchPatch::hive(2, 1),
            BranchPatch::ro_violation(0xBAD0_BAD0, adapter_ipa),
        ];
        let rep = pool
            .fork_and_run_4way(pool.root_snapshot(), patches)
            .expect("run with extra RO slot");
        assert!(rep.fused_wall_elapsed_ns >= rep.fork.wall_elapsed_ns);

        // Cell 0 computed its tag using the Slot 2 adapter weight word!
        let expected_c0 = expected_hive_tag(adapter_magic, 0);
        match rep.run.cells[0].exit {
            CellExit::Hypercall { x2, .. } => assert_eq!(x2, expected_c0),
            CellExit::Mmio { value, .. } => assert_eq!(value, expected_c0),
            CellExit::ReadOnlyWriteFault { .. } => panic!("cell 0 should read adapter cleanly"),
        }
        // Cell 3 was hardware-trapped on its illegal write to Slot 2!
        assert_eq!(
            rep.run.cells[3].exit,
            CellExit::ReadOnlyWriteFault {
                gpa: adapter_ipa,
                value: 0xBAD0_BAD0,
                len: 8,
            }
        );

        // Exercise snapshot_meta, snapshot_lca, write_cell_cow_bytes, cell_vcpu_snapshot & error bounds.
        let s1 = pool.promote_cell(0).expect("promote cell 0");
        let s2 = pool.promote_cell(1).expect("promote cell 1");
        assert_eq!(pool.snapshot_meta(s1).expect("meta s1").delta_pages, 1);
        assert_eq!(pool.snapshot_lca(s1, s2).expect("lca"), pool.root_snapshot());

        pool.write_cell_cow_bytes(2, 10 * PAGE_SIZE, &[0x42; 8])
            .expect("host write");
        assert!(pool.cell_dirty_bitmap(2).expect("bm").is_set(10));
        // After `cmp x13, x1` (1 == 1), NZCV has Z|C set while EL1h|DAIF mode bits remain exact.
        let live_vcpu0 = pool.cell_vcpu_snapshot(0).expect("vcpu 0");
        assert_eq!(live_vcpu0.pstate & 0x3ff, PSTATE_EL1H_DAIF);
        let _ = pool.rewind_all_to(pool.root_snapshot()).expect("rewind root");
        assert_eq!(
            pool.cell_vcpu_snapshot(0).expect("rewound vcpu 0").pstate,
            PSTATE_EL1H_DAIF
        );

        assert!(matches!(
            pool.read_cell_cow_bytes(POOL_WAYS, 0, 8),
            Err(PoolError::InvalidCellId { cell_id: POOL_WAYS })
        ));
        assert!(matches!(
            pool.snapshot_vcpu(SnapshotId(999)),
            Err(PoolError::Snapshot(SnapshotError::InvalidSnapshot(SnapshotId(999))))
        ));
    }

    #[test]
    fn worker_lane_concurrent_callers_serialize_without_cross_delivery_or_deadlock() {
        let lanes: [Arc<WorkerLane>; POOL_WAYS] =
            core::array::from_fn(|_| Arc::new(WorkerLane::new()));
        let mut workers = Vec::with_capacity(POOL_WAYS);

        for (cell_id, lane_ref) in lanes.iter().enumerate() {
            let lane = Arc::clone(lane_ref);
            workers.push(thread::spawn(move || {
                let _exit_guard = WorkerExitGuard { lane: &lane };
                loop {
                    let job = {
                        let mut guard = lane.state.lock().unwrap_or_else(|e| e.into_inner());
                        while guard.job.is_none() && !guard.shutdown {
                            guard = lane
                                .wake_worker
                                .wait(guard)
                                .unwrap_or_else(|e| e.into_inner());
                        }
                        if guard.shutdown {
                            return;
                        }
                        guard.job.take()
                    };
                    let Some(job) = job else {
                        continue;
                    };
                    let reply = match job {
                        WorkerJob::ReadCowBytes { offset, len } => Ok(WorkerReply::Bytes(vec![
                            cell_id as u8,
                            (offset & 0xff) as u8,
                            ((offset >> 8) & 0xff) as u8,
                            (len & 0xff) as u8,
                        ])),
                        WorkerJob::Audit => Ok(WorkerReply::Bytes(vec![0xAA, cell_id as u8])),
                        _ => Err(PoolError::InvalidCellId { cell_id }),
                    };
                    let mut guard = lane.state.lock().unwrap_or_else(|e| e.into_inner());
                    guard.reply = Some(reply);
                    lane.wake_coord.notify_one();
                }
            }));
        }

        // Mix single-lane concurrent callers and 4-lane ascending-lock-order callers simultaneously.
        thread::scope(|s| {
            for tid in 0..8usize {
                let lanes_ref = &lanes;
                s.spawn(move || {
                    for iter in 0..100usize {
                        if tid < 4 {
                            // Single-lane caller colliding with peers on the same cell_id.
                            let cell_id = (tid + iter) % POOL_WAYS;
                            let offset = (tid << 8) | iter;
                            let len = tid + 1;
                            let mut g = lanes_ref[cell_id].acquire_caller();
                            g.submit(WorkerJob::ReadCowBytes { offset, len });
                            match g.wait_reply(cell_id).expect("single-lane reply") {
                                WorkerReply::Bytes(b) => assert_eq!(
                                    b,
                                    vec![
                                        cell_id as u8,
                                        (offset & 0xff) as u8,
                                        ((offset >> 8) & 0xff) as u8,
                                        (len & 0xff) as u8,
                                    ]
                                ),
                                _ => panic!("unexpected reply variant"),
                            }
                        } else {
                            // Multi-lane caller acquiring lanes 0..POOL_WAYS in ascending order.
                            let mut guards: [LaneCallerGuard<'_>; POOL_WAYS] =
                                core::array::from_fn(|c| lanes_ref[c].acquire_caller());
                            for g in &mut guards {
                                g.submit(WorkerJob::Audit);
                            }
                            for (c, g) in guards.iter_mut().enumerate() {
                                match g.wait_reply(c).expect("multi-lane reply") {
                                    WorkerReply::Bytes(b) => assert_eq!(b, vec![0xAA, c as u8]),
                                    _ => panic!("unexpected multi-lane reply variant"),
                                }
                            }
                        }
                    }
                });
            }
        });

        for lane in &lanes {
            lane.signal_shutdown();
        }
        for h in workers {
            h.join().expect("mock worker");
        }
    }

    #[test]
    fn worker_exit_guard_wakes_blocked_caller_on_worker_panic() {
        let lane = Arc::new(WorkerLane::new());
        let lane_w = Arc::clone(&lane);

        let worker = thread::spawn(move || {
            let _exit_guard = WorkerExitGuard { lane: &lane_w };
            let job = {
                let mut guard = lane_w.state.lock().unwrap_or_else(|e| e.into_inner());
                while guard.job.is_none() && !guard.shutdown {
                    guard = lane_w
                        .wake_worker
                        .wait(guard)
                        .unwrap_or_else(|e| e.into_inner());
                }
                guard.job.take()
            };
            assert!(job.is_some());
            // Give caller time to block in `wait_reply`, then panic without writing a reply.
            thread::sleep(std::time::Duration::from_millis(15));
            panic!("simulated worker panic");
        });

        {
            let mut g = lane.acquire_caller();
            g.submit(WorkerJob::Audit);
            let err = g
                .wait_reply(2)
                .err()
                .expect("worker panic must wake caller with WorkerDisconnected");
            assert!(matches!(err, PoolError::WorkerDisconnected { cell_id: 2 }));
        }
        assert!(worker.join().is_err(), "worker thread must have panicked");

        // Subsequent calls on the dead lane must also fail immediately without hanging.
        let mut g2 = lane.acquire_caller();
        g2.submit(WorkerJob::Audit);
        let err2 = g2
            .wait_reply(2)
            .err()
            .expect("dead lane must immediately return WorkerDisconnected");
        assert!(matches!(err2, PoolError::WorkerDisconnected { cell_id: 2 }));
    }

    #[test]
    fn live_kvm_4way_concurrent_shared_ref_readers_and_audit() {
        let weight_magic: u64 = 0x51A7_1234_ABCD_EF00;
        let mut weights = vec![0x44u8; PAGE_SIZE];
        weights[..8].copy_from_slice(&weight_magic.to_le_bytes());

        let mut pool = match CowForkPool::with_hive_payload(32, &weights) {
            Ok(p) => p,
            Err(PoolError::KvmUnavailable(err)) => {
                eprintln!("[cow-pool] skipping concurrent &self KVM test (/dev/kvm unavailable: {err})");
                return;
            }
            Err(err) => panic!("CowForkPool::with_hive_payload failed: {err}"),
        };

        let dirty_counts = [1usize, 2, 3, 4];
        let patches: [BranchPatch; POOL_WAYS] =
            core::array::from_fn(|i| BranchPatch::hive(i as u64, dirty_counts[i]));
        let _ = pool
            .fork_and_run_4way(pool.root_snapshot(), patches)
            .expect("seed divergent cells");

        // Share `&CowForkPool` across 6 concurrent threads invoking `&self` methods simultaneously.
        let pool_ref: &CowForkPool = &pool;
        thread::scope(|s| {
            for tid in 0..6usize {
                s.spawn(move || {
                    for iter in 0..20usize {
                        if tid < 4 {
                            let cell_id = (tid + iter) % POOL_WAYS;
                            let expected_tag = expected_hive_tag(weight_magic, cell_id as u64);
                            let bytes = pool_ref
                                .read_cell_cow_bytes(cell_id, 0, 8)
                                .expect("concurrent read_cell_cow_bytes");
                            assert_eq!(read_u64_le_slice(&bytes), expected_tag);
                            let bm = pool_ref
                                .cell_dirty_bitmap(cell_id)
                                .expect("concurrent cell_dirty_bitmap");
                            assert_eq!(bm.count_dirty(), dirty_counts[cell_id]);
                            let vcpu = pool_ref
                                .cell_vcpu_snapshot(cell_id)
                                .expect("concurrent cell_vcpu_snapshot");
                            assert_eq!(vcpu.pstate & 0x3ff, PSTATE_EL1H_DAIF);
                        } else {
                            let audit = pool_ref.audit().expect("concurrent audit");
                            assert!(audit.shared_readonly_zero_copy);
                            assert!(audit.distinct_cow_arenas);
                            assert_eq!(audit.readonly_duplicated_bytes, 0);
                        }
                    }
                });
            }
        });
    }
}
