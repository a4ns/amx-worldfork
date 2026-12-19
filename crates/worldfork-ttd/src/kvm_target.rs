//! Live bare-metal Apple Silicon M2 (`/dev/kvm`, `linux-aurora 7.3`) EL1 TTD Backend.
//!
//! Wires `worldfork-ttd`'s [`TtdTarget`] trait directly to real ARM64 hardware execution:
//! - Mandatory 36-bit IPA VM (`KVM_CREATE_VM(36)`) with `16 KiB` Stage-2 CoW pages
//! - `KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2 (= 3)` + `KVM_GET_DIRTY_LOG` / `KVM_CLEAR_DIRTY_LOG`
//! - `KVM_ARM_VM_SMCCC_FILTER` forwarding cooperative `HVC #0` (`0xC300_0001`) yields
//! - Live `ID_AA64DFR0_EL1` probe (`DebugVer = 9`, `BRPs = 6`, `WRPs = 4` on Apple M2)
//! - Hardware debug via `KVM_SET_GUEST_DEBUG` (`KVM_GUESTDBG_ENABLE | KVM_GUESTDBG_SINGLESTEP |
//!   KVM_GUESTDBG_USE_SW_BP | KVM_GUESTDBG_USE_HW`) with real `DBGBCR`/`DBGWCR` comparators
//! - Untracked transient `BRK #0` patching for `Z0` software breakpoints so guest CoW RAM and
//!   `DirtyBitmap` stay 100% pure across checkpoints and rewinds.

use core::ffi::{c_int, c_ulong, c_void};
use core::mem::size_of;
use core::ptr::{self, NonNull};
use core::sync::atomic::{Ordering, fence};
use std::fs::OpenOptions;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};

use cow_fork::{DirtyBitmap, GuestMemoryArena, IPA_COW_RAM_BASE, KvmSlotDescriptor, PAGE_SHIFT, PAGE_SIZE};
use kvm_m2::{
    IoctlReq, KVM_API_VERSION, KVM_ARM_PREFERRED_TARGET, KVM_ARM_VCPU_INIT,
    KVM_CAP_ARM_VM_IPA_SIZE, KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2, KVM_CAP_SET_GUEST_DEBUG,
    KVM_CHECK_EXTENSION, KVM_CLEAR_DIRTY_LOG, KVM_CREATE_VCPU, KVM_CREATE_VM, KVM_ENABLE_CAP,
    KVM_EXIT_DEBUG, KVM_EXIT_HYPERCALL, KVM_EXIT_INTR, KVM_EXIT_MMIO, KVM_EXIT_SHUTDOWN,
    KVM_GET_API_VERSION, KVM_GET_DIRTY_LOG, KVM_GET_ONE_REG, KVM_GET_VCPU_MMAP_SIZE,
    KVM_REG_ARM_VENDOR_HYP_BMAP_2, KVM_REG_ARM_VENDOR_HYP_MASK_AURORA_APPLE_AMX,
    KVM_REG_IMP_APL_AMX_STATE_T, KVM_RUN, KVM_SET_DEVICE_ATTR, KVM_SET_GUEST_DEBUG,
    KVM_SET_ONE_REG, KVM_SET_USER_MEMORY_REGION, KvmClearDirtyLog, KvmDeviceAttr, KvmDirtyLog,
    KvmEnableCap, KvmGuestDebug, KvmOneReg, KvmRun, KvmUserspaceMemoryRegion, KvmVcpuInit,
    kvm_vm_type_m2,
};

use crate::engine::{RunMode, TargetStepOutcome, TargetStop, TtdError, TtdTarget};
use crate::hw_debug::{
    AARCH64_BRK0_BYTES, DebugRegPlan, DecodedDebugExit, HwDebugCaps, decode_kvm_debug_exit,
};
use crate::regs::{
    Arm64Regs, KVM_REG_ARM64_CORE_ELR_EL1, KVM_REG_ARM64_CORE_PC, KVM_REG_ARM64_CORE_PSTATE,
    KVM_REG_ARM64_CORE_SP_EL0, KVM_REG_ARM64_CORE_SP_EL1, KVM_REG_ARM64_CORE_SPSR_EL1,
    KVM_REG_ARM64_ID_AA64DFR0_EL1, kvm_reg_arm64_core_x,
};
use crate::rsp::GDB_SIG_SEGV;
use crate::sim_target::{TTD_COOP_HVC_FUNC_ID, encode_insns_le};

const PROT_READ: c_int = 0x1;
const PROT_WRITE: c_int = 0x2;
const MAP_SHARED: c_int = 0x01;

/// `PSTATE.SS` bit (`bit 21`) cleared when saving architectural `PSTATE` during single-step.
const PSR_SS_BIT: u64 = 1u64 << 21;

/// ARM64 VM-fd SMCCC filter group & attribute (`uapi/asm/kvm.h`).
const KVM_ARM_VM_SMCCC_CTRL: u32 = 0;
const KVM_ARM_VM_SMCCC_FILTER: u64 = 0;
const KVM_SMCCC_FILTER_FWD_TO_USER: u8 = 2;

#[repr(C)]
#[derive(Clone, Copy)]
struct KvmSmcccFilter {
    base: u32,
    nr_functions: u32,
    action: u8,
    pad: [u8; 15],
}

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
    // SAFETY: Caller passes a valid open KVM fd and scalar ioctl argument.
    let rc = unsafe { ioctl(fd, req, arg) };
    if rc < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(rc)
    }
}

fn ioctl_ptr<T>(fd: RawFd, req: IoctlReq, data: *mut T) -> io::Result<c_int> {
    // SAFETY: Caller passes a valid open KVM fd and a properly aligned UAPI struct pointer.
    let rc = unsafe { ioctl(fd, req, data) };
    if rc < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(rc)
    }
}

fn set_one_reg_u64(vcpu_fd: RawFd, id: u64, value: u64, name: &str) -> Result<(), TtdError> {
    let mut reg = KvmOneReg::from_ref_u64(id, &value);
    ioctl_ptr(vcpu_fd, KVM_SET_ONE_REG, &mut reg)
        .map(|_| ())
        .map_err(|e| TtdError::Backend(format!("KVM_SET_ONE_REG({name}): {e}")))
}

fn get_one_reg_u64(vcpu_fd: RawFd, id: u64, name: &str) -> Result<u64, TtdError> {
    let mut value = 0u64;
    let mut reg = KvmOneReg::from_mut_u64(id, &mut value);
    ioctl_ptr(vcpu_fd, KVM_GET_ONE_REG, &mut reg)
        .map(|_| value)
        .map_err(|e| TtdError::Backend(format!("KVM_GET_ONE_REG({name}): {e}")))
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

/// Errors opening or initializing live `/dev/kvm` for [`KvmEl1Target`].
#[derive(Debug)]
pub enum KvmTargetInitError {
    /// `/dev/kvm` is absent or inaccessible (e.g. CI container / non-kvm permissions).
    KvmUnavailable(io::Error),
    /// General initialization or ioctl failure.
    Setup(TtdError),
}

impl core::fmt::Display for KvmTargetInitError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::KvmUnavailable(e) => write!(f, "/dev/kvm unavailable: {e}"),
            Self::Setup(e) => write!(f, "KVM TTD setup failed: {e}"),
        }
    }
}

impl std::error::Error for KvmTargetInitError {}

impl From<TtdError> for KvmTargetInitError {
    fn from(err: TtdError) -> Self {
        Self::Setup(err)
    }
}

struct VcpuRunMap {
    ptr: NonNull<u8>,
    len: usize,
}

impl VcpuRunMap {
    fn new(vcpu_fd: RawFd, len: usize) -> Result<Self, TtdError> {
        let required = size_of::<KvmRun>();
        if len < required {
            return Err(TtdError::Backend(format!(
                "KVM_GET_VCPU_MMAP_SIZE {len} < sizeof(KvmRun) ({required})"
            )));
        }
        // SAFETY: `vcpu_fd` is a valid KVM vCPU fd and `len` came from KVM_GET_VCPU_MMAP_SIZE.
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
            return Err(TtdError::Backend(format!(
                "mmap(vcpu_fd) failed: {}",
                io::Error::last_os_error()
            )));
        }
        let ptr = NonNull::new(raw.cast::<u8>())
            .ok_or_else(|| TtdError::Backend("mmap(vcpu_fd) returned null".to_string()))?;
        Ok(Self { ptr, len })
    }

    fn read_snapshot(&self) -> KvmRun {
        // SAFETY: `self.ptr` is page-aligned and maps at least `size_of::<KvmRun>()` bytes.
        unsafe { ptr::read_volatile(self.ptr.as_ptr().cast::<KvmRun>()) }
    }

    fn set_immediate_exit(&self, value: u8) {
        // SAFETY: Offset `kvm_m2::kvm_run_offset::IMMEDIATE_EXIT` (`1`) lies within the mapped
        // `kvm_run` header (`self.len >= size_of::<KvmRun>()`).
        unsafe {
            ptr::write_volatile(
                self.ptr.as_ptr().add(kvm_m2::kvm_run_offset::IMMEDIATE_EXIT),
                value,
            );
        }
    }

    fn set_mmio_data(&self, data: [u8; 8]) {
        let offset =
            kvm_m2::kvm_run_offset::EXIT_UNION + core::mem::offset_of!(kvm_m2::KvmRunMmio, data);
        let word = u64::from_ne_bytes(data);
        // SAFETY: `self.ptr` is page-aligned with `self.len >= size_of::<KvmRun>()`, and
        // `kvm_run::mmio.data` resides at 8-byte aligned offset `32 + 8 = 40`.
        unsafe {
            ptr::write_volatile(self.ptr.as_ptr().add(offset).cast::<u64>(), word);
        }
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

/// Live bare-metal ARM64 EL1 `/dev/kvm` target implementing [`TtdTarget`].
pub struct KvmEl1Target {
    _kvm_fd: OwnedFd,
    vm_fd: OwnedFd,
    vcpu_fd: OwnedFd,
    run_map: VcpuRunMap,
    arena: GuestMemoryArena,
    slot_id: u32,
    manual_dirty_protect: bool,
    smccc_filter_active: bool,
    aurora_amx_enabled: bool,
    caps: HwDebugCaps,
    last_amx_state_t: u64,
    cntvct_shadow: u64,
    pending_mmio_complete: bool,
}

impl KvmEl1Target {
    /// Create a live 36-bit IPA `/dev/kvm` EL1 VM loaded with AArch64 `program` at Page 0
    /// (`0x4000_0000`) and ready for hardware-watchpoint time-travel debugging.
    pub fn from_program(ram_pages: usize, program: &[u32]) -> Result<Self, KvmTargetInitError> {
        let mut arena =
            GuestMemoryArena::new(ram_pages * PAGE_SIZE).map_err(|e| KvmTargetInitError::Setup(e.into()))?;
        let code = encode_insns_le(program);
        arena
            .cow_ram_mut()
            .write_bytes(0, &code)
            .map_err(|e| KvmTargetInitError::Setup(e.into()))?;
        let regs = Arm64Regs::new_el1h(IPA_COW_RAM_BASE, IPA_COW_RAM_BASE + 2 * PAGE_SIZE as u64);
        Self::new(arena, regs)
    }

    /// Create a live 36-bit IPA `/dev/kvm` EL1 VM wrapping an initialized [`GuestMemoryArena`]
    /// and initial [`Arm64Regs`].
    pub fn new(arena: GuestMemoryArena, initial_regs: Arm64Regs) -> Result<Self, KvmTargetInitError> {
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
                    KvmTargetInitError::KvmUnavailable(err)
                } else {
                    KvmTargetInitError::Setup(TtdError::Backend(format!("open(/dev/kvm): {err}")))
                }
            })?;
        let kvm_fd: OwnedFd = kvm_file.into();

        let api_ver = ioctl_arg(kvm_fd.as_raw_fd(), KVM_GET_API_VERSION, 0)
            .map_err(|e| TtdError::Backend(format!("KVM_GET_API_VERSION: {e}")))? as u32;
        if api_ver != KVM_API_VERSION {
            return Err(TtdError::Backend(format!(
                "unexpected KVM API version {api_ver} != {KVM_API_VERSION}"
            ))
            .into());
        }

        let ipa_bits = ioctl_arg(
            kvm_fd.as_raw_fd(),
            KVM_CHECK_EXTENSION,
            c_ulong::from(KVM_CAP_ARM_VM_IPA_SIZE),
        )
        .map_err(|e| TtdError::Backend(format!("KVM_CAP_ARM_VM_IPA_SIZE: {e}")))? as u64;
        let vm_type = kvm_vm_type_m2(ipa_bits)
            .ok_or_else(|| TtdError::Backend(format!("unsupported M2 IPA bits {ipa_bits}")))?;

        let cap_guest_debug = ioctl_arg(
            kvm_fd.as_raw_fd(),
            KVM_CHECK_EXTENSION,
            c_ulong::from(KVM_CAP_SET_GUEST_DEBUG),
        )
        .unwrap_or(0);
        if cap_guest_debug <= 0 {
            return Err(
                TtdError::Backend("KVM_CAP_SET_GUEST_DEBUG is not supported".to_string()).into(),
            );
        }

        let vcpu_mmap_size = ioctl_arg(kvm_fd.as_raw_fd(), KVM_GET_VCPU_MMAP_SIZE, 0)
            .map_err(|e| TtdError::Backend(format!("KVM_GET_VCPU_MMAP_SIZE: {e}")))? as usize;
        let cap_dirty_protect2 = ioctl_arg(
            kvm_fd.as_raw_fd(),
            KVM_CHECK_EXTENSION,
            c_ulong::from(KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2),
        )
        .unwrap_or(0);

        let raw_vm_fd = ioctl_arg(kvm_fd.as_raw_fd(), KVM_CREATE_VM, vm_type as c_ulong)
            .map_err(|e| TtdError::Backend(format!("KVM_CREATE_VM({vm_type}): {e}")))?;
        // SAFETY: Successful KVM_CREATE_VM returns an owned VM fd.
        let vm_fd = unsafe { OwnedFd::from_raw_fd(raw_vm_fd) };

        let mut manual_dirty_protect = false;
        if cap_dirty_protect2 > 0 {
            let mut cap = KvmEnableCap::manual_dirty_log_protect2();
            ioctl_ptr(vm_fd.as_raw_fd(), KVM_ENABLE_CAP, &mut cap)
                .map_err(|e| TtdError::Backend(format!("KVM_ENABLE_CAP(DIRTY_PROTECT2): {e}")))?;
            manual_dirty_protect = true;
        }

        let smccc_filter = KvmSmcccFilter {
            base: TTD_COOP_HVC_FUNC_ID,
            nr_functions: 1,
            action: KVM_SMCCC_FILTER_FWD_TO_USER,
            pad: [0; 15],
        };
        let mut smccc_attr = KvmDeviceAttr::new(
            KVM_ARM_VM_SMCCC_CTRL,
            KVM_ARM_VM_SMCCC_FILTER,
            ptr::from_ref(&smccc_filter).addr() as u64,
        );
        let smccc_filter_active =
            ioctl_ptr(vm_fd.as_raw_fd(), KVM_SET_DEVICE_ATTR, &mut smccc_attr).is_ok();

        // Register all memory slots (Slot 0 dirty-tracked CoW RAM + any Slot 1+ RO slabs).
        fence(Ordering::SeqCst);
        let slot_id = arena.cow_ram().slot_id();
        for desc in arena.kvm_slot_descriptors() {
            let mut region = slot_to_kvm_region(desc);
            ioctl_ptr(vm_fd.as_raw_fd(), KVM_SET_USER_MEMORY_REGION, &mut region)
                .map_err(|e| TtdError::Backend(format!("KVM_SET_USER_MEMORY_REGION: {e}")))?;
        }

        // Drain and clear initial dirty log so Stage-2 write-protects all pages cleanly.
        let mut init_dirty = DirtyBitmap::new();
        let mut init_log = KvmDirtyLog::from_bitmap(slot_id, init_dirty.words_mut());
        ioctl_ptr(vm_fd.as_raw_fd(), KVM_GET_DIRTY_LOG, &mut init_log)
            .map_err(|e| TtdError::Backend(format!("KVM_GET_DIRTY_LOG(init): {e}")))?;
        init_dirty.mask_to_pages(arena.cow_ram().page_count());
        if manual_dirty_protect && init_dirty.any() {
            let mut clear_log = KvmClearDirtyLog::from_bitmap(
                slot_id,
                0,
                arena.cow_ram().page_count() as u32,
                init_dirty.words_mut(),
            );
            ioctl_ptr(vm_fd.as_raw_fd(), KVM_CLEAR_DIRTY_LOG, &mut clear_log)
                .map_err(|e| TtdError::Backend(format!("KVM_CLEAR_DIRTY_LOG(init): {e}")))?;
        }

        // Create and initialize vCPU 0.
        let raw_vcpu_fd = ioctl_arg(vm_fd.as_raw_fd(), KVM_CREATE_VCPU, 0)
            .map_err(|e| TtdError::Backend(format!("KVM_CREATE_VCPU(0): {e}")))?;
        // SAFETY: Successful KVM_CREATE_VCPU returns an owned vCPU fd.
        let vcpu_fd = unsafe { OwnedFd::from_raw_fd(raw_vcpu_fd) };
        let run_map = VcpuRunMap::new(vcpu_fd.as_raw_fd(), vcpu_mmap_size)?;

        let mut target = KvmVcpuInit::default();
        ioctl_ptr(vm_fd.as_raw_fd(), KVM_ARM_PREFERRED_TARGET, &mut target)
            .map_err(|e| TtdError::Backend(format!("KVM_ARM_PREFERRED_TARGET: {e}")))?;
        ioctl_ptr(vcpu_fd.as_raw_fd(), KVM_ARM_VCPU_INIT, &mut target)
            .map_err(|e| TtdError::Backend(format!("KVM_ARM_VCPU_INIT: {e}")))?;

        // Probe live hardware BRP/WRP counts from ID_AA64DFR0_EL1.
        let caps = match get_one_reg_u64(
            vcpu_fd.as_raw_fd(),
            KVM_REG_ARM64_ID_AA64DFR0_EL1,
            "ID_AA64DFR0_EL1",
        ) {
            Ok(dfr0) => HwDebugCaps::from_id_aa64dfr0(dfr0),
            Err(_) => HwDebugCaps::apple_m2_default(),
        };

        // Enable Aurora Apple AMX bit 29 if available before first KVM_RUN.
        let mut bmap2 = get_one_reg_u64(
            vcpu_fd.as_raw_fd(),
            KVM_REG_ARM_VENDOR_HYP_BMAP_2,
            "VENDOR_HYP_BMAP_2",
        )
        .unwrap_or(0);
        if (bmap2 & KVM_REG_ARM_VENDOR_HYP_MASK_AURORA_APPLE_AMX) == 0 {
            let desired = bmap2 | KVM_REG_ARM_VENDOR_HYP_MASK_AURORA_APPLE_AMX;
            if set_one_reg_u64(
                vcpu_fd.as_raw_fd(),
                KVM_REG_ARM_VENDOR_HYP_BMAP_2,
                desired,
                "VENDOR_HYP_BMAP_2",
            )
            .is_ok()
            {
                bmap2 = get_one_reg_u64(
                    vcpu_fd.as_raw_fd(),
                    KVM_REG_ARM_VENDOR_HYP_BMAP_2,
                    "VENDOR_HYP_BMAP_2",
                )
                .unwrap_or(desired);
            }
        }
        let aurora_amx_enabled = (bmap2 & KVM_REG_ARM_VENDOR_HYP_MASK_AURORA_APPLE_AMX) != 0;

        let mut this = Self {
            _kvm_fd: kvm_fd,
            vm_fd,
            vcpu_fd,
            run_map,
            arena,
            slot_id,
            manual_dirty_protect,
            smccc_filter_active,
            aurora_amx_enabled,
            caps,
            last_amx_state_t: initial_regs.amx_state_t,
            cntvct_shadow: initial_regs.cntvct_el0,
            pending_mmio_complete: false,
        };
        this.write_regs(&initial_regs)?;
        Ok(this)
    }

    /// Whether `KVM_ARM_VM_SMCCC_FILTER` forwarding for cooperative `HVC #0` is active.
    #[inline]
    #[must_use]
    pub const fn smccc_filter_active(&self) -> bool {
        self.smccc_filter_active
    }

    /// Whether `linux-aurora 7.3` Apple AMX bit `29` passthrough is active.
    #[inline]
    #[must_use]
    pub const fn aurora_amx_enabled(&self) -> bool {
        self.aurora_amx_enabled
    }

    /// Drains kernel `vcpu->mmio_needed` via a zero-guest-entry `KVM_RUN` with
    /// `kvm_run.immediate_exit = 1` when the prior exit was `KVM_EXIT_MMIO`, preventing
    /// `kvm_handle_mmio_return()` from advancing a restored `PC` by `+4` or clobbering `Xrt`.
    fn drain_pending_mmio_completion(&mut self) -> Result<(), TtdError> {
        if !self.pending_mmio_complete {
            return Ok(());
        }
        let vcpu_fd = self.vcpu_fd.as_raw_fd();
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
            Err(err) => {
                return Err(TtdError::Backend(format!(
                    "KVM_RUN(drain_mmio_immediate_exit): {err}"
                )));
            }
        }
        self.pending_mmio_complete = false;
        Ok(())
    }

    /// Temporarily patch `BRK #0` (`0xD420_0000`) into CoW RAM via `page_mut_untracked` so
    /// software breakpoints never pollute `DirtyBitmap` or `SnapshotTree`, with full ARM64
    /// per-address D-cache clean + I-cache invalidation (`dc cvau` + `ic ivau`).
    fn patch_sw_breakpoints(&mut self, addrs: &[u64]) -> Result<Vec<(u64, [u8; 4])>, TtdError> {
        let mut saved = Vec::with_capacity(addrs.len());
        let base = self.arena.cow_ram().guest_phys_addr();
        let len = self.arena.cow_ram().len() as u64;
        for &addr in addrs {
            if (addr & 0x3) != 0 || addr < base || addr.saturating_add(4) > base.saturating_add(len)
            {
                continue;
            }
            let rel = (addr - base) as usize;
            let page_idx = rel >> PAGE_SHIFT;
            let off = rel & (PAGE_SIZE - 1);
            let page = self.arena.cow_ram_mut().page_mut_untracked(page_idx)?;
            let mut orig = [0u8; 4];
            orig.copy_from_slice(&page[off..off + 4]);
            page[off..off + 4].copy_from_slice(&AARCH64_BRK0_BYTES);
            let va = page[off..].as_ptr();
            sync_patched_insn_cache(va);
            saved.push((addr, orig));
        }
        Ok(saved)
    }

    /// Unconditionally restore original instruction bytes after `KVM_RUN` with full ARM64
    /// per-address I/D cache maintenance (`dc cvau` + `ic ivau`).
    fn restore_sw_breakpoints(&mut self, saved: &[(u64, [u8; 4])]) {
        if saved.is_empty() {
            return;
        }
        let base = self.arena.cow_ram().guest_phys_addr();
        for &(addr, orig) in saved.iter().rev() {
            if (addr & 0x3) == 0 && addr >= base {
                let rel = (addr - base) as usize;
                let page_idx = rel >> PAGE_SHIFT;
                let off = rel & (PAGE_SIZE - 1);
                if let Ok(page) = self.arena.cow_ram_mut().page_mut_untracked(page_idx) {
                    page[off..off + 4].copy_from_slice(&orig);
                    let va = page[off..].as_ptr();
                    sync_patched_insn_cache(va);
                }
            }
        }
    }

    fn clear_kvm_dirty_bitmap(&self, bitmap: &DirtyBitmap) -> Result<(), TtdError> {
        if !self.manual_dirty_protect || bitmap.is_empty() {
            return Ok(());
        }
        let mut mask = *bitmap;
        let page_count = self.arena.cow_ram().page_count();
        mask.mask_to_pages(page_count);
        if mask.is_empty() {
            return Ok(());
        }
        let mut clear_log = KvmClearDirtyLog::from_bitmap(
            self.slot_id,
            0,
            page_count as u32,
            mask.words_mut(),
        );
        ioctl_ptr(self.vm_fd.as_raw_fd(), KVM_CLEAR_DIRTY_LOG, &mut clear_log)
            .map(|_| ())
            .map_err(|e| TtdError::Backend(format!("KVM_CLEAR_DIRTY_LOG: {e}")))
    }
}

#[inline]
fn sync_instruction_visibility() {
    fence(Ordering::SeqCst);
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `dsb ish; isb` are unprivileged architectural serialization barriers on ARM64.
    unsafe {
        core::arch::asm!("dsb ish", "isb", options(nostack, preserves_flags));
    }
}

/// Perform per-address ARMv8-A I/D cache maintenance (`dc cvau` + `dsb ish` + `ic ivau` +
/// `dsb ish` + `isb`) for a single 4-byte aligned patched/restored AArch64 instruction word.
#[inline]
fn sync_patched_insn_cache(va: *const u8) {
    fence(Ordering::SeqCst);
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `va` points to a valid, mapped, 4-byte aligned instruction word inside guest CoW RAM
    // (which never straddles a cache line). Linux ARM64 sets `SCTLR_EL1.UCI=1`, permitting EL0
    // `dc cvau` and `ic ivau` cache maintenance instructions.
    unsafe {
        core::arch::asm!(
            "dc cvau, {addr}",
            "dsb ish",
            "ic ivau, {addr}",
            "dsb ish",
            "isb",
            addr = in(reg) va,
            options(nostack, preserves_flags),
        );
    }
    #[cfg(not(target_arch = "aarch64"))]
    let _ = va;
}

impl TtdTarget for KvmEl1Target {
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
        self.drain_pending_mmio_completion()?;
        let fd = self.vcpu_fd.as_raw_fd();
        let mut regs = Arm64Regs::default();
        for (i, slot) in regs.x.iter_mut().enumerate() {
            *slot = get_one_reg_u64(fd, kvm_reg_arm64_core_x(i as u64), "Xn")?;
        }
        regs.sp_el0 = get_one_reg_u64(fd, KVM_REG_ARM64_CORE_SP_EL0, "SP_EL0")?;
        regs.sp_el1 = get_one_reg_u64(fd, KVM_REG_ARM64_CORE_SP_EL1, "SP_EL1")?;
        regs.pc = get_one_reg_u64(fd, KVM_REG_ARM64_CORE_PC, "PC")?;
        regs.pstate = get_one_reg_u64(fd, KVM_REG_ARM64_CORE_PSTATE, "PSTATE")? & !PSR_SS_BIT;
        regs.elr_el1 = get_one_reg_u64(fd, KVM_REG_ARM64_CORE_ELR_EL1, "ELR_EL1")?;
        regs.spsr_el1 = get_one_reg_u64(fd, KVM_REG_ARM64_CORE_SPSR_EL1, "SPSR_EL1")?;
        regs.amx_state_t = get_one_reg_u64(fd, KVM_REG_IMP_APL_AMX_STATE_T, "AMX_STATE_T")
            .unwrap_or(self.last_amx_state_t);
        regs.cntvct_el0 = self.cntvct_shadow;
        Ok(regs)
    }

    fn write_regs(&mut self, regs: &Arm64Regs) -> Result<(), TtdError> {
        self.drain_pending_mmio_completion()?;
        let fd = self.vcpu_fd.as_raw_fd();
        for (i, &val) in regs.x.iter().enumerate() {
            set_one_reg_u64(fd, kvm_reg_arm64_core_x(i as u64), val, "Xn")?;
        }
        set_one_reg_u64(fd, KVM_REG_ARM64_CORE_SP_EL0, regs.sp_el0, "SP_EL0")?;
        set_one_reg_u64(fd, KVM_REG_ARM64_CORE_SP_EL1, regs.sp_el1, "SP_EL1")?;
        set_one_reg_u64(fd, KVM_REG_ARM64_CORE_PC, regs.pc, "PC")?;
        set_one_reg_u64(
            fd,
            KVM_REG_ARM64_CORE_PSTATE,
            regs.pstate & !PSR_SS_BIT,
            "PSTATE",
        )?;
        set_one_reg_u64(fd, KVM_REG_ARM64_CORE_ELR_EL1, regs.elr_el1, "ELR_EL1")?;
        set_one_reg_u64(fd, KVM_REG_ARM64_CORE_SPSR_EL1, regs.spsr_el1, "SPSR_EL1")?;
        self.last_amx_state_t = regs.amx_state_t;
        self.cntvct_shadow = regs.cntvct_el0;
        Ok(())
    }

    fn apply_kvm_debug(&mut self, dbg: &KvmGuestDebug) -> Result<(), TtdError> {
        let mut copy = *dbg;
        ioctl_ptr(self.vcpu_fd.as_raw_fd(), KVM_SET_GUEST_DEBUG, &mut copy)
            .map(|_| ())
            .map_err(|e| TtdError::Backend(format!("KVM_SET_GUEST_DEBUG: {e}")))
    }

    fn sync_dirty_log(&mut self) -> Result<DirtyBitmap, TtdError> {
        let mut hw_dirty = DirtyBitmap::new();
        let mut dirty_log = KvmDirtyLog::from_bitmap(self.slot_id, hw_dirty.words_mut());
        ioctl_ptr(self.vm_fd.as_raw_fd(), KVM_GET_DIRTY_LOG, &mut dirty_log)
            .map_err(|e| TtdError::Backend(format!("KVM_GET_DIRTY_LOG: {e}")))?;
        hw_dirty.mask_to_pages(self.arena.cow_ram().page_count());
        if hw_dirty.any() {
            self.arena.cow_ram_mut().ingest_kvm_dirty_bitmap(&hw_dirty);
            self.clear_kvm_dirty_bitmap(&hw_dirty)?;
        }
        Ok(*self.arena.cow_ram().dirty_bitmap())
    }

    fn sync_after_rewind(&mut self, restored_pages: &DirtyBitmap) -> Result<(), TtdError> {
        // Drain any pending KVM dirty bits and re-arm Stage-2 write protection on restored pages.
        let mut hw_dirty = DirtyBitmap::new();
        let mut dirty_log = KvmDirtyLog::from_bitmap(self.slot_id, hw_dirty.words_mut());
        ioctl_ptr(self.vm_fd.as_raw_fd(), KVM_GET_DIRTY_LOG, &mut dirty_log)
            .map_err(|e| TtdError::Backend(format!("KVM_GET_DIRTY_LOG(post-rewind): {e}")))?;
        hw_dirty.union_with(restored_pages);
        self.clear_kvm_dirty_bitmap(&hw_dirty)?;
        sync_instruction_visibility();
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
        if limit == 0 {
            return Ok(TargetStepOutcome {
                steps_retired: 0,
                stop: TargetStop::StepLimit,
            });
        }

        // Enable simultaneous KVM_GUESTDBG_SINGLESTEP + USE_HW + USE_SW_BP so ARMv8-A
        // synchronous hardware watchpoints/breakpoints take priority BEFORE instruction
        // retirement while every non-trapping instruction yields exact 1-step accounting.
        let mut kvm_dbg = debug_plan.to_kvm_guest_debug(true, self.caps)?;
        // Always trap guest-embedded BRK #imm16 instructions too.
        kvm_dbg.control |= kvm_m2::KVM_GUESTDBG_USE_SW_BP;
        self.apply_kvm_debug(&kvm_dbg)?;

        let saved_sw = self.patch_sw_breakpoints(&debug_plan.sw_breakpoints)?;
        let result = (|| -> Result<TargetStepOutcome, TtdError> {
            let vcpu_fd = self.vcpu_fd.as_raw_fd();
            let mut retired = 0u64;

            while retired < limit {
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
                    Err(err) => {
                        return Err(TtdError::Backend(format!("KVM_RUN failed: {err}")));
                    }
                }

                let run = self.run_map.read_snapshot();
                self.pending_mmio_complete = run.exit_reason == KVM_EXIT_MMIO;
                match run.exit_reason {
                    KVM_EXIT_INTR => continue,
                    KVM_EXIT_DEBUG => match decode_kvm_debug_exit(run.debug().arch) {
                        DecodedDebugExit::SingleStep => {
                            retired += 1;
                            self.cntvct_shadow = self.cntvct_shadow.wrapping_add(1);
                        }
                        DecodedDebugExit::HwBreakpoint => {
                            return Ok(TargetStepOutcome {
                                steps_retired: retired,
                                stop: TargetStop::HwBreak,
                            });
                        }
                        DecodedDebugExit::HwWatchpoint { far, is_write, .. } => {
                            return Ok(TargetStepOutcome {
                                steps_retired: retired,
                                stop: TargetStop::HwWatchpoint { far, is_write },
                            });
                        }
                        DecodedDebugExit::SwBreak { .. } => {
                            return Ok(TargetStepOutcome {
                                steps_retired: retired,
                                stop: TargetStop::SwBreak,
                            });
                        }
                        DecodedDebugExit::Unknown { .. } => {
                            return Ok(TargetStepOutcome {
                                steps_retired: retired,
                                stop: TargetStop::Fault(GDB_SIG_SEGV),
                            });
                        }
                    },
                    KVM_EXIT_HYPERCALL => {
                        let hc = run.hypercall();
                        // Guest reports quiescent AMX_STATE_T in X1 per amx-worldfork HVC ABI.
                        if let Ok(amx_t) = get_one_reg_u64(vcpu_fd, kvm_reg_arm64_core_x(1), "X1") {
                            self.last_amx_state_t = amx_t;
                        }
                        let _ = set_one_reg_u64(vcpu_fd, kvm_reg_arm64_core_x(0), 0, "X0");
                        retired += 1;
                        self.cntvct_shadow = self.cntvct_shadow.wrapping_add(1);
                        return Ok(TargetStepOutcome {
                            steps_retired: retired,
                            stop: TargetStop::CooperativeYield { func_id: hc.nr },
                        });
                    }
                    KVM_EXIT_MMIO => {
                        let mmio = run.mmio();
                        if mmio.is_write == 0 {
                            self.run_map.set_mmio_data([0u8; 8]);
                        }
                        retired += 1;
                        self.cntvct_shadow = self.cntvct_shadow.wrapping_add(1);
                        return Ok(TargetStepOutcome {
                            steps_retired: retired,
                            stop: TargetStop::CooperativeYield {
                                func_id: mmio.phys_addr,
                            },
                        });
                    }
                    KVM_EXIT_SHUTDOWN => {
                        return Ok(TargetStepOutcome {
                            steps_retired: retired,
                            stop: TargetStop::Exited(0),
                        });
                    }
                    _ => {
                        return Ok(TargetStepOutcome {
                            steps_retired: retired,
                            stop: TargetStop::Fault(GDB_SIG_SEGV),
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
        })();

        self.restore_sw_breakpoints(&saved_sw);
        // Reset KVM_SET_GUEST_DEBUG(0) so the next `run_steps` call always performs a clean
        // `0 -> 1` KVM_GUESTDBG_SINGLESTEP transition (preventing stale Active-pending PSTATE.SS
        // traps after `write_regs` rewinds or `KVM_EXIT_HYPERCALL` exits on ARM64 Linux KVM).
        let _ = self.apply_kvm_debug(&KvmGuestDebug::default());
        if self.pending_mmio_complete {
            let drain_res = self.drain_pending_mmio_completion();
            if result.is_ok() {
                drain_res?;
            }
        }
        result
    }
}
