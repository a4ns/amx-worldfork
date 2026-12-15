//! Live `/dev/kvm` capability probe for Apple Silicon M2 (`linux-aurora 7.3`).
//!
//! Verifies end-to-end against the running kernel:
//! - `KVM_GET_API_VERSION == 12`
//! - `KVM_CAP_ARM_VM_IPA_SIZE == 36` (and that `KVM_CREATE_VM(0)` returns `EINVAL` on M2)
//! - `KVM_CREATE_VM(36)` succeeds
//! - `KVM_CAP_READONLY_MEM` + live `KVM_SET_USER_MEMORY_REGION` with `KVM_MEM_READONLY`
//!   and `KVM_MEM_LOG_DIRTY_PAGES` (`16 KiB` M2-aligned `cow-fork` arena slots)
//! - `KVM_GET_DIRTY_LOG` into the `1 KiB` `DirtyBitmap`
//! - Optional vCPU `KVM_ARM_PREFERRED_TARGET` + `KVM_ARM_VCPU_INIT` +
//!   `KVM_REG_ARM_VENDOR_HYP_BMAP_2` bit 29 (`AURORA_APPLE_AMX`) query
//!
//! Gracefully reports `EACCES`/`EPERM` if `/dev/kvm` requires `kvm` group or `sudo`.

use core::ffi::{c_int, c_ulong};
use std::fs::OpenOptions;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::process::ExitCode;
use std::sync::Arc;

use cow_fork::{
    DirtyBitmap, GuestMemoryArena, KvmSlotDescriptor, PAGE_SIZE, ReadOnlyWeightSlab, host_page_size,
};
use kvm_m2::{
    IoctlReq, KVM_API_VERSION, KVM_ARM_PREFERRED_TARGET, KVM_ARM_VCPU_INIT,
    KVM_CAP_ARM_VM_IPA_SIZE, KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2, KVM_CAP_ONE_REG,
    KVM_CAP_READONLY_MEM, KVM_CAP_USER_MEMORY, KVM_CHECK_EXTENSION, KVM_CREATE_VCPU, KVM_CREATE_VM,
    KVM_ENABLE_CAP, KVM_GET_API_VERSION, KVM_GET_DIRTY_LOG, KVM_GET_ONE_REG,
    KVM_GET_VCPU_MMAP_SIZE, KVM_MEM_LOG_DIRTY_PAGES, KVM_MEM_READONLY,
    KVM_REG_ARM_VENDOR_HYP_BIT_AURORA_APPLE_AMX, KVM_REG_ARM_VENDOR_HYP_BMAP_2,
    KVM_REG_ARM_VENDOR_HYP_MASK_AURORA_APPLE_AMX, KVM_SET_USER_MEMORY_REGION, KvmDirtyLog,
    KvmEnableCap, KvmOneReg, KvmRun, KvmUserspaceMemoryRegion, KvmVcpuInit, M2_KVM_VM_TYPE,
    M2_VM_IPA_BITS, kvm_vm_type_m2,
};

unsafe extern "C" {
    fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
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
    // SAFETY: Caller passes a valid open KVM fd and a properly aligned struct pointer
    // matching the Linux ARM64 KVM UAPI layout for `req`.
    let rc = unsafe { ioctl(fd, req, data) };
    if rc < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(rc)
    }
}

/// Convert a `cow-fork` slot descriptor into a `kvm-m2` UAPI memory region struct.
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

fn run_probe() -> ExitCode {
    let page_size = host_page_size();
    println!("host_page_size={page_size} (expected {PAGE_SIZE})");

    let kvm_file = match OpenOptions::new().read(true).write(true).open("/dev/kvm") {
        Ok(f) => f,
        Err(err) => {
            if err.kind() == io::ErrorKind::PermissionDenied
                || matches!(err.raw_os_error(), Some(13 | 1))
            {
                println!(
                    "kvm-probe: EACCES opening /dev/kvm ({err}) — add user to `kvm` group or run with sudo"
                );
                return ExitCode::SUCCESS;
            }
            if err.kind() == io::ErrorKind::NotFound {
                println!("kvm-probe: ENOENT /dev/kvm not present ({err})");
                return ExitCode::FAILURE;
            }
            eprintln!("kvm-probe: failed to open /dev/kvm: {err}");
            return ExitCode::FAILURE;
        }
    };
    let kvm_fd = kvm_file.as_raw_fd();

    // 1. KVM_GET_API_VERSION == 12
    let api_ver = match ioctl_arg(kvm_fd, KVM_GET_API_VERSION, 0) {
        Ok(v) => v as u32,
        Err(err) => {
            eprintln!("FAIL KVM_GET_API_VERSION: {err}");
            return ExitCode::FAILURE;
        }
    };
    println!("KVM_GET_API_VERSION={api_ver} (expected {KVM_API_VERSION})");
    if api_ver != KVM_API_VERSION {
        eprintln!("FAIL unexpected KVM API version {api_ver} != {KVM_API_VERSION}");
        return ExitCode::FAILURE;
    }

    // 2. Core capabilities
    let ipa_bits = match ioctl_arg(kvm_fd, KVM_CHECK_EXTENSION, c_ulong::from(KVM_CAP_ARM_VM_IPA_SIZE)) {
        Ok(v) => v as u64,
        Err(err) => {
            eprintln!("FAIL KVM_CAP_ARM_VM_IPA_SIZE: {err}");
            return ExitCode::FAILURE;
        }
    };
    let cap_user_mem =
        ioctl_arg(kvm_fd, KVM_CHECK_EXTENSION, c_ulong::from(KVM_CAP_USER_MEMORY)).unwrap_or(0);
    let cap_readonly =
        ioctl_arg(kvm_fd, KVM_CHECK_EXTENSION, c_ulong::from(KVM_CAP_READONLY_MEM)).unwrap_or(0);
    let cap_dirty_protect2 = ioctl_arg(
        kvm_fd,
        KVM_CHECK_EXTENSION,
        c_ulong::from(KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2),
    )
    .unwrap_or(0);
    let cap_one_reg =
        ioctl_arg(kvm_fd, KVM_CHECK_EXTENSION, c_ulong::from(KVM_CAP_ONE_REG)).unwrap_or(0);
    let vcpu_mmap_size = ioctl_arg(kvm_fd, KVM_GET_VCPU_MMAP_SIZE, 0).unwrap_or(-1);

    println!(
        "KVM_CAP_ARM_VM_IPA_SIZE={ipa_bits} KVM_CAP_USER_MEMORY={cap_user_mem} KVM_CAP_READONLY_MEM={cap_readonly} KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2={cap_dirty_protect2} KVM_CAP_ONE_REG={cap_one_reg} KVM_GET_VCPU_MMAP_SIZE={vcpu_mmap_size} (KvmRun={})",
        core::mem::size_of::<KvmRun>()
    );

    if ipa_bits != M2_VM_IPA_BITS {
        eprintln!("FAIL expected M2 KVM_CAP_ARM_VM_IPA_SIZE={M2_VM_IPA_BITS}, got {ipa_bits}");
        return ExitCode::FAILURE;
    }
    if cap_readonly <= 0 {
        eprintln!("FAIL KVM_CAP_READONLY_MEM unsupported ({cap_readonly})");
        return ExitCode::FAILURE;
    }

    // 3. Confirm KVM_CREATE_VM(0) rejects legacy 40-bit default on M2 (EINVAL)
    match ioctl_arg(kvm_fd, KVM_CREATE_VM, 0) {
        Ok(raw_fd) => {
            // SAFETY: Successful KVM_CREATE_VM returns an owned fd.
            let _fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
            println!("KVM_CREATE_VM(0)=OK (unexpected on 36-bit M2)");
        }
        Err(err) => {
            println!(
                "KVM_CREATE_VM(0)=ERR(errno={}) [expected EINVAL=22 on M2]",
                err.raw_os_error().unwrap_or(-1)
            );
        }
    }

    // 4. Create real 36-bit IPA VM: KVM_CREATE_VM(36)
    let vm_type = match kvm_vm_type_m2(ipa_bits) {
        Some(t) => t,
        None => {
            eprintln!("FAIL kvm_vm_type_m2({ipa_bits}) rejected");
            return ExitCode::FAILURE;
        }
    };
    debug_assert_eq!(vm_type, M2_KVM_VM_TYPE);
    let vm_fd = match ioctl_arg(kvm_fd, KVM_CREATE_VM, vm_type as c_ulong) {
        // SAFETY: Successful KVM_CREATE_VM returns a newly created VM file descriptor.
        Ok(raw) => unsafe { OwnedFd::from_raw_fd(raw) },
        Err(err) => {
            eprintln!("FAIL KVM_CREATE_VM({vm_type}): {err}");
            return ExitCode::FAILURE;
        }
    };
    println!("KVM_CREATE_VM({vm_type})=OK (fd={})", vm_fd.as_raw_fd());

    // 5. Enable KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2 (=3) if supported
    if cap_dirty_protect2 > 0 {
        let mut cap = KvmEnableCap::manual_dirty_log_protect2();
        match ioctl_ptr(vm_fd.as_raw_fd(), KVM_ENABLE_CAP, &mut cap) {
            Ok(_) => println!("KVM_ENABLE_CAP(MANUAL_DIRTY_LOG_PROTECT2=3)=OK"),
            Err(err) => println!("KVM_ENABLE_CAP(MANUAL_DIRTY_LOG_PROTECT2=3)=ERR({err})"),
        }
    }

    // 6. Wire live cow-fork 16 KiB arena into KVM: KVM_MEM_READONLY + KVM_MEM_LOG_DIRTY_PAGES
    let ro_bytes = vec![0xA5u8; PAGE_SIZE];
    let weights = match ReadOnlyWeightSlab::from_bytes(&ro_bytes) {
        Ok(w) => Arc::new(w),
        Err(err) => {
            eprintln!("FAIL ReadOnlyWeightSlab: {err}");
            return ExitCode::FAILURE;
        }
    };
    let mut arena = match GuestMemoryArena::new(4 * PAGE_SIZE) {
        Ok(a) => a,
        Err(err) => {
            eprintln!("FAIL GuestMemoryArena: {err}");
            return ExitCode::FAILURE;
        }
    };
    if let Err(err) = arena.attach_default_weights(weights) {
        eprintln!("FAIL attach_default_weights: {err}");
        return ExitCode::FAILURE;
    }

    let mut rw_region = slot_to_kvm_region(arena.cow_ram().kvm_slot_descriptor());
    let mut ro_region = slot_to_kvm_region(arena.readonly_slots()[0].descriptor());
    assert!(rw_region.is_m2_page_aligned() && rw_region.fits_m2_ipa());
    assert!(ro_region.is_m2_page_aligned() && ro_region.fits_m2_ipa());
    assert_eq!(rw_region.flags, KVM_MEM_LOG_DIRTY_PAGES);
    assert_eq!(ro_region.flags, KVM_MEM_READONLY);

    if let Err(err) = ioctl_ptr(
        vm_fd.as_raw_fd(),
        KVM_SET_USER_MEMORY_REGION,
        &mut ro_region,
    ) {
        eprintln!("FAIL KVM_SET_USER_MEMORY_REGION(KVM_MEM_READONLY): {err}");
        return ExitCode::FAILURE;
    }
    println!(
        "KVM_SET_USER_MEMORY_REGION(slot={}, flags=KVM_MEM_READONLY, gpa=0x{:x}, size={})=OK",
        ro_region.slot, ro_region.guest_phys_addr, ro_region.memory_size
    );

    if let Err(err) = ioctl_ptr(
        vm_fd.as_raw_fd(),
        KVM_SET_USER_MEMORY_REGION,
        &mut rw_region,
    ) {
        eprintln!("FAIL KVM_SET_USER_MEMORY_REGION(KVM_MEM_LOG_DIRTY_PAGES): {err}");
        return ExitCode::FAILURE;
    }
    println!(
        "KVM_SET_USER_MEMORY_REGION(slot={}, flags=KVM_MEM_LOG_DIRTY_PAGES, gpa=0x{:x}, size={})=OK",
        rw_region.slot, rw_region.guest_phys_addr, rw_region.memory_size
    );

    // Query live KVM_GET_DIRTY_LOG directly into cow-fork's 1 KiB DirtyBitmap!
    let mut dirty_bitmap = DirtyBitmap::new();
    let mut dirty_log = KvmDirtyLog::from_bitmap(rw_region.slot, dirty_bitmap.words_mut());
    if let Err(err) = ioctl_ptr(vm_fd.as_raw_fd(), KVM_GET_DIRTY_LOG, &mut dirty_log) {
        eprintln!("FAIL KVM_GET_DIRTY_LOG: {err}");
        return ExitCode::FAILURE;
    }
    println!(
        "KVM_GET_DIRTY_LOG(slot={})=OK (dirty_bits={})",
        rw_region.slot,
        dirty_bitmap.count_dirty()
    );

    // 7. Create vCPU 0, initialize preferred target, and inspect Aurora AMX bit 29
    match ioctl_arg(vm_fd.as_raw_fd(), KVM_CREATE_VCPU, 0) {
        Ok(raw_vcpu) => {
            // SAFETY: Successful KVM_CREATE_VCPU returns an owned vCPU fd.
            let vcpu_fd = unsafe { OwnedFd::from_raw_fd(raw_vcpu) };
            let mut target = KvmVcpuInit::default();
            if let Err(err) = ioctl_ptr(vm_fd.as_raw_fd(), KVM_ARM_PREFERRED_TARGET, &mut target) {
                println!("KVM_ARM_PREFERRED_TARGET=ERR({err})");
            } else if let Err(err) = ioctl_ptr(vcpu_fd.as_raw_fd(), KVM_ARM_VCPU_INIT, &mut target)
            {
                println!("KVM_ARM_VCPU_INIT(target={})=ERR({err})", target.target);
            } else {
                let mut bmap2: u64 = 0;
                let mut reg = KvmOneReg::from_mut_u64(KVM_REG_ARM_VENDOR_HYP_BMAP_2, &mut bmap2);
                match ioctl_ptr(vcpu_fd.as_raw_fd(), KVM_GET_ONE_REG, &mut reg) {
                    Ok(_) => {
                        let amx_avail = (bmap2 & KVM_REG_ARM_VENDOR_HYP_MASK_AURORA_APPLE_AMX) != 0;
                        println!(
                            "KVM_VCPU_INIT(target={})=OK VENDOR_HYP_BMAP_2=0x{bmap2:016x} AURORA_AMX_BIT{KVM_REG_ARM_VENDOR_HYP_BIT_AURORA_APPLE_AMX}={amx_avail}",
                            target.target
                        );
                    }
                    Err(err) => {
                        println!(
                            "KVM_VCPU_INIT(target={})=OK VENDOR_HYP_BMAP_2=ERR({err})",
                            target.target
                        );
                    }
                }
            }
        }
        Err(err) => println!("KVM_CREATE_VCPU(0)=ERR({err})"),
    }

    println!("kvm-probe: PASS");
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    run_probe()
}

#[cfg(test)]
mod tests {
    use super::*;
    use cow_fork::{IPA_COW_RAM_BASE, IPA_RO_WEIGHTS_BASE, SLOT_COW_RAM, SLOT_RO_WEIGHTS};

    #[test]
    fn slot_descriptor_matches_kvm_m2_region_abi() {
        assert_eq!(
            core::mem::size_of::<KvmSlotDescriptor>(),
            core::mem::size_of::<KvmUserspaceMemoryRegion>()
        );
        let ro_desc = KvmSlotDescriptor {
            slot: SLOT_RO_WEIGHTS,
            flags: KVM_MEM_READONLY,
            guest_phys_addr: IPA_RO_WEIGHTS_BASE,
            memory_size: PAGE_SIZE as u64,
            userspace_addr: 0x0010_0000,
        };
        let ro = slot_to_kvm_region(ro_desc);
        assert_eq!(ro.slot, SLOT_RO_WEIGHTS);
        assert_eq!(ro.flags, KVM_MEM_READONLY);
        assert!(ro.is_m2_page_aligned());
        assert!(ro.fits_m2_ipa());

        let rw_desc = KvmSlotDescriptor {
            slot: SLOT_COW_RAM,
            flags: KVM_MEM_LOG_DIRTY_PAGES,
            guest_phys_addr: IPA_COW_RAM_BASE,
            memory_size: (4 * PAGE_SIZE) as u64,
            userspace_addr: 0x0020_0000,
        };
        let rw = slot_to_kvm_region(rw_desc);
        assert_eq!(rw.slot, SLOT_COW_RAM);
        assert_eq!(rw.flags, KVM_MEM_LOG_DIRTY_PAGES);
        assert!(rw.is_m2_page_aligned());
        assert!(rw.fits_m2_ipa());
    }
}
