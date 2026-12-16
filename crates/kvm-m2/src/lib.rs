//! Zero-dependency `#![no_std]` ARM64 Linux `7.3` (`linux-aurora`) KVM UAPI
//! definitions for Apple M2 (`J415` / `T8112`).
//!
//! # Live M2 Hardware & Stock `7.3` ABI Invariants
//!
//! 1. **Mandatory 36-bit IPA VM creation:** On Apple M2, `KVM_CAP_ARM_VM_IPA_SIZE`
//!    (`165`) reports `36`, and `KVM_CREATE_VM(0)` (legacy 40-bit default) fails
//!    with `EINVAL`. Always pass [`M2_VM_IPA_BITS`] (`36`) via
//!    [`kvm_vm_type_arm_ipa_size`].
//! 2. **16 KiB Stage-2 pages & 1 KiB dirty bitmap:** Stock `linux-aurora 7.3`
//!    runs `CONFIG_ARM64_16K_PAGES=y` without `userfaultfd`. A `128 MiB` mutable
//!    guest RAM slot (`8,192` pages of `16 KiB`) tracks dirty state in a `1 KiB`
//!    (`128 * u64`) bitmap via `KVM_MEM_LOG_DIRTY_PAGES` +
//!    `KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2` (`= 3`), while shared weights use
//!    `KVM_MEM_READONLY`.
//! 3. **Apple AMX passthrough (bit `29`):** In live `uapi/asm/kvm.h` (`7.3`),
//!    Aurora exposes guest AMX via [`KVM_REG_ARM_VENDOR_HYP_BIT_AURORA_APPLE_AMX`]
//!    (`29`, function 93) inside firmware feature bitmap register
//!    [`KVM_REG_ARM_VENDOR_HYP_BMAP_2`] (`KVM_REG_ARM_FW_FEAT_BMAP_REG(3)`), set
//!    via `KVM_SET_ONE_REG` after `KVM_ARM_VCPU_INIT` and before first `KVM_RUN`.
//! 4. **Quiescent AMX snapshot barrier:** Stock `7.3` has no `KVM_GET_ONE_REG`
//!    for the `5 KiB` (`80 * 64 B`) AMX X/Y/Z register file. Guests must execute
//!    `AMX_CLR` and verify `SYS_IMP_APL_AMX_STATE_T & 1 == 0`
//!    ([`is_amx_quiescent`]) before every cooperative `HVC` yield/snapshot.
//! 5. **vGICv3 CPU sysregs group macro:** The live kernel macro is
//!    [`KVM_DEV_ARM_VGIC_GRP_CPU_SYSREGS`] (`6`), never `CPU_SYS_REGS`.

#![no_std]
#![forbid(unsafe_code)]

use core::ffi::c_ulong;
use core::mem::size_of;

/// Linux `ioctl` request code type on 64-bit Linux (`unsigned long`).
pub type IoctlReq = c_ulong;

// ============================================================================
// Linux asm-generic/ioctl.h encoding (ARM64)
// ============================================================================

const IOC_NRBITS: u32 = 8;
const IOC_TYPEBITS: u32 = 8;
const IOC_SIZEBITS: u32 = 14;

const IOC_TYPESHIFT: u32 = IOC_NRBITS;
const IOC_SIZESHIFT: u32 = IOC_TYPESHIFT + IOC_TYPEBITS;
const IOC_DIRSHIFT: u32 = IOC_SIZESHIFT + IOC_SIZEBITS;
const IOC_SIZEMASK: usize = (1usize << IOC_SIZEBITS) - 1;

const IOC_NONE: u32 = 0;
const IOC_WRITE: u32 = 1;
const IOC_READ: u32 = 2;

/// Encode a Linux `asm-generic/ioctl.h` request number (`_IOC`).
#[must_use]
pub const fn ioc(dir: u32, ty: u8, nr: u8, size: usize) -> IoctlReq {
    assert!(size <= IOC_SIZEMASK, "ioctl argument exceeds 14-bit size");
    ((dir as IoctlReq) << IOC_DIRSHIFT)
        | ((size as IoctlReq) << IOC_SIZESHIFT)
        | ((ty as IoctlReq) << IOC_TYPESHIFT)
        | (nr as IoctlReq)
}

/// Encode `_IO(KVMIO, nr)`.
#[must_use]
pub const fn kvm_io(nr: u8) -> IoctlReq {
    ioc(IOC_NONE, KVMIO, nr, 0)
}

/// Encode `_IOR(KVMIO, nr, T)`.
#[must_use]
pub const fn kvm_ior<T>(nr: u8) -> IoctlReq {
    ioc(IOC_READ, KVMIO, nr, size_of::<T>())
}

/// Encode `_IOW(KVMIO, nr, T)`.
#[must_use]
pub const fn kvm_iow<T>(nr: u8) -> IoctlReq {
    ioc(IOC_WRITE, KVMIO, nr, size_of::<T>())
}

/// Encode `_IOWR(KVMIO, nr, T)`.
#[must_use]
pub const fn kvm_iowr<T>(nr: u8) -> IoctlReq {
    ioc(IOC_READ | IOC_WRITE, KVMIO, nr, size_of::<T>())
}

// ============================================================================
// Core KVM constants & Apple M2 hardware invariants
// ============================================================================

/// KVM ioctl magic byte (`0xAE`).
pub const KVMIO: u8 = 0xAE;

/// Stable KVM API version returned by `KVM_GET_API_VERSION`.
pub const KVM_API_VERSION: u32 = 12;

/// Apple M2 (`T8112`) physical/IPA width (`KVM_CAP_ARM_VM_IPA_SIZE = 36`).
/// Passing `0` to `KVM_CREATE_VM` returns `EINVAL` on M2.
pub const M2_VM_IPA_BITS: u64 = 36;

/// Maximum guest IPA byte limit on M2 (`64 GiB`, `1 << 36`).
pub const M2_VM_IPA_LIMIT: u64 = 1u64 << M2_VM_IPA_BITS;

/// Stock `linux-aurora 7.3` host and Stage-2 page size (`16 KiB`).
pub const M2_PAGE_SIZE: usize = 16 * 1024;

/// Log2 of [`M2_PAGE_SIZE`].
pub const M2_PAGE_SHIFT: u32 = 14;

/// Canonical mutable CoW guest RAM cap (`128 MiB` = `8,192` x `16 KiB` pages).
pub const M2_GUEST_RAM_MAX_BYTES: usize = 128 * 1024 * 1024;

/// Dirty-page bitmap size for [`M2_GUEST_RAM_MAX_BYTES`] (`1,024 B` = `1 KiB`).
pub const M2_DIRTY_BITMAP_BYTES: usize = M2_GUEST_RAM_MAX_BYTES / M2_PAGE_SIZE / 8;

/// Dirty-page bitmap word count (`128` x `u64` = `16` cache lines).
pub const M2_DIRTY_BITMAP_WORDS: usize = M2_DIRTY_BITMAP_BYTES / 8;

/// Mask for the IPA size bits in `KVM_CREATE_VM` machine type on ARM64.
pub const KVM_VM_TYPE_ARM_IPA_SIZE_MASK: u64 = 0xff;

/// Protected VM bit in `KVM_CREATE_VM` machine type on ARM64 (`1UL << 31`).
pub const KVM_VM_TYPE_ARM_PROTECTED: u64 = 1u64 << 31;

/// Valid machine-type bitmask for ARM64 `KVM_CREATE_VM`.
pub const KVM_VM_TYPE_ARM_MASK: u64 = KVM_VM_TYPE_ARM_IPA_SIZE_MASK | KVM_VM_TYPE_ARM_PROTECTED;

/// Encode ARM64 `KVM_CREATE_VM` machine type for a given IPA width in bits.
#[must_use]
pub const fn kvm_vm_type_arm_ipa_size(ipa_bits: u64) -> u64 {
    ipa_bits & KVM_VM_TYPE_ARM_IPA_SIZE_MASK
}

/// Validated `KVM_CREATE_VM` machine type for Apple M2.
///
/// Rejects `0` (which fails with `EINVAL` on M2), values `< 32` (below ARM64
/// KVM minimum IPA), and values `> 36` (exceeding M2 `T8112` PARange).
#[must_use]
pub const fn kvm_vm_type_m2(ipa_bits: u64) -> Option<u64> {
    match ipa_bits {
        32..=M2_VM_IPA_BITS => Some(kvm_vm_type_arm_ipa_size(ipa_bits)),
        _ => None,
    }
}

/// Default `KVM_CREATE_VM` machine-type argument for Apple M2 (`36`).
pub const M2_KVM_VM_TYPE: u64 = kvm_vm_type_arm_ipa_size(M2_VM_IPA_BITS);

// ============================================================================
// Memory slot flags & dirty-log manual protection flags
// ============================================================================

/// Track writes to this memslot in the dirty bitmap (`1UL << 0`).
pub const KVM_MEM_LOG_DIRTY_PAGES: u32 = 1;

/// Map this memslot read-only in Stage-2 page tables (`1UL << 1`).
pub const KVM_MEM_READONLY: u32 = 1 << 1;

/// Back this memslot with a `guest_memfd` (`1UL << 2`).
pub const KVM_MEM_GUEST_MEMFD: u32 = 1 << 2;

/// Enable manual write-protect clearing via `KVM_CLEAR_DIRTY_LOG` (`1 << 0`).
pub const KVM_DIRTY_LOG_MANUAL_PROTECT_ENABLE: u64 = 1;

/// Mark newly created dirty-tracked slots initially dirty (`1 << 1`).
pub const KVM_DIRTY_LOG_INITIALLY_SET: u64 = 1 << 1;

/// Recommended `KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2` argument (`3`).
pub const KVM_DIRTY_LOG_MANUAL_PROTECT2_DEFAULT: u64 =
    KVM_DIRTY_LOG_MANUAL_PROTECT_ENABLE | KVM_DIRTY_LOG_INITIALLY_SET;

// ============================================================================
// KVM capabilities (`KVM_CHECK_EXTENSION` / `KVM_ENABLE_CAP`)
// ============================================================================

pub const KVM_CAP_USER_MEMORY: u32 = 3;
pub const KVM_CAP_NR_VCPUS: u32 = 9;
pub const KVM_CAP_NR_MEMSLOTS: u32 = 10;
pub const KVM_CAP_SET_GUEST_DEBUG: u32 = 23;
pub const KVM_CAP_MAX_VCPUS: u32 = 66;
pub const KVM_CAP_ONE_REG: u32 = 70;
pub const KVM_CAP_READONLY_MEM: u32 = 81;
pub const KVM_CAP_ARM_PSCI: u32 = 87;
pub const KVM_CAP_DEVICE_CTRL: u32 = 89;
pub const KVM_CAP_ENABLE_CAP_VM: u32 = 98;
pub const KVM_CAP_ARM_PSCI_0_2: u32 = 102;
pub const KVM_CAP_CHECK_EXTENSION_VM: u32 = 105;
pub const KVM_CAP_ARM_PMU_V3: u32 = 126;
pub const KVM_CAP_IMMEDIATE_EXIT: u32 = 136;
pub const KVM_CAP_ARM_USER_IRQ: u32 = 144;
pub const KVM_CAP_ARM_VM_IPA_SIZE: u32 = 165;
pub const KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2: u32 = 168;
pub const KVM_CAP_ARM_NISV_TO_USER: u32 = 177;
pub const KVM_CAP_EXIT_HYPERCALL: u32 = 201;
pub const KVM_CAP_COUNTER_OFFSET: u32 = 227;
pub const KVM_CAP_MEMORY_FAULT_INFO: u32 = 232;

// ============================================================================
// ARM64 vCPU targets & `KvmVcpuInit` feature bits (`uapi/asm/kvm.h`)
// ============================================================================

pub const KVM_ARM_TARGET_AEM_V8: u32 = 0;
pub const KVM_ARM_TARGET_FOUNDATION_V8: u32 = 1;
pub const KVM_ARM_TARGET_CORTEX_A57: u32 = 2;
pub const KVM_ARM_TARGET_XGENE_POTENZA: u32 = 3;
pub const KVM_ARM_TARGET_CORTEX_A53: u32 = 4;
pub const KVM_ARM_TARGET_GENERIC_V8: u32 = 5;
pub const KVM_ARM_NUM_TARGETS: u32 = 6;

pub const KVM_ARM_VCPU_POWER_OFF: u32 = 0;
pub const KVM_ARM_VCPU_EL1_32BIT: u32 = 1;
pub const KVM_ARM_VCPU_PSCI_0_2: u32 = 2;
pub const KVM_ARM_VCPU_PMU_V3: u32 = 3;
pub const KVM_ARM_VCPU_SVE: u32 = 4;
pub const KVM_ARM_VCPU_PTRAUTH_ADDRESS: u32 = 5;
pub const KVM_ARM_VCPU_PTRAUTH_GENERIC: u32 = 6;
pub const KVM_ARM_VCPU_HAS_EL2: u32 = 7;
pub const KVM_ARM_VCPU_HAS_EL2_E2H0: u32 = 8;
pub const KVM_ARM_VCPU_PMU_V3_STRICT: u32 = 9;

// ============================================================================
// ARM64 `KVM_GET_ONE_REG` / `KVM_SET_ONE_REG` IDs & Aurora Apple AMX ABI
// ============================================================================

pub const KVM_REG_ARCH_MASK: u64 = 0xff00_0000_0000_0000;
pub const KVM_REG_ARM64: u64 = 0x6000_0000_0000_0000;

pub const KVM_REG_SIZE_SHIFT: u32 = 52;
pub const KVM_REG_SIZE_MASK: u64 = 0x00f0_0000_0000_0000;
pub const KVM_REG_SIZE_U8: u64 = 0x0000_0000_0000_0000;
pub const KVM_REG_SIZE_U16: u64 = 0x0010_0000_0000_0000;
pub const KVM_REG_SIZE_U32: u64 = 0x0020_0000_0000_0000;
pub const KVM_REG_SIZE_U64: u64 = 0x0030_0000_0000_0000;
pub const KVM_REG_SIZE_U128: u64 = 0x0040_0000_0000_0000;
pub const KVM_REG_SIZE_U256: u64 = 0x0050_0000_0000_0000;

pub const KVM_REG_ARM_COPROC_MASK: u64 = 0x0000_0000_0fff_0000;
pub const KVM_REG_ARM_COPROC_SHIFT: u32 = 16;

/// General-purpose core registers (`struct kvm_regs`).
pub const KVM_REG_ARM_CORE: u64 = 0x0010 << KVM_REG_ARM_COPROC_SHIFT;
/// AArch64 system registers.
pub const KVM_REG_ARM64_SYSREG: u64 = 0x0013 << KVM_REG_ARM_COPROC_SHIFT;
/// KVM firmware pseudo-registers.
pub const KVM_REG_ARM_FW: u64 = 0x0014 << KVM_REG_ARM_COPROC_SHIFT;
/// KVM firmware feature bitmap pseudo-registers.
pub const KVM_REG_ARM_FW_FEAT_BMAP: u64 = 0x0016 << KVM_REG_ARM_COPROC_SHIFT;

pub const KVM_REG_ARM64_SYSREG_OP0_MASK: u64 = 0x0000_0000_0000_c000;
pub const KVM_REG_ARM64_SYSREG_OP0_SHIFT: u32 = 14;
pub const KVM_REG_ARM64_SYSREG_OP1_MASK: u64 = 0x0000_0000_0000_3800;
pub const KVM_REG_ARM64_SYSREG_OP1_SHIFT: u32 = 11;
pub const KVM_REG_ARM64_SYSREG_CRN_MASK: u64 = 0x0000_0000_0000_0780;
pub const KVM_REG_ARM64_SYSREG_CRN_SHIFT: u32 = 7;
pub const KVM_REG_ARM64_SYSREG_CRM_MASK: u64 = 0x0000_0000_0000_0078;
pub const KVM_REG_ARM64_SYSREG_CRM_SHIFT: u32 = 3;
pub const KVM_REG_ARM64_SYSREG_OP2_MASK: u64 = 0x0000_0000_0000_0007;
pub const KVM_REG_ARM64_SYSREG_OP2_SHIFT: u32 = 0;

/// Construct a 64-bit KVM `ONE_REG` identifier matching `ARM64_SYS_REG(...)`.
#[must_use]
pub const fn arm64_sys_reg(op0: u64, op1: u64, crn: u64, crm: u64, op2: u64) -> u64 {
    KVM_REG_ARM64
        | KVM_REG_SIZE_U64
        | KVM_REG_ARM64_SYSREG
        | ((op0 << KVM_REG_ARM64_SYSREG_OP0_SHIFT) & KVM_REG_ARM64_SYSREG_OP0_MASK)
        | ((op1 << KVM_REG_ARM64_SYSREG_OP1_SHIFT) & KVM_REG_ARM64_SYSREG_OP1_MASK)
        | ((crn << KVM_REG_ARM64_SYSREG_CRN_SHIFT) & KVM_REG_ARM64_SYSREG_CRN_MASK)
        | ((crm << KVM_REG_ARM64_SYSREG_CRM_SHIFT) & KVM_REG_ARM64_SYSREG_CRM_MASK)
        | (op2 & KVM_REG_ARM64_SYSREG_OP2_MASK)
}

/// Construct a raw AArch64 instruction sysreg encoding matching kernel `sys_reg(...)`.
#[must_use]
pub const fn aarch64_sys_reg(op0: u32, op1: u32, crn: u32, crm: u32, op2: u32) -> u32 {
    ((op0 & 0x3) << 19)
        | ((op1 & 0x7) << 16)
        | ((crn & 0xf) << 12)
        | ((crm & 0xf) << 8)
        | ((op2 & 0x7) << 5)
}

/// Construct a KVM firmware feature bitmap register ID (`KVM_REG_ARM_FW_FEAT_BMAP_REG(r)`).
#[must_use]
pub const fn kvm_reg_arm_fw_feat_bmap_reg(r: u64) -> u64 {
    KVM_REG_ARM64 | KVM_REG_SIZE_U64 | KVM_REG_ARM_FW_FEAT_BMAP | (r & 0xffff)
}

pub const KVM_REG_ARM_STD_BMAP: u64 = kvm_reg_arm_fw_feat_bmap_reg(0);
pub const KVM_REG_ARM_STD_HYP_BMAP: u64 = kvm_reg_arm_fw_feat_bmap_reg(1);
pub const KVM_REG_ARM_VENDOR_HYP_BMAP: u64 = kvm_reg_arm_fw_feat_bmap_reg(2);

/// Vendor hypercall feature bitmap register for functions 64..=127 (`0x6030_0000_0016_0003`).
///
/// On `linux-aurora 7.3`, set bit [`KVM_REG_ARM_VENDOR_HYP_BIT_AURORA_APPLE_AMX`] (`29`)
/// in this register via `KVM_SET_ONE_REG` after `KVM_ARM_VCPU_INIT` and before the first
/// `KVM_RUN` to grant the guest hardware Apple AMX access.
pub const KVM_REG_ARM_VENDOR_HYP_BMAP_2: u64 = kvm_reg_arm_fw_feat_bmap_reg(3);

/// Aurora `7.3`: KVM grants the guest Apple AMX (vendor hypercall function 93, bit `29`).
pub const KVM_REG_ARM_VENDOR_HYP_BIT_AURORA_APPLE_AMX: u32 = 29;
/// Aurora `7.3`: KVM emulates Apple `ASPSR_EL1` for the guest (function 94, bit `30`).
pub const KVM_REG_ARM_VENDOR_HYP_BIT_AURORA_APPLE_ASPSR: u32 = 30;
/// Aurora `7.3`: KVM emulates Apple `AFPCR_EL0` for the guest (function 95, bit `31`).
pub const KVM_REG_ARM_VENDOR_HYP_BIT_AURORA_APPLE_AFPCR: u32 = 31;

/// Bitmask for [`KVM_REG_ARM_VENDOR_HYP_BIT_AURORA_APPLE_AMX`] inside
/// [`KVM_REG_ARM_VENDOR_HYP_BMAP_2`].
pub const KVM_REG_ARM_VENDOR_HYP_MASK_AURORA_APPLE_AMX: u64 =
    1u64 << KVM_REG_ARM_VENDOR_HYP_BIT_AURORA_APPLE_AMX;

// Physical & Virtual Timer EL0 register IDs (preserving Linux's historic CVAL/CNT swap).
pub const KVM_REG_ARM_PTIMER_CTL: u64 = arm64_sys_reg(3, 3, 14, 2, 1);
pub const KVM_REG_ARM_PTIMER_CVAL: u64 = arm64_sys_reg(3, 3, 14, 2, 2);
pub const KVM_REG_ARM_PTIMER_CNT: u64 = arm64_sys_reg(3, 3, 14, 0, 1);

pub const KVM_REG_ARM_TIMER_CTL: u64 = arm64_sys_reg(3, 3, 14, 3, 1);
/// Note: Linux UAPI historically swapped `TIMER_CVAL` and `TIMER_CNT` encodings.
pub const KVM_REG_ARM_TIMER_CVAL: u64 = arm64_sys_reg(3, 3, 14, 0, 2);
/// Note: Linux UAPI historically swapped `TIMER_CVAL` and `TIMER_CNT` encodings.
pub const KVM_REG_ARM_TIMER_CNT: u64 = arm64_sys_reg(3, 3, 14, 3, 2);

// ============================================================================
// Apple M2 AMX guest sysregs & quiescent snapshot barrier (`asm/apple_amx.h`)
// ============================================================================

/// Apple `IMP_APL_AMX_STATE_T` (`S3_4_C15_C1_3`) raw AArch64 sysreg encoding.
pub const SYS_IMP_APL_AMX_STATE_T: u32 = aarch64_sys_reg(3, 4, 15, 1, 3);
/// Apple `IMP_APL_AMX_STATE_T` KVM `ARM64_SYS_REG` encoding.
pub const KVM_REG_IMP_APL_AMX_STATE_T: u64 = arm64_sys_reg(3, 4, 15, 1, 3);

/// Bit 0 of `SYS_IMP_APL_AMX_STATE_T`: set between `AMX_SET` and `AMX_CLR`.
pub const AMX_STATE_T_APPLE_ACTIVE: u64 = 1;

/// Apple `IMP_APL_AMX_CTL_EL1` (`S3_4_C15_C1_4`) raw AArch64 sysreg encoding.
pub const SYS_IMP_APL_AMX_CTL_EL1: u32 = aarch64_sys_reg(3, 4, 15, 1, 4);
/// Apple `IMP_APL_AMX_CTL_EL1` KVM `ARM64_SYS_REG` encoding.
pub const KVM_REG_IMP_APL_AMX_CTL_EL1: u64 = arm64_sys_reg(3, 4, 15, 1, 4);

/// Apple `IMP_APL_AMX_CTL_EL12` (`S3_4_C15_C4_6`) raw AArch64 sysreg encoding.
pub const SYS_IMP_APL_AMX_CTL_EL12: u32 = aarch64_sys_reg(3, 4, 15, 4, 6);
/// Apple `IMP_APL_AMX_CTL_EL12` KVM `ARM64_SYS_REG` encoding.
pub const KVM_REG_IMP_APL_AMX_CTL_EL12: u64 = arm64_sys_reg(3, 4, 15, 4, 6);

/// `AMX_CTL_EL1` bit 63: enable AMX.
pub const AMX_CTL_APPLE_EN: u64 = 1u64 << 63;
/// `AMX_CTL_EL2` bit 62: allow EL1 guest kernel AMX use.
pub const AMX_CTL_APPLE_EN_EL1: u64 = 1u64 << 62;
/// `AMX_CTL_EL1` bit 8: fault if `AMX_SET` executes while already active.
pub const AMX_CTL_APPLE_SET_FAULT: u64 = 1u64 << 8;
/// Guest-writable `AMX_CTL_EL1` bitmask.
pub const AMX_CTL_APPLE_GUEST_BITS: u64 = AMX_CTL_APPLE_EN | AMX_CTL_APPLE_SET_FAULT;

/// Number of 64-byte Apple AMX X vector registers (`X0..=X7`).
pub const APPLE_AMX_X_REGS: usize = 8;
/// Number of 64-byte Apple AMX Y vector registers (`Y0..=Y7`).
pub const APPLE_AMX_Y_REGS: usize = 8;
/// Number of 64-byte Apple AMX Z matrix accumulator rows (`Z0..=Z63`).
pub const APPLE_AMX_Z_ROWS: usize = 64;
/// Total number of 64-byte architectural Apple AMX registers (`8 + 8 + 64 = 80`).
pub const APPLE_AMX_TOTAL_REGS: usize = APPLE_AMX_X_REGS + APPLE_AMX_Y_REGS + APPLE_AMX_Z_ROWS;
/// Byte width of one Apple AMX X/Y/Z register (`512` bits = `64 B`).
pub const APPLE_AMX_REG_BYTES: usize = 64;
/// Size of the architectural Apple AMX state (`8 X + 8 Y + 64 Z` rows x `64 B` = `5 KiB`).
/// Not exposed over `KVM_GET_ONE_REG` in stock `linux-aurora 7.3`.
pub const APPLE_AMX_REGS_SIZE: usize = APPLE_AMX_TOTAL_REGS * APPLE_AMX_REG_BYTES;

/// ARMv8-A `CPACR_EL1` (`S3_0_C1_C0_2`) raw AArch64 sysreg encoding.
pub const SYS_CPACR_EL1: u32 = aarch64_sys_reg(3, 0, 1, 0, 2);
/// `CPACR_EL1.FPEN = 0b11` (bits `21:20`): enable EL0/EL1 FP, SIMD, and AMX access.
pub const CPACR_EL1_FPEN_FULL: u64 = 0x3u64 << 20;

/// Reserved encoding space for Apple AMX instructions (`0x0020_1000`).
pub const AMX_APPLE_INSN: u32 = 0x0020_1000;
/// Opcode mask for Apple AMX instructions (`0xffff_fc00`).
pub const AMX_APPLE_INSN_MASK: u32 = 0xffff_fc00;

/// Apple AMX operation codes inside [`AMX_APPLE_INSN`] (`bits [9:5]`).
pub const AMX_OP_LDX: u32 = 0;
pub const AMX_OP_LDY: u32 = 1;
pub const AMX_OP_STX: u32 = 2;
pub const AMX_OP_STY: u32 = 3;
pub const AMX_OP_LDZ: u32 = 4;
pub const AMX_OP_STZ: u32 = 5;
pub const AMX_OP_SET_CLR: u32 = 17;

/// Encode a raw Apple AMX instruction (`0x0020_1000 | (op << 5) | operand`).
#[must_use]
pub const fn amx_insn(op: u32, operand: u32) -> u32 {
    AMX_APPLE_INSN | ((op & 0x1f) << 5) | (operand & 0x1f)
}

/// Encode Apple AMX `LDX X<gpr>` (load 64 B into `X[(gpr >> 56) & 7]` from `gpr[55:0]`).
#[must_use]
pub const fn amx_ldx(gpr: u32) -> u32 {
    amx_insn(AMX_OP_LDX, gpr)
}

/// Encode Apple AMX `LDY X<gpr>` (load 64 B into `Y[(gpr >> 56) & 7]` from `gpr[55:0]`).
#[must_use]
pub const fn amx_ldy(gpr: u32) -> u32 {
    amx_insn(AMX_OP_LDY, gpr)
}

/// Encode Apple AMX `STX X<gpr>` (store 64 B from `X[(gpr >> 56) & 7]` to `gpr[55:0]`).
#[must_use]
pub const fn amx_stx(gpr: u32) -> u32 {
    amx_insn(AMX_OP_STX, gpr)
}

/// Encode Apple AMX `STY X<gpr>` (store 64 B from `Y[(gpr >> 56) & 7]` to `gpr[55:0]`).
#[must_use]
pub const fn amx_sty(gpr: u32) -> u32 {
    amx_insn(AMX_OP_STY, gpr)
}

/// Encode Apple AMX `LDZ X<gpr>` (load 64 B into `Z[(gpr >> 56) & 63]` from `gpr[55:0]`).
#[must_use]
pub const fn amx_ldz(gpr: u32) -> u32 {
    amx_insn(AMX_OP_LDZ, gpr)
}

/// Encode Apple AMX `STZ X<gpr>` (store 64 B from `Z[(gpr >> 56) & 63]` to `gpr[55:0]`).
#[must_use]
pub const fn amx_stz(gpr: u32) -> u32 {
    amx_insn(AMX_OP_STZ, gpr)
}

/// `AMX_SET` instruction word (`0x0020_1220`).
pub const AMX_SET_INSN: u32 = amx_insn(AMX_OP_SET_CLR, 0);
/// `AMX_CLR` instruction word (`0x0020_1221`).
pub const AMX_CLR_INSN: u32 = amx_insn(AMX_OP_SET_CLR, 1);
/// Exception Class for Apple IMPDEF traps (`0x3f`).
pub const ESR_ELX_EC_APPLE_IMPDEF: u32 = 0x3f;
/// ISS value for AMX execution while disabled (`3`).
pub const ESR_APPLE_ISS_AMX_DISABLED: u32 = 3;

/// Returns `true` iff the guest's `SYS_IMP_APL_AMX_STATE_T` reports AMX cleared
/// (`bit 0 == 0`), satisfying the mandatory quiescent snapshot barrier before
/// a cooperative `HVC` yield on stock `linux-aurora 7.3`.
#[must_use]
pub const fn is_amx_quiescent(amx_state_t: u64) -> bool {
    (amx_state_t & AMX_STATE_T_APPLE_ACTIVE) == 0
}

// ============================================================================
// ARM vGICv3 & vCPU device-control constants (`uapi/asm/kvm.h`)
// ============================================================================

pub const KVM_CREATE_DEVICE_TEST: u32 = 1;
pub const KVM_DEV_TYPE_ARM_VGIC_V2: u32 = 5;
pub const KVM_DEV_TYPE_ARM_VGIC_V3: u32 = 7;
pub const KVM_DEV_TYPE_ARM_VGIC_ITS: u32 = 8;

pub const KVM_DEV_ARM_VGIC_GRP_ADDR: u32 = 0;
pub const KVM_DEV_ARM_VGIC_GRP_DIST_REGS: u32 = 1;
pub const KVM_DEV_ARM_VGIC_GRP_CPU_REGS: u32 = 2;
pub const KVM_DEV_ARM_VGIC_GRP_NR_IRQS: u32 = 3;
pub const KVM_DEV_ARM_VGIC_GRP_CTRL: u32 = 4;
pub const KVM_DEV_ARM_VGIC_GRP_REDIST_REGS: u32 = 5;
/// Live kernel macro is `KVM_DEV_ARM_VGIC_GRP_CPU_SYSREGS` (NOT `CPU_SYS_REGS`).
pub const KVM_DEV_ARM_VGIC_GRP_CPU_SYSREGS: u32 = 6;
pub const KVM_DEV_ARM_VGIC_GRP_LEVEL_INFO: u32 = 7;
pub const KVM_DEV_ARM_VGIC_GRP_ITS_REGS: u32 = 8;
pub const KVM_DEV_ARM_VGIC_GRP_MAINT_IRQ: u32 = 9;

pub const KVM_DEV_ARM_VGIC_CTRL_INIT: u64 = 0;
pub const KVM_DEV_ARM_VGIC_SAVE_PENDING_TABLES: u64 = 3;
pub const KVM_DEV_ARM_VGIC_USERSPACE_PPIS: u64 = 5;

pub const KVM_VGIC_V3_ADDR_TYPE_DIST: u64 = 2;
pub const KVM_VGIC_V3_ADDR_TYPE_REDIST: u64 = 3;
pub const KVM_VGIC_V3_ITS_ADDR_TYPE: u64 = 4;
pub const KVM_VGIC_V3_ADDR_TYPE_REDIST_REGION: u64 = 5;

pub const KVM_VGIC_V3_DIST_SIZE: u64 = 64 * 1024;
pub const KVM_VGIC_V3_REDIST_SIZE: u64 = 2 * 64 * 1024;
pub const KVM_VGIC_V3_ITS_SIZE: u64 = 2 * 64 * 1024;

pub const KVM_ARM_VCPU_PMU_V3_CTRL: u32 = 0;
pub const KVM_ARM_VCPU_PMU_V3_IRQ: u64 = 0;
pub const KVM_ARM_VCPU_PMU_V3_INIT: u64 = 1;
pub const KVM_ARM_VCPU_PMU_V3_FILTER: u64 = 2;
pub const KVM_ARM_VCPU_PMU_V3_SET_PMU: u64 = 3;
pub const KVM_ARM_VCPU_PMU_V3_SET_NR_COUNTERS: u64 = 4;

// ============================================================================
// Guest debug & `kvm_run` exit reasons (`uapi/linux/kvm.h` + `asm/kvm.h`)
// ============================================================================

pub const KVM_ARM_MAX_DBG_REGS: usize = 16;

pub const KVM_GUESTDBG_ENABLE: u32 = 0x0000_0001;
pub const KVM_GUESTDBG_SINGLESTEP: u32 = 0x0000_0002;
pub const KVM_GUESTDBG_USE_SW_BP: u32 = 1 << 16;
pub const KVM_GUESTDBG_USE_HW: u32 = 1 << 17;

pub const KVM_DEBUG_ARCH_HSR_HIGH_VALID: u32 = 1;

pub const KVM_EXIT_UNKNOWN: u32 = 0;
pub const KVM_EXIT_EXCEPTION: u32 = 1;
pub const KVM_EXIT_IO: u32 = 2;
pub const KVM_EXIT_HYPERCALL: u32 = 3;
pub const KVM_EXIT_DEBUG: u32 = 4;
pub const KVM_EXIT_HLT: u32 = 5;
pub const KVM_EXIT_MMIO: u32 = 6;
pub const KVM_EXIT_IRQ_WINDOW_OPEN: u32 = 7;
pub const KVM_EXIT_SHUTDOWN: u32 = 8;
pub const KVM_EXIT_FAIL_ENTRY: u32 = 9;
pub const KVM_EXIT_INTR: u32 = 10;
pub const KVM_EXIT_INTERNAL_ERROR: u32 = 17;
pub const KVM_EXIT_SYSTEM_EVENT: u32 = 24;
pub const KVM_EXIT_ARM_NISV: u32 = 28;
pub const KVM_EXIT_DIRTY_RING_FULL: u32 = 31;
pub const KVM_EXIT_MEMORY_FAULT: u32 = 39;
pub const KVM_EXIT_ARM_SEA: u32 = 41;
pub const KVM_EXIT_ARM_LDST64B: u32 = 42;

pub const KVM_SYSTEM_EVENT_SHUTDOWN: u32 = 1;
pub const KVM_SYSTEM_EVENT_RESET: u32 = 2;
pub const KVM_SYSTEM_EVENT_CRASH: u32 = 3;
pub const KVM_SYSTEM_EVENT_WAKEUP: u32 = 4;
pub const KVM_SYSTEM_EVENT_SUSPEND: u32 = 5;

pub const KVM_HYPERCALL_EXIT_SMC: u64 = 1;
pub const KVM_HYPERCALL_EXIT_16BIT: u64 = 1 << 1;

pub const KVM_ARM_DEV_EL1_VTIMER: u64 = 1;
pub const KVM_ARM_DEV_EL1_PTIMER: u64 = 1 << 1;
pub const KVM_ARM_DEV_PMU: u64 = 1 << 2;

/// Exact byte size of `struct kvm_run::s` padding array (`SYNC_REGS_SIZE_BYTES`).
pub const SYNC_REGS_SIZE_BYTES: usize = 2048;

// ============================================================================
// Exact `#[repr(C)]` Linux ARM64 KVM UAPI structs
// ============================================================================

/// Exact `#[repr(C)]` match for `struct kvm_userspace_memory_region` (`32 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KvmUserspaceMemoryRegion {
    pub slot: u32,
    pub flags: u32,
    pub guest_phys_addr: u64,
    pub memory_size: u64,
    pub userspace_addr: u64,
}

impl KvmUserspaceMemoryRegion {
    /// Construct a `KvmUserspaceMemoryRegion` with explicit fields.
    #[must_use]
    pub const fn new(
        slot: u32,
        flags: u32,
        guest_phys_addr: u64,
        memory_size: u64,
        userspace_addr: u64,
    ) -> Self {
        Self {
            slot,
            flags,
            guest_phys_addr,
            memory_size,
            userspace_addr,
        }
    }

    /// Construct a `KVM_MEM_READONLY` region (zero-copy shared weights/code).
    #[must_use]
    pub const fn readonly(
        slot: u32,
        guest_phys_addr: u64,
        memory_size: u64,
        userspace_addr: u64,
    ) -> Self {
        Self::new(
            slot,
            KVM_MEM_READONLY,
            guest_phys_addr,
            memory_size,
            userspace_addr,
        )
    }

    /// Construct a `KVM_MEM_LOG_DIRTY_PAGES` region (CoW mutable guest RAM).
    #[must_use]
    pub const fn dirty_tracked(
        slot: u32,
        guest_phys_addr: u64,
        memory_size: u64,
        userspace_addr: u64,
    ) -> Self {
        Self::new(
            slot,
            KVM_MEM_LOG_DIRTY_PAGES,
            guest_phys_addr,
            memory_size,
            userspace_addr,
        )
    }

    /// Returns `true` iff GPA, HVA, and non-zero size are `16 KiB` aligned.
    #[must_use]
    pub const fn is_m2_page_aligned(&self) -> bool {
        let mask = (M2_PAGE_SIZE as u64) - 1;
        self.memory_size > 0
            && (self.guest_phys_addr & mask) == 0
            && (self.memory_size & mask) == 0
            && (self.userspace_addr & mask) == 0
    }

    /// Returns `true` iff `[guest_phys_addr, guest_phys_addr + memory_size)`
    /// fits within Apple M2's 36-bit IPA space (`64 GiB`).
    #[must_use]
    pub const fn fits_m2_ipa(&self) -> bool {
        match self.guest_phys_addr.checked_add(self.memory_size) {
            Some(end) => end <= M2_VM_IPA_LIMIT,
            None => false,
        }
    }
}

/// Exact `#[repr(C)]` match for `struct kvm_vcpu_init` (`32 B`, align `4`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KvmVcpuInit {
    pub target: u32,
    pub features: [u32; 7],
}

impl KvmVcpuInit {
    /// Construct a zero-feature `KvmVcpuInit` for the given ARM target.
    #[must_use]
    pub const fn new(target: u32) -> Self {
        Self {
            target,
            features: [0; 7],
        }
    }

    /// Set a `KVM_ARM_VCPU_*` feature bit (`0..224`). Returns `false` if out of range.
    pub const fn set_feature(&mut self, feature_bit: u32) -> bool {
        let word = (feature_bit / 32) as usize;
        if word >= self.features.len() {
            return false;
        }
        self.features[word] |= 1u32 << (feature_bit % 32);
        true
    }

    /// Query whether a `KVM_ARM_VCPU_*` feature bit is set.
    #[must_use]
    pub const fn has_feature(&self, feature_bit: u32) -> bool {
        let word = (feature_bit / 32) as usize;
        if word >= self.features.len() {
            return false;
        }
        (self.features[word] & (1u32 << (feature_bit % 32))) != 0
    }
}

/// Exact `#[repr(C)]` match for `struct kvm_one_reg` (`16 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KvmOneReg {
    pub id: u64,
    pub addr: u64,
}

impl KvmOneReg {
    /// Construct a `KvmOneReg` for register `id` with userspace value address `addr`.
    #[must_use]
    pub const fn new(id: u64, addr: u64) -> Self {
        Self { id, addr }
    }

    /// Construct a `KvmOneReg` targeting `KVM_REG_ARM_VENDOR_HYP_BMAP_2`
    /// (used to enable [`KVM_REG_ARM_VENDOR_HYP_BIT_AURORA_APPLE_AMX`] = `29`).
    #[must_use]
    pub const fn aurora_vendor_hyp_bmap_2(value_addr: u64) -> Self {
        Self::new(KVM_REG_ARM_VENDOR_HYP_BMAP_2, value_addr)
    }

    /// Construct a `KvmOneReg` from a mutable `u64` reference.
    #[must_use]
    pub fn from_mut_u64(id: u64, value: &mut u64) -> Self {
        Self::new(id, core::ptr::from_mut(value).addr() as u64)
    }

    /// Construct a `KvmOneReg` from a shared `u64` reference (for `KVM_SET_ONE_REG`).
    #[must_use]
    pub fn from_ref_u64(id: u64, value: &u64) -> Self {
        Self::new(id, core::ptr::from_ref(value).addr() as u64)
    }
}

/// Exact `#[repr(C)]` match for `struct kvm_dirty_log` (`16 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KvmDirtyLog {
    pub slot: u32,
    pub padding1: u32,
    /// Userspace pointer (`void *dirty_bitmap`, 8-byte aligned on AArch64).
    pub dirty_bitmap: u64,
}

impl KvmDirtyLog {
    /// Construct a `KvmDirtyLog` for `slot` pointing at `dirty_bitmap_addr`.
    #[must_use]
    pub const fn new(slot: u32, dirty_bitmap_addr: u64) -> Self {
        Self {
            slot,
            padding1: 0,
            dirty_bitmap: dirty_bitmap_addr,
        }
    }

    /// Construct a `KvmDirtyLog` targeting a `u64` slice bitmap buffer.
    #[must_use]
    pub fn from_bitmap(slot: u32, bitmap: &mut [u64]) -> Self {
        Self::new(slot, bitmap.as_mut_ptr().addr() as u64)
    }
}

/// Exact `#[repr(C)]` match for `struct kvm_clear_dirty_log` (`24 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KvmClearDirtyLog {
    pub slot: u32,
    pub num_pages: u32,
    pub first_page: u64,
    /// Userspace pointer (`void *dirty_bitmap`, 8-byte aligned on AArch64).
    pub dirty_bitmap: u64,
}

impl KvmClearDirtyLog {
    /// Construct a `KvmClearDirtyLog` for `[first_page, first_page + num_pages)`.
    #[must_use]
    pub const fn new(slot: u32, first_page: u64, num_pages: u32, dirty_bitmap_addr: u64) -> Self {
        Self {
            slot,
            num_pages,
            first_page,
            dirty_bitmap: dirty_bitmap_addr,
        }
    }

    /// Construct a `KvmClearDirtyLog` targeting a `u64` slice bitmap buffer.
    #[must_use]
    pub fn from_bitmap(slot: u32, first_page: u64, num_pages: u32, bitmap: &mut [u64]) -> Self {
        Self::new(slot, first_page, num_pages, bitmap.as_mut_ptr().addr() as u64)
    }
}

/// Exact `#[repr(C)]` match for `struct kvm_enable_cap` (`104 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvmEnableCap {
    pub cap: u32,
    pub flags: u32,
    pub args: [u64; 4],
    pub pad: [u8; 64],
}

impl KvmEnableCap {
    /// Construct a zero-padded `KvmEnableCap`.
    #[must_use]
    pub const fn new(cap: u32, args: [u64; 4]) -> Self {
        Self {
            cap,
            flags: 0,
            args,
            pad: [0; 64],
        }
    }

    /// Construct `KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2` with
    /// `KVM_DIRTY_LOG_MANUAL_PROTECT_ENABLE | KVM_DIRTY_LOG_INITIALLY_SET` (`= 3`).
    #[must_use]
    pub const fn manual_dirty_log_protect2() -> Self {
        Self::new(
            KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2,
            [KVM_DIRTY_LOG_MANUAL_PROTECT2_DEFAULT, 0, 0, 0],
        )
    }
}

impl Default for KvmEnableCap {
    fn default() -> Self {
        Self::new(0, [0; 4])
    }
}

/// Exact `#[repr(C)]` match for `struct kvm_create_device` (`12 B`, align `4`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KvmCreateDevice {
    pub device_type: u32,
    pub fd: u32,
    pub flags: u32,
}

impl KvmCreateDevice {
    /// Construct a `KvmCreateDevice` request (e.g., `KVM_DEV_TYPE_ARM_VGIC_V3`).
    #[must_use]
    pub const fn new(device_type: u32, flags: u32) -> Self {
        Self {
            device_type,
            fd: 0,
            flags,
        }
    }
}

/// Exact `#[repr(C)]` match for `struct kvm_device_attr` (`24 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KvmDeviceAttr {
    pub flags: u32,
    pub group: u32,
    pub attr: u64,
    pub addr: u64,
}

impl KvmDeviceAttr {
    /// Construct a `KvmDeviceAttr` with zero flags.
    #[must_use]
    pub const fn new(group: u32, attr: u64, addr: u64) -> Self {
        Self {
            flags: 0,
            group,
            attr,
            addr,
        }
    }
}

/// Exact `#[repr(C)]` match for `struct kvm_guest_debug_arch` (`512 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KvmGuestDebugArch {
    pub dbg_bcr: [u64; KVM_ARM_MAX_DBG_REGS],
    pub dbg_bvr: [u64; KVM_ARM_MAX_DBG_REGS],
    pub dbg_wcr: [u64; KVM_ARM_MAX_DBG_REGS],
    pub dbg_wvr: [u64; KVM_ARM_MAX_DBG_REGS],
}

/// Exact `#[repr(C)]` match for `struct kvm_guest_debug` (`520 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KvmGuestDebug {
    pub control: u32,
    pub pad: u32,
    pub arch: KvmGuestDebugArch,
}

/// Exact `#[repr(C)]` match for `struct kvm_debug_exit_arch` (`16 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KvmDebugExitArch {
    pub hsr: u32,
    pub hsr_high: u32,
    pub far: u64,
}

/// Exact `#[repr(C)]` match for ARM64 `struct kvm_sync_regs` (`8 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KvmSyncRegs {
    pub device_irq_level: u64,
}

// ============================================================================
// `struct kvm_run` exact header, exit payloads, offsets & full ABI layout
// ============================================================================

/// Byte offsets of `struct kvm_run` fields on 64-bit ARM64 (`linux-aurora 7.3`).
pub mod kvm_run_offset {
    pub const REQUEST_INTERRUPT_WINDOW: usize = 0;
    pub const IMMEDIATE_EXIT: usize = 1;
    pub const PADDING1: usize = 2;
    pub const EXIT_REASON: usize = 8;
    pub const READY_FOR_INTERRUPT_INJECTION: usize = 12;
    pub const IF_FLAG: usize = 13;
    pub const FLAGS: usize = 14;
    pub const CR8: usize = 16;
    pub const APIC_BASE: usize = 24;
    pub const EXIT_UNION: usize = 32;
    pub const KVM_VALID_REGS: usize = 288;
    pub const KVM_DIRTY_REGS: usize = 296;
    pub const SYNC_REGS: usize = 304;
    pub const SIZE: usize = 2352;
}

/// Exact `#[repr(C)]` prefix header of `struct kvm_run` (`32 B`, offsets `0..32`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KvmRunHeader {
    pub request_interrupt_window: u8,
    pub immediate_exit: u8,
    pub padding1: [u8; 6],
    pub exit_reason: u32,
    pub ready_for_interrupt_injection: u8,
    pub if_flag: u8,
    pub flags: u16,
    pub cr8: u64,
    pub apic_base: u64,
}

/// Exact `#[repr(C)]` match for `kvm_run::fail_entry` (`16 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KvmRunFailEntry {
    pub hardware_entry_failure_reason: u64,
    pub cpu: u32,
    pub pad: u32,
}

/// Exact `#[repr(C)]` match for `kvm_run::mmio` (`24 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KvmRunMmio {
    pub phys_addr: u64,
    pub data: [u8; 8],
    pub len: u32,
    pub is_write: u8,
    pub pad: [u8; 3],
}

/// Exact `#[repr(C)]` match for `kvm_run::hypercall` (`72 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KvmRunHypercall {
    pub nr: u64,
    pub args: [u64; 6],
    pub ret: u64,
    pub flags: u64,
}

/// Exact `#[repr(C)]` match for `kvm_run::debug` (`16 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KvmRunDebug {
    pub arch: KvmDebugExitArch,
}

/// Exact `#[repr(C)]` match for `kvm_run::internal` (`136 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KvmRunInternal {
    pub suberror: u32,
    pub ndata: u32,
    pub data: [u64; 16],
}

/// Exact `#[repr(C)]` match for `kvm_run::system_event` (`136 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KvmRunSystemEvent {
    pub event_type: u32,
    pub ndata: u32,
    pub data: [u64; 16],
}

/// Exact `#[repr(C)]` match for `kvm_run::arm_nisv` (`16 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KvmRunArmNisv {
    pub esr_iss: u64,
    pub fault_ipa: u64,
}

/// Exact `#[repr(C)]` match for `kvm_run::memory_fault` (`24 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KvmRunMemoryFault {
    pub flags: u64,
    pub gpa: u64,
    pub size: u64,
}

/// Exact `#[repr(C)]` match for `kvm_run::arm_sea` (`32 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KvmRunArmSea {
    pub flags: u64,
    pub esr: u64,
    pub gva: u64,
    pub gpa: u64,
}

/// Raw `256 B` (8-byte aligned) exit union backing `struct kvm_run` bytes `32..288`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KvmRunExitData {
    pub words: [u64; 32],
}

/// Exact `#[repr(C)]` match for `struct kvm_run::s` (`2,048 B`, align `8`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvmRunSyncRegs {
    pub regs: KvmSyncRegs,
    pub padding: [u8; SYNC_REGS_SIZE_BYTES - size_of::<KvmSyncRegs>()],
}

impl Default for KvmRunSyncRegs {
    fn default() -> Self {
        Self {
            regs: KvmSyncRegs::default(),
            padding: [0; SYNC_REGS_SIZE_BYTES - size_of::<KvmSyncRegs>()],
        }
    }
}

/// Exact `#[repr(C)]` match for ARM64 `struct kvm_run` (`2,352 B`, align `8`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvmRun {
    pub request_interrupt_window: u8,
    pub immediate_exit: u8,
    pub padding1: [u8; 6],
    pub exit_reason: u32,
    pub ready_for_interrupt_injection: u8,
    pub if_flag: u8,
    pub flags: u16,
    pub cr8: u64,
    pub apic_base: u64,
    pub exit: KvmRunExitData,
    pub kvm_valid_regs: u64,
    pub kvm_dirty_regs: u64,
    pub s: KvmRunSyncRegs,
}

impl KvmRun {
    /// Construct a zero-initialized `KvmRun`.
    #[must_use]
    pub const fn zeroed() -> Self {
        Self {
            request_interrupt_window: 0,
            immediate_exit: 0,
            padding1: [0; 6],
            exit_reason: 0,
            ready_for_interrupt_injection: 0,
            if_flag: 0,
            flags: 0,
            cr8: 0,
            apic_base: 0,
            exit: KvmRunExitData { words: [0; 32] },
            kvm_valid_regs: 0,
            kvm_dirty_regs: 0,
            s: KvmRunSyncRegs {
                regs: KvmSyncRegs {
                    device_irq_level: 0,
                },
                padding: [0; SYNC_REGS_SIZE_BYTES - size_of::<KvmSyncRegs>()],
            },
        }
    }

    /// Snapshot the 32-byte header prefix of `KvmRun`.
    #[must_use]
    pub const fn header(&self) -> KvmRunHeader {
        KvmRunHeader {
            request_interrupt_window: self.request_interrupt_window,
            immediate_exit: self.immediate_exit,
            padding1: self.padding1,
            exit_reason: self.exit_reason,
            ready_for_interrupt_injection: self.ready_for_interrupt_injection,
            if_flag: self.if_flag,
            flags: self.flags,
            cr8: self.cr8,
            apic_base: self.apic_base,
        }
    }

    /// Safely decode `kvm_run::mmio` from bytes `32..56`.
    #[must_use]
    pub const fn mmio(&self) -> KvmRunMmio {
        let w2 = self.exit.words[2].to_ne_bytes();
        KvmRunMmio {
            phys_addr: self.exit.words[0],
            data: self.exit.words[1].to_ne_bytes(),
            len: u32::from_ne_bytes([w2[0], w2[1], w2[2], w2[3]]),
            is_write: w2[4],
            pad: [w2[5], w2[6], w2[7]],
        }
    }

    /// Write response bytes into `kvm_run::mmio.data` for an MMIO read exit.
    pub fn set_mmio_data(&mut self, data: [u8; 8]) {
        self.exit.words[1] = u64::from_ne_bytes(data);
    }

    /// Safely decode `kvm_run::hypercall` from bytes `32..104`.
    #[must_use]
    pub const fn hypercall(&self) -> KvmRunHypercall {
        let w = &self.exit.words;
        KvmRunHypercall {
            nr: w[0],
            args: [w[1], w[2], w[3], w[4], w[5], w[6]],
            ret: w[7],
            flags: w[8],
        }
    }

    /// Store hypercall return value into `kvm_run::hypercall.ret`.
    pub fn set_hypercall_ret(&mut self, ret: u64) {
        self.exit.words[7] = ret;
    }

    /// Safely decode `kvm_run::fail_entry` from bytes `32..48`.
    #[must_use]
    pub const fn fail_entry(&self) -> KvmRunFailEntry {
        let w1 = self.exit.words[1].to_ne_bytes();
        KvmRunFailEntry {
            hardware_entry_failure_reason: self.exit.words[0],
            cpu: u32::from_ne_bytes([w1[0], w1[1], w1[2], w1[3]]),
            pad: u32::from_ne_bytes([w1[4], w1[5], w1[6], w1[7]]),
        }
    }

    /// Safely decode `kvm_run::debug` from bytes `32..48`.
    #[must_use]
    pub const fn debug(&self) -> KvmRunDebug {
        let w0 = self.exit.words[0].to_ne_bytes();
        KvmRunDebug {
            arch: KvmDebugExitArch {
                hsr: u32::from_ne_bytes([w0[0], w0[1], w0[2], w0[3]]),
                hsr_high: u32::from_ne_bytes([w0[4], w0[5], w0[6], w0[7]]),
                far: self.exit.words[1],
            },
        }
    }

    /// Safely decode `kvm_run::internal` from bytes `32..168`.
    #[must_use]
    pub const fn internal(&self) -> KvmRunInternal {
        let w0 = self.exit.words[0].to_ne_bytes();
        let w = &self.exit.words;
        KvmRunInternal {
            suberror: u32::from_ne_bytes([w0[0], w0[1], w0[2], w0[3]]),
            ndata: u32::from_ne_bytes([w0[4], w0[5], w0[6], w0[7]]),
            data: [
                w[1], w[2], w[3], w[4], w[5], w[6], w[7], w[8], w[9], w[10], w[11], w[12], w[13],
                w[14], w[15], w[16],
            ],
        }
    }

    /// Safely decode `kvm_run::system_event` from bytes `32..168`.
    #[must_use]
    pub const fn system_event(&self) -> KvmRunSystemEvent {
        let w0 = self.exit.words[0].to_ne_bytes();
        let w = &self.exit.words;
        KvmRunSystemEvent {
            event_type: u32::from_ne_bytes([w0[0], w0[1], w0[2], w0[3]]),
            ndata: u32::from_ne_bytes([w0[4], w0[5], w0[6], w0[7]]),
            data: [
                w[1], w[2], w[3], w[4], w[5], w[6], w[7], w[8], w[9], w[10], w[11], w[12], w[13],
                w[14], w[15], w[16],
            ],
        }
    }

    /// Safely decode `kvm_run::arm_nisv` from bytes `32..48`.
    #[must_use]
    pub const fn arm_nisv(&self) -> KvmRunArmNisv {
        KvmRunArmNisv {
            esr_iss: self.exit.words[0],
            fault_ipa: self.exit.words[1],
        }
    }

    /// Safely decode `kvm_run::memory_fault` from bytes `32..56`.
    #[must_use]
    pub const fn memory_fault(&self) -> KvmRunMemoryFault {
        KvmRunMemoryFault {
            flags: self.exit.words[0],
            gpa: self.exit.words[1],
            size: self.exit.words[2],
        }
    }

    /// Safely decode `kvm_run::arm_sea` from bytes `32..64`.
    #[must_use]
    pub const fn arm_sea(&self) -> KvmRunArmSea {
        KvmRunArmSea {
            flags: self.exit.words[0],
            esr: self.exit.words[1],
            gva: self.exit.words[2],
            gpa: self.exit.words[3],
        }
    }
}

impl Default for KvmRun {
    fn default() -> Self {
        Self::zeroed()
    }
}

// ============================================================================
// Exact ARM64 KVM ioctl request numbers
// ============================================================================

// System fd (`/dev/kvm`) ioctls
pub const KVM_GET_API_VERSION: IoctlReq = kvm_io(0x00);
pub const KVM_CREATE_VM: IoctlReq = kvm_io(0x01);
pub const KVM_CHECK_EXTENSION: IoctlReq = kvm_io(0x03);
pub const KVM_GET_VCPU_MMAP_SIZE: IoctlReq = kvm_io(0x04);

// VM fd ioctls
pub const KVM_CREATE_VCPU: IoctlReq = kvm_io(0x41);
pub const KVM_GET_DIRTY_LOG: IoctlReq = kvm_iow::<KvmDirtyLog>(0x42);
pub const KVM_SET_USER_MEMORY_REGION: IoctlReq = kvm_iow::<KvmUserspaceMemoryRegion>(0x46);
pub const KVM_ENABLE_CAP: IoctlReq = kvm_iow::<KvmEnableCap>(0xa3);
pub const KVM_CLEAR_DIRTY_LOG: IoctlReq = kvm_iowr::<KvmClearDirtyLog>(0xc0);
pub const KVM_CREATE_DEVICE: IoctlReq = kvm_iowr::<KvmCreateDevice>(0xe0);

// Device fd ioctls
pub const KVM_SET_DEVICE_ATTR: IoctlReq = kvm_iow::<KvmDeviceAttr>(0xe1);
pub const KVM_GET_DEVICE_ATTR: IoctlReq = kvm_iow::<KvmDeviceAttr>(0xe2);
pub const KVM_HAS_DEVICE_ATTR: IoctlReq = kvm_iow::<KvmDeviceAttr>(0xe3);

// vCPU fd ioctls
pub const KVM_RUN: IoctlReq = kvm_io(0x80);
pub const KVM_SET_GUEST_DEBUG: IoctlReq = kvm_iow::<KvmGuestDebug>(0x9b);
pub const KVM_GET_ONE_REG: IoctlReq = kvm_iow::<KvmOneReg>(0xab);
pub const KVM_SET_ONE_REG: IoctlReq = kvm_iow::<KvmOneReg>(0xac);
pub const KVM_ARM_VCPU_INIT: IoctlReq = kvm_iow::<KvmVcpuInit>(0xae);
pub const KVM_ARM_PREFERRED_TARGET: IoctlReq = kvm_ior::<KvmVcpuInit>(0xaf);

// ============================================================================
// Compile-time ABI layout guards
// ============================================================================

const _: () = {
    assert!(size_of::<KvmUserspaceMemoryRegion>() == 32);
    assert!(size_of::<KvmVcpuInit>() == 32);
    assert!(size_of::<KvmOneReg>() == 16);
    assert!(size_of::<KvmDirtyLog>() == 16);
    assert!(size_of::<KvmClearDirtyLog>() == 24);
    assert!(size_of::<KvmEnableCap>() == 104);
    assert!(size_of::<KvmCreateDevice>() == 12);
    assert!(size_of::<KvmDeviceAttr>() == 24);
    assert!(size_of::<KvmGuestDebugArch>() == 512);
    assert!(size_of::<KvmGuestDebug>() == 520);
    assert!(size_of::<KvmDebugExitArch>() == 16);
    assert!(size_of::<KvmSyncRegs>() == 8);
    assert!(size_of::<KvmRunHeader>() == 32);
    assert!(size_of::<KvmRunExitData>() == 256);
    assert!(size_of::<KvmRunSyncRegs>() == 2048);
    assert!(size_of::<KvmRun>() == kvm_run_offset::SIZE);
    assert!(M2_DIRTY_BITMAP_BYTES == 1024);
    assert!(M2_DIRTY_BITMAP_WORDS == 128);
};

// ============================================================================
// Unit tests (zero std dependency)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, offset_of, size_of};

    #[test]
    fn exact_ioctl_numbers_match_arm64_linux_7_3() {
        assert_eq!(KVM_GET_API_VERSION, 0x0000_ae00);
        assert_eq!(KVM_CREATE_VM, 0x0000_ae01);
        assert_eq!(KVM_CHECK_EXTENSION, 0x0000_ae03);
        assert_eq!(KVM_GET_VCPU_MMAP_SIZE, 0x0000_ae04);
        assert_eq!(KVM_CREATE_VCPU, 0x0000_ae41);
        assert_eq!(KVM_GET_DIRTY_LOG, 0x4010_ae42);
        assert_eq!(KVM_SET_USER_MEMORY_REGION, 0x4020_ae46);
        assert_eq!(KVM_RUN, 0x0000_ae80);
        assert_eq!(KVM_SET_GUEST_DEBUG, 0x4208_ae9b);
        assert_eq!(KVM_ENABLE_CAP, 0x4068_aea3);
        assert_eq!(KVM_GET_ONE_REG, 0x4010_aeab);
        assert_eq!(KVM_SET_ONE_REG, 0x4010_aeac);
        assert_eq!(KVM_ARM_VCPU_INIT, 0x4020_aeae);
        assert_eq!(KVM_ARM_PREFERRED_TARGET, 0x8020_aeaf);
        assert_eq!(KVM_CLEAR_DIRTY_LOG, 0xc018_aec0);
        assert_eq!(KVM_CREATE_DEVICE, 0xc00c_aee0);
        assert_eq!(KVM_SET_DEVICE_ATTR, 0x4018_aee1);
        assert_eq!(KVM_GET_DEVICE_ATTR, 0x4018_aee2);
        assert_eq!(KVM_HAS_DEVICE_ATTR, 0x4018_aee3);
    }

    #[test]
    fn exact_struct_sizes_alignments_and_offsets() {
        assert_eq!(size_of::<KvmUserspaceMemoryRegion>(), 32);
        assert_eq!(align_of::<KvmUserspaceMemoryRegion>(), 8);
        assert_eq!(offset_of!(KvmUserspaceMemoryRegion, slot), 0);
        assert_eq!(offset_of!(KvmUserspaceMemoryRegion, flags), 4);
        assert_eq!(offset_of!(KvmUserspaceMemoryRegion, guest_phys_addr), 8);
        assert_eq!(offset_of!(KvmUserspaceMemoryRegion, memory_size), 16);
        assert_eq!(offset_of!(KvmUserspaceMemoryRegion, userspace_addr), 24);

        assert_eq!(size_of::<KvmVcpuInit>(), 32);
        assert_eq!(align_of::<KvmVcpuInit>(), 4);
        assert_eq!(offset_of!(KvmVcpuInit, target), 0);
        assert_eq!(offset_of!(KvmVcpuInit, features), 4);

        assert_eq!(size_of::<KvmOneReg>(), 16);
        assert_eq!(align_of::<KvmOneReg>(), 8);
        assert_eq!(offset_of!(KvmOneReg, id), 0);
        assert_eq!(offset_of!(KvmOneReg, addr), 8);

        assert_eq!(size_of::<KvmDirtyLog>(), 16);
        assert_eq!(align_of::<KvmDirtyLog>(), 8);
        assert_eq!(offset_of!(KvmDirtyLog, slot), 0);
        assert_eq!(offset_of!(KvmDirtyLog, padding1), 4);
        assert_eq!(offset_of!(KvmDirtyLog, dirty_bitmap), 8);

        assert_eq!(size_of::<KvmClearDirtyLog>(), 24);
        assert_eq!(align_of::<KvmClearDirtyLog>(), 8);
        assert_eq!(offset_of!(KvmClearDirtyLog, slot), 0);
        assert_eq!(offset_of!(KvmClearDirtyLog, num_pages), 4);
        assert_eq!(offset_of!(KvmClearDirtyLog, first_page), 8);
        assert_eq!(offset_of!(KvmClearDirtyLog, dirty_bitmap), 16);

        assert_eq!(size_of::<KvmEnableCap>(), 104);
        assert_eq!(align_of::<KvmEnableCap>(), 8);
        assert_eq!(offset_of!(KvmEnableCap, cap), 0);
        assert_eq!(offset_of!(KvmEnableCap, flags), 4);
        assert_eq!(offset_of!(KvmEnableCap, args), 8);
        assert_eq!(offset_of!(KvmEnableCap, pad), 40);

        assert_eq!(size_of::<KvmCreateDevice>(), 12);
        assert_eq!(align_of::<KvmCreateDevice>(), 4);
        assert_eq!(offset_of!(KvmCreateDevice, device_type), 0);
        assert_eq!(offset_of!(KvmCreateDevice, fd), 4);
        assert_eq!(offset_of!(KvmCreateDevice, flags), 8);

        assert_eq!(size_of::<KvmDeviceAttr>(), 24);
        assert_eq!(align_of::<KvmDeviceAttr>(), 8);
        assert_eq!(offset_of!(KvmDeviceAttr, flags), 0);
        assert_eq!(offset_of!(KvmDeviceAttr, group), 4);
        assert_eq!(offset_of!(KvmDeviceAttr, attr), 8);
        assert_eq!(offset_of!(KvmDeviceAttr, addr), 16);

        assert_eq!(size_of::<KvmGuestDebugArch>(), 512);
        assert_eq!(align_of::<KvmGuestDebugArch>(), 8);
        assert_eq!(offset_of!(KvmGuestDebugArch, dbg_bcr), 0);
        assert_eq!(offset_of!(KvmGuestDebugArch, dbg_bvr), 128);
        assert_eq!(offset_of!(KvmGuestDebugArch, dbg_wcr), 256);
        assert_eq!(offset_of!(KvmGuestDebugArch, dbg_wvr), 384);

        assert_eq!(size_of::<KvmGuestDebug>(), 520);
        assert_eq!(align_of::<KvmGuestDebug>(), 8);
        assert_eq!(offset_of!(KvmGuestDebug, control), 0);
        assert_eq!(offset_of!(KvmGuestDebug, pad), 4);
        assert_eq!(offset_of!(KvmGuestDebug, arch), 8);

        assert_eq!(size_of::<KvmRunMmio>(), 24);
        assert_eq!(offset_of!(KvmRunMmio, phys_addr), 0);
        assert_eq!(offset_of!(KvmRunMmio, data), 8);
        assert_eq!(offset_of!(KvmRunMmio, len), 16);
        assert_eq!(offset_of!(KvmRunMmio, is_write), 20);

        assert_eq!(size_of::<KvmRunHypercall>(), 72);
        assert_eq!(offset_of!(KvmRunHypercall, nr), 0);
        assert_eq!(offset_of!(KvmRunHypercall, args), 8);
        assert_eq!(offset_of!(KvmRunHypercall, ret), 56);
        assert_eq!(offset_of!(KvmRunHypercall, flags), 64);

        assert_eq!(size_of::<KvmRunFailEntry>(), 16);
        assert_eq!(size_of::<KvmRunDebug>(), 16);
        assert_eq!(size_of::<KvmRunInternal>(), 136);
        assert_eq!(size_of::<KvmRunSystemEvent>(), 136);
        assert_eq!(size_of::<KvmRunArmNisv>(), 16);
        assert_eq!(size_of::<KvmRunMemoryFault>(), 24);
        assert_eq!(size_of::<KvmRunArmSea>(), 32);
    }

    #[test]
    fn exact_kvm_run_header_and_section_offsets() {
        assert_eq!(size_of::<KvmRun>(), 2352);
        assert_eq!(align_of::<KvmRun>(), 8);
        assert_eq!(
            offset_of!(KvmRun, request_interrupt_window),
            kvm_run_offset::REQUEST_INTERRUPT_WINDOW
        );
        assert_eq!(
            offset_of!(KvmRun, immediate_exit),
            kvm_run_offset::IMMEDIATE_EXIT
        );
        assert_eq!(offset_of!(KvmRun, padding1), kvm_run_offset::PADDING1);
        assert_eq!(offset_of!(KvmRun, exit_reason), kvm_run_offset::EXIT_REASON);
        assert_eq!(
            offset_of!(KvmRun, ready_for_interrupt_injection),
            kvm_run_offset::READY_FOR_INTERRUPT_INJECTION
        );
        assert_eq!(offset_of!(KvmRun, if_flag), kvm_run_offset::IF_FLAG);
        assert_eq!(offset_of!(KvmRun, flags), kvm_run_offset::FLAGS);
        assert_eq!(offset_of!(KvmRun, cr8), kvm_run_offset::CR8);
        assert_eq!(offset_of!(KvmRun, apic_base), kvm_run_offset::APIC_BASE);
        assert_eq!(offset_of!(KvmRun, exit), kvm_run_offset::EXIT_UNION);
        assert_eq!(
            offset_of!(KvmRun, kvm_valid_regs),
            kvm_run_offset::KVM_VALID_REGS
        );
        assert_eq!(
            offset_of!(KvmRun, kvm_dirty_regs),
            kvm_run_offset::KVM_DIRTY_REGS
        );
        assert_eq!(offset_of!(KvmRun, s), kvm_run_offset::SYNC_REGS);
        assert_eq!(offset_of!(KvmRunSyncRegs, regs), 0);
        assert_eq!(offset_of!(KvmSyncRegs, device_irq_level), 0);
    }

    #[test]
    fn live_m2_hardware_invariants_and_aurora_amx_regs() {
        // M2 IPA=36 guard rejects 0 (EINVAL on M2) and >36.
        assert_eq!(kvm_vm_type_m2(0), None);
        assert_eq!(kvm_vm_type_m2(31), None);
        assert_eq!(kvm_vm_type_m2(36), Some(36));
        assert_eq!(kvm_vm_type_m2(40), None);
        assert_eq!(M2_KVM_VM_TYPE, 36);

        // Live VGICv3 CPU sysregs group macro.
        assert_eq!(KVM_DEV_ARM_VGIC_GRP_CPU_SYSREGS, 6);

        // Aurora 7.3 AMX vendor hypercall bitmap register + bit 29.
        assert_eq!(KVM_REG_ARM_VENDOR_HYP_BMAP_2, 0x6030_0000_0016_0003);
        assert_eq!(KVM_REG_ARM_VENDOR_HYP_BIT_AURORA_APPLE_AMX, 29);
        assert_eq!(KVM_REG_ARM_VENDOR_HYP_BIT_AURORA_APPLE_ASPSR, 30);
        assert_eq!(KVM_REG_ARM_VENDOR_HYP_BIT_AURORA_APPLE_AFPCR, 31);
        assert_eq!(KVM_REG_ARM_VENDOR_HYP_MASK_AURORA_APPLE_AMX, 1u64 << 29);

        // Timers & Apple AMX sysreg encodings.
        assert_eq!(KVM_REG_ARM_TIMER_CTL, 0x6030_0000_0013_df19);
        assert_eq!(KVM_REG_ARM_TIMER_CVAL, 0x6030_0000_0013_df02);
        assert_eq!(KVM_REG_ARM_TIMER_CNT, 0x6030_0000_0013_df1a);
        assert_eq!(KVM_REG_IMP_APL_AMX_STATE_T, 0x6030_0000_0013_e78b);
        assert_eq!(KVM_REG_IMP_APL_AMX_CTL_EL1, 0x6030_0000_0013_e78c);
        assert_eq!(KVM_REG_IMP_APL_AMX_CTL_EL12, 0x6030_0000_0013_e7a6);
        assert_eq!(SYS_IMP_APL_AMX_STATE_T, 0x001c_f160);
        assert_eq!(SYS_IMP_APL_AMX_CTL_EL1, 0x001c_f180);
        assert_eq!(SYS_IMP_APL_AMX_CTL_EL12, 0x001c_f4c0);

        // Quiescent AMX snapshot barrier: bit 0 == 0.
        assert!(is_amx_quiescent(0));
        assert!(is_amx_quiescent(0xffff_ffff_ffff_fffe));
        assert!(!is_amx_quiescent(1));
        assert!(!is_amx_quiescent(AMX_STATE_T_APPLE_ACTIVE));

        // Apple AMX instruction encodings inside 0x0020_1000 space.
        assert_eq!(AMX_SET_INSN, 0x0020_1220);
        assert_eq!(AMX_CLR_INSN, 0x0020_1221);
        assert_eq!(amx_ldx(9), 0x0020_1009);
        assert_eq!(amx_ldy(9), 0x0020_1029);
        assert_eq!(amx_stx(9), 0x0020_1049);
        assert_eq!(amx_sty(9), 0x0020_1069);
        assert_eq!(amx_ldz(9), 0x0020_1089);
        assert_eq!(amx_stz(9), 0x0020_10a9);
        assert_eq!(APPLE_AMX_REGS_SIZE, 5120);
        assert_eq!(SYS_CPACR_EL1, 0x0018_1040);
    }

    #[test]
    fn helpers_build_valid_m2_regions_vcpu_init_and_kvm_run_views() {
        let rw =
            KvmUserspaceMemoryRegion::dirty_tracked(0, 0x4000_0000, 128 * 1024 * 1024, 0x0010_0000);
        assert_eq!(rw.flags, KVM_MEM_LOG_DIRTY_PAGES);
        assert!(rw.is_m2_page_aligned());
        assert!(rw.fits_m2_ipa());

        let ro = KvmUserspaceMemoryRegion::readonly(1, 0x8000_0000, 64 * 1024 * 1024, 0x2000_0000);
        assert_eq!(ro.flags, KVM_MEM_READONLY);
        assert!(ro.is_m2_page_aligned());
        assert!(ro.fits_m2_ipa());

        let unaligned = KvmUserspaceMemoryRegion::readonly(2, 0x1000, 0x4000, 0x4000);
        assert!(!unaligned.is_m2_page_aligned());

        let oob = KvmUserspaceMemoryRegion::readonly(3, M2_VM_IPA_LIMIT, 0x4000, 0x4000);
        assert!(!oob.fits_m2_ipa());

        let mut init = KvmVcpuInit::new(KVM_ARM_TARGET_GENERIC_V8);
        assert!(init.set_feature(KVM_ARM_VCPU_PSCI_0_2));
        assert!(init.set_feature(KVM_ARM_VCPU_PMU_V3));
        assert!(init.has_feature(KVM_ARM_VCPU_PSCI_0_2));
        assert!(init.has_feature(KVM_ARM_VCPU_PMU_V3));
        assert!(!init.has_feature(KVM_ARM_VCPU_SVE));
        assert!(!init.set_feature(224));

        let cap = KvmEnableCap::manual_dirty_log_protect2();
        assert_eq!(cap.cap, KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2);
        assert_eq!(cap.args[0], 3);

        let mut run = KvmRun::zeroed();
        run.exit_reason = KVM_EXIT_MMIO;
        run.exit.words[0] = 0x0900_0000;
        run.set_mmio_data([1, 2, 3, 4, 5, 6, 7, 8]);
        run.exit.words[2] = u64::from_ne_bytes([4, 0, 0, 0, 1, 0, 0, 0]);
        let mmio = run.mmio();
        assert_eq!(mmio.phys_addr, 0x0900_0000);
        assert_eq!(mmio.data, [1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(mmio.len, 4);
        assert_eq!(mmio.is_write, 1);

        run.exit_reason = KVM_EXIT_HYPERCALL;
        run.exit.words[0] = 0x8600_0001;
        run.exit.words[1] = 42;
        run.set_hypercall_ret(0xdead_beef);
        let hc = run.hypercall();
        assert_eq!(hc.nr, 0x8600_0001);
        assert_eq!(hc.args[0], 42);
        assert_eq!(hc.ret, 0xdead_beef);
    }
}
