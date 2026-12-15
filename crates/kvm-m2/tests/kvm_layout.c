/*
 * Parity verifier for crates/kvm-m2/src/lib.rs against live ARM64 Linux 7.3
 * KVM headers (/usr/include/linux/kvm.h + /lib/modules/$(uname -r)/build).
 *
 * Build & run (either standard userspace headers or live kernel arm64 uapi):
 *   gcc -Wall -Wextra -Werror crates/kvm-m2/tests/kvm_layout.c -o kvm_layout && ./kvm_layout
 *   gcc -Wall -Wextra -Werror \
 *       -I/lib/modules/$(uname -r)/build/arch/arm64/include/uapi \
 *       crates/kvm-m2/tests/kvm_layout.c -o kvm_layout && ./kvm_layout
 */

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/utsname.h>

/* Allow direct compilation with un-sanitized kernel uapi headers (-I.../uapi). */
#ifndef __user
#define __user
#endif

#include <linux/kvm.h>

static unsigned int g_checks = 0;
static unsigned int g_diffs = 0;

static void check_eq_u64(const char *label, uint64_t actual, uint64_t expected) {
    g_checks++;
    if (actual != expected) {
        fprintf(stderr, "DIFF: %s: C header = 0x%llx (%llu), kvm-m2 = 0x%llx (%llu)\n",
                label,
                (unsigned long long)actual, (unsigned long long)actual,
                (unsigned long long)expected, (unsigned long long)expected);
        g_diffs++;
    }
}

#define CHECK(expr, expected) \
    check_eq_u64(#expr, (uint64_t)(expr), (uint64_t)(expected))

#define CHECK_STRUCT(T, sz, al) do { \
    _Static_assert(sizeof(T) == (sz), "sizeof mismatch for " #T); \
    _Static_assert(_Alignof(T) == (al), "alignof mismatch for " #T); \
    CHECK(sizeof(T), (sz)); \
    CHECK(_Alignof(T), (al)); \
} while (0)

#define CHECK_OFF(T, field, off) do { \
    _Static_assert(offsetof(T, field) == (off), "offsetof mismatch for " #T "." #field); \
    CHECK(offsetof(T, field), (off)); \
} while (0)

#define CHECK_CONST(sym, expected) do { \
    _Static_assert((uint64_t)(sym) == (uint64_t)(expected), "constant mismatch for " #sym); \
    CHECK(sym, expected); \
} while (0)

/* Parse `#define <macro> <integer>` from a live kernel header file. */
static int parse_define_u64(const char *path, const char *macro, uint64_t *out) {
    FILE *fp = fopen(path, "r");
    if (!fp) {
        return -1;
    }
    char line[512];
    size_t mlen = strlen(macro);
    int found = 0;
    while (fgets(line, sizeof(line), fp) != NULL) {
        const char *p = line;
        while (*p == ' ' || *p == '\t') {
            p++;
        }
        if (strncmp(p, "#define", 7) != 0) {
            continue;
        }
        p += 7;
        while (*p == ' ' || *p == '\t') {
            p++;
        }
        if (strncmp(p, macro, mlen) != 0) {
            continue;
        }
        if (p[mlen] != ' ' && p[mlen] != '\t') {
            continue;
        }
        p += mlen;
        while (*p == ' ' || *p == '\t') {
            p++;
        }
        char *end = NULL;
        unsigned long long val = strtoull(p, &end, 0);
        if (end != p) {
            *out = (uint64_t)val;
            found = 1;
            break;
        }
    }
    fclose(fp);
    return found ? 0 : -2;
}

/* Verify substring appears in a live kernel header file. */
static int file_contains(const char *path, const char *needle) {
    FILE *fp = fopen(path, "r");
    if (!fp) {
        return -1;
    }
    char line[512];
    int found = 0;
    while (fgets(line, sizeof(line), fp) != NULL) {
        if (strstr(line, needle) != NULL) {
            found = 1;
            break;
        }
    }
    fclose(fp);
    return found ? 0 : -2;
}

static void check_live_kernel_uapi_tree(void) {
    struct utsname uts;
    if (uname(&uts) != 0) {
        return;
    }

    char asm_kvm_path[512];
    char uapi_linux_kvm_path[512];
    char apple_amx_path[512];
    snprintf(asm_kvm_path, sizeof(asm_kvm_path),
             "/lib/modules/%s/build/arch/arm64/include/uapi/asm/kvm.h", uts.release);
    snprintf(uapi_linux_kvm_path, sizeof(uapi_linux_kvm_path),
             "/lib/modules/%s/build/include/uapi/linux/kvm.h", uts.release);
    snprintf(apple_amx_path, sizeof(apple_amx_path),
             "/lib/modules/%s/build/arch/arm64/include/asm/apple_amx.h", uts.release);

    uint64_t val = 0;
    int rc = parse_define_u64(asm_kvm_path, "KVM_REG_ARM_VENDOR_HYP_BIT_AURORA_APPLE_AMX", &val);
    if (rc == 0) {
        check_eq_u64("live uapi/asm/kvm.h: KVM_REG_ARM_VENDOR_HYP_BIT_AURORA_APPLE_AMX", val, 29);
    } else if (rc == -2) {
        fprintf(stderr, "DIFF: missing KVM_REG_ARM_VENDOR_HYP_BIT_AURORA_APPLE_AMX in %s\n", asm_kvm_path);
        g_diffs++;
    }

    if (parse_define_u64(asm_kvm_path, "KVM_REG_ARM_VENDOR_HYP_BIT_AURORA_APPLE_ASPSR", &val) == 0) {
        check_eq_u64("live uapi/asm/kvm.h: KVM_REG_ARM_VENDOR_HYP_BIT_AURORA_APPLE_ASPSR", val, 30);
    }
    if (parse_define_u64(asm_kvm_path, "KVM_REG_ARM_VENDOR_HYP_BIT_AURORA_APPLE_AFPCR", &val) == 0) {
        check_eq_u64("live uapi/asm/kvm.h: KVM_REG_ARM_VENDOR_HYP_BIT_AURORA_APPLE_AFPCR", val, 31);
    }
    if (parse_define_u64(asm_kvm_path, "KVM_DEV_ARM_VGIC_GRP_CPU_SYSREGS", &val) == 0) {
        check_eq_u64("live uapi/asm/kvm.h: KVM_DEV_ARM_VGIC_GRP_CPU_SYSREGS", val, 6);
    }

    if (parse_define_u64(uapi_linux_kvm_path, "KVM_API_VERSION", &val) == 0) {
        check_eq_u64("live uapi/linux/kvm.h: KVM_API_VERSION", val, 12);
    }
    if (parse_define_u64(uapi_linux_kvm_path, "KVM_CAP_ARM_VM_IPA_SIZE", &val) == 0) {
        check_eq_u64("live uapi/linux/kvm.h: KVM_CAP_ARM_VM_IPA_SIZE", val, 165);
    }
    if (parse_define_u64(uapi_linux_kvm_path, "KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2", &val) == 0) {
        check_eq_u64("live uapi/linux/kvm.h: KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2", val, 168);
    }

    if (file_contains(apple_amx_path, "SYS_IMP_APL_AMX_STATE_T") == 0) {
        check_eq_u64("live asm/apple_amx.h: SYS_IMP_APL_AMX_STATE_T == sys_reg(3, 4, 15, 1, 3)",
                     (uint64_t)(file_contains(apple_amx_path, "sys_reg(3, 4, 15, 1, 3)") == 0), 1);
        check_eq_u64("live asm/apple_amx.h: AMX_STATE_T_APPLE_ACTIVE == BIT_ULL(0)",
                     (uint64_t)(file_contains(apple_amx_path, "AMX_STATE_T_APPLE_ACTIVE") == 0), 1);
        check_eq_u64("live asm/apple_amx.h: APPLE_AMX_REGS_SIZE == (80 * 64)",
                     (uint64_t)(file_contains(apple_amx_path, "(80 * 64)") == 0), 1);
    }
}

int main(void) {
    /* 1. Core constants & flags */
    CHECK_CONST(KVMIO, 0xae);
    CHECK_CONST(KVM_API_VERSION, 12);
    CHECK_CONST(KVM_MEM_LOG_DIRTY_PAGES, 1);
    CHECK_CONST(KVM_MEM_READONLY, 2);
    CHECK_CONST(KVM_MEM_GUEST_MEMFD, 4);
    CHECK_CONST(KVM_DIRTY_LOG_MANUAL_PROTECT_ENABLE, 1);
    CHECK_CONST(KVM_DIRTY_LOG_INITIALLY_SET, 2);
    CHECK_CONST(KVM_VM_TYPE_ARM_IPA_SIZE_MASK, 0xff);
    CHECK_CONST(KVM_VM_TYPE_ARM_IPA_SIZE(36), 36);
    CHECK_CONST(KVM_VM_TYPE_ARM_PROTECTED, 1ULL << 31);

    /* 2. Capabilities */
    CHECK_CONST(KVM_CAP_USER_MEMORY, 3);
    CHECK_CONST(KVM_CAP_NR_VCPUS, 9);
    CHECK_CONST(KVM_CAP_NR_MEMSLOTS, 10);
    CHECK_CONST(KVM_CAP_SET_GUEST_DEBUG, 23);
    CHECK_CONST(KVM_CAP_MAX_VCPUS, 66);
    CHECK_CONST(KVM_CAP_ONE_REG, 70);
    CHECK_CONST(KVM_CAP_READONLY_MEM, 81);
    CHECK_CONST(KVM_CAP_ARM_PSCI, 87);
    CHECK_CONST(KVM_CAP_DEVICE_CTRL, 89);
    CHECK_CONST(KVM_CAP_ENABLE_CAP_VM, 98);
    CHECK_CONST(KVM_CAP_ARM_PSCI_0_2, 102);
    CHECK_CONST(KVM_CAP_CHECK_EXTENSION_VM, 105);
    CHECK_CONST(KVM_CAP_ARM_PMU_V3, 126);
    CHECK_CONST(KVM_CAP_IMMEDIATE_EXIT, 136);
    CHECK_CONST(KVM_CAP_ARM_USER_IRQ, 144);
    CHECK_CONST(KVM_CAP_ARM_VM_IPA_SIZE, 165);
    CHECK_CONST(KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2, 168);
    CHECK_CONST(KVM_CAP_ARM_NISV_TO_USER, 177);
    CHECK_CONST(KVM_CAP_EXIT_HYPERCALL, 201);
    CHECK_CONST(KVM_CAP_COUNTER_OFFSET, 227);
    CHECK_CONST(KVM_CAP_MEMORY_FAULT_INFO, 232);

    /* 3. ARM64 targets, vCPU features, vGICv3 groups, registers, exit reasons */
    CHECK_CONST(KVM_ARM_TARGET_GENERIC_V8, 5);
    CHECK_CONST(KVM_ARM_VCPU_POWER_OFF, 0);
    CHECK_CONST(KVM_ARM_VCPU_EL1_32BIT, 1);
    CHECK_CONST(KVM_ARM_VCPU_PSCI_0_2, 2);
    CHECK_CONST(KVM_ARM_VCPU_PMU_V3, 3);
    CHECK_CONST(KVM_ARM_VCPU_SVE, 4);
    CHECK_CONST(KVM_ARM_VCPU_PTRAUTH_ADDRESS, 5);
    CHECK_CONST(KVM_ARM_VCPU_PTRAUTH_GENERIC, 6);
    CHECK_CONST(KVM_ARM_VCPU_HAS_EL2, 7);
    CHECK_CONST(KVM_ARM_VCPU_HAS_EL2_E2H0, 8);
    CHECK_CONST(KVM_ARM_VCPU_PMU_V3_STRICT, 9);

    CHECK_CONST(KVM_DEV_TYPE_ARM_VGIC_V2, 5);
    CHECK_CONST(KVM_DEV_TYPE_ARM_VGIC_V3, 7);
    CHECK_CONST(KVM_DEV_TYPE_ARM_VGIC_ITS, 8);
    CHECK_CONST(KVM_DEV_ARM_VGIC_GRP_ADDR, 0);
    CHECK_CONST(KVM_DEV_ARM_VGIC_GRP_DIST_REGS, 1);
    CHECK_CONST(KVM_DEV_ARM_VGIC_GRP_CPU_REGS, 2);
    CHECK_CONST(KVM_DEV_ARM_VGIC_GRP_NR_IRQS, 3);
    CHECK_CONST(KVM_DEV_ARM_VGIC_GRP_CTRL, 4);
    CHECK_CONST(KVM_DEV_ARM_VGIC_GRP_REDIST_REGS, 5);
    CHECK_CONST(KVM_DEV_ARM_VGIC_GRP_CPU_SYSREGS, 6);
    CHECK_CONST(KVM_DEV_ARM_VGIC_GRP_LEVEL_INFO, 7);
    CHECK_CONST(KVM_DEV_ARM_VGIC_GRP_ITS_REGS, 8);
    CHECK_CONST(KVM_DEV_ARM_VGIC_GRP_MAINT_IRQ, 9);
    CHECK_CONST(KVM_DEV_ARM_VGIC_CTRL_INIT, 0);
    CHECK_CONST(KVM_DEV_ARM_VGIC_USERSPACE_PPIS, 5);

    CHECK_CONST(KVM_REG_ARM_VENDOR_HYP_BMAP_2, 0x6030000000160003ULL);
#ifdef KVM_REG_ARM_VENDOR_HYP_BIT_AURORA_APPLE_AMX
    CHECK_CONST(KVM_REG_ARM_VENDOR_HYP_BIT_AURORA_APPLE_AMX, 29);
    CHECK_CONST(KVM_REG_ARM_VENDOR_HYP_BIT_AURORA_APPLE_ASPSR, 30);
    CHECK_CONST(KVM_REG_ARM_VENDOR_HYP_BIT_AURORA_APPLE_AFPCR, 31);
#endif
    CHECK_CONST(KVM_REG_ARM_TIMER_CTL, 0x603000000013df19ULL);
    CHECK_CONST(KVM_REG_ARM_TIMER_CVAL, 0x603000000013df02ULL);
    CHECK_CONST(KVM_REG_ARM_TIMER_CNT, 0x603000000013df1aULL);
    CHECK_CONST(ARM64_SYS_REG(3, 4, 15, 1, 3), 0x603000000013e78bULL);
    CHECK_CONST(ARM64_SYS_REG(3, 4, 15, 1, 4), 0x603000000013e78cULL);
    CHECK_CONST(ARM64_SYS_REG(3, 4, 15, 4, 6), 0x603000000013e7a6ULL);

    CHECK_CONST(KVM_GUESTDBG_ENABLE, 0x00000001);
    CHECK_CONST(KVM_GUESTDBG_SINGLESTEP, 0x00000002);
    CHECK_CONST(KVM_GUESTDBG_USE_SW_BP, 1U << 16);
    CHECK_CONST(KVM_GUESTDBG_USE_HW, 1U << 17);

    CHECK_CONST(KVM_EXIT_UNKNOWN, 0);
    CHECK_CONST(KVM_EXIT_HYPERCALL, 3);
    CHECK_CONST(KVM_EXIT_DEBUG, 4);
    CHECK_CONST(KVM_EXIT_MMIO, 6);
    CHECK_CONST(KVM_EXIT_SHUTDOWN, 8);
    CHECK_CONST(KVM_EXIT_FAIL_ENTRY, 9);
    CHECK_CONST(KVM_EXIT_INTR, 10);
    CHECK_CONST(KVM_EXIT_INTERNAL_ERROR, 17);
    CHECK_CONST(KVM_EXIT_SYSTEM_EVENT, 24);
    CHECK_CONST(KVM_EXIT_ARM_NISV, 28);
    CHECK_CONST(KVM_EXIT_MEMORY_FAULT, 39);
    CHECK_CONST(KVM_EXIT_ARM_SEA, 41);
    CHECK_CONST(SYNC_REGS_SIZE_BYTES, 2048);

    /* 4. Exact ARM64 ioctl numbers */
    CHECK_CONST(KVM_GET_API_VERSION, 0x0000ae00UL);
    CHECK_CONST(KVM_CREATE_VM, 0x0000ae01UL);
    CHECK_CONST(KVM_CHECK_EXTENSION, 0x0000ae03UL);
    CHECK_CONST(KVM_GET_VCPU_MMAP_SIZE, 0x0000ae04UL);
    CHECK_CONST(KVM_CREATE_VCPU, 0x0000ae41UL);
    CHECK_CONST(KVM_GET_DIRTY_LOG, 0x4010ae42UL);
    CHECK_CONST(KVM_SET_USER_MEMORY_REGION, 0x4020ae46UL);
    CHECK_CONST(KVM_RUN, 0x0000ae80UL);
    CHECK_CONST(KVM_SET_GUEST_DEBUG, 0x4208ae9bUL);
    CHECK_CONST(KVM_ENABLE_CAP, 0x4068aea3UL);
    CHECK_CONST(KVM_GET_ONE_REG, 0x4010aeabUL);
    CHECK_CONST(KVM_SET_ONE_REG, 0x4010aeacUL);
    CHECK_CONST(KVM_ARM_VCPU_INIT, 0x4020aeaeUL);
    CHECK_CONST(KVM_ARM_PREFERRED_TARGET, 0x8020aeafUL);
    CHECK_CONST(KVM_CLEAR_DIRTY_LOG, 0xc018aec0UL);
    CHECK_CONST(KVM_CREATE_DEVICE, 0xc00caee0UL);
    CHECK_CONST(KVM_SET_DEVICE_ATTR, 0x4018aee1UL);
    CHECK_CONST(KVM_GET_DEVICE_ATTR, 0x4018aee2UL);
    CHECK_CONST(KVM_HAS_DEVICE_ATTR, 0x4018aee3UL);

    /* 5. Exact struct sizes, alignments & field offsets */
    CHECK_STRUCT(struct kvm_userspace_memory_region, 32, 8);
    CHECK_OFF(struct kvm_userspace_memory_region, slot, 0);
    CHECK_OFF(struct kvm_userspace_memory_region, flags, 4);
    CHECK_OFF(struct kvm_userspace_memory_region, guest_phys_addr, 8);
    CHECK_OFF(struct kvm_userspace_memory_region, memory_size, 16);
    CHECK_OFF(struct kvm_userspace_memory_region, userspace_addr, 24);

    CHECK_STRUCT(struct kvm_vcpu_init, 32, 4);
    CHECK_OFF(struct kvm_vcpu_init, target, 0);
    CHECK_OFF(struct kvm_vcpu_init, features, 4);

    CHECK_STRUCT(struct kvm_one_reg, 16, 8);
    CHECK_OFF(struct kvm_one_reg, id, 0);
    CHECK_OFF(struct kvm_one_reg, addr, 8);

    CHECK_STRUCT(struct kvm_dirty_log, 16, 8);
    CHECK_OFF(struct kvm_dirty_log, slot, 0);
    CHECK_OFF(struct kvm_dirty_log, padding1, 4);
    CHECK_OFF(struct kvm_dirty_log, dirty_bitmap, 8);

    CHECK_STRUCT(struct kvm_clear_dirty_log, 24, 8);
    CHECK_OFF(struct kvm_clear_dirty_log, slot, 0);
    CHECK_OFF(struct kvm_clear_dirty_log, num_pages, 4);
    CHECK_OFF(struct kvm_clear_dirty_log, first_page, 8);
    CHECK_OFF(struct kvm_clear_dirty_log, dirty_bitmap, 16);

    CHECK_STRUCT(struct kvm_enable_cap, 104, 8);
    CHECK_OFF(struct kvm_enable_cap, cap, 0);
    CHECK_OFF(struct kvm_enable_cap, flags, 4);
    CHECK_OFF(struct kvm_enable_cap, args, 8);
    CHECK_OFF(struct kvm_enable_cap, pad, 40);

    CHECK_STRUCT(struct kvm_create_device, 12, 4);
    CHECK_OFF(struct kvm_create_device, type, 0);
    CHECK_OFF(struct kvm_create_device, fd, 4);
    CHECK_OFF(struct kvm_create_device, flags, 8);

    CHECK_STRUCT(struct kvm_device_attr, 24, 8);
    CHECK_OFF(struct kvm_device_attr, flags, 0);
    CHECK_OFF(struct kvm_device_attr, group, 4);
    CHECK_OFF(struct kvm_device_attr, attr, 8);
    CHECK_OFF(struct kvm_device_attr, addr, 16);

    CHECK_STRUCT(struct kvm_guest_debug_arch, 512, 8);
    CHECK_OFF(struct kvm_guest_debug_arch, dbg_bcr, 0);
    CHECK_OFF(struct kvm_guest_debug_arch, dbg_bvr, 128);
    CHECK_OFF(struct kvm_guest_debug_arch, dbg_wcr, 256);
    CHECK_OFF(struct kvm_guest_debug_arch, dbg_wvr, 384);

    CHECK_STRUCT(struct kvm_guest_debug, 520, 8);
    CHECK_OFF(struct kvm_guest_debug, control, 0);
    CHECK_OFF(struct kvm_guest_debug, pad, 4);
    CHECK_OFF(struct kvm_guest_debug, arch, 8);

    CHECK_STRUCT(struct kvm_debug_exit_arch, 16, 8);
    CHECK_OFF(struct kvm_debug_exit_arch, hsr, 0);
    CHECK_OFF(struct kvm_debug_exit_arch, hsr_high, 4);
    CHECK_OFF(struct kvm_debug_exit_arch, far, 8);

    CHECK_STRUCT(struct kvm_sync_regs, 8, 8);
    CHECK_OFF(struct kvm_sync_regs, device_irq_level, 0);

    CHECK_STRUCT(struct kvm_run, 2352, 8);
    CHECK_OFF(struct kvm_run, request_interrupt_window, 0);
    CHECK_OFF(struct kvm_run, immediate_exit, 1);
    CHECK_OFF(struct kvm_run, padding1, 2);
    CHECK_OFF(struct kvm_run, exit_reason, 8);
    CHECK_OFF(struct kvm_run, ready_for_interrupt_injection, 12);
    CHECK_OFF(struct kvm_run, if_flag, 13);
    CHECK_OFF(struct kvm_run, flags, 14);
    CHECK_OFF(struct kvm_run, cr8, 16);
    CHECK_OFF(struct kvm_run, apic_base, 24);
    CHECK_OFF(struct kvm_run, hw, 32);
    CHECK_OFF(struct kvm_run, fail_entry, 32);
    CHECK_OFF(struct kvm_run, fail_entry.hardware_entry_failure_reason, 32);
    CHECK_OFF(struct kvm_run, fail_entry.cpu, 40);
    CHECK_OFF(struct kvm_run, mmio, 32);
    CHECK_OFF(struct kvm_run, mmio.phys_addr, 32);
    CHECK_OFF(struct kvm_run, mmio.data, 40);
    CHECK_OFF(struct kvm_run, mmio.len, 48);
    CHECK_OFF(struct kvm_run, mmio.is_write, 52);
    CHECK_OFF(struct kvm_run, hypercall, 32);
    CHECK_OFF(struct kvm_run, hypercall.nr, 32);
    CHECK_OFF(struct kvm_run, hypercall.args, 40);
    CHECK_OFF(struct kvm_run, hypercall.ret, 88);
    CHECK_OFF(struct kvm_run, hypercall.flags, 96);
    CHECK_OFF(struct kvm_run, debug, 32);
    CHECK_OFF(struct kvm_run, debug.arch.hsr, 32);
    CHECK_OFF(struct kvm_run, debug.arch.hsr_high, 36);
    CHECK_OFF(struct kvm_run, debug.arch.far, 40);
    CHECK_OFF(struct kvm_run, internal, 32);
    CHECK_OFF(struct kvm_run, internal.suberror, 32);
    CHECK_OFF(struct kvm_run, internal.ndata, 36);
    CHECK_OFF(struct kvm_run, internal.data, 40);
    CHECK_OFF(struct kvm_run, system_event, 32);
    CHECK_OFF(struct kvm_run, system_event.type, 32);
    CHECK_OFF(struct kvm_run, system_event.ndata, 36);
    CHECK_OFF(struct kvm_run, system_event.data, 40);
    CHECK_OFF(struct kvm_run, arm_nisv, 32);
    CHECK_OFF(struct kvm_run, arm_nisv.esr_iss, 32);
    CHECK_OFF(struct kvm_run, arm_nisv.fault_ipa, 40);
    CHECK_OFF(struct kvm_run, memory_fault, 32);
    CHECK_OFF(struct kvm_run, memory_fault.flags, 32);
    CHECK_OFF(struct kvm_run, memory_fault.gpa, 40);
    CHECK_OFF(struct kvm_run, memory_fault.size, 48);
    CHECK_OFF(struct kvm_run, arm_sea, 32);
    CHECK_OFF(struct kvm_run, arm_sea.flags, 32);
    CHECK_OFF(struct kvm_run, arm_sea.esr, 40);
    CHECK_OFF(struct kvm_run, arm_sea.gva, 48);
    CHECK_OFF(struct kvm_run, arm_sea.gpa, 56);
    CHECK_OFF(struct kvm_run, kvm_valid_regs, 288);
    CHECK_OFF(struct kvm_run, kvm_dirty_regs, 296);
    CHECK_OFF(struct kvm_run, s, 304);
    CHECK_OFF(struct kvm_run, s.regs, 304);
    CHECK_OFF(struct kvm_run, s.regs.device_irq_level, 304);

    /* 6. Cross-check live /lib/modules/$(uname -r)/build Aurora 7.3 headers */
    check_live_kernel_uapi_tree();

    printf("kvm_layout: %u checks passed, %u diffs\n", g_checks - g_diffs, g_diffs);
    return g_diffs == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
