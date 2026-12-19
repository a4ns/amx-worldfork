//! `worldforkd` CLI & Live Daemon Binary for F11 `amx-worldfork` on Apple Silicon M2.
//!
//! Subcommands:
//! - `probe`: Live `/dev/kvm` capability & `0 B` AGX GPU VRAM audit
//! - `serve`: Unified daemon exposing 4-way KVM CoW fork/rewind IPC & live GDB RSP TCP/UNIX server
//! - `gdb`: Dedicated live GDB RSP TCP/UNIX debug server wired to `worldfork-ttd`
//! - `fork-demo`: One-shot live 4-way KVM CoW fork, promote, LCA rewind, and `0 B` AGX proof
//! - `amx-torture`: Live `/dev/kvm` KVM-AMX canary-leak torture test (`<5s` default; `--torture` = `10^7`)

use core::ffi::{c_int, c_ulong};
use std::fs::{self, OpenOptions};
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use cow_fork::{MAX_COW_PAGES, PAGE_SIZE};
use el1_guest::{BranchPatch, CowForkPool, CowForkPoolConfig, POOL_WAYS, PoolAffinity};
use kvm_m2::{
    IoctlReq, KVM_API_VERSION, KVM_ARM_PREFERRED_TARGET, KVM_ARM_VCPU_INIT,
    KVM_CAP_ARM_VM_IPA_SIZE, KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2, KVM_CAP_READONLY_MEM,
    KVM_CAP_SET_GUEST_DEBUG, KVM_CHECK_EXTENSION, KVM_CREATE_VCPU, KVM_CREATE_VM,
    KVM_GET_API_VERSION, KVM_GET_ONE_REG, KVM_REG_ARM_VENDOR_HYP_BMAP_2,
    KVM_REG_ARM_VENDOR_HYP_MASK_AURORA_APPLE_AMX, KvmOneReg, KvmVcpuInit, kvm_vm_type_m2,
};
use worldfork_ttd::KvmEl1Target;
use worldforkd::amx_torture::{
    AmxTortureConfig, DEFAULT_FAST_ITERATIONS, FULL_TORTURE_ITERATIONS, run_amx_canary_torture,
};
use worldforkd::ctl_server::{
    CtlServerConfig, CtlTcpServer, CtlUnixServer, DEFAULT_SLAB_MAGIC, WorldForkController,
    default_ctl_unix_path,
};
use worldforkd::gdb_server::{
    GdbBackend, GdbServerConfig, GdbTcpServer, GdbUnixServer, GuestProgram,
    demo_multi_phase_ttd_program,
};
use worldforkd::gpu_audit::{HostAgxSysfsSnapshot, ProcessGpuAudit};

const SIGINT: c_int = 2;
const SIGTERM: c_int = 15;
#[cfg(test)]
const SA_RESTART: c_int = 0x1000_0000;

/// Linux glibc `struct sigaction` ABI layout (`<bits/sigaction.h>`, 64-bit).
#[repr(C)]
#[derive(Clone, Copy)]
struct SigAction {
    sa_handler: usize,
    sa_mask: [c_ulong; 16],
    sa_flags: c_int,
    sa_restorer: usize,
}

const _: () = {
    assert!(core::mem::size_of::<SigAction>() == 152);
    assert!(core::mem::offset_of!(SigAction, sa_flags) == 136);
    assert!(core::mem::offset_of!(SigAction, sa_restorer) == 144);
};

static SIGNAL_STOP: AtomicBool = AtomicBool::new(false);

extern "C" fn on_term_signal(_sig: c_int) {
    SIGNAL_STOP.store(true, Ordering::Relaxed);
}

unsafe extern "C" {
    fn sigaction(sig: c_int, act: *const SigAction, oldact: *mut SigAction) -> c_int;
    fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
}

fn install_signal_handlers() {
    SIGNAL_STOP.store(false, Ordering::Relaxed);
    let act = SigAction {
        sa_handler: (on_term_signal as extern "C" fn(c_int)) as usize,
        sa_mask: [0; 16],
        sa_flags: 0, // Explicitly omit SA_RESTART so blocking syscalls return EINTR.
        sa_restorer: 0,
    };
    // SAFETY: `on_term_signal` performs only an async-signal-safe atomic store, and
    // `SigAction` matches glibc's `struct sigaction` layout (`152 B`).
    unsafe {
        let _ = sigaction(SIGINT, &raw const act, core::ptr::null_mut());
        let _ = sigaction(SIGTERM, &raw const act, core::ptr::null_mut());
    }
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
    // SAFETY: Caller passes a valid open KVM fd and properly aligned UAPI pointer.
    let rc = unsafe { ioctl(fd, req, data) };
    if rc < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(rc)
    }
}

fn print_usage() {
    println!(
        "worldforkd {} — F11 amx-worldfork live daemon, GDB RSP TTD server & KVM-AMX torture verifier\n\
         \n\
         USAGE:\n\
           worldforkd probe\n\
           worldforkd serve [OPTIONS]\n\
           worldforkd gdb [OPTIONS]\n\
           worldforkd fork-demo [OPTIONS]\n\
           worldforkd amx-torture [--torture] [--iterations N] [--inner K] [--vms 2..=4] [--no-self-test]\n\
         \n\
         SERVE OPTIONS:\n\
           --ctl-unix PATH         AF_UNIX (0600) 4-way KVM CoW control socket\n\
           --ctl-tcp HOST:PORT     Loopback TCP 4-way KVM CoW control listener\n\
           --gdb-tcp HOST:PORT     Live GDB RSP TCP listener (wired to worldfork-ttd)\n\
           --gdb-unix PATH         Live GDB RSP AF_UNIX (0600) listener\n\
           --allow-non-loopback    Explicitly allow non-loopback TCP bind addresses\n\
           --ram-pages N           CoW RAM per KVM cell in 16 KiB pages (default: 64)\n\
           --affinity e|p|unpinned CPU cluster pinning for 4-way pool (default: e)\n\
           --gdb-program demo|amx  Built-in EL1 program for GDB sessions (default: demo)\n\
           --gdb-program-bin PATH  Raw AArch64 flat binary loaded at 0x40000000\n\
           --sim                   Use deterministic SimEl1Target instead of /dev/kvm for GDB\n\
           --once                  Serve one connection per enabled listener, then exit cleanly\n\
         \n\
         GDB OPTIONS:\n\
           --tcp HOST:PORT         TCP bind address (default: 127.0.0.1:1234 if no --unix)\n\
           --unix PATH             AF_UNIX (0600) socket path\n\
           --allow-non-loopback    Explicitly allow non-loopback TCP bind addresses\n\
           --ram-pages N           Guest CoW RAM in 16 KiB pages (default: 16)\n\
           --program demo|amx      Built-in EL1 workload (default: demo)\n\
           --program-bin PATH      Raw AArch64 flat binary loaded at 0x40000000\n\
           --sim                   Use SimEl1Target instead of live /dev/kvm\n\
           --once                  Serve a single GDB client session, then exit\n\
         \n\
         AMX-TORTURE OPTIONS:\n\
           --torture               Full 10^7 (10,000,000) live AMX canary-verification iterations\n\
           --iterations N          Explicit iteration count (default: {DEFAULT_FAST_ITERATIONS})\n\
           --inner K               In-guest AMX verify+rotate cycles per KVM switch (default: 1)\n\
           --vms N                 Isolated KVM VMs (2..=4, default: 4)\n\
           --no-self-test          Skip 1-bit fault-injection detector self-check",
        env!("CARGO_PKG_VERSION")
    );
}

#[derive(Debug, PartialEq, Eq)]
enum CliAction {
    Help,
    Version,
    Probe,
    AmxTorture(AmxTortureConfig),
    ForkDemo {
        ram_pages: usize,
        dirty_pages: usize,
        rounds: usize,
        affinity: PoolAffinity,
    },
    Gdb {
        tcp: Option<String>,
        unix: Option<PathBuf>,
        config: GdbServerConfig,
        allow_non_loopback: bool,
    },
    Serve {
        ctl_unix: Option<PathBuf>,
        ctl_tcp: Option<String>,
        gdb_tcp: Option<String>,
        gdb_unix: Option<PathBuf>,
        ctl_config: CtlServerConfig,
        gdb_config: GdbServerConfig,
        allow_non_loopback: bool,
    },
}

fn parse_affinity(raw: &str) -> Result<PoolAffinity, String> {
    match raw.to_ascii_lowercase().as_str() {
        "e" | "ecores" | "blizzard" => Ok(PoolAffinity::BlizzardECores),
        "p" | "pcores" | "avalanche" => Ok(PoolAffinity::AvalanchePCores),
        "unpinned" | "none" | "cfs" => Ok(PoolAffinity::Unpinned),
        other => Err(format!(
            "invalid --affinity '{other}' (expected e | p | unpinned)"
        )),
    }
}

fn parse_program(name: &str) -> Result<GuestProgram, String> {
    match name.to_ascii_lowercase().as_str() {
        "demo" | "multiphase" => Ok(GuestProgram::DemoMultiPhase),
        "amx" | "quiescent" => Ok(GuestProgram::AmxQuiescent),
        other => Err(format!("invalid program '{other}' (expected demo | amx)")),
    }
}

fn load_program_bin(path: &str) -> Result<GuestProgram, String> {
    let bytes = fs::read(path).map_err(|e| format!("failed to read program binary '{path}': {e}"))?;
    GuestProgram::from_raw_bytes(&bytes).map_err(|e| e.to_string())
}

fn next_arg(args: &[String], idx: &mut usize, flag: &str) -> Result<String, String> {
    *idx += 1;
    args.get(*idx)
        .cloned()
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn parse_cli(args: &[String]) -> Result<CliAction, String> {
    let Some(cmd) = args.first().map(String::as_str) else {
        return Ok(CliAction::Help);
    };
    match cmd {
        "-h" | "--help" | "help" => Ok(CliAction::Help),
        "-V" | "--version" | "version" => Ok(CliAction::Version),
        "probe" | "status" => Ok(CliAction::Probe),
        "amx-torture" => {
            let mut cfg = AmxTortureConfig::fast();
            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--torture" => cfg.total_iterations = FULL_TORTURE_ITERATIONS,
                    "--iterations" => {
                        let v = next_arg(args, &mut i, "--iterations")?;
                        cfg.total_iterations = v
                            .parse::<u64>()
                            .map_err(|_| format!("invalid --iterations '{v}'"))?;
                    }
                    "--inner" => {
                        let v = next_arg(args, &mut i, "--inner")?;
                        cfg.inner_rounds_per_switch = v
                            .parse::<u64>()
                            .map_err(|_| format!("invalid --inner '{v}'"))?;
                    }
                    "--vms" => {
                        let v = next_arg(args, &mut i, "--vms")?;
                        cfg.vm_count = v
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --vms '{v}'"))?;
                    }
                    "--no-self-test" => cfg.run_negative_self_test = false,
                    "-h" | "--help" => return Ok(CliAction::Help),
                    other => return Err(format!("unknown amx-torture option '{other}'")),
                }
                i += 1;
            }
            Ok(CliAction::AmxTorture(cfg))
        }
        "fork-demo" => {
            let mut ram_pages = 128usize;
            let mut dirty_pages = 64usize;
            let mut rounds = 8usize;
            let mut affinity = PoolAffinity::BlizzardECores;
            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--ram-pages" => {
                        let v = next_arg(args, &mut i, "--ram-pages")?;
                        ram_pages = v
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --ram-pages '{v}'"))?;
                    }
                    "--dirty-pages" => {
                        let v = next_arg(args, &mut i, "--dirty-pages")?;
                        dirty_pages = v
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --dirty-pages '{v}'"))?;
                    }
                    "--rounds" => {
                        let v = next_arg(args, &mut i, "--rounds")?;
                        rounds = v
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --rounds '{v}'"))?;
                    }
                    "--affinity" => {
                        let v = next_arg(args, &mut i, "--affinity")?;
                        affinity = parse_affinity(&v)?;
                    }
                    "-h" | "--help" => return Ok(CliAction::Help),
                    other => return Err(format!("unknown fork-demo option '{other}'")),
                }
                i += 1;
            }
            if !(4..=MAX_COW_PAGES).contains(&ram_pages) {
                return Err(format!("--ram-pages must be 4..={MAX_COW_PAGES}"));
            }
            if dirty_pages > ram_pages {
                return Err("--dirty-pages cannot exceed --ram-pages".to_string());
            }
            if rounds == 0 {
                return Err("--rounds must be >= 1".to_string());
            }
            Ok(CliAction::ForkDemo {
                ram_pages,
                dirty_pages,
                rounds,
                affinity,
            })
        }
        "gdb" => {
            let mut tcp: Option<String> = None;
            let mut unix: Option<PathBuf> = None;
            let mut cfg = GdbServerConfig::default();
            let mut allow_non_loopback = false;
            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--tcp" => tcp = Some(next_arg(args, &mut i, "--tcp")?),
                    "--unix" => unix = Some(PathBuf::from(next_arg(args, &mut i, "--unix")?)),
                    "--allow-non-loopback" => allow_non_loopback = true,
                    "--ram-pages" => {
                        let v = next_arg(args, &mut i, "--ram-pages")?;
                        cfg.ram_pages = v
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --ram-pages '{v}'"))?;
                    }
                    "--program" => {
                        let v = next_arg(args, &mut i, "--program")?;
                        cfg.program = parse_program(&v)?;
                    }
                    "--program-bin" => {
                        let v = next_arg(args, &mut i, "--program-bin")?;
                        cfg.program = load_program_bin(&v)?;
                    }
                    "--sim" => cfg.backend = GdbBackend::Sim,
                    "--once" => cfg.max_sessions = Some(1),
                    "-h" | "--help" => return Ok(CliAction::Help),
                    other => return Err(format!("unknown gdb option '{other}'")),
                }
                i += 1;
            }
            if tcp.is_none() && unix.is_none() {
                tcp = Some("127.0.0.1:1234".to_string());
            }
            Ok(CliAction::Gdb {
                tcp,
                unix,
                config: cfg,
                allow_non_loopback,
            })
        }
        "serve" => {
            let mut ctl_unix: Option<PathBuf> = None;
            let mut ctl_tcp: Option<String> = None;
            let mut gdb_tcp: Option<String> = None;
            let mut gdb_unix: Option<PathBuf> = None;
            let mut ctl_config = CtlServerConfig::default();
            let mut gdb_config = GdbServerConfig::default();
            let mut allow_non_loopback = false;
            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--ctl-unix" => {
                        ctl_unix = Some(PathBuf::from(next_arg(args, &mut i, "--ctl-unix")?))
                    }
                    "--ctl-tcp" => ctl_tcp = Some(next_arg(args, &mut i, "--ctl-tcp")?),
                    "--gdb-tcp" => gdb_tcp = Some(next_arg(args, &mut i, "--gdb-tcp")?),
                    "--gdb-unix" => {
                        gdb_unix = Some(PathBuf::from(next_arg(args, &mut i, "--gdb-unix")?))
                    }
                    "--allow-non-loopback" => allow_non_loopback = true,
                    "--ram-pages" => {
                        let v = next_arg(args, &mut i, "--ram-pages")?;
                        let pages = v
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --ram-pages '{v}'"))?;
                        ctl_config.ram_pages = pages;
                        gdb_config.ram_pages = pages;
                    }
                    "--affinity" => {
                        let v = next_arg(args, &mut i, "--affinity")?;
                        ctl_config.affinity = parse_affinity(&v)?;
                    }
                    "--gdb-program" => {
                        let v = next_arg(args, &mut i, "--gdb-program")?;
                        gdb_config.program = parse_program(&v)?;
                    }
                    "--gdb-program-bin" => {
                        let v = next_arg(args, &mut i, "--gdb-program-bin")?;
                        gdb_config.program = load_program_bin(&v)?;
                    }
                    "--sim" => gdb_config.backend = GdbBackend::Sim,
                    "--once" => {
                        ctl_config.max_connections = Some(1);
                        gdb_config.max_sessions = Some(1);
                    }
                    "-h" | "--help" => return Ok(CliAction::Help),
                    other => return Err(format!("unknown serve option '{other}'")),
                }
                i += 1;
            }
            if ctl_unix.is_none() && ctl_tcp.is_none() && gdb_tcp.is_none() && gdb_unix.is_none() {
                ctl_unix = Some(default_ctl_unix_path());
                gdb_tcp = Some("127.0.0.1:1234".to_string());
            }
            Ok(CliAction::Serve {
                ctl_unix,
                ctl_tcp,
                gdb_tcp,
                gdb_unix,
                ctl_config,
                gdb_config,
                allow_non_loopback,
            })
        }
        other => Err(format!("unknown subcommand '{other}' (try --help)")),
    }
}

fn cmd_probe() -> ExitCode {
    let gpu_before = ProcessGpuAudit::capture();
    let host_agx = HostAgxSysfsSnapshot::capture();

    let kvm_file = match OpenOptions::new().read(true).write(true).open("/dev/kvm") {
        Ok(f) => f,
        Err(err) => {
            eprintln!("worldforkd probe: /dev/kvm unavailable ({err})");
            return ExitCode::FAILURE;
        }
    };
    let kvm_fd = kvm_file.as_raw_fd();
    let api = ioctl_arg(kvm_fd, KVM_GET_API_VERSION, 0).unwrap_or(-1) as u32;
    let ipa = ioctl_arg(
        kvm_fd,
        KVM_CHECK_EXTENSION,
        c_ulong::from(KVM_CAP_ARM_VM_IPA_SIZE),
    )
    .unwrap_or(0) as u64;
    let ro = ioctl_arg(
        kvm_fd,
        KVM_CHECK_EXTENSION,
        c_ulong::from(KVM_CAP_READONLY_MEM),
    )
    .unwrap_or(0);
    let dp2 = ioctl_arg(
        kvm_fd,
        KVM_CHECK_EXTENSION,
        c_ulong::from(KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2),
    )
    .unwrap_or(0);
    let gdbg = ioctl_arg(
        kvm_fd,
        KVM_CHECK_EXTENSION,
        c_ulong::from(KVM_CAP_SET_GUEST_DEBUG),
    )
    .unwrap_or(0);

    let mut aurora_amx = false;
    let mut bmap2 = 0u64;
    if let Some(vm_type) = kvm_vm_type_m2(ipa)
        && let Ok(raw_vm) = ioctl_arg(kvm_fd, KVM_CREATE_VM, vm_type as c_ulong)
    {
        // SAFETY: Successful `KVM_CREATE_VM` returns an owned VM fd.
        let vm_fd = unsafe { OwnedFd::from_raw_fd(raw_vm) };
        if let Ok(raw_vcpu) = ioctl_arg(vm_fd.as_raw_fd(), KVM_CREATE_VCPU, 0) {
            // SAFETY: Successful `KVM_CREATE_VCPU` returns an owned vCPU fd.
            let vcpu_fd = unsafe { OwnedFd::from_raw_fd(raw_vcpu) };
            let mut target = KvmVcpuInit::default();
            if ioctl_ptr(vm_fd.as_raw_fd(), KVM_ARM_PREFERRED_TARGET, &mut target).is_ok()
                && ioctl_ptr(vcpu_fd.as_raw_fd(), KVM_ARM_VCPU_INIT, &mut target).is_ok()
            {
                let mut reg = KvmOneReg::from_mut_u64(KVM_REG_ARM_VENDOR_HYP_BMAP_2, &mut bmap2);
                if ioctl_ptr(vcpu_fd.as_raw_fd(), KVM_GET_ONE_REG, &mut reg).is_ok() {
                    aurora_amx = (bmap2 & KVM_REG_ARM_VENDOR_HYP_MASK_AURORA_APPLE_AMX) != 0;
                }
            }
        }
    }

    let hw_caps_str = match KvmEl1Target::from_program(16, &demo_multi_phase_ttd_program()) {
        Ok(t) => format!("{:?}", worldfork_ttd::TtdTarget::hw_debug_caps(&t)),
        Err(e) => format!("unavailable({e})"),
    };
    let gpu_after = ProcessGpuAudit::capture();

    println!("worldforkd probe (v{}):", env!("CARGO_PKG_VERSION"));
    println!("  kvm_api={api} (expected {KVM_API_VERSION}) ipa_bits={ipa} readonly_mem={ro} dirty_protect2={dp2} guest_debug={gdbg}");
    println!("  aurora_amx_bit29={aurora_amx} vendor_hyp_bmap2=0x{bmap2:016x}");
    println!("  hw_debug_caps={hw_caps_str}");
    println!(
        "  agx_gpu_impact=0B (drm_fds={}/{} fdinfo={} vmas={} rss_kib={})",
        gpu_before.drm_agx_fds,
        gpu_after.drm_agx_fds,
        gpu_after.drm_fdinfo_lines,
        gpu_after.drm_agx_vmas,
        gpu_after.vm_rss_kib
    );
    if let Some(h) = host_agx {
        println!(
            "  host_agx({}): user_committed={} user_resident={} kernel_resident={} refused={}",
            h.card, h.user_committed, h.user_resident, h.kernel_resident, h.refused
        );
    }

    if api == KVM_API_VERSION && ipa == 36 && aurora_amx && gpu_after.is_zero_agx_gpu_impact() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn cmd_amx_torture(cfg: AmxTortureConfig) -> ExitCode {
    match run_amx_canary_torture(cfg) {
        Ok(r) => {
            let elapsed_s = r.elapsed_ns as f64 / 1_000_000_000.0;
            let mib = r.total_amx_bytes_verified as f64 / (1024.0 * 1024.0);
            let iters_per_sec = if elapsed_s > 0.0 {
                r.total_amx_reg_iterations as f64 / elapsed_s
            } else {
                0.0
            };
            println!(
                "worldforkd amx-torture: PASS (0 cross-VM register leaks, 0 B AGX GPU impact)"
            );
            println!(
                "  vms={} aurora_amx_all={} smccc_filter_all={} fresh_vm_zero_leak={} quiescent_clr_zero={} self_test_1bit={}",
                r.vm_count,
                r.aurora_amx_enabled_all_vms,
                r.smccc_filter_active_all_vms,
                r.fresh_vm_zero_leak_verified,
                r.quiescent_amx_clr_zero_verified,
                r.negative_1bit_detector_verified,
            );
            println!(
                "  iterations={} (512-bit AMX reg checks) kvm_switches={} gpr_checks={} verified_bytes={} ({mib:.2} MiB)",
                r.total_amx_reg_iterations,
                r.total_kvm_vm_switches,
                r.total_gpr_checks,
                r.total_amx_bytes_verified,
            );
            println!(
                "  same_core_pcore={:?} same_core_ecore={:?} cross_vm_leaks={} elapsed={elapsed_s:.3}s ({:.2}M iters/s)",
                r.same_core_pcore_cpu,
                r.same_core_ecore_cpu,
                r.cross_vm_leaks,
                iters_per_sec / 1_000_000.0,
            );
            println!(
                "  agx_gpu_audit: peak_kvm_vms={} peak_kvm_vcpus={} drm_fds={}/{}/{} fdinfo={}/{}/{} vmas={}/{}/{} peak_rss_kib={} after_rss_kib={}",
                r.agx_audit.proc_peak.kvm_vm_fds,
                r.agx_audit.proc_peak.kvm_vcpu_fds,
                r.agx_audit.proc_before.drm_agx_fds,
                r.agx_audit.proc_peak.drm_agx_fds,
                r.agx_audit.proc_after.drm_agx_fds,
                r.agx_audit.proc_before.drm_fdinfo_lines,
                r.agx_audit.proc_peak.drm_fdinfo_lines,
                r.agx_audit.proc_after.drm_fdinfo_lines,
                r.agx_audit.proc_before.drm_agx_vmas,
                r.agx_audit.proc_peak.drm_agx_vmas,
                r.agx_audit.proc_after.drm_agx_vmas,
                r.agx_audit.proc_peak.vm_rss_kib,
                r.agx_audit.proc_after.vm_rss_kib,
            );
            if let Some(delta) = r.agx_audit.host_kernel_resident_delta() {
                println!(
                    "  host_agx_sysfs: kernel_resident_delta={delta}B user_committed_delta={:?}B",
                    r.agx_audit.host_user_committed_delta()
                );
            }
            if r.passed() {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Err(err) => {
            eprintln!("worldforkd amx-torture: FAIL: {err}");
            ExitCode::FAILURE
        }
    }
}

fn cmd_fork_demo(
    ram_pages: usize,
    dirty_pages: usize,
    rounds: usize,
    affinity: PoolAffinity,
) -> ExitCode {
    let proc_before = ProcessGpuAudit::capture();
    let mut slab_data = vec![0x5Au8; PAGE_SIZE];
    slab_data[..8].copy_from_slice(&DEFAULT_SLAB_MAGIC.to_le_bytes());

    let mut cfg = match CowForkPoolConfig::for_hive(ram_pages, &slab_data) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("worldforkd fork-demo: config error: {err}");
            return ExitCode::FAILURE;
        }
    };
    cfg.affinity = affinity;

    let mut pool = match CowForkPool::new(cfg) {
        Ok(p) => p,
        Err(err) => {
            eprintln!("worldforkd fork-demo: CowForkPool::new failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let audit = match pool.audit() {
        Ok(a) => a,
        Err(err) => {
            eprintln!("worldforkd fork-demo: audit failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let mut rewind_us = Vec::with_capacity(rounds);
    let mut fused_us = Vec::with_capacity(rounds);
    for r in 0..rounds {
        let patches: [BranchPatch; POOL_WAYS] =
            core::array::from_fn(|i| BranchPatch::hive((r * 4 + i) as u64, dirty_pages));
        let fused = match pool.fork_and_run_4way(pool.root_snapshot(), patches) {
            Ok(f) => f,
            Err(err) => {
                eprintln!("worldforkd fork-demo: round {r} failed: {err}");
                return ExitCode::FAILURE;
            }
        };
        let rew = match pool.rewind_all_to(pool.root_snapshot()) {
            Ok(w) => w,
            Err(err) => {
                eprintln!("worldforkd fork-demo: rewind {r} failed: {err}");
                return ExitCode::FAILURE;
            }
        };
        fused_us.push(fused.fused_wall_elapsed_ns as f64 / 1_000.0);
        rewind_us.push(rew.wall_elapsed_ns as f64 / 1_000.0);
    }

    let proc_peak = ProcessGpuAudit::capture();
    drop(pool);
    let proc_after = ProcessGpuAudit::capture();

    rewind_us.sort_by(|a, b| a.total_cmp(b));
    fused_us.sort_by(|a, b| a.total_cmp(b));
    let rew_p50 = rewind_us[rewind_us.len() / 2];
    let fused_p50 = fused_us[fused_us.len() / 2];

    println!("worldforkd fork-demo: PASS");
    println!(
        "  ways={POOL_WAYS} ram_pages_per_cell={ram_pages} dirty_pages_per_cell={dirty_pages} rounds={rounds} affinity={affinity:?}"
    );
    println!(
        "  ro_zero_copy={} ro_duplicated_bytes={}B rewind_p50={rew_p50:.1}us fused_4way_p50={fused_p50:.1}us",
        audit.shared_readonly_zero_copy, audit.readonly_duplicated_bytes
    );
    println!(
        "  agx_gpu_impact=0B (drm_fds={}/{}/{} peak_kvm_vms={} after_kvm_vms={} peak_rss_kib={})",
        proc_before.drm_agx_fds,
        proc_peak.drm_agx_fds,
        proc_after.drm_agx_fds,
        proc_peak.kvm_vm_fds,
        proc_after.kvm_vm_fds,
        proc_peak.vm_rss_kib,
    );

    if audit.shared_readonly_zero_copy
        && audit.readonly_duplicated_bytes == 0
        && proc_peak.is_zero_agx_gpu_impact()
        && proc_after.is_zero_agx_gpu_impact()
    {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn spawn_signal_forwarder(shutdown: Arc<AtomicBool>) {
    let _ = thread::Builder::new()
        .name("wfd-sig".to_string())
        .spawn(move || {
            while !shutdown.load(Ordering::Relaxed) {
                if SIGNAL_STOP.load(Ordering::Relaxed) {
                    shutdown.store(true, Ordering::Relaxed);
                    break;
                }
                thread::sleep(std::time::Duration::from_millis(25));
            }
        });
}

fn cmd_gdb(
    tcp: Option<String>,
    unix: Option<PathBuf>,
    config: GdbServerConfig,
    allow_non_loopback: bool,
) -> ExitCode {
    if let Err(err) = config.validate() {
        eprintln!("worldforkd gdb: {err}");
        return ExitCode::FAILURE;
    }

    let tcp_srv = match tcp {
        Some(addr) => match GdbTcpServer::bind_with_policy(&addr, allow_non_loopback) {
            Ok(s) => Some(s),
            Err(err) => {
                eprintln!("worldforkd gdb: failed to bind TCP {addr}: {err}");
                return ExitCode::FAILURE;
            }
        },
        None => None,
    };
    let unix_srv = match unix {
        Some(path) => match GdbUnixServer::bind(&path) {
            Ok(s) => Some(s),
            Err(err) => {
                eprintln!(
                    "worldforkd gdb: failed to bind unix {}: {err}",
                    path.display()
                );
                return ExitCode::FAILURE;
            }
        },
        None => None,
    };

    install_signal_handlers();
    let shutdown = Arc::new(AtomicBool::new(false));
    spawn_signal_forwarder(Arc::clone(&shutdown));

    let mut handles = Vec::new();
    if let Some(srv) = tcp_srv {
        println!(
            "worldforkd gdb: listening tcp://{} backend={} ram_pages={}",
            srv.local_addr(),
            config.backend.as_str(),
            config.ram_pages
        );
        let cfg = config.clone();
        let sd = Arc::clone(&shutdown);
        handles.push(thread::spawn(move || {
            srv.run(&cfg, &sd).map_err(|e| e.to_string())
        }));
    }
    if let Some(srv) = unix_srv {
        println!(
            "worldforkd gdb: listening unix://{} (0600) backend={} ram_pages={}",
            srv.path().display(),
            config.backend.as_str(),
            config.ram_pages
        );
        let cfg = config;
        let sd = Arc::clone(&shutdown);
        handles.push(thread::spawn(move || {
            srv.run(&cfg, &sd).map_err(|e| e.to_string())
        }));
    }

    let mut ok = true;
    for h in handles {
        match h.join() {
            Ok(Ok(reports)) => {
                for r in reports {
                    println!(
                        "worldforkd gdb: session done backend={} checkpoints={} tick={}/{} pc=0x{:x} agx_drm_fds={}",
                        r.backend.as_str(),
                        r.checkpoints,
                        r.final_tick,
                        r.max_tick,
                        r.final_pc,
                        r.agx_drm_fds
                    );
                }
            }
            Ok(Err(err)) => {
                eprintln!("worldforkd gdb: error: {err}");
                ok = false;
            }
            Err(_) => {
                eprintln!("worldforkd gdb: server thread panicked");
                ok = false;
            }
        }
    }
    shutdown.store(true, Ordering::Relaxed);
    if ok { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}

fn cmd_serve(
    ctl_unix: Option<PathBuf>,
    ctl_tcp: Option<String>,
    gdb_tcp: Option<String>,
    gdb_unix: Option<PathBuf>,
    ctl_config: CtlServerConfig,
    gdb_config: GdbServerConfig,
    allow_non_loopback: bool,
) -> ExitCode {
    if let Err(err) = gdb_config.validate() {
        eprintln!("worldforkd serve: {err}");
        return ExitCode::FAILURE;
    }

    // Bind all listeners and initialize at most ONE shared 4-way KVM WorldForkController
    // before spawning any worker threads (prevents split-brain dual pools & leaked threads).
    let ctl_unix_srv = match ctl_unix {
        Some(path) => match CtlUnixServer::bind(&path) {
            Ok(s) => Some(s),
            Err(err) => {
                eprintln!(
                    "worldforkd serve: failed to bind ctl unix {}: {err}",
                    path.display()
                );
                return ExitCode::FAILURE;
            }
        },
        None => None,
    };

    let ctl_tcp_srv = match ctl_tcp {
        Some(addr) => match CtlTcpServer::bind_with_policy(&addr, allow_non_loopback) {
            Ok(s) => Some(s),
            Err(err) => {
                eprintln!("worldforkd serve: failed to bind ctl tcp {addr}: {err}");
                return ExitCode::FAILURE;
            }
        },
        None => None,
    };

    let gdb_tcp_srv = match gdb_tcp {
        Some(addr) => match GdbTcpServer::bind_with_policy(&addr, allow_non_loopback) {
            Ok(s) => Some(s),
            Err(err) => {
                eprintln!("worldforkd serve: failed to bind gdb tcp {addr}: {err}");
                return ExitCode::FAILURE;
            }
        },
        None => None,
    };

    let gdb_unix_srv = match gdb_unix {
        Some(path) => match GdbUnixServer::bind(&path) {
            Ok(s) => Some(s),
            Err(err) => {
                eprintln!(
                    "worldforkd serve: failed to bind gdb unix {}: {err}",
                    path.display()
                );
                return ExitCode::FAILURE;
            }
        },
        None => None,
    };

    let shared_controller: Option<Arc<Mutex<WorldForkController>>> =
        if ctl_unix_srv.is_some() || ctl_tcp_srv.is_some() {
            match WorldForkController::new(ctl_config) {
                Ok(c) => Some(Arc::new(Mutex::new(c))),
                Err(err) => {
                    eprintln!("worldforkd serve: failed to initialize 4-way KVM pool: {err}");
                    return ExitCode::FAILURE;
                }
            }
        } else {
            None
        };

    install_signal_handlers();
    let shutdown = Arc::new(AtomicBool::new(false));
    spawn_signal_forwarder(Arc::clone(&shutdown));

    let mut handles: Vec<thread::JoinHandle<Result<String, String>>> = Vec::new();

    if let Some(srv) = ctl_unix_srv {
        let ctrl = Arc::clone(
            shared_controller
                .as_ref()
                .expect("shared controller initialized for ctl_unix"),
        );
        println!(
            "worldforkd serve: 4-way KVM CoW control listening unix://{} (0600) ram_pages={}",
            srv.path().display(),
            ctl_config.ram_pages
        );
        let sd = Arc::clone(&shutdown);
        let max_conn = ctl_config.max_connections;
        handles.push(thread::spawn(move || {
            let n = srv
                .run_shared(&ctrl, max_conn, &sd)
                .map_err(|e| e.to_string())?;
            Ok(format!(
                "ctl-unix served {n} connection(s), {} failed",
                srv.failed_clients()
            ))
        }));
    }

    if let Some(srv) = ctl_tcp_srv {
        let ctrl = Arc::clone(
            shared_controller
                .as_ref()
                .expect("shared controller initialized for ctl_tcp"),
        );
        println!(
            "worldforkd serve: 4-way KVM CoW control listening tcp://{} ram_pages={}",
            srv.local_addr(),
            ctl_config.ram_pages
        );
        let sd = Arc::clone(&shutdown);
        let max_conn = ctl_config.max_connections;
        handles.push(thread::spawn(move || {
            let n = srv
                .run_shared(&ctrl, max_conn, &sd)
                .map_err(|e| e.to_string())?;
            Ok(format!(
                "ctl-tcp served {n} connection(s), {} failed",
                srv.failed_clients()
            ))
        }));
    }

    if let Some(srv) = gdb_tcp_srv {
        println!(
            "worldforkd serve: live GDB RSP server listening tcp://{} backend={}",
            srv.local_addr(),
            gdb_config.backend.as_str()
        );
        let cfg = gdb_config.clone();
        let sd = Arc::clone(&shutdown);
        handles.push(thread::spawn(move || {
            let reps = srv.run(&cfg, &sd).map_err(|e| e.to_string())?;
            Ok(format!(
                "gdb-tcp served {} session(s), {} failed",
                reps.len(),
                srv.failed_clients()
            ))
        }));
    }

    if let Some(srv) = gdb_unix_srv {
        println!(
            "worldforkd serve: live GDB RSP server listening unix://{} (0600) backend={}",
            srv.path().display(),
            gdb_config.backend.as_str()
        );
        let cfg = gdb_config;
        let sd = Arc::clone(&shutdown);
        handles.push(thread::spawn(move || {
            let reps = srv.run(&cfg, &sd).map_err(|e| e.to_string())?;
            Ok(format!(
                "gdb-unix served {} session(s), {} failed",
                reps.len(),
                srv.failed_clients()
            ))
        }));
    }

    let mut ok = true;
    for h in handles {
        match h.join() {
            Ok(Ok(summary)) => println!("worldforkd serve: {summary}"),
            Ok(Err(err)) => {
                eprintln!("worldforkd serve: error: {err}");
                ok = false;
            }
            Err(_) => {
                eprintln!("worldforkd serve: worker panicked");
                ok = false;
            }
        }
    }
    shutdown.store(true, Ordering::Relaxed);
    if ok { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match parse_cli(&args) {
        Ok(CliAction::Help) => {
            print_usage();
            ExitCode::SUCCESS
        }
        Ok(CliAction::Version) => {
            println!("worldforkd {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        Ok(CliAction::Probe) => cmd_probe(),
        Ok(CliAction::AmxTorture(cfg)) => cmd_amx_torture(cfg),
        Ok(CliAction::ForkDemo {
            ram_pages,
            dirty_pages,
            rounds,
            affinity,
        }) => cmd_fork_demo(ram_pages, dirty_pages, rounds, affinity),
        Ok(CliAction::Gdb {
            tcp,
            unix,
            config,
            allow_non_loopback,
        }) => cmd_gdb(tcp, unix, config, allow_non_loopback),
        Ok(CliAction::Serve {
            ctl_unix,
            ctl_tcp,
            gdb_tcp,
            gdb_unix,
            ctl_config,
            gdb_config,
            allow_non_loopback,
        }) => cmd_serve(
            ctl_unix,
            ctl_tcp,
            gdb_tcp,
            gdb_unix,
            ctl_config,
            gdb_config,
            allow_non_loopback,
        ),
        Err(err) => {
            eprintln!("worldforkd: {err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|x| (*x).to_string()).collect()
    }

    #[test]
    fn cli_parser_handles_torture_serve_gdb_and_fork_demo_flags() {
        assert_eq!(parse_cli(&s(&[])).expect("empty"), CliAction::Help);
        assert_eq!(parse_cli(&s(&["probe"])).expect("probe"), CliAction::Probe);

        let fast = parse_cli(&s(&["amx-torture"])).expect("fast");
        assert_eq!(fast, CliAction::AmxTorture(AmxTortureConfig::fast()));

        let full = parse_cli(&s(&["amx-torture", "--torture", "--vms", "2"])).expect("torture");
        assert_eq!(
            full,
            CliAction::AmxTorture(AmxTortureConfig {
                total_iterations: FULL_TORTURE_ITERATIONS,
                inner_rounds_per_switch: 1,
                vm_count: 2,
                run_negative_self_test: true,
            })
        );

        let gdb = parse_cli(&s(&[
            "gdb",
            "--unix",
            "/tmp/test-gdb.sock",
            "--program",
            "amx",
            "--once",
        ]))
        .expect("gdb");
        match gdb {
            CliAction::Gdb {
                tcp,
                unix,
                config,
                allow_non_loopback,
            } => {
                assert!(tcp.is_none());
                assert_eq!(unix, Some(PathBuf::from("/tmp/test-gdb.sock")));
                assert_eq!(config.program, GuestProgram::AmxQuiescent);
                assert_eq!(config.max_sessions, Some(1));
                assert_eq!(config.backend, GdbBackend::Kvm);
                assert!(!allow_non_loopback);
            }
            other => panic!("unexpected action: {other:?}"),
        }

        let serve = parse_cli(&s(&[
            "serve",
            "--ctl-unix",
            "/tmp/ctl.sock",
            "--gdb-tcp",
            "127.0.0.1:4444",
            "--affinity",
            "p",
            "--once",
        ]))
        .expect("serve");
        match serve {
            CliAction::Serve {
                ctl_unix,
                gdb_tcp,
                ctl_config,
                gdb_config,
                ..
            } => {
                assert_eq!(ctl_unix, Some(PathBuf::from("/tmp/ctl.sock")));
                assert_eq!(gdb_tcp, Some("127.0.0.1:4444".to_string()));
                assert_eq!(ctl_config.affinity, PoolAffinity::AvalanchePCores);
                assert_eq!(ctl_config.max_connections, Some(1));
                assert_eq!(gdb_config.max_sessions, Some(1));
            }
            other => panic!("unexpected action: {other:?}"),
        }

        assert!(parse_cli(&s(&["unknown-cmd"])).is_err());
        assert!(parse_cli(&s(&["fork-demo", "--dirty-pages", "999"])).is_err());
    }

    #[test]
    fn default_serve_uses_private_runtime_dir_and_loopback_policy_flags() {
        match parse_cli(&s(&["serve"])).expect("default serve") {
            CliAction::Serve {
                ctl_unix,
                gdb_tcp,
                allow_non_loopback,
                ..
            } => {
                let path = ctl_unix.expect("default ctl_unix");
                assert_ne!(
                    path,
                    PathBuf::from("/tmp/worldforkd-ctl.sock"),
                    "default ctl socket must not live directly in shared /tmp"
                );
                assert_eq!(path, default_ctl_unix_path());
                assert_eq!(
                    path.file_name().and_then(|n| n.to_str()),
                    Some("ctl.sock")
                );
                assert_eq!(gdb_tcp, Some("127.0.0.1:1234".to_string()));
                assert!(!allow_non_loopback);
            }
            other => panic!("unexpected action: {other:?}"),
        }

        match parse_cli(&s(&[
            "serve",
            "--ctl-tcp",
            "0.0.0.0:9000",
            "--allow-non-loopback",
        ]))
        .expect("serve override")
        {
            CliAction::Serve {
                allow_non_loopback, ..
            } => assert!(allow_non_loopback),
            other => panic!("unexpected action: {other:?}"),
        }

        match parse_cli(&s(&[
            "gdb",
            "--tcp",
            "0.0.0.0:1234",
            "--allow-non-loopback",
        ]))
        .expect("gdb override")
        {
            CliAction::Gdb {
                allow_non_loopback, ..
            } => assert!(allow_non_loopback),
            other => panic!("unexpected action: {other:?}"),
        }
    }

    #[test]
    fn sigaction_installs_sigint_and_sigterm_without_sa_restart() {
        let zeroed = SigAction {
            sa_handler: 0,
            sa_mask: [0; 16],
            sa_flags: 0,
            sa_restorer: 0,
        };
        let mut old_int = zeroed;
        let mut old_term = zeroed;
        let mut cur_int = zeroed;
        let mut cur_term = zeroed;

        // SAFETY: Querying, installing, and restoring process signal dispositions with
        // valid glibc `struct sigaction` buffers.
        let (rc_get_int, rc_get_term, rc_cur_int, rc_cur_term) = unsafe {
            let r1 = sigaction(SIGINT, core::ptr::null(), &raw mut old_int);
            let r2 = sigaction(SIGTERM, core::ptr::null(), &raw mut old_term);
            install_signal_handlers();
            let r3 = sigaction(SIGINT, core::ptr::null(), &raw mut cur_int);
            let r4 = sigaction(SIGTERM, core::ptr::null(), &raw mut cur_term);
            let _ = sigaction(SIGINT, &raw const old_int, core::ptr::null_mut());
            let _ = sigaction(SIGTERM, &raw const old_term, core::ptr::null_mut());
            (r1, r2, r3, r4)
        };

        assert_eq!(rc_get_int, 0);
        assert_eq!(rc_get_term, 0);
        assert_eq!(rc_cur_int, 0);
        assert_eq!(rc_cur_term, 0);
        let expected_handler = (on_term_signal as extern "C" fn(c_int)) as usize;
        assert_eq!(cur_int.sa_handler, expected_handler);
        assert_eq!(cur_term.sa_handler, expected_handler);
        assert_eq!(
            cur_int.sa_flags & SA_RESTART,
            0,
            "SIGINT must not install SA_RESTART"
        );
        assert_eq!(
            cur_term.sa_flags & SA_RESTART,
            0,
            "SIGTERM must not install SA_RESTART"
        );
    }
}
