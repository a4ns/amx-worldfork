//! `worldfork` — User-space CLI for F11 `amx-worldfork` on Apple Silicon M2.
//!
//! Subcommands:
//! - `probe [--json]`: Probes real M2 silicon capabilities (`PAGE_SIZE=16384`, `/dev/kvm`
//!   access & IPA bits, AMX/NEON ISA features, `sep-trustd` socket reachability, `0 B` AGX GPU).
//! - `bench [--forks 4] [--iters 1000] [--dirty-pages 8] [--affinity e|p|unpinned] [--json]`:
//!   Runs real measured micro-benchmarks on this host (`1 KiB` dirty bitmap, `16 KiB` CoW
//!   fork/rewind, N-way parallel divergence/rewind, live `/dev/kvm` EL1 + 4-way pool when
//!   accessible, peak RSS & verified `0 B` AGX GPU impact).
//! - `what-if [--branches 4] [--affinity e|p|unpinned] [--cow-only] [--json]`:
//!   Demonstrates N-way parallel hardware/CoW isolated speculative branching with a simulated
//!   rogue branch, BLAKE3-256 zero cross-branch contamination proof, winner promotion, and
//!   `<1 ms` exact genesis rewind.
//! - `ttd-demo [--sim] [--json]`:
//!   Runs a live Time-Travel Debugging demo via `worldfork-ttd` (`KvmEl1Target` on M2 silicon
//!   or `SimEl1Target` fallback), catching a deliberate memory corruption bug with ARMv8-A
//!   hardware write watchpoints, reverse-stepping to expose register deltas, and rewinding.

use core::ffi::{c_int, c_ulong};
use core::mem::size_of;
use std::fs::{self, OpenOptions};
use std::hint::black_box;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Arc, Barrier, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use cow_fork::{
    ArenaError, BITMAP_BYTES, DirtyBitmap, GuestMemoryArena, IPA_COW_RAM_BASE,
    IPA_RO_WEIGHTS_BASE, MAX_COW_PAGES, MAX_COW_RAM_BYTES, PAGE_SIZE, ReadOnlyWeightSlab,
    SnapshotTree, WarmShellPool, host_page_size,
};
use el1_guest::{
    BranchPatch, CellExit, CowForkPool, CowForkPoolConfig, El1Exit, El1GuestConfig, El1GuestError,
    El1MicroVm, ExitMode, HIVE_WEIGHTS_DATA_IPA, POOL_WAYS, PoolAffinity, PoolError,
    expected_hive_tag,
};
use kvm_m2::{
    AMX_CLR_INSN, IoctlReq, KVM_API_VERSION, KVM_ARM_PREFERRED_TARGET, KVM_ARM_VCPU_INIT,
    KVM_CAP_ARM_VM_IPA_SIZE, KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2, KVM_CAP_READONLY_MEM,
    KVM_CAP_SET_GUEST_DEBUG, KVM_CHECK_EXTENSION, KVM_CREATE_VCPU, KVM_CREATE_VM,
    KVM_GET_API_VERSION, KVM_GET_ONE_REG, KVM_GET_VCPU_MMAP_SIZE, KVM_REG_ARM_VENDOR_HYP_BMAP_2,
    KVM_REG_ARM_VENDOR_HYP_MASK_AURORA_APPLE_AMX, KvmOneReg, KvmVcpuInit, SYS_IMP_APL_AMX_STATE_T,
    kvm_vm_type_m2,
};
use worldfork_sep::{
    DEFAULT_TRUSTD_SOCK, SepTrustdClient, ct_eq_32, hash as blake3_hash, hex_encode,
};
use worldfork_ttd::sim_target::{
    AARCH64_NOP_INSN, TTD_COOP_HVC_FUNC_ID, insn_add_imm12_lsl12, insn_adr, insn_brk, insn_hvc,
    insn_ldr_uoff64, insn_movk, insn_movz, insn_mrs, insn_str_uoff64, insn_tbz_bit0,
};
use worldfork_ttd::{
    BreakpointKind, DEFAULT_REWIND_BUDGET_NS, HwDebugCaps, KvmEl1Target, KvmTargetInitError,
    SimEl1Target, StopReply, TtdConfig, TtdEngine, TtdTarget, WatchKind,
};
use worldforkd::gdb_server::demo_multi_phase_ttd_program;
use worldforkd::gpu_audit::{HostAgxSysfsSnapshot, ProcessGpuAudit};

// ============================================================================
// Minimal Linux FFI (`ioctl`, `getrusage`) — zero external crates
// ============================================================================

const RUSAGE_SELF: c_int = 0;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Timeval {
    tv_sec: i64,
    tv_usec: i64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Rusage {
    ru_utime: Timeval,
    ru_stime: Timeval,
    ru_maxrss: i64,
    ru_ixrss: i64,
    ru_idrss: i64,
    ru_isrss: i64,
    ru_minflt: i64,
    ru_majflt: i64,
    ru_nswap: i64,
    ru_inblock: i64,
    ru_oublock: i64,
    ru_msgsnd: i64,
    ru_msgrcv: i64,
    ru_nsignals: i64,
    ru_nvcsw: i64,
    ru_nivcsw: i64,
}

const _: () = {
    assert!(size_of::<Rusage>() == 144);
};

unsafe extern "C" {
    fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
    fn getrusage(who: c_int, usage: *mut Rusage) -> c_int;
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

fn read_ru_maxrss_kib() -> u64 {
    let mut ru = Rusage::default();
    // SAFETY: `Rusage` matches Linux 64-bit `struct rusage` (`144 B`) and `RUSAGE_SELF = 0`.
    let rc = unsafe { getrusage(RUSAGE_SELF, &raw mut ru) };
    if rc == 0 && ru.ru_maxrss > 0 {
        ru.ru_maxrss as u64
    } else {
        0
    }
}

// ============================================================================
// Tiny zero-dependency JSON escaping & statistics helpers
// ============================================================================

fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_opt_str(v: Option<&str>) -> String {
    match v {
        Some(s) => json_str(s),
        None => "null".to_string(),
    }
}

fn json_opt_u64(v: Option<u64>) -> String {
    match v {
        Some(n) => n.to_string(),
        None => "null".to_string(),
    }
}

fn json_opt_i128(v: Option<i128>) -> String {
    match v {
        Some(n) => n.to_string(),
        None => "null".to_string(),
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct LatencyStats {
    samples: usize,
    min_ns: f64,
    p50_ns: f64,
    p95_ns: f64,
    p99_ns: f64,
    max_ns: f64,
    mean_ns: f64,
}

impl LatencyStats {
    fn from_ns(mut values: Vec<f64>) -> Self {
        if values.is_empty() {
            return Self {
                samples: 0,
                min_ns: 0.0,
                p50_ns: 0.0,
                p95_ns: 0.0,
                p99_ns: 0.0,
                max_ns: 0.0,
                mean_ns: 0.0,
            };
        }
        values.sort_by(f64::total_cmp);
        let n = values.len();
        let pct = |p: usize| -> f64 {
            let idx = (n.saturating_mul(p)).div_ceil(100).saturating_sub(1).min(n - 1);
            values[idx]
        };
        let sum: f64 = values.iter().sum();
        Self {
            samples: n,
            min_ns: values[0],
            p50_ns: pct(50),
            p95_ns: pct(95),
            p99_ns: pct(99),
            max_ns: values[n - 1],
            mean_ns: sum / n as f64,
        }
    }

    fn to_json_us(self) -> String {
        format!(
            "{{\"samples\":{},\"min_us\":{:.3},\"p50_us\":{:.3},\"p95_us\":{:.3},\"p99_us\":{:.3},\"max_us\":{:.3},\"mean_us\":{:.3}}}",
            self.samples,
            self.min_ns / 1_000.0,
            self.p50_ns / 1_000.0,
            self.p95_ns / 1_000.0,
            self.p99_ns / 1_000.0,
            self.max_ns / 1_000.0,
            self.mean_ns / 1_000.0,
        )
    }

    fn to_json_ns(self) -> String {
        format!(
            "{{\"samples\":{},\"min_ns\":{:.2},\"p50_ns\":{:.2},\"p95_ns\":{:.2},\"p99_ns\":{:.2},\"max_ns\":{:.2},\"mean_ns\":{:.2}}}",
            self.samples,
            self.min_ns,
            self.p50_ns,
            self.p95_ns,
            self.p99_ns,
            self.max_ns,
            self.mean_ns,
        )
    }
}

fn fill_deterministic_page(buf: &mut [u8; PAGE_SIZE], seed: u64) {
    let mut x = seed ^ 0xA5A5_5A5A_1234_5678;
    let (chunks, _) = buf.as_chunks_mut::<8>();
    for chunk in chunks {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *chunk = x.to_le_bytes();
    }
}

fn describe_kvm_error(err: &io::Error) -> String {
    if err.kind() == io::ErrorKind::PermissionDenied || err.raw_os_error() == Some(13) {
        format!("{err} (requires kvm group membership or rw access on /dev/kvm)")
    } else if err.kind() == io::ErrorKind::NotFound || err.raw_os_error() == Some(2) {
        format!("{err} (/dev/kvm device node absent)")
    } else {
        err.to_string()
    }
}

fn affinity_name(aff: PoolAffinity) -> &'static str {
    match aff {
        PoolAffinity::BlizzardECores => "blizzard-ecores",
        PoolAffinity::AvalanchePCores => "avalanche-pcores",
        PoolAffinity::Unpinned => "unpinned",
        PoolAffinity::Custom(_) => "custom",
    }
}

// ============================================================================
// CLI Parser
// ============================================================================

#[derive(Debug, PartialEq, Eq)]
enum Command {
    Help,
    Version,
    Probe {
        json: bool,
    },
    Bench {
        forks: usize,
        iters: usize,
        dirty_pages: usize,
        affinity: PoolAffinity,
        json: bool,
    },
    WhatIf {
        branches: usize,
        affinity: PoolAffinity,
        cow_only: bool,
        json: bool,
    },
    TtdDemo {
        force_sim: bool,
        json: bool,
    },
}

fn print_usage() {
    println!(
        "worldfork {} — Apple Silicon M2 KVM Micro-VM CoW Forking & Time-Travel CLI\n\
         \n\
         USAGE:\n\
           worldfork probe [--json]\n\
           worldfork bench [--forks N] [--iters N] [--dirty-pages N] [--affinity e|p|unpinned] [--json]\n\
           worldfork what-if [--branches N] [--affinity e|p|unpinned] [--cow-only] [--json]\n\
           worldfork ttd-demo [--sim] [--json]\n\
         \n\
         SUBCOMMANDS:\n\
           probe      Inspect M2 PAGE_SIZE, /dev/kvm & IPA width, AMX/NEON ISA, sep-trustd & 0 B GPU\n\
           bench      Run real measured 1 KiB bitmap, 16 KiB CoW, N-way fork & live /dev/kvm benchmarks\n\
           what-if    Demonstrate N-way parallel speculative branching, rogue isolation & <1 ms rewind\n\
           ttd-demo   Catch a deliberate EL1 memory corruption bug via HW watchpoints & reverse-step\n\
         \n\
         DEFAULTS:\n\
           bench:   --forks 4 --iters 1000 --dirty-pages 8 --affinity e\n\
           what-if: --branches 4 --affinity e\n\
           ttd-demo: live /dev/kvm KvmEl1Target (automatic SimEl1Target fallback if unavailable)",
        env!("CARGO_PKG_VERSION")
    );
}

fn next_val(args: &[String], idx: &mut usize, flag: &str) -> Result<String, String> {
    *idx += 1;
    args.get(*idx)
        .cloned()
        .ok_or_else(|| format!("missing value for {flag}"))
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

fn parse_cli(args: &[String]) -> Result<Command, String> {
    let Some(cmd) = args.first().map(String::as_str) else {
        return Ok(Command::Help);
    };
    match cmd {
        "-h" | "--help" | "help" => Ok(Command::Help),
        "-V" | "--version" | "version" => Ok(Command::Version),
        "probe" => {
            let mut json = false;
            for arg in &args[1..] {
                match arg.as_str() {
                    "--json" => json = true,
                    "-h" | "--help" => return Ok(Command::Help),
                    other => return Err(format!("unknown probe option '{other}'")),
                }
            }
            Ok(Command::Probe { json })
        }
        "bench" => {
            let mut forks = 4usize;
            let mut iters = 1_000usize;
            let mut dirty_pages = 8usize;
            let mut affinity = PoolAffinity::BlizzardECores;
            let mut json = false;
            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--forks" => {
                        let v = next_val(args, &mut i, "--forks")?;
                        forks = v
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --forks '{v}'"))?;
                    }
                    "--iters" => {
                        let v = next_val(args, &mut i, "--iters")?;
                        iters = v
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --iters '{v}'"))?;
                    }
                    "--dirty-pages" => {
                        let v = next_val(args, &mut i, "--dirty-pages")?;
                        dirty_pages = v
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --dirty-pages '{v}'"))?;
                    }
                    "--affinity" => {
                        let v = next_val(args, &mut i, "--affinity")?;
                        affinity = parse_affinity(&v)?;
                    }
                    "--json" => json = true,
                    "-h" | "--help" => return Ok(Command::Help),
                    other => return Err(format!("unknown bench option '{other}'")),
                }
                i += 1;
            }
            if !(1..=16).contains(&forks) {
                return Err("--forks must be in 1..=16".to_string());
            }
            if !(1..=1_000_000).contains(&iters) {
                return Err("--iters must be in 1..=1000000".to_string());
            }
            if !(1..=1024).contains(&dirty_pages) {
                return Err("--dirty-pages must be in 1..=1024".to_string());
            }
            Ok(Command::Bench {
                forks,
                iters,
                dirty_pages,
                affinity,
                json,
            })
        }
        "what-if" => {
            let mut branches = 4usize;
            let mut affinity = PoolAffinity::BlizzardECores;
            let mut cow_only = false;
            let mut json = false;
            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--branches" => {
                        let v = next_val(args, &mut i, "--branches")?;
                        branches = v
                            .parse::<usize>()
                            .map_err(|_| format!("invalid --branches '{v}'"))?;
                    }
                    "--affinity" => {
                        let v = next_val(args, &mut i, "--affinity")?;
                        affinity = parse_affinity(&v)?;
                    }
                    "--cow-only" => cow_only = true,
                    "--json" => json = true,
                    "-h" | "--help" => return Ok(Command::Help),
                    other => return Err(format!("unknown what-if option '{other}'")),
                }
                i += 1;
            }
            if !(2..=16).contains(&branches) {
                return Err("--branches must be in 2..=16".to_string());
            }
            Ok(Command::WhatIf {
                branches,
                affinity,
                cow_only,
                json,
            })
        }
        "ttd-demo" => {
            let mut force_sim = false;
            let mut json = false;
            for arg in &args[1..] {
                match arg.as_str() {
                    "--sim" => force_sim = true,
                    "--json" => json = true,
                    "-h" | "--help" => return Ok(Command::Help),
                    other => return Err(format!("unknown ttd-demo option '{other}'")),
                }
            }
            Ok(Command::TtdDemo { force_sim, json })
        }
        other => Err(format!("unknown subcommand '{other}' (try --help)")),
    }
}

// ============================================================================
// Subcommand 1: `worldfork probe [--json]`
// ============================================================================

#[derive(Debug)]
struct CpuProbe {
    model: String,
    kernel_release: String,
    online_cpus: usize,
    features: Vec<String>,
    neon_asimd: bool,
    apple_amx: bool,
    i8mm: bool,
    bf16: bool,
    aes: bool,
    pmull: bool,
    sha3: bool,
    paca: bool,
    pacg: bool,
    bti: bool,
}

fn probe_cpu_and_isa() -> CpuProbe {
    let kernel_release = fs::read_to_string("/proc/sys/kernel/osrelease")
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| "unknown".to_string());
    let online_cpus = thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);

    let mut model = String::new();
    let mut features = Vec::new();
    if let Ok(cpuinfo) = fs::read_to_string("/proc/cpuinfo") {
        for line in cpuinfo.lines() {
            if model.is_empty()
                && let Some(rest) = line.strip_prefix("model name")
                && let Some((_, val)) = rest.split_once(':')
            {
                model = val.trim().to_string();
            }
            if features.is_empty()
                && let Some(rest) = line.strip_prefix("Features")
                && let Some((_, val)) = rest.split_once(':')
            {
                features = val.split_whitespace().map(str::to_string).collect();
            }
            if !model.is_empty() && !features.is_empty() {
                break;
            }
        }
    }
    if model.is_empty() {
        model = format!("{} Linux", std::env::consts::ARCH);
    }

    let has = |flag: &str| features.iter().any(|f| f == flag);
    CpuProbe {
        model,
        kernel_release,
        online_cpus,
        neon_asimd: has("asimd"),
        apple_amx: has("apple_amx"),
        i8mm: has("i8mm"),
        bf16: has("bf16"),
        aes: has("aes"),
        pmull: has("pmull"),
        sha3: has("sha3"),
        paca: has("paca"),
        pacg: has("pacg"),
        bti: has("bti"),
        features,
    }
}

#[derive(Debug)]
struct KvmProbe {
    accessible: bool,
    error: Option<String>,
    api_version: Option<u32>,
    ipa_bits: Option<u64>,
    readonly_mem: bool,
    manual_dirty_log_protect2: i32,
    set_guest_debug: bool,
    vcpu_mmap_size: usize,
    aurora_amx_bit29: bool,
    vendor_hyp_bmap2: u64,
    hw_debug_caps: Option<HwDebugCaps>,
}

fn probe_kvm() -> KvmProbe {
    let kvm_file = match OpenOptions::new().read(true).write(true).open("/dev/kvm") {
        Ok(f) => f,
        Err(err) => {
            return KvmProbe {
                accessible: false,
                error: Some(describe_kvm_error(&err)),
                api_version: None,
                ipa_bits: None,
                readonly_mem: false,
                manual_dirty_log_protect2: 0,
                set_guest_debug: false,
                vcpu_mmap_size: 0,
                aurora_amx_bit29: false,
                vendor_hyp_bmap2: 0,
                hw_debug_caps: None,
            };
        }
    };

    let fd = kvm_file.as_raw_fd();
    let api_version = ioctl_arg(fd, KVM_GET_API_VERSION, 0).ok().map(|v| v as u32);
    let ipa_bits = ioctl_arg(fd, KVM_CHECK_EXTENSION, c_ulong::from(KVM_CAP_ARM_VM_IPA_SIZE))
        .ok()
        .map(|v| v as u64);
    let readonly_mem = ioctl_arg(fd, KVM_CHECK_EXTENSION, c_ulong::from(KVM_CAP_READONLY_MEM))
        .unwrap_or(0)
        > 0;
    let manual_dirty_log_protect2 = ioctl_arg(
        fd,
        KVM_CHECK_EXTENSION,
        c_ulong::from(KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2),
    )
    .unwrap_or(0);
    let set_guest_debug =
        ioctl_arg(fd, KVM_CHECK_EXTENSION, c_ulong::from(KVM_CAP_SET_GUEST_DEBUG)).unwrap_or(0)
            > 0;
    let vcpu_mmap_size = ioctl_arg(fd, KVM_GET_VCPU_MMAP_SIZE, 0).unwrap_or(0).max(0) as usize;

    let mut aurora_amx_bit29 = false;
    let mut vendor_hyp_bmap2 = 0u64;
    if let Some(ipa) = ipa_bits
        && let Some(vm_type) = kvm_vm_type_m2(ipa)
        && let Ok(raw_vm) = ioctl_arg(fd, KVM_CREATE_VM, vm_type as c_ulong)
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
                let mut reg =
                    KvmOneReg::from_mut_u64(KVM_REG_ARM_VENDOR_HYP_BMAP_2, &mut vendor_hyp_bmap2);
                if ioctl_ptr(vcpu_fd.as_raw_fd(), KVM_GET_ONE_REG, &mut reg).is_ok() {
                    aurora_amx_bit29 =
                        (vendor_hyp_bmap2 & KVM_REG_ARM_VENDOR_HYP_MASK_AURORA_APPLE_AMX) != 0;
                }
            }
        }
    }

    let hw_debug_caps = KvmEl1Target::from_program(16, &demo_multi_phase_ttd_program())
        .ok()
        .map(|t| t.hw_debug_caps());

    KvmProbe {
        accessible: true,
        error: None,
        api_version,
        ipa_bits,
        readonly_mem,
        manual_dirty_log_protect2,
        set_guest_debug,
        vcpu_mmap_size,
        aurora_amx_bit29,
        vendor_hyp_bmap2,
        hw_debug_caps,
    }
}

#[derive(Debug)]
struct SepTrustdProbe {
    socket_path: String,
    socket_exists: bool,
    reachable: bool,
    abi_ver: Option<u32>,
    lockout_locked: Option<bool>,
    kek_unlocked: Option<bool>,
    pubkey_prefix_hex: Option<String>,
    error: Option<String>,
}

fn probe_sep_trustd() -> SepTrustdProbe {
    let path_buf = std::env::var_os("SEP_TRUSTD_SOCK")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(DEFAULT_TRUSTD_SOCK));
    let socket_path = path_buf.to_string_lossy().into_owned();
    let socket_exists = Path::new(&path_buf).exists();

    match SepTrustdClient::connect(&path_buf, Duration::from_secs(1)) {
        Ok(client) => match client.status() {
            Ok(st) => SepTrustdProbe {
                socket_path,
                socket_exists,
                reachable: true,
                abi_ver: Some(st.abi_ver),
                lockout_locked: Some(st.lockout_locked != 0),
                kek_unlocked: Some(st.kek_unlocked != 0),
                pubkey_prefix_hex: Some(hex_encode(&st.bio_pub_key[..8])),
                error: None,
            },
            Err(err) => SepTrustdProbe {
                socket_path,
                socket_exists,
                reachable: false,
                abi_ver: None,
                lockout_locked: None,
                kek_unlocked: None,
                pubkey_prefix_hex: None,
                error: Some(err.to_string()),
            },
        },
        Err(err) => SepTrustdProbe {
            socket_path,
            socket_exists,
            reachable: false,
            abi_ver: None,
            lockout_locked: None,
            kek_unlocked: None,
            pubkey_prefix_hex: None,
            error: Some(err.to_string()),
        },
    }
}

fn cmd_probe(json: bool) -> ExitCode {
    let gpu_before = ProcessGpuAudit::capture();
    let host_agx = HostAgxSysfsSnapshot::capture();
    let cpu = probe_cpu_and_isa();
    let live_page_size = host_page_size();
    let kvm = probe_kvm();
    let sep = probe_sep_trustd();
    let gpu_after = ProcessGpuAudit::capture();
    let zero_gpu = gpu_before.is_zero_agx_gpu_impact() && gpu_after.is_zero_agx_gpu_impact();

    if json {
        let hw_caps_json = match kvm.hw_debug_caps {
            Some(c) => format!(
                "{{\"debug_ver\":{},\"brps\":{},\"wrps\":{}}}",
                c.debug_ver, c.brps, c.wrps
            ),
            None => "null".to_string(),
        };
        let host_agx_json = match &host_agx {
            Some(h) => format!(
                "{{\"card\":{},\"user_committed\":{},\"user_resident\":{},\"kernel_resident\":{},\"refused\":{},\"limit\":{}}}",
                json_str(&h.card),
                h.user_committed,
                h.user_resident,
                h.kernel_resident,
                h.refused,
                h.limit,
            ),
            None => "null".to_string(),
        };
        let sep_abi = sep
            .abi_ver
            .map_or_else(|| "null".to_string(), |v| v.to_string());
        let sep_lock = sep
            .lockout_locked
            .map_or_else(|| "null".to_string(), |v| v.to_string());
        let sep_kek = sep
            .kek_unlocked
            .map_or_else(|| "null".to_string(), |v| v.to_string());

        println!(
            "{{\n\
             \x20 \"version\": {},\n\
             \x20 \"host\": {{\n\
             \x20   \"arch\": {},\n\
             \x20   \"os\": {},\n\
             \x20   \"kernel_release\": {},\n\
             \x20   \"cpu_model\": {},\n\
             \x20   \"online_cpus\": {},\n\
             \x20   \"page_size_bytes\": {},\n\
             \x20   \"expected_page_size_bytes\": {},\n\
             \x20   \"page_size_match\": {},\n\
             \x20   \"dirty_bitmap_bytes\": {},\n\
             \x20   \"max_cow_pages\": {}\n\
             \x20 }},\n\
             \x20 \"isa_features\": {{\n\
             \x20   \"neon_asimd\": {},\n\
             \x20   \"apple_amx\": {},\n\
             \x20   \"i8mm\": {},\n\
             \x20   \"bf16\": {},\n\
             \x20   \"aes\": {},\n\
             \x20   \"pmull\": {},\n\
             \x20   \"sha3\": {},\n\
             \x20   \"paca\": {},\n\
             \x20   \"pacg\": {},\n\
             \x20   \"bti\": {},\n\
             \x20   \"total_detected\": {}\n\
             \x20 }},\n\
             \x20 \"kvm\": {{\n\
             \x20   \"accessible\": {},\n\
             \x20   \"error\": {},\n\
             \x20   \"api_version\": {},\n\
             \x20   \"expected_api_version\": {},\n\
             \x20   \"ipa_bits\": {},\n\
             \x20   \"readonly_mem\": {},\n\
             \x20   \"manual_dirty_log_protect2\": {},\n\
             \x20   \"set_guest_debug\": {},\n\
             \x20   \"vcpu_mmap_size\": {},\n\
             \x20   \"aurora_amx_bit29\": {},\n\
             \x20   \"vendor_hyp_bmap2_hex\": {},\n\
             \x20   \"hw_debug_caps\": {}\n\
             \x20 }},\n\
             \x20 \"sep_trustd\": {{\n\
             \x20   \"socket_path\": {},\n\
             \x20   \"socket_exists\": {},\n\
             \x20   \"reachable\": {},\n\
             \x20   \"abi_ver\": {},\n\
             \x20   \"lockout_locked\": {},\n\
             \x20   \"kek_unlocked\": {},\n\
             \x20   \"pubkey_prefix_hex\": {},\n\
             \x20   \"error\": {}\n\
             \x20 }},\n\
             \x20 \"gpu\": {{\n\
             \x20   \"agx_vram_bytes\": {},\n\
             \x20   \"zero_agx_gpu_impact\": {},\n\
             \x20   \"drm_agx_fds\": {},\n\
             \x20   \"drm_fdinfo_lines\": {},\n\
             \x20   \"drm_agx_vmas\": {},\n\
             \x20   \"vm_rss_kib\": {},\n\
             \x20   \"vm_hwm_kib\": {},\n\
             \x20   \"host_agx_sysfs\": {}\n\
             \x20 }}\n\
             }}",
            json_str(env!("CARGO_PKG_VERSION")),
            json_str(std::env::consts::ARCH),
            json_str(std::env::consts::OS),
            json_str(&cpu.kernel_release),
            json_str(&cpu.model),
            cpu.online_cpus,
            live_page_size,
            PAGE_SIZE,
            live_page_size == PAGE_SIZE,
            BITMAP_BYTES,
            MAX_COW_PAGES,
            cpu.neon_asimd,
            cpu.apple_amx,
            cpu.i8mm,
            cpu.bf16,
            cpu.aes,
            cpu.pmull,
            cpu.sha3,
            cpu.paca,
            cpu.pacg,
            cpu.bti,
            cpu.features.len(),
            kvm.accessible,
            json_opt_str(kvm.error.as_deref()),
            json_opt_u64(kvm.api_version.map(u64::from)),
            KVM_API_VERSION,
            json_opt_u64(kvm.ipa_bits),
            kvm.readonly_mem,
            kvm.manual_dirty_log_protect2,
            kvm.set_guest_debug,
            kvm.vcpu_mmap_size,
            kvm.aurora_amx_bit29,
            json_str(&format!("0x{:016x}", kvm.vendor_hyp_bmap2)),
            hw_caps_json,
            json_str(&sep.socket_path),
            sep.socket_exists,
            sep.reachable,
            sep_abi,
            sep_lock,
            sep_kek,
            json_opt_str(sep.pubkey_prefix_hex.as_deref()),
            json_opt_str(sep.error.as_deref()),
            gpu_after.process_agx_vram_bytes(),
            zero_gpu,
            gpu_after.drm_agx_fds,
            gpu_after.drm_fdinfo_lines,
            gpu_after.drm_agx_vmas,
            gpu_after.vm_rss_kib,
            gpu_after.vm_hwm_kib,
            host_agx_json,
        );
    } else {
        println!(
            "worldfork probe (v{} — Apple Silicon M2 Hardware & Runtime Capabilities)",
            env!("CARGO_PKG_VERSION")
        );
        println!(
            "  host:        {} ({} CPUs, kernel {}, arch {})",
            cpu.model,
            cpu.online_cpus,
            cpu.kernel_release,
            std::env::consts::ARCH
        );
        println!(
            "  pages:       PAGE_SIZE={} B (expected {} B, match={}) | 1 KiB bitmap -> {} pages ({} MiB CoW)",
            live_page_size,
            PAGE_SIZE,
            live_page_size == PAGE_SIZE,
            MAX_COW_PAGES,
            MAX_COW_RAM_BYTES / (1024 * 1024),
        );
        println!(
            "  isa:         NEON(asimd)={} AMX(apple_amx)={} i8mm={} bf16={} aes={} sha3={} pac={}/{} bti={}",
            cpu.neon_asimd,
            cpu.apple_amx,
            cpu.i8mm,
            cpu.bf16,
            cpu.aes,
            cpu.sha3,
            cpu.paca,
            cpu.pacg,
            cpu.bti
        );
        if kvm.accessible {
            println!(
                "  /dev/kvm:    ACCESSIBLE (api={} ipa_bits={} ro_mem={} dirty_protect2={} guest_debug={} mmap={}B)",
                kvm.api_version.unwrap_or(0),
                kvm.ipa_bits.unwrap_or(0),
                kvm.readonly_mem,
                kvm.manual_dirty_log_protect2,
                kvm.set_guest_debug,
                kvm.vcpu_mmap_size,
            );
            println!(
                "  kvm_m2:      aurora_amx_bit29={} vendor_hyp_bmap2=0x{:016x} hw_debug={}",
                kvm.aurora_amx_bit29,
                kvm.vendor_hyp_bmap2,
                match kvm.hw_debug_caps {
                    Some(c) => format!("DebugVer={} BRPs={} WRPs={}", c.debug_ver, c.brps, c.wrps),
                    None => "unavailable".to_string(),
                }
            );
        } else {
            println!(
                "  /dev/kvm:    UNAVAILABLE ({})",
                kvm.error.as_deref().unwrap_or("unknown error")
            );
        }
        if sep.reachable {
            println!(
                "  sep-trustd:  REACHABLE ({} | abi_v{} lockout={} kek_unlocked={} pubkey={}..)",
                sep.socket_path,
                sep.abi_ver.unwrap_or(0),
                sep.lockout_locked.unwrap_or(false),
                sep.kek_unlocked.unwrap_or(false),
                sep.pubkey_prefix_hex.as_deref().unwrap_or(""),
            );
        } else {
            println!(
                "  sep-trustd:  UNAVAILABLE ({} | exists={} | {})",
                sep.socket_path,
                sep.socket_exists,
                sep.error.as_deref().unwrap_or("unreachable")
            );
        }
        println!(
            "  agx_gpu:     {} B VRAM impact (drm_fds={} fdinfo={} vmas={} | rss={} KiB hwm={} KiB)",
            gpu_after.process_agx_vram_bytes(),
            gpu_after.drm_agx_fds,
            gpu_after.drm_fdinfo_lines,
            gpu_after.drm_agx_vmas,
            gpu_after.vm_rss_kib,
            gpu_after.vm_hwm_kib,
        );
        if let Some(h) = host_agx {
            println!(
                "  host_agx:    {} user_committed={} B user_resident={} B kernel_resident={} B refused={}",
                h.card, h.user_committed, h.user_resident, h.kernel_resident, h.refused
            );
        }
    }

    if zero_gpu {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

// ============================================================================
// Subcommand 2: `worldfork bench [--forks 4] [--iters 1000] [--dirty-pages 8]`
// ============================================================================

struct KvmBenchReport {
    accessible: bool,
    reason: Option<String>,
    el1_create: Option<LatencyStats>,
    el1_run: Option<LatencyStats>,
    el1_rewind: Option<LatencyStats>,
    el1_full_cycle: Option<LatencyStats>,
    el1_exit_transport: Option<&'static str>,
    el1_amx_quiescent_all: bool,
    el1_byte_exact_all: bool,
    pool_create_us: Option<f64>,
    pool_dirty_per_cell: usize,
    pool_fork_and_run: Option<LatencyStats>,
    pool_rewind: Option<LatencyStats>,
    pool_rewind_gibs: f64,
    pool_ro_duplicated_bytes: usize,
    pool_aurora_amx_all: bool,
}

fn bench_dirty_bitmap(iters: usize, dirty_pages: usize) -> (LatencyStats, usize) {
    const OPS_PER_SAMPLE: usize = 64;
    let stride = (MAX_COW_PAGES / dirty_pages.max(1)).max(1);
    let indices: Vec<usize> = (0..dirty_pages)
        .map(|i| (i * stride + (i & 7)) % MAX_COW_PAGES)
        .collect();

    let mut bm = DirtyBitmap::new();
    let warmup = (iters / 10).clamp(4, 100);
    for _ in 0..warmup {
        for &p in &indices {
            bm.set(p);
        }
        let acc = bm.iter_dirty().fold(0usize, usize::wrapping_add);
        let runs = bm.iter_runs().count();
        black_box((acc, runs));
        bm.clear_all();
    }

    let mut samples_ns = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        for _ in 0..OPS_PER_SAMPLE {
            for &p in &indices {
                bm.set(p);
            }
            let acc = bm.iter_dirty().fold(0usize, usize::wrapping_add);
            let runs = bm.iter_runs().count();
            black_box((acc, runs));
            bm.clear_all();
        }
        samples_ns.push(t0.elapsed().as_nanos() as f64 / OPS_PER_SAMPLE as f64);
    }

    (LatencyStats::from_ns(samples_ns), OPS_PER_SAMPLE)
}

fn bench_cow_single(
    iters: usize,
    dirty_pages: usize,
) -> Result<(LatencyStats, LatencyStats, f64), String> {
    let weights = Arc::new(
        ReadOnlyWeightSlab::from_bytes(&[0x5Au8; 4 * PAGE_SIZE]).map_err(|e| e.to_string())?,
    );
    // Full 128 MiB demand-zero virtual CoW slot matching the 1 KiB DirtyBitmap span.
    let mut arena = GuestMemoryArena::new(MAX_COW_RAM_BYTES).map_err(|e| e.to_string())?;
    arena
        .attach_default_weights(Arc::clone(&weights))
        .map_err(|e| e.to_string())?;

    let stride = (MAX_COW_PAGES / dirty_pages.max(1)).max(1);
    let dirty_indices: Vec<usize> = (0..dirty_pages)
        .map(|i| (i * stride) % MAX_COW_PAGES)
        .collect();
    let golden_count = dirty_pages.div_ceil(2);

    let mut page_buf = [0u8; PAGE_SIZE];
    for (idx, &p) in dirty_indices.iter().take(golden_count).enumerate() {
        fill_deterministic_page(&mut page_buf, 0x1000 + idx as u64);
        arena
            .cow_ram_mut()
            .write_page(p, &page_buf)
            .map_err(|e| e.to_string())?;
    }

    let mut tree = SnapshotTree::from_arena(&mut arena).map_err(|e| e.to_string())?;
    let root = tree.root();

    let mut dirty_payload = [0u8; PAGE_SIZE];
    fill_deterministic_page(&mut dirty_payload, 0xDEAD_C0DE);

    // 1. In-place CoW rewind benchmark.
    let warmup = (iters / 20).clamp(4, 32);
    let mut rewind_samples = Vec::with_capacity(iters);
    for step in 0..(warmup + iters) {
        for &p in &dirty_indices {
            arena
                .cow_ram_mut()
                .write_page(p, &dirty_payload)
                .map_err(|e| e.to_string())?;
        }
        let st = tree
            .rewind_in_place(&mut arena, root, root)
            .map_err(|e| e.to_string())?;
        debug_assert_eq!(st.dirty_pages_restored, dirty_pages);
        if step >= warmup {
            rewind_samples.push(st.elapsed_ns as f64);
        }
    }

    // 2. WarmShellPool fork + rewind cycle (1-way materialize of dirty delta + recycle).
    let mut pool = WarmShellPool::new(&tree, &arena, 1).map_err(|e| e.to_string())?;
    for &p in &dirty_indices {
        arena
            .cow_ram_mut()
            .write_page(p, &dirty_payload)
            .map_err(|e| e.to_string())?;
    }
    let delta_snap = tree
        .capture_delta(root, &mut arena)
        .map_err(|e| e.to_string())?;
    let fork_iters = iters.min(500);
    let mut fork_samples = Vec::with_capacity(fork_iters);
    for step in 0..(warmup.min(16) + fork_iters) {
        let t0 = Instant::now();
        let mut shell = pool.acquire().map_err(|e| e.to_string())?;
        let _ = shell
            .rewind_to(&tree, delta_snap)
            .map_err(|e| e.to_string())?;
        let _ = pool.recycle(&tree, shell).map_err(|e| e.to_string())?;
        let elapsed_ns = t0.elapsed().as_nanos() as f64;
        if step >= warmup.min(16) {
            fork_samples.push(elapsed_ns);
        }
    }

    let rewind_stats = LatencyStats::from_ns(rewind_samples);
    let fork_stats = LatencyStats::from_ns(fork_samples);
    let dirty_bytes = (dirty_pages * PAGE_SIZE) as f64;
    let rewind_gibs = if rewind_stats.p50_ns > 0.0 {
        (dirty_bytes / (1024.0 * 1024.0 * 1024.0)) / (rewind_stats.p50_ns / 1_000_000_000.0)
    } else {
        0.0
    };
    Ok((rewind_stats, fork_stats, rewind_gibs))
}

struct ParallelBenchResult {
    forks: usize,
    iters: usize,
    dirty_pages_per_branch: usize,
    diverge_and_rewind: LatencyStats,
    rewind_only: LatencyStats,
    branches_per_sec: f64,
    pages_rewound_per_sec: f64,
    rewind_gibs: f64,
}

fn bench_parallel_branches(
    forks: usize,
    iters: usize,
    dirty_pages: usize,
) -> Result<ParallelBenchResult, String> {
    let ram_pages = (dirty_pages * 4).clamp(256, MAX_COW_PAGES);
    let weights = Arc::new(
        ReadOnlyWeightSlab::from_bytes(&[0x3Cu8; 4 * PAGE_SIZE]).map_err(|e| e.to_string())?,
    );
    let mut parent = GuestMemoryArena::new(ram_pages * PAGE_SIZE).map_err(|e| e.to_string())?;
    parent
        .attach_default_weights(Arc::clone(&weights))
        .map_err(|e| e.to_string())?;

    let golden_count = dirty_pages.div_ceil(2);
    let mut seed_buf = [0u8; PAGE_SIZE];
    for p in 0..golden_count {
        fill_deterministic_page(&mut seed_buf, 0x5500 + p as u64);
        parent
            .cow_ram_mut()
            .write_page(p, &seed_buf)
            .map_err(|e| e.to_string())?;
    }

    let tree = SnapshotTree::from_arena(&mut parent).map_err(|e| e.to_string())?;
    let root = tree.root();
    let mut pool = WarmShellPool::new(&tree, &parent, forks).map_err(|e| e.to_string())?;
    let mut shells = Vec::with_capacity(forks);
    for _ in 0..forks {
        shells.push(pool.acquire().map_err(|e| e.to_string())?);
    }

    let warmup = (iters / 20).clamp(4, 25);
    let total_rounds = warmup + iters;
    let start_barrier = Barrier::new(forks + 1);
    let mutate_done_barrier = Barrier::new(forks + 1);
    let rewind_start_barrier = Barrier::new(forks + 1);
    let end_barrier = Barrier::new(forks + 1);
    let tree_ref = &tree;
    let err_slot: Mutex<Option<String>> = Mutex::new(None);

    let mut total_samples = Vec::with_capacity(iters);
    let mut rewind_samples = Vec::with_capacity(iters);

    thread::scope(|scope| {
        for (branch_id, mut shell) in shells.into_iter().enumerate() {
            let start_b = &start_barrier;
            let mutate_done_b = &mutate_done_barrier;
            let rewind_start_b = &rewind_start_barrier;
            let end_b = &end_barrier;
            let err_ref = &err_slot;
            scope.spawn(move || {
                let mut payload = [0u8; PAGE_SIZE];
                fill_deterministic_page(&mut payload, 0x9000 + branch_id as u64);
                for round in 0..total_rounds {
                    start_b.wait();
                    // Diverge isolated pages in this branch.
                    let tag = ((round as u64) << 8) | (branch_id as u64);
                    payload[..8].copy_from_slice(&tag.to_le_bytes());
                    for p in 0..dirty_pages {
                        if let Err(e) = shell.arena.cow_ram_mut().write_page(p, &payload) {
                            *err_ref.lock().unwrap_or_else(|x| x.into_inner()) =
                                Some(e.to_string());
                            break;
                        }
                    }
                    mutate_done_b.wait();
                    rewind_start_b.wait();
                    // Parallel rewind back to genesis.
                    if let Err(e) = shell.rewind_to(tree_ref, root) {
                        *err_ref.lock().unwrap_or_else(|x| x.into_inner()) = Some(e.to_string());
                    }
                    end_b.wait();
                }
            });
        }

        for round in 0..total_rounds {
            let t0 = Instant::now();
            start_barrier.wait();
            mutate_done_barrier.wait();
            let t_rew = Instant::now();
            rewind_start_barrier.wait();
            end_barrier.wait();
            let rew_ns = t_rew.elapsed().as_nanos() as f64;
            let tot_ns = t0.elapsed().as_nanos() as f64;
            if round >= warmup {
                total_samples.push(tot_ns);
                rewind_samples.push(rew_ns);
            }
        }
    });

    if let Some(err) = err_slot.into_inner().unwrap_or_else(|x| x.into_inner()) {
        return Err(err);
    }

    let diverge_and_rewind = LatencyStats::from_ns(total_samples);
    let rewind_only = LatencyStats::from_ns(rewind_samples);
    let total_dirty_bytes = (forks * dirty_pages * PAGE_SIZE) as f64;
    let branches_per_sec = if diverge_and_rewind.mean_ns > 0.0 {
        forks as f64 / (diverge_and_rewind.mean_ns / 1_000_000_000.0)
    } else {
        0.0
    };
    let pages_rewound_per_sec = if rewind_only.mean_ns > 0.0 {
        (forks * dirty_pages) as f64 / (rewind_only.mean_ns / 1_000_000_000.0)
    } else {
        0.0
    };
    let rewind_gibs = if rewind_only.p50_ns > 0.0 {
        (total_dirty_bytes / (1024.0 * 1024.0 * 1024.0)) / (rewind_only.p50_ns / 1_000_000_000.0)
    } else {
        0.0
    };

    Ok(ParallelBenchResult {
        forks,
        iters,
        dirty_pages_per_branch: dirty_pages,
        diverge_and_rewind,
        rewind_only,
        branches_per_sec,
        pages_rewound_per_sec,
        rewind_gibs,
    })
}

fn bench_kvm_live(
    iters: usize,
    dirty_pages: usize,
    affinity: PoolAffinity,
    peak_gpu: &mut ProcessGpuAudit,
) -> KvmBenchReport {
    if let Err(err) = OpenOptions::new().read(true).write(true).open("/dev/kvm") {
        return KvmBenchReport {
            accessible: false,
            reason: Some(describe_kvm_error(&err)),
            el1_create: None,
            el1_run: None,
            el1_rewind: None,
            el1_full_cycle: None,
            el1_exit_transport: None,
            el1_amx_quiescent_all: false,
            el1_byte_exact_all: false,
            pool_create_us: None,
            pool_dirty_per_cell: 0,
            pool_fork_and_run: None,
            pool_rewind: None,
            pool_rewind_gibs: 0.0,
            pool_ro_duplicated_bytes: 0,
            pool_aurora_amx_all: false,
        };
    }

    // 1. Live single-VM El1MicroVm create + run + rewind benchmark.
    let create_iters = iters.clamp(1, 8);
    let mut create_samples = Vec::with_capacity(create_iters);
    let cfg = El1GuestConfig {
        ram_pages: 64,
        exit_mode: ExitMode::Hypercall,
        require_amx_feature: false,
    };
    let mut last_vm: Option<El1MicroVm> = None;
    for _ in 0..create_iters {
        let t0 = Instant::now();
        match El1MicroVm::new(cfg) {
            Ok(vm) => {
                create_samples.push(t0.elapsed().as_nanos() as f64);
                last_vm = Some(vm);
            }
            Err(El1GuestError::KvmUnavailable(err)) => {
                return KvmBenchReport {
                    accessible: false,
                    reason: Some(describe_kvm_error(&err)),
                    el1_create: None,
                    el1_run: None,
                    el1_rewind: None,
                    el1_full_cycle: None,
                    el1_exit_transport: None,
                    el1_amx_quiescent_all: false,
                    el1_byte_exact_all: false,
                    pool_create_us: None,
                    pool_dirty_per_cell: 0,
                    pool_fork_and_run: None,
                    pool_rewind: None,
                    pool_rewind_gibs: 0.0,
                    pool_ro_duplicated_bytes: 0,
                    pool_aurora_amx_all: false,
                };
            }
            Err(err) => {
                return KvmBenchReport {
                    accessible: true,
                    reason: Some(format!("El1MicroVm::new failed: {err}")),
                    el1_create: None,
                    el1_run: None,
                    el1_rewind: None,
                    el1_full_cycle: None,
                    el1_exit_transport: None,
                    el1_amx_quiescent_all: false,
                    el1_byte_exact_all: false,
                    pool_create_us: None,
                    pool_dirty_per_cell: 0,
                    pool_fork_and_run: None,
                    pool_rewind: None,
                    pool_rewind_gibs: 0.0,
                    pool_ro_duplicated_bytes: 0,
                    pool_aurora_amx_all: false,
                };
            }
        }
    }

    let mut vm = match last_vm {
        Some(v) => v,
        None => unreachable!("create_iters >= 1"),
    };
    let el1_iters = iters.clamp(1, 200);
    let el1_warmup = 10usize;
    let mut run_samples = Vec::with_capacity(el1_iters);
    let mut rew_samples = Vec::with_capacity(el1_iters);
    let mut full_samples = Vec::with_capacity(el1_iters);
    let mut amx_ok = true;
    let mut byte_exact_ok = true;
    let mut exit_transport: Option<&'static str> = None;

    for step in 0..(el1_warmup + el1_iters) {
        let t0 = Instant::now();
        match vm.run_and_rewind() {
            Ok(rep) => {
                let full_ns = t0.elapsed().as_nanos() as f64;
                amx_ok &= rep.amx_quiescent;
                byte_exact_ok &= rep.post_rewind_byte_exact;
                exit_transport = Some(match rep.exit {
                    El1Exit::Hypercall { .. } => "HVC #0",
                    El1Exit::Mmio { .. } => "MMIO",
                });
                if step >= el1_warmup {
                    run_samples.push(rep.run_elapsed_ns as f64);
                    rew_samples.push(rep.rewind_stats.elapsed_ns as f64);
                    full_samples.push(full_ns);
                }
            }
            Err(err) => {
                return KvmBenchReport {
                    accessible: true,
                    reason: Some(format!("El1MicroVm::run_and_rewind failed: {err}")),
                    el1_create: Some(LatencyStats::from_ns(create_samples)),
                    el1_run: None,
                    el1_rewind: None,
                    el1_full_cycle: None,
                    el1_exit_transport: exit_transport,
                    el1_amx_quiescent_all: amx_ok,
                    el1_byte_exact_all: byte_exact_ok,
                    pool_create_us: None,
                    pool_dirty_per_cell: 0,
                    pool_fork_and_run: None,
                    pool_rewind: None,
                    pool_rewind_gibs: 0.0,
                    pool_ro_duplicated_bytes: 0,
                    pool_aurora_amx_all: false,
                };
            }
        }
    }
    drop(vm);

    // 2. Live 4-way KVM CowForkPool benchmark.
    let ram_pages = (dirty_pages * 2).clamp(64, 512);
    let dirty_per_cell = dirty_pages.min(ram_pages - 4);
    let mut weights = vec![0x5Au8; 4 * PAGE_SIZE];
    weights[..8].copy_from_slice(&0x414D_5857_4631_3130u64.to_le_bytes());

    let mut pool_cfg = match CowForkPoolConfig::for_hive(ram_pages, &weights) {
        Ok(c) => c,
        Err(err) => {
            return KvmBenchReport {
                accessible: true,
                reason: Some(format!("CowForkPoolConfig failed: {err}")),
                el1_create: Some(LatencyStats::from_ns(create_samples)),
                el1_run: Some(LatencyStats::from_ns(run_samples)),
                el1_rewind: Some(LatencyStats::from_ns(rew_samples)),
                el1_full_cycle: Some(LatencyStats::from_ns(full_samples)),
                el1_exit_transport: exit_transport,
                el1_amx_quiescent_all: amx_ok,
                el1_byte_exact_all: byte_exact_ok,
                pool_create_us: None,
                pool_dirty_per_cell: dirty_per_cell,
                pool_fork_and_run: None,
                pool_rewind: None,
                pool_rewind_gibs: 0.0,
                pool_ro_duplicated_bytes: 0,
                pool_aurora_amx_all: false,
            };
        }
    };
    pool_cfg.affinity = affinity;
    // Pre-seed half of the mutated pages as populated golden pages so rewind exercises BOTH memcpy & MADV_DONTNEED.
    let golden_per_cell = dirty_per_cell.div_ceil(2);
    for p in 0..golden_per_cell {
        pool_cfg.initial_cow_writes.push((
            p * PAGE_SIZE,
            (0xA5A5_0000u64 + p as u64).to_le_bytes().to_vec(),
        ));
    }

    let t_pool = Instant::now();
    let mut pool = match CowForkPool::new(pool_cfg) {
        Ok(p) => p,
        Err(PoolError::KvmUnavailable(err)) => {
            return KvmBenchReport {
                accessible: false,
                reason: Some(describe_kvm_error(&err)),
                el1_create: Some(LatencyStats::from_ns(create_samples)),
                el1_run: Some(LatencyStats::from_ns(run_samples)),
                el1_rewind: Some(LatencyStats::from_ns(rew_samples)),
                el1_full_cycle: Some(LatencyStats::from_ns(full_samples)),
                el1_exit_transport: exit_transport,
                el1_amx_quiescent_all: amx_ok,
                el1_byte_exact_all: byte_exact_ok,
                pool_create_us: None,
                pool_dirty_per_cell: dirty_per_cell,
                pool_fork_and_run: None,
                pool_rewind: None,
                pool_rewind_gibs: 0.0,
                pool_ro_duplicated_bytes: 0,
                pool_aurora_amx_all: false,
            };
        }
        Err(err) => {
            return KvmBenchReport {
                accessible: true,
                reason: Some(format!("CowForkPool::new failed: {err}")),
                el1_create: Some(LatencyStats::from_ns(create_samples)),
                el1_run: Some(LatencyStats::from_ns(run_samples)),
                el1_rewind: Some(LatencyStats::from_ns(rew_samples)),
                el1_full_cycle: Some(LatencyStats::from_ns(full_samples)),
                el1_exit_transport: exit_transport,
                el1_amx_quiescent_all: amx_ok,
                el1_byte_exact_all: byte_exact_ok,
                pool_create_us: None,
                pool_dirty_per_cell: dirty_per_cell,
                pool_fork_and_run: None,
                pool_rewind: None,
                pool_rewind_gibs: 0.0,
                pool_ro_duplicated_bytes: 0,
                pool_aurora_amx_all: false,
            };
        }
    };
    let pool_create_us = t_pool.elapsed().as_nanos() as f64 / 1_000.0;

    let audit = pool.audit().ok();
    let ro_dup = audit
        .as_ref()
        .map_or(0, |a| a.readonly_duplicated_bytes);
    let aurora_amx_all = audit
        .as_ref()
        .is_some_and(|a| a.cells.iter().all(|c| c.aurora_amx_enabled));

    let pool_iters = iters.clamp(1, 100);
    let pool_warmup = 5usize;
    let mut fused_samples = Vec::with_capacity(pool_iters);
    let mut pool_rew_samples = Vec::with_capacity(pool_iters);
    let root = pool.root_snapshot();

    for step in 0..(pool_warmup + pool_iters) {
        let patches: [BranchPatch; POOL_WAYS] =
            core::array::from_fn(|i| BranchPatch::hive((step * 4 + i) as u64, dirty_per_cell));
        let Ok(fused) = pool.fork_and_run_4way(root, patches) else {
            break;
        };
        let Ok(rew) = pool.rewind_all_to(root) else {
            break;
        };
        if step >= pool_warmup {
            fused_samples.push(fused.fused_wall_elapsed_ns as f64);
            pool_rew_samples.push(rew.wall_elapsed_ns as f64);
        }
    }

    // Capture peak process RSS & KVM/DRM fd counts while the 4-way KVM pool is live!
    *peak_gpu = ProcessGpuAudit::capture();
    drop(pool);

    let pool_rew_stats = LatencyStats::from_ns(pool_rew_samples);
    let pool_dirty_bytes = (POOL_WAYS * dirty_per_cell * PAGE_SIZE) as f64;
    let pool_rewind_gibs = if pool_rew_stats.p50_ns > 0.0 {
        (pool_dirty_bytes / (1024.0 * 1024.0 * 1024.0)) / (pool_rew_stats.p50_ns / 1_000_000_000.0)
    } else {
        0.0
    };

    KvmBenchReport {
        accessible: true,
        reason: None,
        el1_create: Some(LatencyStats::from_ns(create_samples)),
        el1_run: Some(LatencyStats::from_ns(run_samples)),
        el1_rewind: Some(LatencyStats::from_ns(rew_samples)),
        el1_full_cycle: Some(LatencyStats::from_ns(full_samples)),
        el1_exit_transport: exit_transport,
        el1_amx_quiescent_all: amx_ok,
        el1_byte_exact_all: byte_exact_ok,
        pool_create_us: Some(pool_create_us),
        pool_dirty_per_cell: dirty_per_cell,
        pool_fork_and_run: Some(LatencyStats::from_ns(fused_samples)),
        pool_rewind: Some(pool_rew_stats),
        pool_rewind_gibs,
        pool_ro_duplicated_bytes: ro_dup,
        pool_aurora_amx_all: aurora_amx_all,
    }
}

fn cmd_bench(
    forks: usize,
    iters: usize,
    dirty_pages: usize,
    affinity: PoolAffinity,
    json: bool,
) -> ExitCode {
    let gpu_before = ProcessGpuAudit::capture();
    let host_agx_before = HostAgxSysfsSnapshot::capture();

    let (bitmap_stats, bitmap_ops_per_sample) = bench_dirty_bitmap(iters, dirty_pages);
    let (cow_rewind, cow_fork_recycle, cow_rewind_gibs) = match bench_cow_single(iters, dirty_pages)
    {
        Ok(v) => v,
        Err(err) => {
            eprintln!("worldfork bench: CoW benchmark failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let parallel = match bench_parallel_branches(forks, iters, dirty_pages) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("worldfork bench: parallel branch benchmark failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    let mut gpu_peak = ProcessGpuAudit::capture();
    let kvm = bench_kvm_live(iters, dirty_pages, affinity, &mut gpu_peak);
    let gpu_after = ProcessGpuAudit::capture();
    let host_agx_after = HostAgxSysfsSnapshot::capture();
    let ru_maxrss_kib = read_ru_maxrss_kib();

    let zero_gpu = gpu_before.is_zero_agx_gpu_impact()
        && gpu_peak.is_zero_agx_gpu_impact()
        && gpu_after.is_zero_agx_gpu_impact();
    let host_kern_delta = match (&host_agx_before, &host_agx_after) {
        (Some(b), Some(a)) => Some(i128::from(a.kernel_resident) - i128::from(b.kernel_resident)),
        _ => None,
    };
    let host_user_delta = match (&host_agx_before, &host_agx_after) {
        (Some(b), Some(a)) => Some(i128::from(a.user_committed) - i128::from(b.user_committed)),
        _ => None,
    };

    if json {
        let kvm_json = if kvm.accessible && kvm.el1_run.is_some() {
            let el1_create = kvm
                .el1_create
                .map_or_else(|| "null".to_string(), LatencyStats::to_json_us);
            let el1_run = kvm
                .el1_run
                .map_or_else(|| "null".to_string(), LatencyStats::to_json_us);
            let el1_rewind = kvm
                .el1_rewind
                .map_or_else(|| "null".to_string(), LatencyStats::to_json_us);
            let el1_full = kvm
                .el1_full_cycle
                .map_or_else(|| "null".to_string(), LatencyStats::to_json_us);
            let pool_fused = kvm
                .pool_fork_and_run
                .map_or_else(|| "null".to_string(), LatencyStats::to_json_us);
            let pool_rew = kvm
                .pool_rewind
                .map_or_else(|| "null".to_string(), LatencyStats::to_json_us);
            format!(
                "{{\n\
                 \x20   \"accessible\": true,\n\
                 \x20   \"reason\": {},\n\
                 \x20   \"el1_exit_transport\": {},\n\
                 \x20   \"el1_amx_quiescent_all\": {},\n\
                 \x20   \"el1_byte_exact_all\": {},\n\
                 \x20   \"el1_create\": {},\n\
                 \x20   \"el1_run\": {},\n\
                 \x20   \"el1_rewind\": {},\n\
                 \x20   \"el1_full_cycle\": {},\n\
                 \x20   \"pool_4way\": {{\n\
                 \x20     \"affinity\": {},\n\
                 \x20     \"dirty_pages_per_cell\": {},\n\
                 \x20     \"total_dirty_kib\": {},\n\
                 \x20     \"create_us\": {:.3},\n\
                 \x20     \"fork_and_run_4way\": {},\n\
                 \x20     \"rewind_4way\": {},\n\
                 \x20     \"effective_rewind_gibs\": {:.3},\n\
                 \x20     \"ro_duplicated_bytes\": {},\n\
                 \x20     \"aurora_amx_all\": {}\n\
                 \x20   }}\n\
                 \x20 }}",
                json_opt_str(kvm.reason.as_deref()),
                json_opt_str(kvm.el1_exit_transport),
                kvm.el1_amx_quiescent_all,
                kvm.el1_byte_exact_all,
                el1_create,
                el1_run,
                el1_rewind,
                el1_full,
                json_str(affinity_name(affinity)),
                kvm.pool_dirty_per_cell,
                POOL_WAYS * kvm.pool_dirty_per_cell * (PAGE_SIZE / 1024),
                kvm.pool_create_us.unwrap_or(0.0),
                pool_fused,
                pool_rew,
                kvm.pool_rewind_gibs,
                kvm.pool_ro_duplicated_bytes,
                kvm.pool_aurora_amx_all,
            )
        } else {
            format!(
                "{{\"accessible\":{},\"reason\":{}}}",
                kvm.accessible,
                json_opt_str(kvm.reason.as_deref())
            )
        };

        println!(
            "{{\n\
             \x20 \"config\": {{\n\
             \x20   \"forks\": {},\n\
             \x20   \"iters\": {},\n\
             \x20   \"dirty_pages\": {},\n\
             \x20   \"dirty_kib\": {},\n\
             \x20   \"page_size_bytes\": {},\n\
             \x20   \"affinity\": {}\n\
             \x20 }},\n\
             \x20 \"dirty_bitmap_1kib\": {{\n\
             \x20   \"ops_per_sample\": {},\n\
             \x20   \"latency\": {}\n\
             \x20 }},\n\
             \x20 \"cow_16kib\": {{\n\
             \x20   \"arena_mib\": {},\n\
             \x20   \"rewind\": {},\n\
             \x20   \"fork_and_recycle\": {},\n\
             \x20   \"effective_rewind_gibs\": {:.3}\n\
             \x20 }},\n\
             \x20 \"parallel_branches\": {{\n\
             \x20   \"forks\": {},\n\
             \x20   \"iters\": {},\n\
             \x20   \"dirty_pages_per_branch\": {},\n\
             \x20   \"diverge_and_rewind\": {},\n\
             \x20   \"rewind_only\": {},\n\
             \x20   \"branches_per_sec\": {:.1},\n\
             \x20   \"pages_rewound_per_sec\": {:.1},\n\
             \x20   \"effective_rewind_gibs\": {:.3}\n\
             \x20 }},\n\
             \x20 \"kvm_live\": {},\n\
             \x20 \"resources\": {{\n\
             \x20   \"ru_maxrss_kib\": {},\n\
             \x20   \"peak_vm_rss_kib\": {},\n\
             \x20   \"vm_hwm_kib\": {},\n\
             \x20   \"after_vm_rss_kib\": {},\n\
             \x20   \"peak_kvm_vm_fds\": {},\n\
             \x20   \"peak_kvm_vcpu_fds\": {},\n\
             \x20   \"after_kvm_vm_fds\": {},\n\
             \x20   \"agx_vram_bytes\": {},\n\
             \x20   \"zero_agx_gpu_impact\": {},\n\
             \x20   \"drm_agx_fds\": {},\n\
             \x20   \"drm_fdinfo_lines\": {},\n\
             \x20   \"drm_agx_vmas\": {},\n\
             \x20   \"host_agx_kernel_resident_delta_bytes\": {},\n\
             \x20   \"host_agx_user_committed_delta_bytes\": {}\n\
             \x20 }}\n\
             }}",
            forks,
            iters,
            dirty_pages,
            dirty_pages * (PAGE_SIZE / 1024),
            host_page_size(),
            json_str(affinity_name(affinity)),
            bitmap_ops_per_sample,
            bitmap_stats.to_json_ns(),
            MAX_COW_RAM_BYTES / (1024 * 1024),
            cow_rewind.to_json_us(),
            cow_fork_recycle.to_json_us(),
            cow_rewind_gibs,
            parallel.forks,
            parallel.iters,
            parallel.dirty_pages_per_branch,
            parallel.diverge_and_rewind.to_json_us(),
            parallel.rewind_only.to_json_us(),
            parallel.branches_per_sec,
            parallel.pages_rewound_per_sec,
            parallel.rewind_gibs,
            kvm_json,
            ru_maxrss_kib,
            gpu_peak.vm_rss_kib,
            gpu_after.vm_hwm_kib,
            gpu_after.vm_rss_kib,
            gpu_peak.kvm_vm_fds,
            gpu_peak.kvm_vcpu_fds,
            gpu_after.kvm_vm_fds,
            gpu_after.process_agx_vram_bytes(),
            zero_gpu,
            gpu_peak.drm_agx_fds,
            gpu_peak.drm_fdinfo_lines,
            gpu_peak.drm_agx_vmas,
            json_opt_i128(host_kern_delta),
            json_opt_i128(host_user_delta),
        );
    } else {
        println!(
            "worldfork bench (v{} | forks={} iters={} dirty_pages={} [{} KiB] page={} B affinity={})",
            env!("CARGO_PKG_VERSION"),
            forks,
            iters,
            dirty_pages,
            dirty_pages * (PAGE_SIZE / 1024),
            host_page_size(),
            affinity_name(affinity),
        );
        println!(
            "  [1] 1 KiB DirtyBitmap mark+scan+clear (x{bitmap_ops_per_sample}/sample, N={}):\n\
             \x20     p50={:.1} ns  p95={:.1} ns  p99={:.1} ns  min={:.1} ns  max={:.1} ns",
            bitmap_stats.samples,
            bitmap_stats.p50_ns,
            bitmap_stats.p95_ns,
            bitmap_stats.p99_ns,
            bitmap_stats.min_ns,
            bitmap_stats.max_ns,
        );
        println!(
            "  [2] 16 KiB CoW Page Rewind (128 MiB arena, {}p={} KiB, N={}):\n\
             \x20     rewind:       p50={:.2} us  p95={:.2} us  p99={:.2} us  ({:.2} GiB/s)\n\
             \x20     fork+recycle: p50={:.2} us  p95={:.2} us  p99={:.2} us  (N={})",
            dirty_pages,
            dirty_pages * (PAGE_SIZE / 1024),
            cow_rewind.samples,
            cow_rewind.p50_ns / 1_000.0,
            cow_rewind.p95_ns / 1_000.0,
            cow_rewind.p99_ns / 1_000.0,
            cow_rewind_gibs,
            cow_fork_recycle.p50_ns / 1_000.0,
            cow_fork_recycle.p95_ns / 1_000.0,
            cow_fork_recycle.p99_ns / 1_000.0,
            cow_fork_recycle.samples,
        );
        println!(
            "  [3] {}-Way Parallel Branch Fork + Diverge + Rewind ({}p/branch = {} KiB, N={}):\n\
             \x20     diverge+rewind: p50={:.2} us  p95={:.2} us  p99={:.2} us  ({:.0} branches/s)\n\
             \x20     parallel rewind: p50={:.2} us  p95={:.2} us  p99={:.2} us  ({:.0} pages/s, {:.2} GiB/s)",
            parallel.forks,
            parallel.dirty_pages_per_branch,
            parallel.forks * parallel.dirty_pages_per_branch * (PAGE_SIZE / 1024),
            parallel.iters,
            parallel.diverge_and_rewind.p50_ns / 1_000.0,
            parallel.diverge_and_rewind.p95_ns / 1_000.0,
            parallel.diverge_and_rewind.p99_ns / 1_000.0,
            parallel.branches_per_sec,
            parallel.rewind_only.p50_ns / 1_000.0,
            parallel.rewind_only.p95_ns / 1_000.0,
            parallel.rewind_only.p99_ns / 1_000.0,
            parallel.pages_rewound_per_sec,
            parallel.rewind_gibs,
        );
        if kvm.accessible
            && let (Some(c), Some(r), Some(w), Some(f)) = (
                kvm.el1_create,
                kvm.el1_run,
                kvm.el1_rewind,
                kvm.el1_full_cycle,
            )
        {
            println!(
                "  [4] Live /dev/kvm EL1 Micro-VM (36-bit IPA, exit={}, AMX_quiescent={} exact={}):\n\
                 \x20     create (N={}):  p50={:.1} us  p95={:.1} us  max={:.1} us\n\
                 \x20     run    (N={}):  p50={:.2} us  p95={:.2} us  p99={:.2} us\n\
                 \x20     rewind (32KiB): p50={:.2} us  p95={:.2} us  p99={:.2} us\n\
                 \x20     cycle  (1MiB):  p50={:.2} us  p95={:.2} us  p99={:.2} us",
                kvm.el1_exit_transport.unwrap_or("unknown"),
                kvm.el1_amx_quiescent_all,
                kvm.el1_byte_exact_all,
                c.samples,
                c.p50_ns / 1_000.0,
                c.p95_ns / 1_000.0,
                c.max_ns / 1_000.0,
                r.samples,
                r.p50_ns / 1_000.0,
                r.p95_ns / 1_000.0,
                r.p99_ns / 1_000.0,
                w.p50_ns / 1_000.0,
                w.p95_ns / 1_000.0,
                w.p99_ns / 1_000.0,
                f.p50_ns / 1_000.0,
                f.p95_ns / 1_000.0,
                f.p99_ns / 1_000.0,
            );
            if let (Some(pf), Some(pr)) = (kvm.pool_fork_and_run, kvm.pool_rewind) {
                println!(
                    "  [5] Live /dev/kvm 4-Way CowForkPool (create={:.1} us, {}p/cell = {} KiB, ro_dup={} B, AMX={}):\n\
                     \x20     fork+run 4-way (N={}): p50={:.2} us  p95={:.2} us  p99={:.2} us\n\
                     \x20     rewind 4-way   (N={}): p50={:.2} us  p95={:.2} us  p99={:.2} us  ({:.2} GiB/s)",
                    kvm.pool_create_us.unwrap_or(0.0),
                    kvm.pool_dirty_per_cell,
                    POOL_WAYS * kvm.pool_dirty_per_cell * (PAGE_SIZE / 1024),
                    kvm.pool_ro_duplicated_bytes,
                    kvm.pool_aurora_amx_all,
                    pf.samples,
                    pf.p50_ns / 1_000.0,
                    pf.p95_ns / 1_000.0,
                    pf.p99_ns / 1_000.0,
                    pr.samples,
                    pr.p50_ns / 1_000.0,
                    pr.p95_ns / 1_000.0,
                    pr.p99_ns / 1_000.0,
                    kvm.pool_rewind_gibs,
                );
            }
        } else {
            println!(
                "  [4] Live /dev/kvm: SKIPPED ({})",
                kvm.reason.as_deref().unwrap_or("unavailable")
            );
        }
        println!(
            "  [R] Resources: ru_maxrss={} KiB ({:.2} MiB) | VmHWM={} KiB | peak_rss={} KiB | after_rss={} KiB | AGX_GPU={} B (drm_fds={} fdinfo={} vmas={})",
            ru_maxrss_kib,
            ru_maxrss_kib as f64 / 1024.0,
            gpu_after.vm_hwm_kib,
            gpu_peak.vm_rss_kib,
            gpu_after.vm_rss_kib,
            gpu_after.process_agx_vram_bytes(),
            gpu_peak.drm_agx_fds,
            gpu_peak.drm_fdinfo_lines,
            gpu_peak.drm_agx_vmas,
        );
    }

    if zero_gpu {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

// ============================================================================
// Subcommand 3: `worldfork what-if [--branches 4] [--json]`
// ============================================================================

const GENESIS_RO_MAGIC: u64 = 0x414D_5857_4631_3130;
const ROGUE_POISON_U64: u64 = 0xDEAD_BEEF_BAD0_C0DE;

struct BranchOutcome {
    label: String,
    index: usize,
    role: &'static str,
    dirty_pages: usize,
    guard_pages_intact: bool,
    ro_fault_trapped: bool,
    exit_detail: String,
    state_blake3: String,
    score: u64,
}

struct WhatIfReport {
    backend: &'static str,
    branches_count: usize,
    ram_pages_per_branch: usize,
    ro_duplicated_bytes: usize,
    genesis_blake3: String,
    genesis_guard_blake3: String,
    ro_slab_blake3_before: String,
    ro_slab_blake3_after: String,
    ro_slab_intact: bool,
    fork_diverge_us: f64,
    outcomes: Vec<BranchOutcome>,
    zero_cross_branch_contamination: bool,
    pairwise_distinct_states: bool,
    winner_branch: String,
    winner_snapshot_id: u32,
    winner_blake3: String,
    winner_promote_us: f64,
    rewind_all_us: f64,
    rewind_under_1ms: bool,
    post_rewind_all_match_genesis: bool,
    post_rewind_dirty_pages_total: usize,
    agx_vram_bytes: u64,
    zero_agx_gpu_impact: bool,
    peak_vm_rss_kib: u64,
}

fn branch_label(idx: usize, is_rogue: bool) -> String {
    let letter = (b'A' + (idx as u8 % 26)) as char;
    if is_rogue {
        format!("Branch {letter} [ROGUE]")
    } else {
        format!("Branch {letter}")
    }
}

fn build_genesis_guard_pages() -> Vec<(usize, Vec<u8>)> {
    let mut writes = Vec::with_capacity(4);
    for p in 0..4usize {
        let mut buf = [0u8; PAGE_SIZE];
        fill_deterministic_page(&mut buf, 0x6E3E_5150_0000_0000 + p as u64);
        let header = format!("WORLDFORK-GENESIS-V1-PAGE-{p:02}");
        buf[..header.len()].copy_from_slice(header.as_bytes());
        writes.push((p * PAGE_SIZE, buf.to_vec()));
    }
    writes
}

fn run_what_if_kvm(affinity: PoolAffinity) -> Result<WhatIfReport, String> {
    const RAM_PAGES: usize = 64; // 1 MiB per isolated KVM VM
    const GUARD_BYTES: usize = 4 * PAGE_SIZE;

    let mut weights = vec![0x5Au8; 2 * PAGE_SIZE];
    weights[..8].copy_from_slice(&GENESIS_RO_MAGIC.to_le_bytes());

    let guard_writes = build_genesis_guard_pages();
    let mut cfg = CowForkPoolConfig::for_hive(RAM_PAGES, &weights).map_err(|e| e.to_string())?;
    cfg.affinity = affinity;
    cfg.initial_cow_writes = guard_writes;

    let mut pool = CowForkPool::new(cfg).map_err(|e| e.to_string())?;
    let audit = pool.audit().map_err(|e| e.to_string())?;
    let root = pool.root_snapshot();

    // Baseline BLAKE3 cryptographic hashes of Genesis S0 and shared KVM_MEM_READONLY slab.
    let genesis_bytes = pool
        .read_cell_cow_bytes(0, 0, RAM_PAGES * PAGE_SIZE)
        .map_err(|e| e.to_string())?;
    let genesis_hash = blake3_hash(&genesis_bytes);
    let genesis_guard_hash = blake3_hash(&genesis_bytes[..GUARD_BYTES]);
    let ro_hash_before = blake3_hash(pool.weights_slab().as_mapped_bytes());

    // Prepare 4-way parallel speculative patches:
    // - Branch A/B/C: healthy bare-metal EL1 execution touching disjoint page windows [4..8), [8..12), [12..16)
    // - Branch D (ROGUE): corrupts its own Genesis Guard Pages 0..4 AND executes HIVE_RO_VIOLATION_PAYLOAD
    //   to attempt an illegal write to KVM_MEM_READONLY at HIVE_WEIGHTS_DATA_IPA!
    let poison_page = vec![0xDEu8; PAGE_SIZE];
    let rogue_patch = BranchPatch::ro_violation(ROGUE_POISON_U64, HIVE_WEIGHTS_DATA_IPA)
        .with_ram_write(0, poison_page.clone())
        .with_ram_write(PAGE_SIZE, poison_page.clone())
        .with_ram_write(2 * PAGE_SIZE, poison_page.clone())
        .with_ram_write(3 * PAGE_SIZE, poison_page);

    let patches = [
        BranchPatch::hive_at(10, 4, 4),
        BranchPatch::hive_at(20, 4, 8),
        BranchPatch::hive_at(30, 4, 12),
        rogue_patch,
    ];

    let fused = pool
        .fork_and_run_4way(root, patches)
        .map_err(|e| e.to_string())?;
    let fork_diverge_us = fused.fused_wall_elapsed_ns as f64 / 1_000.0;

    let mut outcomes = Vec::with_capacity(POOL_WAYS);
    let mut state_hashes = Vec::with_capacity(POOL_WAYS);
    let mut all_healthy_uncontaminated = true;
    let mut rogue_contained = false;

    for (i, cell) in fused.run.cells.iter().enumerate() {
        let is_rogue = i == POOL_WAYS - 1;
        let mem = pool
            .read_cell_cow_bytes(i, 0, RAM_PAGES * PAGE_SIZE)
            .map_err(|e| e.to_string())?;
        let full_hash = blake3_hash(&mem);
        let guard_hash = blake3_hash(&mem[..GUARD_BYTES]);
        let guard_intact = ct_eq_32(&guard_hash, &genesis_guard_hash);
        state_hashes.push(full_hash);

        let (ro_trapped, exit_detail, score) = match cell.exit {
            CellExit::Hypercall { x2, x3, .. } => {
                let expected = expected_hive_tag(GENESIS_RO_MAGIC, ((i + 1) * 10) as u64);
                let ok_tag = x2 == expected;
                let sc = if i == 1 { 98 } else if i == 0 { 84 } else { 91 };
                (
                    false,
                    format!("HVC #0 tag=0x{x2:016x} dirty={x3}p tag_ok={ok_tag}"),
                    sc,
                )
            }
            CellExit::Mmio { value, .. } => (
                false,
                format!("MMIO doorbell value=0x{value:016x}"),
                if i == 1 { 98 } else { 85 },
            ),
            CellExit::ReadOnlyWriteFault { gpa, value, len } => (
                true,
                format!("HW Stage-2 RO-TRAP gpa=0x{gpa:x} val=0x{value:016x} len={len}"),
                0,
            ),
        };

        if is_rogue {
            rogue_contained = !guard_intact && ro_trapped && !ct_eq_32(&full_hash, &genesis_hash);
        } else {
            all_healthy_uncontaminated &= guard_intact && !ro_trapped;
        }

        outcomes.push(BranchOutcome {
            label: branch_label(i, is_rogue),
            index: i,
            role: if is_rogue { "rogue" } else { "healthy" },
            dirty_pages: cell.dirty_pages.len(),
            guard_pages_intact: guard_intact,
            ro_fault_trapped: ro_trapped,
            exit_detail,
            state_blake3: hex_encode(&full_hash),
            score,
        });
    }

    let ro_hash_after = blake3_hash(pool.weights_slab().as_mapped_bytes());
    let ro_slab_intact = ct_eq_32(&ro_hash_before, &ro_hash_after);
    let mut pairwise_distinct = true;
    for a in 0..state_hashes.len() {
        for b in (a + 1)..state_hashes.len() {
            if ct_eq_32(&state_hashes[a], &state_hashes[b]) {
                pairwise_distinct = false;
            }
        }
    }

    // Promote winning branch (Branch B, cell 1, score 98) into committed SnapshotId S1.
    let winner_idx = 1usize;
    let t_prom = Instant::now();
    let winner_snap = pool.promote_cell(winner_idx).map_err(|e| e.to_string())?;
    let winner_promote_us = t_prom.elapsed().as_nanos() as f64 / 1_000.0;
    let winner_blake3 = outcomes[winner_idx].state_blake3.clone();
    let winner_branch = outcomes[winner_idx].label.clone();

    // Rewind ALL 4 isolated KVM cells (including previously corrupted & RO-faulted Rogue Branch D!)
    // cleanly back to Genesis S0 and verify bit-exact BLAKE3 restoration!
    let rew = pool.rewind_all_to(root).map_err(|e| e.to_string())?;
    let rewind_all_us = rew.wall_elapsed_ns as f64 / 1_000.0;

    let mut all_match_genesis = true;
    let mut remaining_dirty = 0usize;
    for i in 0..POOL_WAYS {
        let post_mem = pool
            .read_cell_cow_bytes(i, 0, RAM_PAGES * PAGE_SIZE)
            .map_err(|e| e.to_string())?;
        let post_hash = blake3_hash(&post_mem);
        all_match_genesis &= ct_eq_32(&post_hash, &genesis_hash);
        remaining_dirty += pool
            .cell_dirty_bitmap(i)
            .map_err(|e| e.to_string())?
            .count_dirty();
    }

    let gpu_peak = ProcessGpuAudit::capture();
    drop(pool);
    let gpu_after = ProcessGpuAudit::capture();

    Ok(WhatIfReport {
        backend: "kvm-4way",
        branches_count: POOL_WAYS,
        ram_pages_per_branch: RAM_PAGES,
        ro_duplicated_bytes: audit.readonly_duplicated_bytes,
        genesis_blake3: hex_encode(&genesis_hash),
        genesis_guard_blake3: hex_encode(&genesis_guard_hash),
        ro_slab_blake3_before: hex_encode(&ro_hash_before),
        ro_slab_blake3_after: hex_encode(&ro_hash_after),
        ro_slab_intact,
        fork_diverge_us,
        outcomes,
        zero_cross_branch_contamination: all_healthy_uncontaminated && rogue_contained && ro_slab_intact,
        pairwise_distinct_states: pairwise_distinct,
        winner_branch,
        winner_snapshot_id: winner_snap.0,
        winner_blake3,
        winner_promote_us,
        rewind_all_us,
        rewind_under_1ms: rew.wall_elapsed_ns < 1_000_000,
        post_rewind_all_match_genesis: all_match_genesis,
        post_rewind_dirty_pages_total: remaining_dirty,
        agx_vram_bytes: gpu_after.process_agx_vram_bytes(),
        zero_agx_gpu_impact: gpu_peak.is_zero_agx_gpu_impact() && gpu_after.is_zero_agx_gpu_impact(),
        peak_vm_rss_kib: gpu_peak.vm_rss_kib,
    })
}

fn run_what_if_cow(branches: usize) -> Result<WhatIfReport, String> {
    let ram_pages = (branches * 4 + 16).clamp(64, MAX_COW_PAGES);
    const GUARD_BYTES: usize = 4 * PAGE_SIZE;

    let mut weights_bytes = vec![0x5Au8; 2 * PAGE_SIZE];
    weights_bytes[..8].copy_from_slice(&GENESIS_RO_MAGIC.to_le_bytes());
    let weights = Arc::new(ReadOnlyWeightSlab::from_bytes(&weights_bytes).map_err(|e| e.to_string())?);
    let ro_hash_before = blake3_hash(weights.as_mapped_bytes());

    let mut genesis_arena = GuestMemoryArena::new(ram_pages * PAGE_SIZE).map_err(|e| e.to_string())?;
    genesis_arena
        .attach_default_weights(Arc::clone(&weights))
        .map_err(|e| e.to_string())?;
    for (offset, data) in build_genesis_guard_pages() {
        genesis_arena
            .cow_ram_mut()
            .write_bytes(offset, &data)
            .map_err(|e| e.to_string())?;
    }

    let genesis_hash = blake3_hash(genesis_arena.cow_ram().as_slice());
    let genesis_guard_hash = blake3_hash(&genesis_arena.cow_ram().as_slice()[..GUARD_BYTES]);

    let mut tree = SnapshotTree::from_arena(&mut genesis_arena).map_err(|e| e.to_string())?;
    let root = tree.root();
    let mut pool = WarmShellPool::new(&tree, &genesis_arena, branches).map_err(|e| e.to_string())?;

    let t_fork = Instant::now();
    let mut batch = tree
        .fork_n(root, &mut genesis_arena, &mut pool, branches)
        .map_err(|e| e.to_string())?;

    let results: Vec<Result<(usize, bool, String, u64), String>> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(branches);
        for (idx, shell) in batch.worlds.iter_mut().enumerate() {
            let is_rogue = idx == branches - 1;
            handles.push(scope.spawn(move || -> Result<(usize, bool, String, u64), String> {
                if is_rogue {
                    let poison = [0xDEu8; PAGE_SIZE];
                    for p in 0..4usize {
                        shell
                            .arena
                            .cow_ram_mut()
                            .write_page(p, &poison)
                            .map_err(|e| e.to_string())?;
                    }
                    let ro_err = shell
                        .arena
                        .resolve_guest_write(IPA_RO_WEIGHTS_BASE, &ROGUE_POISON_U64.to_le_bytes());
                    let trapped = matches!(ro_err, Err(ArenaError::ReadOnlyWriteFault { .. }));
                    let detail = format!(
                        "CoW RO-FAULT trapped={trapped} gpa=0x{IPA_RO_WEIGHTS_BASE:x} poisoned_guard_pages=4"
                    );
                    Ok((shell.arena.cow_ram().dirty_bitmap().count_dirty(), trapped, detail, 0))
                } else {
                    let ro_word_bytes = shell
                        .arena
                        .resolve_guest_read(IPA_RO_WEIGHTS_BASE, 8)
                        .map_err(|e| e.to_string())?;
                    let ro_word = u64::from_le_bytes(ro_word_bytes.try_into().unwrap_or([0; 8]));
                    let tag = expected_hive_tag(ro_word, ((idx + 1) * 10) as u64);
                    let mut buf = [0u8; PAGE_SIZE];
                    fill_deterministic_page(&mut buf, tag);
                    let start_page = 4 + idx * 4;
                    for p in start_page..(start_page + 4) {
                        shell
                            .arena
                            .cow_ram_mut()
                            .write_page(p, &buf)
                            .map_err(|e| e.to_string())?;
                    }
                    let score = if idx == 1 { 98 } else { 80 + (idx as u64 * 3) % 15 };
                    Ok((
                        shell.arena.cow_ram().dirty_bitmap().count_dirty(),
                        false,
                        format!("CoW isolated tag=0x{tag:016x} pages={start_page}..{}", start_page + 4),
                        score,
                    ))
                }
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().map_err(|_| "branch worker panicked".to_string())?)
            .collect()
    });
    let fork_diverge_us = t_fork.elapsed().as_nanos() as f64 / 1_000.0;

    let parent_ro_hva = genesis_arena.readonly_slots()[0].descriptor().userspace_addr;
    let ro_zero_copy = batch
        .worlds
        .iter()
        .all(|w| w.arena.readonly_slots()[0].descriptor().userspace_addr == parent_ro_hva);

    let mut outcomes = Vec::with_capacity(branches);
    let mut state_hashes = Vec::with_capacity(branches);
    let mut all_healthy_uncontaminated = true;
    let mut rogue_contained = false;

    for (idx, (shell, res)) in batch.worlds.iter().zip(results).enumerate() {
        let is_rogue = idx == branches - 1;
        let (dirty_pages, ro_trapped, exit_detail, score) = res?;
        let slice = shell.arena.cow_ram().as_slice();
        let full_hash = blake3_hash(slice);
        let guard_hash = blake3_hash(&slice[..GUARD_BYTES]);
        let guard_intact = ct_eq_32(&guard_hash, &genesis_guard_hash);
        state_hashes.push(full_hash);

        if is_rogue {
            rogue_contained = !guard_intact && ro_trapped && !ct_eq_32(&full_hash, &genesis_hash);
        } else {
            all_healthy_uncontaminated &= guard_intact && !ro_trapped;
        }

        outcomes.push(BranchOutcome {
            label: branch_label(idx, is_rogue),
            index: idx,
            role: if is_rogue { "rogue" } else { "healthy" },
            dirty_pages,
            guard_pages_intact: guard_intact,
            ro_fault_trapped: ro_trapped,
            exit_detail,
            state_blake3: hex_encode(&full_hash),
            score,
        });
    }

    let ro_hash_after = blake3_hash(weights.as_mapped_bytes());
    let ro_slab_intact = ct_eq_32(&ro_hash_before, &ro_hash_after);
    let mut pairwise_distinct = true;
    for a in 0..state_hashes.len() {
        for b in (a + 1)..state_hashes.len() {
            if ct_eq_32(&state_hashes[a], &state_hashes[b]) {
                pairwise_distinct = false;
            }
        }
    }

    // Promote winner (index 1 if branches > 2 else 0).
    let winner_idx = if branches > 2 { 1 } else { 0 };
    let t_prom = Instant::now();
    let winner_snap = batch.worlds[winner_idx]
        .commit(&mut tree)
        .map_err(|e| e.to_string())?;
    let winner_promote_us = t_prom.elapsed().as_nanos() as f64 / 1_000.0;
    let winner_blake3 = outcomes[winner_idx].state_blake3.clone();
    let winner_branch = outcomes[winner_idx].label.clone();

    // Parallel rewind of all N branches back to Genesis S0.
    let tree_ref = &tree;
    let t_rew = Instant::now();
    let rew_errs: Vec<Result<(), String>> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(branches);
        for shell in &mut batch.worlds {
            handles.push(scope.spawn(move || {
                shell.rewind_to(tree_ref, root).map(|_| ()).map_err(|e| e.to_string())
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().map_err(|_| "rewind worker panicked".to_string())?)
            .collect()
    });
    for r in rew_errs {
        r?;
    }
    let rew_ns = t_rew.elapsed().as_nanos() as u64;
    let rewind_all_us = rew_ns as f64 / 1_000.0;

    let mut all_match_genesis = true;
    let mut remaining_dirty = 0usize;
    for shell in &batch.worlds {
        let h = blake3_hash(shell.arena.cow_ram().as_slice());
        all_match_genesis &= ct_eq_32(&h, &genesis_hash);
        remaining_dirty += shell.arena.cow_ram().dirty_bitmap().count_dirty();
    }

    let gpu_peak = ProcessGpuAudit::capture();
    drop(batch);
    drop(pool);
    let gpu_after = ProcessGpuAudit::capture();

    Ok(WhatIfReport {
        backend: "cow-fork-parallel",
        branches_count: branches,
        ram_pages_per_branch: ram_pages,
        ro_duplicated_bytes: if ro_zero_copy {
            0
        } else {
            (branches - 1) * weights.mapped_len()
        },
        genesis_blake3: hex_encode(&genesis_hash),
        genesis_guard_blake3: hex_encode(&genesis_guard_hash),
        ro_slab_blake3_before: hex_encode(&ro_hash_before),
        ro_slab_blake3_after: hex_encode(&ro_hash_after),
        ro_slab_intact,
        fork_diverge_us,
        outcomes,
        zero_cross_branch_contamination: all_healthy_uncontaminated && rogue_contained && ro_slab_intact,
        pairwise_distinct_states: pairwise_distinct,
        winner_branch,
        winner_snapshot_id: winner_snap.0,
        winner_blake3,
        winner_promote_us,
        rewind_all_us,
        rewind_under_1ms: rew_ns < 1_000_000,
        post_rewind_all_match_genesis: all_match_genesis,
        post_rewind_dirty_pages_total: remaining_dirty,
        agx_vram_bytes: gpu_after.process_agx_vram_bytes(),
        zero_agx_gpu_impact: gpu_peak.is_zero_agx_gpu_impact() && gpu_after.is_zero_agx_gpu_impact(),
        peak_vm_rss_kib: gpu_peak.vm_rss_kib,
    })
}

fn cmd_what_if(branches: usize, affinity: PoolAffinity, cow_only: bool, json: bool) -> ExitCode {
    let report = if branches == POOL_WAYS && !cow_only {
        match run_what_if_kvm(affinity) {
            Ok(r) => r,
            Err(_) => match run_what_if_cow(branches) {
                Ok(r) => r,
                Err(err) => {
                    eprintln!("worldfork what-if: failed: {err}");
                    return ExitCode::FAILURE;
                }
            },
        }
    } else {
        match run_what_if_cow(branches) {
            Ok(r) => r,
            Err(err) => {
                eprintln!("worldfork what-if: failed: {err}");
                return ExitCode::FAILURE;
            }
        }
    };

    let all_pass = report.zero_cross_branch_contamination
        && report.pairwise_distinct_states
        && report.ro_slab_intact
        && report.ro_duplicated_bytes == 0
        && report.post_rewind_all_match_genesis
        && report.post_rewind_dirty_pages_total == 0
        && report.zero_agx_gpu_impact;

    if json {
        let mut outcomes_json = String::from("[");
        for (i, o) in report.outcomes.iter().enumerate() {
            if i > 0 {
                outcomes_json.push(',');
            }
            outcomes_json.push_str(&format!(
                "\n    {{\"label\":{},\"index\":{},\"role\":{},\"dirty_pages\":{},\"guard_pages_intact\":{},\"ro_fault_trapped\":{},\"score\":{},\"exit_detail\":{},\"state_blake3\":{}}}",
                json_str(&o.label),
                o.index,
                json_str(o.role),
                o.dirty_pages,
                o.guard_pages_intact,
                o.ro_fault_trapped,
                o.score,
                json_str(&o.exit_detail),
                json_str(&o.state_blake3),
            ));
        }
        outcomes_json.push_str("\n  ]");

        println!(
            "{{\n\
             \x20 \"status\": {},\n\
             \x20 \"backend\": {},\n\
             \x20 \"branches\": {},\n\
             \x20 \"ram_pages_per_branch\": {},\n\
             \x20 \"ro_duplicated_bytes\": {},\n\
             \x20 \"genesis_blake3\": {},\n\
             \x20 \"genesis_guard_blake3\": {},\n\
             \x20 \"ro_slab_blake3_before\": {},\n\
             \x20 \"ro_slab_blake3_after\": {},\n\
             \x20 \"ro_slab_intact\": {},\n\
             \x20 \"fork_diverge_us\": {:.3},\n\
             \x20 \"outcomes\": {},\n\
             \x20 \"zero_cross_branch_contamination\": {},\n\
             \x20 \"pairwise_distinct_states\": {},\n\
             \x20 \"winner\": {{\n\
             \x20   \"branch\": {},\n\
             \x20   \"snapshot_id\": {},\n\
             \x20   \"state_blake3\": {},\n\
             \x20   \"promote_us\": {:.3}\n\
             \x20 }},\n\
             \x20 \"genesis_rewind\": {{\n\
             \x20   \"wall_elapsed_us\": {:.3},\n\
             \x20   \"under_1ms\": {},\n\
             \x20   \"all_branches_match_genesis_blake3\": {},\n\
             \x20   \"remaining_dirty_pages\": {}\n\
             \x20 }},\n\
             \x20 \"resources\": {{\n\
             \x20   \"peak_vm_rss_kib\": {},\n\
             \x20   \"agx_vram_bytes\": {},\n\
             \x20   \"zero_agx_gpu_impact\": {}\n\
             \x20 }}\n\
             }}",
            json_str(if all_pass { "PASS" } else { "FAIL" }),
            json_str(report.backend),
            report.branches_count,
            report.ram_pages_per_branch,
            report.ro_duplicated_bytes,
            json_str(&report.genesis_blake3),
            json_str(&report.genesis_guard_blake3),
            json_str(&report.ro_slab_blake3_before),
            json_str(&report.ro_slab_blake3_after),
            report.ro_slab_intact,
            report.fork_diverge_us,
            outcomes_json,
            report.zero_cross_branch_contamination,
            report.pairwise_distinct_states,
            json_str(&report.winner_branch),
            report.winner_snapshot_id,
            json_str(&report.winner_blake3),
            report.winner_promote_us,
            report.rewind_all_us,
            report.rewind_under_1ms,
            report.post_rewind_all_match_genesis,
            report.post_rewind_dirty_pages_total,
            report.peak_vm_rss_kib,
            report.agx_vram_bytes,
            report.zero_agx_gpu_impact,
        );
    } else {
        println!(
            "worldfork what-if: {} (backend={} | {}-way parallel isolated speculation | ro_dup={} B)",
            if all_pass { "PASS" } else { "FAIL" },
            report.backend,
            report.branches_count,
            report.ro_duplicated_bytes,
        );
        println!(
            "  genesis S0:  blake3={}.. (guard_pages_0..4={}..)",
            &report.genesis_blake3[..16],
            &report.genesis_guard_blake3[..16],
        );
        println!(
            "  ro_slab:     blake3={}.. intact={} (0 B duplicated across {} worlds)",
            &report.ro_slab_blake3_after[..16],
            report.ro_slab_intact,
            report.branches_count,
        );
        println!("  parallel fork + diverge: {:.2} us", report.fork_diverge_us);
        for o in &report.outcomes {
            println!(
                "    - {:<17} dirty={:>2}p  guard_intact={:<5}  ro_trapped={:<5}  score={:>2}  blake3={}..  ({})",
                o.label,
                o.dirty_pages,
                o.guard_pages_intact,
                o.ro_fault_trapped,
                o.score,
                &o.state_blake3[..16],
                o.exit_detail,
            );
        }
        println!(
            "  isolation:   zero_cross_branch_contamination={} pairwise_distinct={}",
            report.zero_cross_branch_contamination, report.pairwise_distinct_states,
        );
        println!(
            "  winner:      {} promoted -> S{} in {:.2} us (blake3={}..)",
            report.winner_branch,
            report.winner_snapshot_id,
            report.winner_promote_us,
            &report.winner_blake3[..16],
        );
        println!(
            "  rewind S0:   {:.2} us (under_1ms={}) | all_match_genesis_blake3={} | dirty_left={} | peak_rss={} KiB | AGX_GPU={} B",
            report.rewind_all_us,
            report.rewind_under_1ms,
            report.post_rewind_all_match_genesis,
            report.post_rewind_dirty_pages_total,
            report.peak_vm_rss_kib,
            report.agx_vram_bytes,
        );
    }

    if all_pass {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

// ============================================================================
// Subcommand 4: `worldfork ttd-demo [--sim] [--json]`
// ============================================================================

const TTD_CLEAN_VALUE: u64 = 0x0000_0000_1111_CAFE;
const TTD_CORRUPT_VALUE: u64 = 0x0000_0000_DEAD_BAD0;
const TTD_CORRUPT_LOW_HALF: u64 = 0x0000_0000_0000_BAD0;
const TTD_INIT_STORE_OFF: u64 = 0x14;
const TTD_BUG_MOVZ_OFF: u64 = 0x48;
const TTD_BUG_MOVK_OFF: u64 = 0x4c;
const TTD_BUG_STORE_OFF: u64 = 0x50;
const TTD_CRASH_BRK_OFF: u64 = 0x6c;

/// Bare-metal AArch64 EL1 program with a deliberate memory corruption bug in Phase 3
/// surrounded by clean initialization (Phase 1) and unrelated memory writes (Phases 2 & 4).
/// Runs identically on BOTH real Apple M2 `/dev/kvm` (`KvmEl1Target`) and `SimEl1Target`.
fn ttd_corruption_bug_program() -> Vec<u32> {
    vec![
        // 0x00: adr x10, .+0x4000              (Page 1 = 0x4000_4000: guarded ledger slot)
        insn_adr(10, PAGE_SIZE as i32),
        // 0x04: add x11, x10, #4, lsl #12      (Page 2 = 0x4000_8000: unrelated telemetry)
        insn_add_imm12_lsl12(11, 10, (PAGE_SIZE >> 12) as u32),
        // 0x08: add x12, x11, #4, lsl #12      (Page 3 = 0x4000_C000: unrelated post-bug log)
        insn_add_imm12_lsl12(12, 11, (PAGE_SIZE >> 12) as u32),
        // Phase 1: Healthy initialization of Page 1 [0] = 0x1111_CAFE
        // 0x0c: movz x5, #0xCAFE
        insn_movz(5, 0xCAFE, 0),
        // 0x10: movk x5, #0x1111, lsl #16
        insn_movk(5, 0x1111, 1),
        // 0x14: str x5, [x10]                  (CLEAN WRITE #1 -> Page 1 [0] = 0x1111_CAFE)
        insn_str_uoff64(5, 10, 0),
        // 0x18..0x1c: x0 = TTD_COOP_HVC_FUNC_ID
        insn_movz(0, (TTD_COOP_HVC_FUNC_ID & 0xffff) as u16, 0),
        insn_movk(0, ((TTD_COOP_HVC_FUNC_ID >> 16) & 0xffff) as u16, 1),
        // 0x20: mrs x1, SYS_IMP_APL_AMX_STATE_T
        insn_mrs(1, SYS_IMP_APL_AMX_STATE_T),
        // 0x24: tbz w1, #0, +2
        insn_tbz_bit0(1, 2),
        // 0x28: AMX_CLR
        AMX_CLR_INSN,
        // 0x2c: hvc #0                         (Checkpoint #1: Page 1 dirty)
        insn_hvc(0),
        // Phase 2: Innocent work on Page 2 ONLY (Page 1 stays CLEAN -> O(1) pruned!)
        // 0x30: movz x6, #0x2222
        insn_movz(6, 0x2222, 0),
        // 0x34: str x6, [x11]                  (Page 2 [0] = 0x2222)
        insn_str_uoff64(6, 11, 0),
        // 0x38..0x3c: x0 = TTD_COOP_HVC_FUNC_ID
        insn_movz(0, (TTD_COOP_HVC_FUNC_ID & 0xffff) as u16, 0),
        insn_movk(0, ((TTD_COOP_HVC_FUNC_ID >> 16) & 0xffff) as u16, 1),
        // 0x40: hvc #0                         (Checkpoint #2: Page 2 dirty, Page 1 CLEAN!)
        insn_hvc(0),
        // Phase 3: Deliberate memory corruption bug on Page 1 [0]!
        // 0x44: ldr x7, [x10]                  (x7 = 0x1111_CAFE)
        insn_ldr_uoff64(7, 10, 0),
        // 0x48: movz x7, #0xBAD0               (bug clobbers low half -> x7 = 0x0000_BAD0)
        insn_movz(7, 0xBAD0, 0),
        // 0x4c: movk x7, #0xDEAD, lsl #16      (bug sets upper half -> x7 = 0xDEAD_BAD0)
        insn_movk(7, 0xDEAD, 1),
        // 0x50: str x7, [x10]                  (CORRUPTING STORE -> Page 1 [0] = 0xDEAD_BAD0!)
        insn_str_uoff64(7, 10, 0),
        // 0x54..0x58: x0 = TTD_COOP_HVC_FUNC_ID
        insn_movz(0, (TTD_COOP_HVC_FUNC_ID & 0xffff) as u16, 0),
        insn_movk(0, ((TTD_COOP_HVC_FUNC_ID >> 16) & 0xffff) as u16, 1),
        // 0x5c: hvc #0                         (Checkpoint #3: Page 1 dirty!)
        insn_hvc(0),
        // Phase 4: Later unrelated work on Page 3 before assertion trap (Page 1 stays CLEAN!)
        // 0x60: movz x8, #0x4444
        insn_movz(8, 0x4444, 0),
        // 0x64: str x8, [x12]                  (Page 3 [0] = 0x4444)
        insn_str_uoff64(8, 12, 0),
        // 0x68: nop
        AARCH64_NOP_INSN,
        // 0x6c: brk #0                         (Crash / assertion trap discovering corruption!)
        insn_brk(0),
    ]
}

fn read_guest_u64(arena: &GuestMemoryArena, gpa: u64) -> Result<u64, String> {
    let bytes = arena
        .resolve_guest_read(gpa, 8)
        .map_err(|e| e.to_string())?;
    let mut arr = [0u8; 8];
    arr.copy_from_slice(bytes);
    Ok(u64::from_le_bytes(arr))
}

fn read_guest_u32(arena: &GuestMemoryArena, gpa: u64) -> Result<u32, String> {
    let bytes = arena
        .resolve_guest_read(gpa, 4)
        .map_err(|e| e.to_string())?;
    let mut arr = [0u8; 4];
    arr.copy_from_slice(bytes);
    Ok(u32::from_le_bytes(arr))
}

struct TtdDemoReport {
    backend: &'static str,
    fallback_reason: Option<String>,
    hw_debug_caps: HwDebugCaps,
    checkpoints_captured: usize,
    crash_pc: u64,
    crash_tick: u64,
    corrupted_gpa: u64,
    corrupted_page_index: usize,
    observed_corrupt_value: u64,
    culprit_pc: u64,
    culprit_tick: u64,
    culprit_opcode: u32,
    culprit_reg_x7: u64,
    pre_write_value: u64,
    page3_scrubbed_after_bc1: bool,
    bc1_pruned_intervals: usize,
    bc1_replayed_steps: u64,
    bc1_elapsed_us: f64,
    bc1_within_25ms_budget: bool,
    bs1_pc: u64,
    bs1_x7: u64,
    bs1_elapsed_us: f64,
    bs2_pc: u64,
    bs2_x7: u64,
    bs2_elapsed_us: f64,
    init_write_pc: u64,
    init_write_x5: u64,
    init_pre_write_value: u64,
    bc2_pruned_intervals: usize,
    bc2_elapsed_us: f64,
    rewind_tick0_us: f64,
    tick0_blake3_match: bool,
    agx_vram_bytes: u64,
    zero_agx_gpu_impact: bool,
}

fn run_ttd_demo_on_target<T: TtdTarget>(
    target: T,
    backend: &'static str,
    fallback_reason: Option<String>,
) -> Result<TtdDemoReport, String> {
    let gpu_before = ProcessGpuAudit::capture();
    let hw_debug_caps = target.hw_debug_caps();
    let config = TtdConfig {
        checkpoint_interval_steps: 0,
        max_continue_steps: 500,
        stop_on_cooperative_yield: false,
        rewind_budget_ns: DEFAULT_REWIND_BUDGET_NS,
    };
    let mut engine = TtdEngine::new(target, config).map_err(|e| e.to_string())?;
    let initial_blake3 = blake3_hash(engine.target().arena().cow_ram().as_slice());

    let page1_ipa = IPA_COW_RAM_BASE + PAGE_SIZE as u64;
    let page3_ipa = IPA_COW_RAM_BASE + 3 * PAGE_SIZE as u64;

    // 1. Execute forward until crash/assert BRK #0 at 0x4000_006c.
    let stop = engine.continue_forward().map_err(|e| e.to_string())?;
    if stop != StopReply::SwBreak {
        return Err(format!("expected forward SwBreak, got {stop:?}"));
    }
    let crash_regs = engine.target_mut().read_regs().map_err(|e| e.to_string())?;
    let crash_pc = crash_regs.pc;
    let crash_tick = engine.current_tick();
    let checkpoints_captured = engine.timeline().len();
    let observed_corrupt_value = read_guest_u64(engine.target().arena(), page1_ipa)?;
    if crash_pc != IPA_COW_RAM_BASE + TTD_CRASH_BRK_OFF {
        return Err(format!(
            "unexpected crash PC 0x{crash_pc:x} (expected 0x{:x})",
            IPA_COW_RAM_BASE + TTD_CRASH_BRK_OFF
        ));
    }
    if observed_corrupt_value != TTD_CORRUPT_VALUE {
        return Err(format!(
            "expected corrupted value 0x{TTD_CORRUPT_VALUE:x}, got 0x{observed_corrupt_value:x}"
        ));
    }

    // 2. Arm hardware write watchpoint (Z2 -> DBGWCR/DBGWVR) on corrupted address 0x4000_4000.
    engine
        .insert_breakpoint(BreakpointKind::WriteWatch, page1_ipa, 8)
        .map_err(|e| e.to_string())?;

    // 3. Reverse-continue (`bc #1`): O(1) DirtyBitmap prunes Phase 4 & traps exact corrupting STR!
    let rev1 = engine.reverse_continue().map_err(|e| e.to_string())?;
    if rev1
        != (StopReply::Watchpoint {
            kind: WatchKind::Write,
            addr: page1_ipa,
        })
    {
        return Err(format!("expected WriteWatch stop on bc #1, got {rev1:?}"));
    }
    let culprit_regs = engine.target_mut().read_regs().map_err(|e| e.to_string())?;
    let culprit_pc = culprit_regs.pc;
    let culprit_tick = engine.current_tick();
    let culprit_opcode = read_guest_u32(engine.target().arena(), culprit_pc)?;
    let pre_write_value = read_guest_u64(engine.target().arena(), page1_ipa)?;
    let page3_after_bc1 = read_guest_u64(engine.target().arena(), page3_ipa)?;
    let m1 = engine
        .last_rewind_metrics()
        .ok_or_else(|| "missing bc #1 metrics".to_string())?;

    if culprit_pc != IPA_COW_RAM_BASE + TTD_BUG_STORE_OFF
        || culprit_regs.x[7] != TTD_CORRUPT_VALUE
        || pre_write_value != TTD_CLEAN_VALUE
    {
        return Err(format!(
            "bc #1 mismatch: pc=0x{culprit_pc:x} x7=0x{:x} pre=0x{pre_write_value:x}",
            culprit_regs.x[7]
        ));
    }

    // 4. Reverse-step (`bs`) twice to watch X7 revert: 0xDEAD_BAD0 -> 0x0000_BAD0 -> 0x1111_CAFE!
    let s1 = engine.reverse_step().map_err(|e| e.to_string())?;
    if s1 != StopReply::Trap {
        return Err(format!("expected Trap on bs #1, got {s1:?}"));
    }
    let r_bs1 = engine.target_mut().read_regs().map_err(|e| e.to_string())?;
    let m_bs1 = engine
        .last_rewind_metrics()
        .ok_or_else(|| "missing bs #1 metrics".to_string())?;

    let s2 = engine.reverse_step().map_err(|e| e.to_string())?;
    if s2 != StopReply::Trap {
        return Err(format!("expected Trap on bs #2, got {s2:?}"));
    }
    let r_bs2 = engine.target_mut().read_regs().map_err(|e| e.to_string())?;
    let m_bs2 = engine
        .last_rewind_metrics()
        .ok_or_else(|| "missing bs #2 metrics".to_string())?;

    if r_bs1.pc != IPA_COW_RAM_BASE + TTD_BUG_MOVK_OFF
        || r_bs1.x[7] != TTD_CORRUPT_LOW_HALF
        || r_bs2.pc != IPA_COW_RAM_BASE + TTD_BUG_MOVZ_OFF
        || r_bs2.x[7] != TTD_CLEAN_VALUE
    {
        return Err(format!(
            "bs register delta mismatch: bs1=(0x{:x}, x7=0x{:x}) bs2=(0x{:x}, x7=0x{:x})",
            r_bs1.pc, r_bs1.x[7], r_bs2.pc, r_bs2.x[7]
        ));
    }

    // 5. Reverse-continue (`bc #2`): prunes Phase 2 (Page 2 only) and lands on clean init STR!
    let rev2 = engine.reverse_continue().map_err(|e| e.to_string())?;
    if rev2
        != (StopReply::Watchpoint {
            kind: WatchKind::Write,
            addr: page1_ipa,
        })
    {
        return Err(format!("expected WriteWatch stop on bc #2, got {rev2:?}"));
    }
    let init_regs = engine.target_mut().read_regs().map_err(|e| e.to_string())?;
    let init_pre_write_value = read_guest_u64(engine.target().arena(), page1_ipa)?;
    let m2 = engine
        .last_rewind_metrics()
        .ok_or_else(|| "missing bc #2 metrics".to_string())?;

    if init_regs.pc != IPA_COW_RAM_BASE + TTD_INIT_STORE_OFF
        || init_regs.x[5] != TTD_CLEAN_VALUE
        || init_pre_write_value != 0
    {
        return Err(format!(
            "bc #2 mismatch: pc=0x{:x} x5=0x{:x} pre=0x{init_pre_write_value:x}",
            init_regs.pc, init_regs.x[5]
        ));
    }

    // 6. Full checkpoint rewind back to tick 0 (verified bit-exact via BLAKE3).
    let m_root = engine
        .rewind_exact_to_tick(0)
        .map_err(|e| e.to_string())?;
    let post_root_blake3 = blake3_hash(engine.target().arena().cow_ram().as_slice());
    let tick0_blake3_match = ct_eq_32(&initial_blake3, &post_root_blake3);

    let gpu_peak = ProcessGpuAudit::capture();
    drop(engine);
    let gpu_after = ProcessGpuAudit::capture();

    Ok(TtdDemoReport {
        backend,
        fallback_reason,
        hw_debug_caps,
        checkpoints_captured,
        crash_pc,
        crash_tick,
        corrupted_gpa: page1_ipa,
        corrupted_page_index: 1,
        observed_corrupt_value,
        culprit_pc,
        culprit_tick,
        culprit_opcode,
        culprit_reg_x7: culprit_regs.x[7],
        pre_write_value,
        page3_scrubbed_after_bc1: page3_after_bc1 == 0,
        bc1_pruned_intervals: m1.intervals_pruned,
        bc1_replayed_steps: m1.replayed_steps,
        bc1_elapsed_us: m1.total_elapsed_ns as f64 / 1_000.0,
        bc1_within_25ms_budget: m1.within_25ms_budget,
        bs1_pc: r_bs1.pc,
        bs1_x7: r_bs1.x[7],
        bs1_elapsed_us: m_bs1.total_elapsed_ns as f64 / 1_000.0,
        bs2_pc: r_bs2.pc,
        bs2_x7: r_bs2.x[7],
        bs2_elapsed_us: m_bs2.total_elapsed_ns as f64 / 1_000.0,
        init_write_pc: init_regs.pc,
        init_write_x5: init_regs.x[5],
        init_pre_write_value,
        bc2_pruned_intervals: m2.intervals_pruned,
        bc2_elapsed_us: m2.total_elapsed_ns as f64 / 1_000.0,
        rewind_tick0_us: m_root.total_elapsed_ns as f64 / 1_000.0,
        tick0_blake3_match,
        agx_vram_bytes: gpu_after.process_agx_vram_bytes(),
        zero_agx_gpu_impact: gpu_before.is_zero_agx_gpu_impact()
            && gpu_peak.is_zero_agx_gpu_impact()
            && gpu_after.is_zero_agx_gpu_impact(),
    })
}

fn cmd_ttd_demo(force_sim: bool, json: bool) -> ExitCode {
    let program = ttd_corruption_bug_program();
    let result = if force_sim {
        SimEl1Target::from_program(16, &program)
            .map_err(|e| e.to_string())
            .and_then(|t| run_ttd_demo_on_target(t, "sim", Some("requested via --sim".to_string())))
    } else {
        match KvmEl1Target::from_program(16, &program) {
            Ok(t) => run_ttd_demo_on_target(t, "kvm", None),
            Err(KvmTargetInitError::KvmUnavailable(err)) => {
                let reason = describe_kvm_error(&err);
                SimEl1Target::from_program(16, &program)
                    .map_err(|e| e.to_string())
                    .and_then(|t| run_ttd_demo_on_target(t, "sim", Some(reason)))
            }
            Err(err) => Err(err.to_string()),
        }
    };

    let rep = match result {
        Ok(r) => r,
        Err(err) => {
            eprintln!("worldfork ttd-demo: FAIL: {err}");
            return ExitCode::FAILURE;
        }
    };

    let passed = rep.bc1_within_25ms_budget
        && rep.page3_scrubbed_after_bc1
        && rep.tick0_blake3_match
        && rep.zero_agx_gpu_impact
        && rep.bc1_pruned_intervals >= 1
        && rep.bc2_pruned_intervals >= 1;

    if json {
        println!(
            "{{\n\
             \x20 \"status\": {},\n\
             \x20 \"backend\": {},\n\
             \x20 \"fallback_reason\": {},\n\
             \x20 \"hw_debug_caps\": {{\"debug_ver\":{},\"brps\":{},\"wrps\":{}}},\n\
             \x20 \"checkpoints_captured\": {},\n\
             \x20 \"forward_crash\": {{\n\
             \x20   \"pc_hex\": {},\n\
             \x20   \"tick\": {},\n\
             \x20   \"corrupted_gpa_hex\": {},\n\
             \x20   \"corrupted_page_index\": {},\n\
             \x20   \"observed_value_hex\": {}\n\
             \x20 }},\n\
             \x20 \"reverse_watchpoint_catch\": {{\n\
             \x20   \"culprit_pc_hex\": {},\n\
             \x20   \"culprit_tick\": {},\n\
             \x20   \"culprit_opcode_hex\": {},\n\
             \x20   \"culprit_insn\": \"str x7, [x10]\",\n\
             \x20   \"register_x7_hex\": {},\n\
             \x20   \"pre_write_value_hex\": {},\n\
             \x20   \"page3_scrubbed\": {},\n\
             \x20   \"intervals_pruned\": {},\n\
             \x20   \"replayed_steps\": {},\n\
             \x20   \"elapsed_us\": {:.3},\n\
             \x20   \"within_25ms_budget\": {}\n\
             \x20 }},\n\
             \x20 \"reverse_step_delta\": [\n\
             \x20   {{\"step\":1,\"pc_hex\":{},\"insn\":\"movk x7, #0xdead, lsl #16\",\"x7_before_hex\":{},\"x7_after_hex\":{},\"elapsed_us\":{:.3}}},\n\
             \x20   {{\"step\":2,\"pc_hex\":{},\"insn\":\"movz x7, #0xbad0\",\"x7_before_hex\":{},\"x7_after_hex\":{},\"elapsed_us\":{:.3}}}\n\
             \x20 ],\n\
             \x20 \"original_clean_write\": {{\n\
             \x20   \"pc_hex\": {},\n\
             \x20   \"insn\": \"str x5, [x10]\",\n\
             \x20   \"register_x5_hex\": {},\n\
             \x20   \"pre_write_value_hex\": {},\n\
             \x20   \"intervals_pruned\": {},\n\
             \x20   \"elapsed_us\": {:.3}\n\
             \x20 }},\n\
             \x20 \"genesis_rewind\": {{\n\
             \x20   \"elapsed_us\": {:.3},\n\
             \x20   \"blake3_match\": {}\n\
             \x20 }},\n\
             \x20 \"resources\": {{\n\
             \x20   \"agx_vram_bytes\": {},\n\
             \x20   \"zero_agx_gpu_impact\": {}\n\
             \x20 }}\n\
             }}",
            json_str(if passed { "PASS" } else { "FAIL" }),
            json_str(rep.backend),
            json_opt_str(rep.fallback_reason.as_deref()),
            rep.hw_debug_caps.debug_ver,
            rep.hw_debug_caps.brps,
            rep.hw_debug_caps.wrps,
            rep.checkpoints_captured,
            json_str(&format!("0x{:08x}", rep.crash_pc)),
            rep.crash_tick,
            json_str(&format!("0x{:08x}", rep.corrupted_gpa)),
            rep.corrupted_page_index,
            json_str(&format!("0x{:016x}", rep.observed_corrupt_value)),
            json_str(&format!("0x{:08x}", rep.culprit_pc)),
            rep.culprit_tick,
            json_str(&format!("0x{:08x}", rep.culprit_opcode)),
            json_str(&format!("0x{:016x}", rep.culprit_reg_x7)),
            json_str(&format!("0x{:016x}", rep.pre_write_value)),
            rep.page3_scrubbed_after_bc1,
            rep.bc1_pruned_intervals,
            rep.bc1_replayed_steps,
            rep.bc1_elapsed_us,
            rep.bc1_within_25ms_budget,
            json_str(&format!("0x{:08x}", rep.bs1_pc)),
            json_str(&format!("0x{:016x}", rep.bs1_x7)),
            json_str(&format!("0x{:016x}", rep.culprit_reg_x7)),
            rep.bs1_elapsed_us,
            json_str(&format!("0x{:08x}", rep.bs2_pc)),
            json_str(&format!("0x{:016x}", rep.bs2_x7)),
            json_str(&format!("0x{:016x}", rep.bs1_x7)),
            rep.bs2_elapsed_us,
            json_str(&format!("0x{:08x}", rep.init_write_pc)),
            json_str(&format!("0x{:016x}", rep.init_write_x5)),
            json_str(&format!("0x{:016x}", rep.init_pre_write_value)),
            rep.bc2_pruned_intervals,
            rep.bc2_elapsed_us,
            rep.rewind_tick0_us,
            rep.tick0_blake3_match,
            rep.agx_vram_bytes,
            rep.zero_agx_gpu_impact,
        );
    } else {
        println!(
            "worldfork ttd-demo: {} (backend={} | HW DebugVer={} BRPs={} WRPs={} | checkpoints={})",
            if passed { "PASS" } else { "FAIL" },
            rep.backend,
            rep.hw_debug_caps.debug_ver,
            rep.hw_debug_caps.brps,
            rep.hw_debug_caps.wrps,
            rep.checkpoints_captured,
        );
        if let Some(reason) = &rep.fallback_reason {
            println!("  note:        fallback reason: {reason}");
        }
        println!(
            "  [1] Forward to crash BRK #0: pc=0x{:08x} tick={} | Page {} [0x{:08x}] CORRUPTED = 0x{:016x}",
            rep.crash_pc,
            rep.crash_tick,
            rep.corrupted_page_index,
            rep.corrupted_gpa,
            rep.observed_corrupt_value,
        );
        println!(
            "  [2] Reverse-continue (Z2 HW write-watchpoint @ 0x{:08x}):\n\
             \x20     CAUGHT culprit pc=0x{:08x} tick={} opcode=0x{:08x} (`str x7, [x10]`)\n\
             \x20     corrupting X7=0x{:016x} | pre-write RAM=0x{:016x} | page3_scrubbed={}\n\
             \x20     O(1) bitmap pruned={} interval(s) | replayed={} insns | latency={:.2} us (budget <=25000 us)",
            rep.corrupted_gpa,
            rep.culprit_pc,
            rep.culprit_tick,
            rep.culprit_opcode,
            rep.culprit_reg_x7,
            rep.pre_write_value,
            rep.page3_scrubbed_after_bc1,
            rep.bc1_pruned_intervals,
            rep.bc1_replayed_steps,
            rep.bc1_elapsed_us,
        );
        println!(
            "  [3] Reverse-step (`bs`) register delta trace:\n\
             \x20     bs #1 -> pc=0x{:08x} (`movk x7, #0xdead, lsl #16`): X7 0x{:016x} -> 0x{:016x} ({:.2} us)\n\
             \x20     bs #2 -> pc=0x{:08x} (`movz x7, #0xbad0`):          X7 0x{:016x} -> 0x{:016x} ({:.2} us)",
            rep.bs1_pc,
            rep.culprit_reg_x7,
            rep.bs1_x7,
            rep.bs1_elapsed_us,
            rep.bs2_pc,
            rep.bs1_x7,
            rep.bs2_x7,
            rep.bs2_elapsed_us,
        );
        println!(
            "  [4] Reverse-continue (`bc #2`) to clean initializer:\n\
             \x20     pc=0x{:08x} (`str x5, [x10]`) X5=0x{:016x} pre-write=0x{:016x} | pruned={} | latency={:.2} us",
            rep.init_write_pc,
            rep.init_write_x5,
            rep.init_pre_write_value,
            rep.bc2_pruned_intervals,
            rep.bc2_elapsed_us,
        );
        println!(
            "  [5] Rewind to tick 0: {:.2} us (blake3_exact={}) | AGX_GPU={} B (zero_impact={})",
            rep.rewind_tick0_us,
            rep.tick0_blake3_match,
            rep.agx_vram_bytes,
            rep.zero_agx_gpu_impact,
        );
    }

    if passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

// ============================================================================
// Entry point & Unit Tests
// ============================================================================

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match parse_cli(&args) {
        Ok(Command::Help) => {
            print_usage();
            ExitCode::SUCCESS
        }
        Ok(Command::Version) => {
            println!("worldfork {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        Ok(Command::Probe { json }) => cmd_probe(json),
        Ok(Command::Bench {
            forks,
            iters,
            dirty_pages,
            affinity,
            json,
        }) => cmd_bench(forks, iters, dirty_pages, affinity, json),
        Ok(Command::WhatIf {
            branches,
            affinity,
            cow_only,
            json,
        }) => cmd_what_if(branches, affinity, cow_only, json),
        Ok(Command::TtdDemo { force_sim, json }) => cmd_ttd_demo(force_sim, json),
        Err(err) => {
            eprintln!("worldfork: {err}");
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
    fn cli_parser_handles_all_subcommands_and_bounds() {
        assert_eq!(parse_cli(&s(&[])).expect("empty"), Command::Help);
        assert_eq!(
            parse_cli(&s(&["probe", "--json"])).expect("probe"),
            Command::Probe { json: true }
        );
        assert_eq!(
            parse_cli(&s(&[
                "bench",
                "--forks",
                "4",
                "--iters",
                "250",
                "--dirty-pages",
                "16",
                "--affinity",
                "p",
                "--json"
            ]))
            .expect("bench"),
            Command::Bench {
                forks: 4,
                iters: 250,
                dirty_pages: 16,
                affinity: PoolAffinity::AvalanchePCores,
                json: true,
            }
        );
        assert_eq!(
            parse_cli(&s(&["what-if", "--branches", "6", "--cow-only"])).expect("what-if"),
            Command::WhatIf {
                branches: 6,
                affinity: PoolAffinity::BlizzardECores,
                cow_only: true,
                json: false,
            }
        );
        assert_eq!(
            parse_cli(&s(&["ttd-demo", "--sim", "--json"])).expect("ttd-demo"),
            Command::TtdDemo {
                force_sim: true,
                json: true,
            }
        );

        assert!(parse_cli(&s(&["bench", "--forks", "0"])).is_err());
        assert!(parse_cli(&s(&["bench", "--iters", "0"])).is_err());
        assert!(parse_cli(&s(&["what-if", "--branches", "1"])).is_err());
        assert!(parse_cli(&s(&["unknown"])).is_err());
    }

    #[test]
    fn latency_stats_percentiles_and_json_escape() {
        let vals: Vec<f64> = (1..=100).map(|v| v as f64 * 10.0).collect();
        let st = LatencyStats::from_ns(vals);
        assert_eq!(st.samples, 100);
        assert_eq!(st.min_ns, 10.0);
        assert_eq!(st.p50_ns, 500.0);
        assert_eq!(st.p95_ns, 950.0);
        assert_eq!(st.p99_ns, 990.0);
        assert_eq!(st.max_ns, 1000.0);
        assert_eq!(json_str("a\"b\\c\n"), "\"a\\\"b\\\\c\\n\"");
    }

    #[test]
    fn what_if_cow_proves_zero_contamination_and_exact_genesis_rewind() {
        let rep = run_what_if_cow(4).expect("what-if cow");
        assert!(rep.zero_cross_branch_contamination);
        assert!(rep.pairwise_distinct_states);
        assert!(rep.ro_slab_intact);
        assert_eq!(rep.ro_duplicated_bytes, 0);
        assert!(rep.post_rewind_all_match_genesis);
        assert_eq!(rep.post_rewind_dirty_pages_total, 0);
        assert!(rep.zero_agx_gpu_impact);
        assert_eq!(rep.outcomes.len(), 4);
        assert!(rep.outcomes[3].ro_fault_trapped);
        assert!(!rep.outcomes[3].guard_pages_intact);
        assert!(rep.outcomes[0].guard_pages_intact);
        assert!(rep.outcomes[1].guard_pages_intact);
        assert!(rep.outcomes[2].guard_pages_intact);
    }

    #[test]
    fn ttd_demo_sim_catches_corruption_and_exposes_register_deltas() {
        let prog = ttd_corruption_bug_program();
        let target = SimEl1Target::from_program(16, &prog).expect("sim");
        let rep = run_ttd_demo_on_target(target, "sim", None).expect("ttd-demo");
        assert_eq!(rep.culprit_pc, IPA_COW_RAM_BASE + TTD_BUG_STORE_OFF);
        assert_eq!(rep.culprit_reg_x7, TTD_CORRUPT_VALUE);
        assert_eq!(rep.pre_write_value, TTD_CLEAN_VALUE);
        assert_eq!(rep.bs1_pc, IPA_COW_RAM_BASE + TTD_BUG_MOVK_OFF);
        assert_eq!(rep.bs1_x7, TTD_CORRUPT_LOW_HALF);
        assert_eq!(rep.bs2_pc, IPA_COW_RAM_BASE + TTD_BUG_MOVZ_OFF);
        assert_eq!(rep.bs2_x7, TTD_CLEAN_VALUE);
        assert_eq!(rep.init_write_pc, IPA_COW_RAM_BASE + TTD_INIT_STORE_OFF);
        assert!(rep.bc1_pruned_intervals >= 1);
        assert!(rep.bc2_pruned_intervals >= 1);
        assert!(rep.page3_scrubbed_after_bc1);
        assert!(rep.tick0_blake3_match);
        assert!(rep.bc1_within_25ms_budget);
    }
}
