//! Live GDB Remote Serial Protocol (RSP) TCP & `AF_UNIX` debug server wired to `worldfork-ttd`.
//!
//! Serves genuine GDB/LLDB remote debugging sessions (including `vCont`, `Z0`..`Z4` hardware
//! watchpoints, `bs` reverse-step, `bc` reverse-continue, `qXfer:features:read:target.xml`,
//! and `monitor checkpoint|timeline|stats|rewind`) over:
//! - Loopback TCP (`TcpListener`, `TCP_NODELAY = true`, loopback enforced unless overridden)
//! - `AF_UNIX` `SOCK_STREAM` (`UnixListener`, atomic `0600` via `umask(0o177)`, symlink-safe unlink)
//!
//! Targets live Apple Silicon M2 `/dev/kvm` ([`KvmEl1Target`]) by default, with an explicit
//! deterministic in-process [`SimEl1Target`] fallback (`GdbBackend::Sim`).

#![forbid(unsafe_code)]

use core::fmt;
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use cow_fork::{IPA_COW_RAM_BASE, MAX_COW_PAGES, PAGE_SIZE};
use kvm_m2::{AMX_CLR_INSN, SYS_IMP_APL_AMX_STATE_T};
use worldfork_ttd::sim_target::{
    AARCH64_NOP_INSN, TTD_COOP_HVC_FUNC_ID, insn_add_imm12, insn_add_imm12_lsl12, insn_adr,
    insn_brk, insn_hvc, insn_ldr_uoff64, insn_movk, insn_movz, insn_mrs, insn_str_uoff64,
    insn_tbz_bit0,
};
use worldfork_ttd::{
    Arm64Regs, DEFAULT_REWIND_BUDGET_NS, GdbRspSession, KvmEl1Target, KvmTargetInitError,
    SimEl1Target, TtdConfig, TtdEngine, TtdError, TtdTarget,
};

use crate::gpu_audit::ProcessGpuAudit;
use crate::sys::{self, TcpBindError};

/// Finite per-socket read/write poll timeout so active GDB sessions observe `shutdown` promptly.
pub const GDB_IO_POLL_TIMEOUT: Duration = Duration::from_millis(250);

/// Maximum idle time allowed for a GDB client waiting on RSP input before closing the session.
pub const GDB_IDLE_TIMEOUT: Duration = Duration::from_secs(60);

/// Maximum write stall time allowed when flushing RSP replies to a GDB client.
pub const GDB_WRITE_TIMEOUT: Duration = Duration::from_secs(10);

/// Execution backend selected for live GDB RSP sessions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GdbBackend {
    /// Live bare-metal Apple Silicon M2 `/dev/kvm` ([`KvmEl1Target`]).
    Kvm,
    /// Deterministic in-process AArch64 EL1 simulator ([`SimEl1Target`]).
    Sim,
}

impl GdbBackend {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Kvm => "kvm",
            Self::Sim => "sim",
        }
    }
}

/// Guest EL1 program loaded at `IPA_COW_RAM_BASE` (`0x4000_0000`) for GDB TTD sessions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GuestProgram {
    /// Built-in 4-phase cooperative HVC + Page 1/2/3 read/write + `AMX_CLR` + `BRK #0` program.
    DemoMultiPhase,
    /// Built-in minimal AMX-quiescent checkpoint + `BRK #0` program.
    AmxQuiescent,
    /// Raw little-endian AArch64 instruction words loaded from user-supplied binary.
    RawWords(Vec<u32>),
}

impl GuestProgram {
    /// Parses raw little-endian AArch64 flat machine code bytes (`4..=MAX_BYTES`, 4-byte aligned).
    pub fn from_raw_bytes(bytes: &[u8]) -> Result<Self, GdbServerError> {
        if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
            return Err(GdbServerError::InvalidConfig(
                "raw AArch64 EL1 program binary must be non-empty and 4-byte aligned",
            ));
        }
        let mut words = Vec::with_capacity(bytes.len() / 4);
        let (chunks, _) = bytes.as_chunks::<4>();
        for &chunk in chunks {
            words.push(u32::from_le_bytes(chunk));
        }
        Ok(Self::RawWords(words))
    }

    /// Materializes the AArch64 instruction slice for loading at `0x4000_0000`.
    #[must_use]
    pub fn to_words(&self) -> Vec<u32> {
        match self {
            Self::DemoMultiPhase => demo_multi_phase_ttd_program(),
            Self::AmxQuiescent => amx_quiescent_ttd_program(),
            Self::RawWords(w) => w.clone(),
        }
    }
}

/// Canonical 4-phase cooperative EL1 TTD workload:
/// - Phase 1: writes `0x1111` to Page 1 (`0x4000_4000`), verifies `AMX_CLR`, cooperative `HVC #0`
/// - Phase 2: writes `0x2222` to Page 2 (`0x4000_8000`, Page 1 clean!), cooperative `HVC #0`
/// - Phase 3: reads Page 1, writes `0x1166` to Page 1 (`0x4000_4000`), cooperative `HVC #0`
/// - Phase 4: writes `0x4444` to Page 3 (`0x4000_C000`, Page 1 clean!), `BRK #0`
#[must_use]
pub fn demo_multi_phase_ttd_program() -> Vec<u32> {
    vec![
        insn_adr(10, PAGE_SIZE as i32),
        insn_add_imm12_lsl12(11, 10, (PAGE_SIZE >> 12) as u32),
        insn_add_imm12_lsl12(12, 11, (PAGE_SIZE >> 12) as u32),
        insn_movz(5, 0x1111, 0),
        insn_str_uoff64(5, 10, 0),
        insn_movz(0, (TTD_COOP_HVC_FUNC_ID & 0xffff) as u16, 0),
        insn_movk(0, ((TTD_COOP_HVC_FUNC_ID >> 16) & 0xffff) as u16, 1),
        insn_mrs(1, SYS_IMP_APL_AMX_STATE_T),
        insn_tbz_bit0(1, 2),
        AMX_CLR_INSN,
        insn_hvc(0),
        insn_movz(6, 0x2222, 0),
        insn_str_uoff64(6, 11, 0),
        insn_movz(0, (TTD_COOP_HVC_FUNC_ID & 0xffff) as u16, 0),
        insn_movk(0, ((TTD_COOP_HVC_FUNC_ID >> 16) & 0xffff) as u16, 1),
        insn_hvc(0),
        insn_ldr_uoff64(7, 10, 0),
        insn_add_imm12(7, 7, 0x55),
        insn_str_uoff64(7, 10, 0),
        insn_movz(0, (TTD_COOP_HVC_FUNC_ID & 0xffff) as u16, 0),
        insn_movk(0, ((TTD_COOP_HVC_FUNC_ID >> 16) & 0xffff) as u16, 1),
        insn_hvc(0),
        insn_movz(8, 0x4444, 0),
        insn_str_uoff64(8, 12, 0),
        AARCH64_NOP_INSN,
        insn_brk(0),
    ]
}

/// Minimal AMX-quiescent EL1 TTD workload exercising `AMX_STATE_T`, `AMX_CLR`, cooperative `HVC #0`,
/// and `BRK #0`.
#[must_use]
pub fn amx_quiescent_ttd_program() -> Vec<u32> {
    vec![
        insn_adr(10, PAGE_SIZE as i32),
        insn_movz(5, 0x414d, 0),
        insn_movk(5, 0x5831, 1),
        insn_str_uoff64(5, 10, 0),
        insn_mrs(1, SYS_IMP_APL_AMX_STATE_T),
        insn_tbz_bit0(1, 2),
        AMX_CLR_INSN,
        insn_mrs(1, SYS_IMP_APL_AMX_STATE_T),
        insn_str_uoff64(1, 10, 8),
        insn_movz(0, (TTD_COOP_HVC_FUNC_ID & 0xffff) as u16, 0),
        insn_movk(0, ((TTD_COOP_HVC_FUNC_ID >> 16) & 0xffff) as u16, 1),
        insn_hvc(0),
        insn_add_imm12(5, 5, 0x10),
        insn_str_uoff64(5, 10, 0),
        insn_brk(0),
    ]
}

/// Configuration for the live GDB RSP server.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GdbServerConfig {
    pub backend: GdbBackend,
    pub ram_pages: usize,
    pub program: GuestProgram,
    pub ttd_config: TtdConfig,
    /// Optional cap on accepted sessions (`Some(1)` for `--once`, `None` for continuous daemon).
    pub max_sessions: Option<usize>,
}

impl Default for GdbServerConfig {
    fn default() -> Self {
        Self {
            backend: GdbBackend::Kvm,
            ram_pages: 16,
            program: GuestProgram::DemoMultiPhase,
            ttd_config: TtdConfig {
                checkpoint_interval_steps: 0,
                max_continue_steps: 100_000,
                stop_on_cooperative_yield: false,
                rewind_budget_ns: DEFAULT_REWIND_BUDGET_NS,
            },
            max_sessions: None,
        }
    }
}

impl GdbServerConfig {
    pub fn validate(&self) -> Result<(), GdbServerError> {
        if !(4..=MAX_COW_PAGES).contains(&self.ram_pages) {
            return Err(GdbServerError::InvalidConfig(
                "ram_pages must be in 4..=8192",
            ));
        }
        let words = self.program.to_words();
        if words.is_empty() || words.len() * 4 > self.ram_pages * PAGE_SIZE {
            return Err(GdbServerError::InvalidConfig(
                "guest program exceeds allocated CoW RAM capacity",
            ));
        }
        Ok(())
    }
}

/// Summary of one completed GDB RSP client session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GdbSessionReport {
    pub backend: GdbBackend,
    pub checkpoints: usize,
    pub final_tick: u64,
    pub max_tick: u64,
    pub final_pc: u64,
    pub agx_drm_fds: usize,
}

/// Errors produced by live GDB RSP server startup or session handling.
#[derive(Debug)]
pub enum GdbServerError {
    InvalidConfig(&'static str),
    Io(io::Error),
    KvmUnavailable(io::Error),
    Ttd(TtdError),
}

impl From<io::Error> for GdbServerError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<TtdError> for GdbServerError {
    fn from(err: TtdError) -> Self {
        Self::Ttd(err)
    }
}

impl From<KvmTargetInitError> for GdbServerError {
    fn from(err: KvmTargetInitError) -> Self {
        match err {
            KvmTargetInitError::KvmUnavailable(e) => Self::KvmUnavailable(e),
            KvmTargetInitError::Setup(e) => Self::Ttd(e),
        }
    }
}

impl From<TcpBindError> for GdbServerError {
    fn from(err: TcpBindError) -> Self {
        match err {
            TcpBindError::InvalidConfig(msg) => Self::InvalidConfig(msg),
            TcpBindError::Io(e) => Self::Io(e),
        }
    }
}

impl fmt::Display for GdbServerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid GDB server config: {msg}"),
            Self::Io(e) => write!(f, "GDB server I/O error: {e}"),
            Self::KvmUnavailable(e) => write!(f, "/dev/kvm unavailable for GDB target: {e}"),
            Self::Ttd(e) => write!(f, "worldfork-ttd engine error: {e}"),
        }
    }
}

impl std::error::Error for GdbServerError {}

/// Serves a single GDB RSP session over any `Read` + `Write` stream using `config`.
pub fn serve_gdb_stream<R: Read, W: Write>(
    reader: &mut R,
    writer: &mut W,
    config: &GdbServerConfig,
) -> Result<GdbSessionReport, GdbServerError> {
    serve_gdb_stream_with_timeout(reader, writer, config, None)
}

fn serve_gdb_stream_with_timeout<R: Read, W: Write>(
    reader: &mut R,
    writer: &mut W,
    config: &GdbServerConfig,
    packet_timeout: Option<Duration>,
) -> Result<GdbSessionReport, GdbServerError> {
    config.validate()?;
    let words = config.program.to_words();
    match config.backend {
        GdbBackend::Kvm => {
            let target = KvmEl1Target::from_program(config.ram_pages, &words)?;
            run_session_on_target(
                target,
                GdbBackend::Kvm,
                config.ttd_config,
                reader,
                writer,
                packet_timeout,
            )
        }
        GdbBackend::Sim => {
            let target = SimEl1Target::from_program(config.ram_pages, &words)?;
            run_session_on_target(
                target,
                GdbBackend::Sim,
                config.ttd_config,
                reader,
                writer,
                packet_timeout,
            )
        }
    }
}

fn run_session_on_target<T: TtdTarget, R: Read, W: Write>(
    target: T,
    backend: GdbBackend,
    ttd_config: TtdConfig,
    reader: &mut R,
    writer: &mut W,
    packet_timeout: Option<Duration>,
) -> Result<GdbSessionReport, GdbServerError> {
    let engine = TtdEngine::new(target, ttd_config)?;
    let mut session = GdbRspSession::new(engine);
    session.serve_stream_with_timeout(reader, writer, packet_timeout)?;

    let final_pc = session
        .engine_mut()
        .target_mut()
        .read_regs()
        .unwrap_or_else(|_| Arm64Regs::new_el1h(IPA_COW_RAM_BASE, IPA_COW_RAM_BASE))
        .pc;
    let agx = ProcessGpuAudit::capture();
    Ok(GdbSessionReport {
        backend,
        checkpoints: session.engine().timeline().len(),
        final_tick: session.engine().current_tick(),
        max_tick: session.engine().max_observed_tick(),
        final_pc,
        agx_drm_fds: agx.drm_agx_fds,
    })
}

struct ShutdownAwareReader<R> {
    inner: R,
    shutdown: Arc<AtomicBool>,
    idle_timeout: Duration,
}

impl<R: Read> Read for ShutdownAwareReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let deadline = Instant::now() + self.idle_timeout;
        loop {
            if self.shutdown.load(Ordering::Relaxed) {
                return Ok(0);
            }
            if Instant::now() >= deadline {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "GDB client idle timeout",
                ));
            }
            match self.inner.read(buf) {
                Ok(n) => return Ok(n),
                Err(err)
                    if err.kind() == io::ErrorKind::Interrupted
                        || matches!(
                            err.kind(),
                            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                        ) =>
                {
                    if self.shutdown.load(Ordering::Relaxed) {
                        return Ok(0);
                    }
                    if Instant::now() >= deadline {
                        return Err(io::Error::new(
                            io::ErrorKind::TimedOut,
                            "GDB client idle timeout",
                        ));
                    }
                }
                Err(err) => return Err(err),
            }
        }
    }
}

struct ShutdownAwareWriter<W> {
    inner: W,
    shutdown: Arc<AtomicBool>,
    write_timeout: Duration,
}

impl<W: Write> Write for ShutdownAwareWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let deadline = Instant::now() + self.write_timeout;
        loop {
            if self.shutdown.load(Ordering::Relaxed) {
                return Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "GDB server shutting down",
                ));
            }
            if Instant::now() >= deadline {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "GDB client write timeout",
                ));
            }
            match self.inner.write(buf) {
                Ok(n) => return Ok(n),
                Err(err)
                    if err.kind() == io::ErrorKind::Interrupted
                        || matches!(
                            err.kind(),
                            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                        ) =>
                {
                    if self.shutdown.load(Ordering::Relaxed) {
                        return Err(io::Error::new(
                            io::ErrorKind::Interrupted,
                            "GDB server shutting down",
                        ));
                    }
                    if Instant::now() >= deadline {
                        return Err(io::Error::new(
                            io::ErrorKind::TimedOut,
                            "GDB client write timeout",
                        ));
                    }
                }
                Err(err) => return Err(err),
            }
        }
    }

    fn write_all(&mut self, mut buf: &[u8]) -> io::Result<()> {
        let deadline = Instant::now() + self.write_timeout;
        while !buf.is_empty() {
            if self.shutdown.load(Ordering::Relaxed) {
                return Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "GDB server shutting down",
                ));
            }
            if Instant::now() >= deadline {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "GDB client write timeout",
                ));
            }
            match self.inner.write(buf) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::WriteZero,
                        "failed to write whole GDB RSP reply",
                    ));
                }
                Ok(n) => {
                    buf = &buf[n..];
                }
                Err(err)
                    if err.kind() == io::ErrorKind::Interrupted
                        || matches!(
                            err.kind(),
                            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                        ) =>
                {
                    if self.shutdown.load(Ordering::Relaxed) {
                        return Err(io::Error::new(
                            io::ErrorKind::Interrupted,
                            "GDB server shutting down",
                        ));
                    }
                    if Instant::now() >= deadline {
                        return Err(io::Error::new(
                            io::ErrorKind::TimedOut,
                            "GDB client write timeout",
                        ));
                    }
                }
                Err(err) => return Err(err),
            }
        }
        Ok(())
    }

    fn flush(&mut self) -> io::Result<()> {
        let deadline = Instant::now() + self.write_timeout;
        loop {
            if self.shutdown.load(Ordering::Relaxed) {
                return Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "GDB server shutting down",
                ));
            }
            if Instant::now() >= deadline {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "GDB client flush timeout",
                ));
            }
            match self.inner.flush() {
                Ok(()) => return Ok(()),
                Err(err)
                    if err.kind() == io::ErrorKind::Interrupted
                        || matches!(
                            err.kind(),
                            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                        ) =>
                {
                    if self.shutdown.load(Ordering::Relaxed) {
                        return Err(io::Error::new(
                            io::ErrorKind::Interrupted,
                            "GDB server shutting down",
                        ));
                    }
                    if Instant::now() >= deadline {
                        return Err(io::Error::new(
                            io::ErrorKind::TimedOut,
                            "GDB client flush timeout",
                        ));
                    }
                }
                Err(err) => return Err(err),
            }
        }
    }
}

/// Bound live TCP GDB RSP server handle (supports `127.0.0.1:0` ephemeral test binding).
pub struct GdbTcpServer {
    listener: TcpListener,
    local_addr: SocketAddr,
    failed_clients: AtomicUsize,
}

impl GdbTcpServer {
    /// Binds a loopback-only TCP GDB RSP listener on `addr` (e.g. `"127.0.0.1:1234"`).
    pub fn bind(addr: &str) -> Result<Self, GdbServerError> {
        Self::bind_with_policy(addr, false)
    }

    /// Binds a TCP GDB RSP listener on `addr`, enforcing `ip.is_loopback()` unless
    /// `allow_non_loopback` is explicitly set to `true`.
    pub fn bind_with_policy(addr: &str, allow_non_loopback: bool) -> Result<Self, GdbServerError> {
        let (listener, local_addr) = sys::bind_tcp_listener(addr, allow_non_loopback)?;
        Ok(Self {
            listener,
            local_addr,
            failed_clients: AtomicUsize::new(0),
        })
    }

    #[inline]
    #[must_use]
    pub const fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Number of GDB client sessions that failed with an I/O, timeout, or session error while
    /// this listener stayed alive and continued accepting.
    #[inline]
    #[must_use]
    pub fn failed_clients(&self) -> usize {
        self.failed_clients.load(Ordering::Relaxed)
    }

    /// Runs the accept loop until `shutdown` is set or `config.max_sessions` sessions finish.
    pub fn run(
        &self,
        config: &GdbServerConfig,
        shutdown: &Arc<AtomicBool>,
    ) -> Result<Vec<GdbSessionReport>, GdbServerError> {
        self.run_with_idle_timeout(config, shutdown, GDB_IDLE_TIMEOUT)
    }

    pub(crate) fn run_with_idle_timeout(
        &self,
        config: &GdbServerConfig,
        shutdown: &Arc<AtomicBool>,
        idle_timeout: Duration,
    ) -> Result<Vec<GdbSessionReport>, GdbServerError> {
        config.validate()?;
        let mut reports = Vec::new();
        while !shutdown.load(Ordering::Relaxed) {
            if let Some(max) = config.max_sessions
                && reports.len() >= max
            {
                break;
            }
            match self.listener.accept() {
                Ok((stream, _peer)) => {
                    match serve_tcp_client(stream, config, shutdown, idle_timeout) {
                        Ok(report) => reports.push(report),
                        Err(GdbServerError::Io(err)) => {
                            let failed = self.failed_clients.fetch_add(1, Ordering::Relaxed) + 1;
                            eprintln!(
                                "worldforkd gdb-tcp: client I/O error (failed_clients={failed}): {err}"
                            );
                        }
                        Err(GdbServerError::Ttd(err)) => {
                            let failed = self.failed_clients.fetch_add(1, Ordering::Relaxed) + 1;
                            eprintln!(
                                "worldforkd gdb-tcp: session error (failed_clients={failed}): {err}"
                            );
                        }
                        Err(fatal) => return Err(fatal),
                    }
                }
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(err) if err.kind() == io::ErrorKind::Interrupted => {
                    continue;
                }
                Err(err)
                    if matches!(
                        err.kind(),
                        io::ErrorKind::ConnectionAborted | io::ErrorKind::ConnectionReset
                    ) =>
                {
                    let failed = self.failed_clients.fetch_add(1, Ordering::Relaxed) + 1;
                    eprintln!(
                        "worldforkd gdb-tcp: accept peer reset (failed_clients={failed}): {err}"
                    );
                }
                Err(err) => return Err(GdbServerError::Io(err)),
            }
        }
        Ok(reports)
    }
}

fn serve_tcp_client(
    stream: TcpStream,
    config: &GdbServerConfig,
    shutdown: &Arc<AtomicBool>,
    idle_timeout: Duration,
) -> Result<GdbSessionReport, GdbServerError> {
    stream.set_nonblocking(false)?;
    let _ = stream.set_nodelay(true);
    stream.set_read_timeout(Some(GDB_IO_POLL_TIMEOUT))?;
    stream.set_write_timeout(Some(GDB_IO_POLL_TIMEOUT))?;
    let raw_writer = stream.try_clone()?;
    let mut reader = ShutdownAwareReader {
        inner: stream,
        shutdown: Arc::clone(shutdown),
        idle_timeout,
    };
    let mut writer = ShutdownAwareWriter {
        inner: raw_writer,
        shutdown: Arc::clone(shutdown),
        write_timeout: GDB_WRITE_TIMEOUT,
    };
    serve_gdb_stream_with_timeout(&mut reader, &mut writer, config, Some(idle_timeout))
}

/// Bound live `AF_UNIX` `SOCK_STREAM` GDB RSP server handle (`0600`, exclusive `flock`,
/// inode-verified symlink-safe unlink on `Drop`).
pub struct GdbUnixServer {
    bound: sys::BoundUnixListener,
    path: PathBuf,
    failed_clients: AtomicUsize,
}

impl GdbUnixServer {
    /// Atomically binds a `0600` `AF_UNIX` GDB RSP listener at `path` (under `umask(0o177)`,
    /// guarded by `<path>.lock` flock and non-blocking `connect()` liveness probe).
    pub fn bind(path: &Path) -> Result<Self, GdbServerError> {
        let bound = sys::bind_unix_listener_0600(path)?;
        Ok(Self {
            bound,
            path: path.to_path_buf(),
            failed_clients: AtomicUsize::new(0),
        })
    }

    #[inline]
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Number of GDB client sessions that failed with an I/O, timeout, or session error while
    /// this listener stayed alive and continued accepting.
    #[inline]
    #[must_use]
    pub fn failed_clients(&self) -> usize {
        self.failed_clients.load(Ordering::Relaxed)
    }

    /// Runs the accept loop until `shutdown` is set or `config.max_sessions` sessions finish.
    pub fn run(
        &self,
        config: &GdbServerConfig,
        shutdown: &Arc<AtomicBool>,
    ) -> Result<Vec<GdbSessionReport>, GdbServerError> {
        self.run_with_idle_timeout(config, shutdown, GDB_IDLE_TIMEOUT)
    }

    pub(crate) fn run_with_idle_timeout(
        &self,
        config: &GdbServerConfig,
        shutdown: &Arc<AtomicBool>,
        idle_timeout: Duration,
    ) -> Result<Vec<GdbSessionReport>, GdbServerError> {
        config.validate()?;
        let mut reports = Vec::new();
        while !shutdown.load(Ordering::Relaxed) {
            if let Some(max) = config.max_sessions
                && reports.len() >= max
            {
                break;
            }
            match self.bound.listener.accept() {
                Ok((stream, _peer)) => {
                    match serve_unix_client(stream, config, shutdown, idle_timeout) {
                        Ok(report) => reports.push(report),
                        Err(GdbServerError::Io(err)) => {
                            let failed = self.failed_clients.fetch_add(1, Ordering::Relaxed) + 1;
                            eprintln!(
                                "worldforkd gdb-unix: client I/O error (failed_clients={failed}): {err}"
                            );
                        }
                        Err(GdbServerError::Ttd(err)) => {
                            let failed = self.failed_clients.fetch_add(1, Ordering::Relaxed) + 1;
                            eprintln!(
                                "worldforkd gdb-unix: session error (failed_clients={failed}): {err}"
                            );
                        }
                        Err(fatal) => return Err(fatal),
                    }
                }
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(err) if err.kind() == io::ErrorKind::Interrupted => {
                    continue;
                }
                Err(err)
                    if matches!(
                        err.kind(),
                        io::ErrorKind::ConnectionAborted | io::ErrorKind::ConnectionReset
                    ) =>
                {
                    let failed = self.failed_clients.fetch_add(1, Ordering::Relaxed) + 1;
                    eprintln!(
                        "worldforkd gdb-unix: accept peer reset (failed_clients={failed}): {err}"
                    );
                }
                Err(err) => return Err(GdbServerError::Io(err)),
            }
        }
        Ok(reports)
    }
}

fn serve_unix_client(
    stream: UnixStream,
    config: &GdbServerConfig,
    shutdown: &Arc<AtomicBool>,
    idle_timeout: Duration,
) -> Result<GdbSessionReport, GdbServerError> {
    stream.set_nonblocking(false)?;
    stream.set_read_timeout(Some(GDB_IO_POLL_TIMEOUT))?;
    stream.set_write_timeout(Some(GDB_IO_POLL_TIMEOUT))?;
    let raw_writer = stream.try_clone()?;
    let mut reader = ShutdownAwareReader {
        inner: stream,
        shutdown: Arc::clone(shutdown),
        idle_timeout,
    };
    let mut writer = ShutdownAwareWriter {
        inner: raw_writer,
        shutdown: Arc::clone(shutdown),
        write_timeout: GDB_WRITE_TIMEOUT,
    };
    serve_gdb_stream_with_timeout(&mut reader, &mut writer, config, Some(idle_timeout))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::net::Shutdown;
    use std::os::unix::fs::{PermissionsExt, symlink};
    use std::sync::atomic::AtomicU64;
    use std::thread;
    use worldfork_ttd::rsp::{encode_hex, frame_packet};

    static SOCK_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_sock(tag: &str) -> PathBuf {
        let seq = SOCK_SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("wfd-gdb-{tag}-{}-{seq}.sock", std::process::id()))
    }

    fn exchange_rsp<S: Read + Write>(stream: &mut S, cmd: &str) -> String {
        let pkt = frame_packet(cmd);
        stream.write_all(pkt.as_bytes()).expect("write rsp");
        stream.flush().expect("flush rsp");

        let mut buf = Vec::new();
        let mut chunk = [0u8; 512];
        loop {
            let n = stream.read(&mut chunk).expect("read rsp");
            assert!(n > 0, "unexpected EOF waiting for RSP reply to {cmd}");
            buf.extend_from_slice(&chunk[..n]);
            // Complete once `$...#xx` is present at the tail.
            if let Some(hash) = buf.iter().rposition(|&b| b == b'#')
                && buf.len() >= hash + 3
            {
                break;
            }
        }
        String::from_utf8(buf).expect("utf8 rsp")
    }

    #[test]
    fn live_kvm_gdb_rsp_tcp_server_watchpoint_reverse_continue_and_reverse_step() {
        // Quick /dev/kvm check via KvmEl1Target; skip cleanly only if unavailable.
        let probe = KvmEl1Target::from_program(16, &demo_multi_phase_ttd_program());
        let backend = match probe {
            Ok(t) => {
                drop(t);
                GdbBackend::Kvm
            }
            Err(KvmTargetInitError::KvmUnavailable(err)) => {
                eprintln!("[worldforkd gdb-tcp] /dev/kvm unavailable ({err}); testing Sim fallback");
                GdbBackend::Sim
            }
            Err(err) => panic!("KvmEl1Target probe failed: {err}"),
        };

        let server = GdbTcpServer::bind("127.0.0.1:0").expect("bind TCP");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_srv = Arc::clone(&shutdown);
        let cfg = GdbServerConfig {
            backend,
            max_sessions: Some(1),
            ..GdbServerConfig::default()
        };

        let handle = thread::spawn(move || server.run(&cfg, &shutdown_srv));

        let mut client = TcpStream::connect(addr).expect("connect TCP GDB server");
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("timeout");

        let sup = exchange_rsp(&mut client, "qSupported:swbreak+;hwbreak+");
        assert!(sup.contains("ReverseStep+"));
        assert!(sup.contains("ReverseContinue+"));

        let noack = exchange_rsp(&mut client, "QStartNoAckMode");
        assert_eq!(noack, format!("+{}", frame_packet("OK")));

        // Run forward to BRK #0 at 0x4000_0064.
        assert_eq!(
            exchange_rsp(&mut client, "vCont;c"),
            frame_packet("T05swbreak:;thread:01;")
        );

        // Insert HW write watchpoint Z2 on Page 1 [0] (0x4000_4000, len 8) and reverse-continue!
        assert_eq!(exchange_rsp(&mut client, "Z2,40004000,8"), frame_packet("OK"));
        assert_eq!(
            exchange_rsp(&mut client, "bc"),
            frame_packet("T05watch:40004000;thread:01;")
        );
        // Verify pre-write value == 0x1111 via `m` memory read.
        assert_eq!(
            exchange_rsp(&mut client, "m40004000,8"),
            frame_packet(&encode_hex(&0x1111u64.to_le_bytes()))
        );
        // Second `bc` lands on WRITE #1 (0x4000_0010), then `bs` lands on 0x4000_000c!
        assert_eq!(
            exchange_rsp(&mut client, "bc"),
            frame_packet("T05watch:40004000;thread:01;")
        );
        assert_eq!(
            exchange_rsp(&mut client, "bs"),
            frame_packet("T05thread:01;")
        );
        assert_eq!(
            exchange_rsp(&mut client, "p20"),
            frame_packet(&encode_hex(&(IPA_COW_RAM_BASE + 0x0c).to_le_bytes()))
        );

        // Query monitor stats & detach cleanly.
        let stats = exchange_rsp(&mut client, &format!("qRcmd,{}", encode_hex(b"stats")));
        assert!(stats.starts_with('$'));
        assert_eq!(exchange_rsp(&mut client, "D"), frame_packet("OK"));
        drop(client);

        let reports = handle.join().expect("server thread").expect("server ok");
        assert_eq!(reports.len(), 1);
        assert_eq!(reports[0].backend, backend);
        assert_eq!(reports[0].checkpoints, 4);
        assert_eq!(reports[0].final_pc, IPA_COW_RAM_BASE + 0x0c);
        assert_eq!(reports[0].agx_drm_fds, 0);
    }

    #[test]
    fn live_kvm_gdb_rsp_unix_socket_0600_read_watchpoint_and_cleanup() {
        let probe = KvmEl1Target::from_program(16, &demo_multi_phase_ttd_program());
        let backend = match probe {
            Ok(t) => {
                drop(t);
                GdbBackend::Kvm
            }
            Err(KvmTargetInitError::KvmUnavailable(_)) => GdbBackend::Sim,
            Err(err) => panic!("KvmEl1Target probe failed: {err}"),
        };

        let sock_path = temp_sock("unix-ttd");
        let server = GdbUnixServer::bind(&sock_path).expect("bind AF_UNIX");
        let mode = fs::metadata(&sock_path)
            .expect("stat sock")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600, "GDB AF_UNIX socket must be strictly 0600");

        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_srv = Arc::clone(&shutdown);
        let cfg = GdbServerConfig {
            backend,
            max_sessions: Some(1),
            ..GdbServerConfig::default()
        };

        let handle = thread::spawn(move || {
            let res = server.run(&cfg, &shutdown_srv);
            drop(server);
            res
        });

        let mut client = UnixStream::connect(&sock_path).expect("connect AF_UNIX GDB server");
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("timeout");

        assert_eq!(
            exchange_rsp(&mut client, "QStartNoAckMode"),
            format!("+{}", frame_packet("OK"))
        );
        assert_eq!(
            exchange_rsp(&mut client, "vCont;c"),
            frame_packet("T05swbreak:;thread:01;")
        );
        // Hardware read watchpoint Z3 on Page 1 [0] -> reverse-continue lands on `ldr x7, [x10]` at 0x40!
        assert_eq!(exchange_rsp(&mut client, "Z3,40004000,8"), frame_packet("OK"));
        assert_eq!(
            exchange_rsp(&mut client, "bc"),
            frame_packet("T05rwatch:40004000;thread:01;")
        );
        assert_eq!(
            exchange_rsp(&mut client, "p20"),
            frame_packet(&encode_hex(&(IPA_COW_RAM_BASE + 0x40).to_le_bytes()))
        );
        assert_eq!(exchange_rsp(&mut client, "D"), frame_packet("OK"));
        drop(client);

        let reports = handle.join().expect("unix thread").expect("unix ok");
        assert_eq!(reports.len(), 1);
        assert_eq!(reports[0].final_pc, IPA_COW_RAM_BASE + 0x40);
        assert_eq!(reports[0].agx_drm_fds, 0);
        assert!(
            !sock_path.exists(),
            "GdbUnixServer must unlink AF_UNIX socket on drop"
        );
    }

    #[test]
    fn gdb_tcp_enforces_loopback_and_unix_rejects_symlink() {
        assert!(matches!(
            GdbTcpServer::bind("0.0.0.0:0"),
            Err(GdbServerError::InvalidConfig(_))
        ));
        assert!(matches!(
            GdbTcpServer::bind("[::]:0"),
            Err(GdbServerError::InvalidConfig(_))
        ));
        let lo = GdbTcpServer::bind("127.0.0.1:0").expect("loopback gdb tcp ok");
        assert!(lo.local_addr().ip().is_loopback());

        let dir = std::env::temp_dir().join(format!(
            "wfd-gdb-symlink-{}-{}",
            std::process::id(),
            SOCK_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).expect("mkdir");
        let victim = dir.join("victim.txt");
        fs::write(&victim, b"preserve").expect("write victim");
        let link = dir.join("gdb.sock");
        symlink(&victim, &link).expect("symlink");

        assert!(
            GdbUnixServer::bind(&link).is_err(),
            "GdbUnixServer::bind must refuse symlink target"
        );
        assert_eq!(fs::read(&victim).expect("victim intact"), b"preserve");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn gdb_tcp_survives_client_reset_and_idle_timeout_and_keeps_serving() {
        let server = Arc::new(GdbTcpServer::bind("127.0.0.1:0").expect("bind gdb tcp"));
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let srv_ref = Arc::clone(&server);
        let sd_ref = Arc::clone(&shutdown);
        let cfg = GdbServerConfig {
            backend: GdbBackend::Sim,
            max_sessions: None,
            ..GdbServerConfig::default()
        };

        let handle = thread::spawn(move || {
            srv_ref.run_with_idle_timeout(&cfg, &sd_ref, Duration::from_millis(400))
        });

        // 1. Abruptly disconnected client must not kill the GDB listener.
        {
            let mut bad = TcpStream::connect(addr).expect("connect bad");
            let _ = bad.write_all(b"$qSupported#37");
            let _ = bad.shutdown(Shutdown::Both);
        }

        // 2. Idle client is evicted after 400 ms, logged/counted, and does not freeze listener.
        let _idle = TcpStream::connect(addr).expect("connect idle");
        thread::sleep(Duration::from_millis(20));

        let t0 = Instant::now();
        let mut client = TcpStream::connect(addr).expect("connect healthy");
        client
            .set_read_timeout(Some(Duration::from_secs(3)))
            .expect("timeout");
        assert_eq!(
            exchange_rsp(&mut client, "QStartNoAckMode"),
            format!("+{}", frame_packet("OK"))
        );
        assert_eq!(exchange_rsp(&mut client, "D"), frame_packet("OK"));
        assert!(
            t0.elapsed() < Duration::from_secs(3),
            "idle client must be evicted within idle_timeout"
        );
        drop(client);
        drop(_idle);

        shutdown.store(true, Ordering::Relaxed);
        let reports = handle.join().expect("gdb tcp thread").expect("gdb tcp ok");
        assert!(
            !reports.is_empty(),
            "healthy GDB client must succeed after failed/idle clients"
        );
        assert!(
            server.failed_clients() >= 1,
            "idle timeout must be recorded in failed_clients"
        );
    }

    #[test]
    fn gdb_unix_survives_idle_timeout_and_shutdown_interrupts_idle_client_promptly() {
        // Part 1: Idle timeout evicts stalled client and serves next client.
        let sock_path = temp_sock("unix-idle");
        let server = Arc::new(GdbUnixServer::bind(&sock_path).expect("bind gdb unix"));
        let shutdown = Arc::new(AtomicBool::new(false));
        let srv_ref = Arc::clone(&server);
        let sd_ref = Arc::clone(&shutdown);
        let cfg = GdbServerConfig {
            backend: GdbBackend::Sim,
            max_sessions: Some(1),
            ..GdbServerConfig::default()
        };

        let handle = thread::spawn(move || {
            srv_ref.run_with_idle_timeout(&cfg, &sd_ref, Duration::from_millis(400))
        });

        let _idle = UnixStream::connect(&sock_path).expect("connect idle unix");
        thread::sleep(Duration::from_millis(20));

        let mut client = UnixStream::connect(&sock_path).expect("connect healthy unix");
        client
            .set_read_timeout(Some(Duration::from_secs(3)))
            .expect("timeout");
        assert_eq!(
            exchange_rsp(&mut client, "QStartNoAckMode"),
            format!("+{}", frame_packet("OK"))
        );
        assert_eq!(exchange_rsp(&mut client, "D"), frame_packet("OK"));
        drop(client);
        drop(_idle);

        let reports = handle.join().expect("gdb unix thread").expect("gdb unix ok");
        assert_eq!(reports.len(), 1);
        assert_eq!(server.failed_clients(), 1);
        drop(server);
        assert!(!sock_path.exists());

        // Part 2: Shutdown wakes an idle client within <= 250 ms poll timeout.
        let sock_path2 = temp_sock("unix-shutdown");
        let server2 = GdbUnixServer::bind(&sock_path2).expect("bind gdb unix 2");
        let shutdown2 = Arc::new(AtomicBool::new(false));
        let sd2 = Arc::clone(&shutdown2);
        let cfg2 = GdbServerConfig {
            backend: GdbBackend::Sim,
            max_sessions: None,
            ..GdbServerConfig::default()
        };
        let handle2 = thread::spawn(move || {
            let res = server2.run_with_idle_timeout(&cfg2, &sd2, Duration::from_secs(60));
            drop(server2);
            res
        });

        let _idle2 = UnixStream::connect(&sock_path2).expect("connect idle unix 2");
        thread::sleep(Duration::from_millis(30));
        let t0 = Instant::now();
        shutdown2.store(true, Ordering::Relaxed);
        let _reports2 = handle2
            .join()
            .expect("gdb unix 2 thread")
            .expect("gdb unix 2 ok");
        assert!(
            t0.elapsed() < Duration::from_secs(2),
            "shutdown must interrupt idle GDB client within poll timeout, took {:?}",
            t0.elapsed()
        );
        drop(_idle2);
        assert!(!sock_path2.exists());
    }

    #[test]
    fn shutdown_aware_writer_enforces_shared_write_all_deadline_across_partial_writes() {
        struct SlowPartialWriter {
            interval: Duration,
        }
        impl Write for SlowPartialWriter {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                thread::sleep(self.interval);
                Ok(buf.len().min(1))
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let shutdown = Arc::new(AtomicBool::new(false));
        let mut writer = ShutdownAwareWriter {
            inner: SlowPartialWriter {
                interval: Duration::from_millis(40),
            },
            shutdown,
            write_timeout: Duration::from_millis(160),
        };

        let t0 = Instant::now();
        let err = writer
            .write_all(&[b'A'; 64])
            .expect_err("slow partial writes must hit shared write_all deadline");
        assert_eq!(err.kind(), io::ErrorKind::TimedOut);
        assert!(
            t0.elapsed() < Duration::from_millis(500),
            "write_all deadline should fire near 160 ms, took {:?}",
            t0.elapsed()
        );
    }

    #[test]
    fn gdb_tcp_evicts_stray_garbage_trickle_within_idle_timeout_and_serves_next_client() {
        let server = Arc::new(GdbTcpServer::bind("127.0.0.1:0").expect("bind gdb tcp"));
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let srv_ref = Arc::clone(&server);
        let sd_ref = Arc::clone(&shutdown);
        let cfg = GdbServerConfig {
            backend: GdbBackend::Sim,
            max_sessions: Some(1),
            ..GdbServerConfig::default()
        };

        let handle = thread::spawn(move || {
            srv_ref.run_with_idle_timeout(&cfg, &sd_ref, Duration::from_millis(200))
        });

        let mut trickle_stream = TcpStream::connect(addr).expect("connect trickler");
        let trickler = thread::spawn(move || {
            for _ in 0..30 {
                if trickle_stream.write_all(b"X").is_err() || trickle_stream.flush().is_err() {
                    break;
                }
                thread::sleep(Duration::from_millis(50));
            }
        });
        thread::sleep(Duration::from_millis(20));

        let t0 = Instant::now();
        let mut client = TcpStream::connect(addr).expect("connect healthy after trickler");
        client
            .set_read_timeout(Some(Duration::from_secs(3)))
            .expect("timeout");
        assert_eq!(
            exchange_rsp(&mut client, "QStartNoAckMode"),
            format!("+{}", frame_packet("OK"))
        );
        assert_eq!(exchange_rsp(&mut client, "D"), frame_packet("OK"));
        assert!(
            t0.elapsed() < Duration::from_millis(1200),
            "garbage trickle client must be evicted within ~200 ms, took {:?}",
            t0.elapsed()
        );
        drop(client);

        let reports = handle.join().expect("gdb tcp thread").expect("gdb tcp ok");
        assert_eq!(reports.len(), 1);
        assert!(server.failed_clients() >= 1);
        let _ = trickler.join();
    }
}
