//! Live 4-way KVM CoW fork/rewind control plane server for `worldforkd`.
//!
//! Owns a pre-warmed 4-way [`el1_guest::CowForkPool`] (`4 × 36-bit IPA KVM VMs`, zero-copy
//! shared `KVM_MEM_READONLY` slab with `0 B` duplicated RAM and `0 B` AGX GPU VRAM impact)
//! and exposes line-oriented commands with single-line JSON replies over:
//! - `AF_UNIX` `SOCK_STREAM` (`0600` permissions, auto-unlinked on drop)
//! - Loopback TCP (`127.0.0.1:<port>`, `TCP_NODELAY = true`)
//!
//! Supported commands:
//! - `PING`
//! - `AUDIT` (live 4-way slot audit + `0 B` AGX GPU audit)
//! - `FORK4 <snap_id> <d0> <d1> <d2> <d3> [branch_base]`
//! - `REWIND <snap_id>`
//! - `PROMOTE <cell_id>`
//! - `READ <cell_id> <offset> <len>`
//! - `SEAL <cell_id>` (pure-Rust `worldfork-sep` `16 KiB` BLAKE3 Merkle MAC over dirty pages)
//! - `QUIT` / `SHUTDOWN`

#![forbid(unsafe_code)]

use core::fmt;
use std::fs;
use std::io::{self, BufRead, BufReader, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use cow_fork::{IPA_COW_RAM_BASE, MAX_COW_PAGES, PAGE_SIZE, SLOT_COW_RAM, SnapshotId};
use el1_guest::{
    BranchPatch, CellExit, CowForkPool, CowForkPoolConfig, POOL_WAYS, PoolAffinity, PoolError,
};
use worldfork_sep::{
    DirtyPageRef, MacKey, SnapshotMerkleMac, SnapshotMetadata, hash_dirty_bitmap, hex_encode,
};

use crate::gpu_audit::ProcessGpuAudit;

/// Default synthetic shared slab sentinel (zero LLM weights!).
pub const DEFAULT_SLAB_MAGIC: u64 = 0x414D_5857_4633_3030;

/// Configuration for the live 4-way KVM CoW fork/rewind control daemon.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CtlServerConfig {
    /// Private Slot 0 CoW RAM size per KVM cell in `16 KiB` pages (`4..=8192`).
    pub ram_pages: usize,
    /// CPU pinning policy for the 4 persistent `qcell-0..3` worker threads.
    pub affinity: PoolAffinity,
    /// Optional cap on accepted control client connections (`Some(1)` for `--once`).
    pub max_connections: Option<usize>,
}

impl Default for CtlServerConfig {
    fn default() -> Self {
        Self {
            ram_pages: 64,
            affinity: PoolAffinity::BlizzardECores,
            max_connections: None,
        }
    }
}

/// Errors produced by control-plane daemon startup or live 4-way KVM pool operations.
#[derive(Debug)]
pub enum CtlServerError {
    InvalidConfig(&'static str),
    Io(io::Error),
    Pool(PoolError),
}

impl From<io::Error> for CtlServerError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<PoolError> for CtlServerError {
    fn from(err: PoolError) -> Self {
        Self::Pool(err)
    }
}

impl fmt::Display for CtlServerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid ctl server config: {msg}"),
            Self::Io(e) => write!(f, "ctl server I/O error: {e}"),
            Self::Pool(e) => write!(f, "4-way KVM CoW pool error: {e}"),
        }
    }
}

impl std::error::Error for CtlServerError {}

/// Live stateful 4-way KVM CoW daemon controller backing TCP & `AF_UNIX` control listeners.
pub struct WorldForkController {
    pool: CowForkPool,
    ram_pages: usize,
    mac_key: MacKey,
    seal_generation: u64,
    weights_hash: [u8; 32],
}

impl WorldForkController {
    /// Pre-warms a live 4-way `/dev/kvm` [`CowForkPool`] with a compact `16 KiB` synthetic
    /// read-only code+data slab (`0 B` LLM weights, `0 B` duplicated weights, `0 B` AGX GPU).
    pub fn new(config: CtlServerConfig) -> Result<Self, CtlServerError> {
        if !(4..=MAX_COW_PAGES).contains(&config.ram_pages) {
            return Err(CtlServerError::InvalidConfig(
                "ram_pages must be in 4..=8192",
            ));
        }

        let mut slab_data = vec![0x5Au8; PAGE_SIZE];
        slab_data[..8].copy_from_slice(&DEFAULT_SLAB_MAGIC.to_le_bytes());

        let mut pool_cfg = CowForkPoolConfig::for_hive(config.ram_pages, &slab_data)?;
        pool_cfg.affinity = config.affinity;
        let pool = CowForkPool::new(pool_cfg)?;

        let weights_hash = worldfork_sep::hash(pool.weights_slab().as_mapped_bytes());
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos() as u64);
        let mut seed = [0u8; 32];
        seed[..8].copy_from_slice(&nanos.to_le_bytes());
        seed[8..16].copy_from_slice(&(std::process::id() as u64).to_le_bytes());
        seed[16..24].copy_from_slice(&DEFAULT_SLAB_MAGIC.to_le_bytes());
        seed[24..32].copy_from_slice(&weights_hash[..8]);
        let mac_key = MacKey::from_unsealed_secret(&seed)
            .map_err(|_| CtlServerError::InvalidConfig("failed to derive session MAC key"))?;

        Ok(Self {
            pool,
            ram_pages: config.ram_pages,
            mac_key,
            seal_generation: 0,
            weights_hash,
        })
    }

    /// Borrows the live 4-way [`CowForkPool`].
    #[inline]
    #[must_use]
    pub const fn pool(&self) -> &CowForkPool {
        &self.pool
    }

    /// Executes one text control command and returns `(json_line, close_client, shutdown_daemon)`.
    pub fn handle_command(&mut self, line: &str) -> (String, bool, bool) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return (json_err("empty command"), false, false);
        }

        let mut parts = trimmed.split_whitespace();
        let verb = parts.next().unwrap_or("");
        match verb.to_ascii_uppercase().as_str() {
            "PING" => (
                format!(
                    "{{\"ok\":true,\"service\":\"worldforkd\",\"version\":\"{}\",\"ways\":{POOL_WAYS}}}",
                    env!("CARGO_PKG_VERSION")
                ),
                false,
                false,
            ),
            "QUIT" => ("{\"ok\":true,\"bye\":true}".to_string(), true, false),
            "SHUTDOWN" => (
                "{\"ok\":true,\"shutting_down\":true}".to_string(),
                true,
                true,
            ),
            "AUDIT" => (self.cmd_audit(), false, false),
            "FORK4" => (self.cmd_fork4(parts.collect()), false, false),
            "REWIND" => (self.cmd_rewind(parts.collect()), false, false),
            "PROMOTE" => (self.cmd_promote(parts.collect()), false, false),
            "READ" => (self.cmd_read(parts.collect()), false, false),
            "SEAL" => (self.cmd_seal(parts.collect()), false, false),
            other => (
                json_err(&format!("unknown command: {other}")),
                false,
                false,
            ),
        }
    }

    fn cmd_audit(&self) -> String {
        let audit = match self.pool.audit() {
            Ok(a) => a,
            Err(err) => return json_err(&err.to_string()),
        };
        let gpu = ProcessGpuAudit::capture();
        let mut cells_json = String::from("[");
        for (idx, c) in audit.cells.iter().enumerate() {
            if idx > 0 {
                cells_json.push(',');
            }
            let cpu = match c.pinned_cpu {
                Some(id) => id.to_string(),
                None => "null".to_string(),
            };
            cells_json.push_str(&format!(
                "{{\"cell_id\":{},\"cow_bytes\":{},\"ro_bytes\":{},\"pinned_cpu\":{},\"amx\":{},\"snap\":{}}}",
                c.cell_id,
                c.cow_bytes,
                c.readonly_bytes,
                cpu,
                c.aurora_amx_enabled,
                c.current_snapshot.0
            ));
        }
        cells_json.push(']');

        format!(
            "{{\"ok\":true,\"shared_readonly_zero_copy\":{},\"distinct_cow_arenas\":{},\"readonly_duplicated_bytes\":{},\"snapshots\":{},\"agx_drm_fds\":{},\"agx_vram_bytes\":{},\"kvm_vm_fds\":{},\"kvm_vcpu_fds\":{},\"vm_rss_kib\":{},\"cells\":{}}}",
            audit.shared_readonly_zero_copy,
            audit.distinct_cow_arenas,
            audit.readonly_duplicated_bytes,
            self.pool.snapshot_count(),
            gpu.drm_agx_fds,
            gpu.process_agx_vram_bytes(),
            gpu.kvm_vm_fds,
            gpu.kvm_vcpu_fds,
            gpu.vm_rss_kib,
            cells_json
        )
    }

    fn cmd_fork4(&mut self, args: Vec<&str>) -> String {
        if args.len() < 5 || args.len() > 6 {
            return json_err("usage: FORK4 <snap_id> <d0> <d1> <d2> <d3> [branch_base]");
        }
        let Ok(snap_id) = args[0].parse::<u32>() else {
            return json_err("invalid snap_id");
        };
        let mut dirty = [0usize; POOL_WAYS];
        for i in 0..POOL_WAYS {
            let Ok(d) = args[i + 1].parse::<usize>() else {
                return json_err("invalid dirty page count");
            };
            if d > self.ram_pages {
                return json_err("dirty page count exceeds cell ram_pages");
            }
            dirty[i] = d;
        }
        let branch_base = match args.get(5) {
            Some(s) => match s.parse::<u64>() {
                Ok(v) => v,
                Err(_) => return json_err("invalid branch_base"),
            },
            None => 0,
        };

        let patches: [BranchPatch; POOL_WAYS] =
            core::array::from_fn(|i| BranchPatch::hive(branch_base + i as u64, dirty[i]));
        let rep = match self.pool.fork_and_run_4way(SnapshotId(snap_id), patches) {
            Ok(r) => r,
            Err(err) => return json_err(&err.to_string()),
        };

        let mut cells_json = String::from("[");
        for (i, c) in rep.run.cells.iter().enumerate() {
            if i > 0 {
                cells_json.push(',');
            }
            let (exit_kind, tag) = match c.exit {
                CellExit::Hypercall { x2, .. } => ("hvc", x2),
                CellExit::Mmio { value, .. } => ("mmio", value),
                CellExit::ReadOnlyWriteFault { gpa, .. } => ("ro_fault", gpa),
            };
            let amx_q = match c.amx_quiescent {
                Some(v) => v.to_string(),
                None => "null".to_string(),
            };
            cells_json.push_str(&format!(
                "{{\"cell_id\":{},\"exit\":\"{}\",\"tag\":\"0x{:016x}\",\"amx_quiescent\":{},\"dirty_pages\":{}}}",
                c.cell_id,
                exit_kind,
                tag,
                amx_q,
                c.dirty_pages.len()
            ));
        }
        cells_json.push(']');

        format!(
            "{{\"ok\":true,\"source_snapshot\":{snap_id},\"fork_wall_us\":{:.1},\"run_wall_us\":{:.1},\"fused_wall_us\":{:.1},\"total_dirty_pages_restored\":{},\"cells\":{}}}",
            rep.fork.wall_elapsed_ns as f64 / 1_000.0,
            rep.run.wall_elapsed_ns as f64 / 1_000.0,
            rep.fused_wall_elapsed_ns as f64 / 1_000.0,
            rep.fork.total_dirty_pages_restored,
            cells_json
        )
    }

    fn cmd_rewind(&mut self, args: Vec<&str>) -> String {
        if args.len() != 1 {
            return json_err("usage: REWIND <snap_id>");
        }
        let Ok(snap_id) = args[0].parse::<u32>() else {
            return json_err("invalid snap_id");
        };
        match self.pool.rewind_all_to(SnapshotId(snap_id)) {
            Ok(rep) => format!(
                "{{\"ok\":true,\"target_snapshot\":{},\"wall_us\":{:.1},\"total_dirty_pages_restored\":{},\"total_bytes_copied\":{}}}",
                rep.target_snapshot.0,
                rep.wall_elapsed_ns as f64 / 1_000.0,
                rep.total_dirty_pages_restored,
                rep.total_bytes_copied
            ),
            Err(err) => json_err(&err.to_string()),
        }
    }

    fn cmd_promote(&mut self, args: Vec<&str>) -> String {
        if args.len() != 1 {
            return json_err("usage: PROMOTE <cell_id>");
        }
        let Ok(cell_id) = args[0].parse::<usize>() else {
            return json_err("invalid cell_id");
        };
        match self.pool.promote_cell(cell_id) {
            Ok(new_id) => format!(
                "{{\"ok\":true,\"cell_id\":{cell_id},\"snapshot_id\":{},\"snapshots\":{}}}",
                new_id.0,
                self.pool.snapshot_count()
            ),
            Err(err) => json_err(&err.to_string()),
        }
    }

    fn cmd_read(&self, args: Vec<&str>) -> String {
        if args.len() != 3 {
            return json_err("usage: READ <cell_id> <offset> <len>");
        }
        let Ok(cell_id) = args[0].parse::<usize>() else {
            return json_err("invalid cell_id");
        };
        let Ok(offset) = parse_usize_dec_or_hex(args[1]) else {
            return json_err("invalid offset");
        };
        let Ok(len) = args[2].parse::<usize>() else {
            return json_err("invalid len");
        };
        if len == 0 || len > 4096 {
            return json_err("len must be in 1..=4096");
        }
        match self.pool.read_cell_cow_bytes(cell_id, offset, len) {
            Ok(bytes) => format!(
                "{{\"ok\":true,\"cell_id\":{cell_id},\"offset\":{offset},\"len\":{len},\"hex\":\"{}\"}}",
                hex_encode(&bytes)
            ),
            Err(err) => json_err(&err.to_string()),
        }
    }

    fn cmd_seal(&mut self, args: Vec<&str>) -> String {
        if args.len() != 1 {
            return json_err("usage: SEAL <cell_id>");
        }
        let Ok(cell_id) = args[0].parse::<usize>() else {
            return json_err("invalid cell_id");
        };
        let audit = match self.pool.audit() {
            Ok(a) => a,
            Err(err) => return json_err(&err.to_string()),
        };
        if cell_id >= POOL_WAYS {
            return json_err("cell_id out of range 0..=3");
        }
        let bm = match self.pool.cell_dirty_bitmap(cell_id) {
            Ok(b) => b,
            Err(err) => return json_err(&err.to_string()),
        };

        let dirty_indices: Vec<usize> = bm.iter_dirty().collect();
        let mut page_storage: Vec<[u8; PAGE_SIZE]> = Vec::with_capacity(dirty_indices.len());
        for &pidx in &dirty_indices {
            let raw = match self
                .pool
                .read_cell_cow_bytes(cell_id, pidx * PAGE_SIZE, PAGE_SIZE)
            {
                Ok(b) => b,
                Err(err) => return json_err(&err.to_string()),
            };
            let mut arr = [0u8; PAGE_SIZE];
            arr.copy_from_slice(&raw);
            page_storage.push(arr);
        }
        let refs: Vec<DirtyPageRef<'_>> = dirty_indices
            .iter()
            .zip(page_storage.iter())
            .map(|(&page_idx, data)| DirtyPageRef { page_idx, data })
            .collect();

        self.seal_generation += 1;
        let mut nonce = [0u8; 16];
        nonce[..8].copy_from_slice(&self.seal_generation.to_le_bytes());
        nonce[8..16].copy_from_slice(&(cell_id as u64).to_le_bytes());

        let snap_id = audit.cells[cell_id].current_snapshot;
        let meta = SnapshotMetadata {
            snapshot_id: snap_id,
            parent_id: None,
            generation: self.seal_generation,
            slot_id: SLOT_COW_RAM,
            guest_phys_base: IPA_COW_RAM_BASE,
            ram_pages: self.ram_pages as u32,
            dirty_bitmap_hash: hash_dirty_bitmap(&bm),
            readonly_weights_hash: self.weights_hash,
            nonce_128b: nonce,
        };

        match SnapshotMerkleMac::seal_dirty_pages(&self.mac_key, &refs, meta) {
            Ok(mac) => format!(
                "{{\"ok\":true,\"cell_id\":{cell_id},\"snapshot_id\":{},\"dirty_pages\":{},\"merkle_root\":\"{}\",\"commit_mac\":\"{}\",\"attestation_digest\":\"{}\"}}",
                snap_id.0,
                mac.dirty_page_count,
                hex_encode(&mac.merkle_root),
                hex_encode(&mac.commit_mac),
                hex_encode(&mac.attestation_digest)
            ),
            Err(err) => json_err(&err.to_string()),
        }
    }
}

fn parse_usize_dec_or_hex(s: &str) -> Result<usize, std::num::ParseIntError> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        usize::from_str_radix(hex, 16)
    } else {
        s.parse::<usize>()
    }
}

fn json_err(msg: &str) -> String {
    let escaped = msg.replace('\\', "\\\\").replace('"', "\\\"");
    format!("{{\"ok\":false,\"error\":\"{escaped}\"}}")
}

fn handle_stream<R: io::Read, W: Write>(
    controller: &mut WorldForkController,
    reader: R,
    writer: &mut W,
    shutdown: &Arc<AtomicBool>,
) -> io::Result<()> {
    let mut buf_reader = BufReader::new(reader);
    let mut line = String::new();
    while !shutdown.load(Ordering::Relaxed) {
        line.clear();
        let n = buf_reader.read_line(&mut line)?;
        if n == 0 {
            break;
        }
        let (reply, close, stop_daemon) = controller.handle_command(&line);
        writer.write_all(reply.as_bytes())?;
        writer.write_all(b"\n")?;
        writer.flush()?;
        if stop_daemon {
            shutdown.store(true, Ordering::Relaxed);
        }
        if close || stop_daemon {
            break;
        }
    }
    Ok(())
}

/// Bound `AF_UNIX` `SOCK_STREAM` (`0600`) control server handle (auto-unlinked on `Drop`).
pub struct CtlUnixServer {
    listener: UnixListener,
    path: PathBuf,
}

impl CtlUnixServer {
    pub fn bind(path: &Path) -> Result<Self, CtlServerError> {
        if path.exists() {
            let _ = fs::remove_file(path);
        }
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let listener = UnixListener::bind(path)?;
        fs::set_permissions(path, fs::Permissions::from_mode(0o600))?;
        listener.set_nonblocking(true)?;
        Ok(Self {
            listener,
            path: path.to_path_buf(),
        })
    }

    #[inline]
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn run(
        &self,
        controller: &mut WorldForkController,
        max_connections: Option<usize>,
        shutdown: &Arc<AtomicBool>,
    ) -> Result<usize, CtlServerError> {
        let mut served = 0usize;
        while !shutdown.load(Ordering::Relaxed) {
            if let Some(max) = max_connections
                && served >= max
            {
                break;
            }
            match self.listener.accept() {
                Ok((stream, _)) => {
                    serve_unix_ctl_client(controller, stream, shutdown)?;
                    served += 1;
                }
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(err) => return Err(CtlServerError::Io(err)),
            }
        }
        Ok(served)
    }
}

impl Drop for CtlUnixServer {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn serve_unix_ctl_client(
    controller: &mut WorldForkController,
    stream: UnixStream,
    shutdown: &Arc<AtomicBool>,
) -> io::Result<()> {
    let _ = stream.set_nonblocking(false);
    let mut writer = stream.try_clone()?;
    handle_stream(controller, stream, &mut writer, shutdown)
}

/// Bound loopback TCP control server handle (`127.0.0.1:<port>`).
pub struct CtlTcpServer {
    listener: TcpListener,
    local_addr: SocketAddr,
}

impl CtlTcpServer {
    pub fn bind(addr: &str) -> Result<Self, CtlServerError> {
        let listener = TcpListener::bind(addr)?;
        let local_addr = listener.local_addr()?;
        listener.set_nonblocking(true)?;
        Ok(Self {
            listener,
            local_addr,
        })
    }

    #[inline]
    #[must_use]
    pub const fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    pub fn run(
        &self,
        controller: &mut WorldForkController,
        max_connections: Option<usize>,
        shutdown: &Arc<AtomicBool>,
    ) -> Result<usize, CtlServerError> {
        let mut served = 0usize;
        while !shutdown.load(Ordering::Relaxed) {
            if let Some(max) = max_connections
                && served >= max
            {
                break;
            }
            match self.listener.accept() {
                Ok((stream, _)) => {
                    serve_tcp_ctl_client(controller, stream, shutdown)?;
                    served += 1;
                }
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(err) => return Err(CtlServerError::Io(err)),
            }
        }
        Ok(served)
    }
}

fn serve_tcp_ctl_client(
    controller: &mut WorldForkController,
    stream: TcpStream,
    shutdown: &Arc<AtomicBool>,
) -> io::Result<()> {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_nodelay(true);
    let mut writer = stream.try_clone()?;
    handle_stream(controller, stream, &mut writer, shutdown)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;
    use std::thread;

    static CTL_SOCK_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_ctl_sock(tag: &str) -> PathBuf {
        let seq = CTL_SOCK_SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("wfd-ctl-{tag}-{}-{seq}.sock", std::process::id()))
    }

    fn send_cmd<S: io::Read + Write>(reader: &mut BufReader<S>, writer: &mut S, cmd: &str) -> String {
        writer.write_all(cmd.as_bytes()).expect("write cmd");
        writer.write_all(b"\n").expect("write nl");
        writer.flush().expect("flush cmd");
        let mut line = String::new();
        let n = reader.read_line(&mut line).expect("read reply");
        assert!(n > 0, "EOF waiting for reply to {cmd}");
        line.trim().to_string()
    }

    #[test]
    fn live_kvm_4way_ctl_unix_daemon_fork_promote_seal_rewind_and_zero_agx() {
        let mut controller = match WorldForkController::new(CtlServerConfig::default()) {
            Ok(c) => c,
            Err(CtlServerError::Pool(PoolError::KvmUnavailable(err))) => {
                eprintln!("[worldforkd ctl] skipping live /dev/kvm test ({err})");
                return;
            }
            Err(err) => panic!("WorldForkController::new failed: {err}"),
        };

        let sock_path = temp_ctl_sock("4way");
        let server = CtlUnixServer::bind(&sock_path).expect("bind ctl unix");
        let mode = fs::metadata(&sock_path)
            .expect("stat")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600);

        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_srv = Arc::clone(&shutdown);
        let handle = thread::spawn(move || {
            let res = server.run(&mut controller, Some(1), &shutdown_srv);
            drop(server);
            res
        });

        let stream = UnixStream::connect(&sock_path).expect("connect ctl unix");
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("timeout");
        let mut writer = stream.try_clone().expect("clone");
        let mut reader = BufReader::new(stream);

        let ping = send_cmd(&mut reader, &mut writer, "PING");
        assert!(ping.contains("\"ok\":true"));
        assert!(ping.contains("\"ways\":4"));

        let audit = send_cmd(&mut reader, &mut writer, "AUDIT");
        assert!(audit.contains("\"shared_readonly_zero_copy\":true"));
        assert!(audit.contains("\"readonly_duplicated_bytes\":0"));
        assert!(audit.contains("\"agx_drm_fds\":0"));
        assert!(audit.contains("\"agx_vram_bytes\":0"));
        assert!(audit.contains("\"kvm_vm_fds\":4"));

        let fork1 = send_cmd(&mut reader, &mut writer, "FORK4 0 1 2 4 3 10");
        assert!(fork1.contains("\"ok\":true"), "fork1: {fork1}");
        assert!(fork1.contains("\"dirty_pages\":4"), "fork1: {fork1}");

        let seal = send_cmd(&mut reader, &mut writer, "SEAL 2");
        assert!(seal.contains("\"ok\":true"), "seal: {seal}");
        assert!(seal.contains("\"dirty_pages\":4"), "seal: {seal}");
        assert!(seal.contains("\"merkle_root\":\""), "seal: {seal}");

        let prom = send_cmd(&mut reader, &mut writer, "PROMOTE 2");
        assert!(prom.contains("\"snapshot_id\":1"), "prom: {prom}");

        let rd = send_cmd(&mut reader, &mut writer, "READ 2 0 16");
        assert!(rd.contains("\"ok\":true"), "rd: {rd}");
        assert!(rd.contains("\"len\":16"), "rd: {rd}");

        let rew = send_cmd(&mut reader, &mut writer, "REWIND 0");
        assert!(rew.contains("\"ok\":true"), "rew: {rew}");
        assert!(rew.contains("\"target_snapshot\":0"), "rew: {rew}");

        let bye = send_cmd(&mut reader, &mut writer, "SHUTDOWN");
        assert!(bye.contains("\"shutting_down\":true"));
        drop(reader);
        drop(writer);

        let served = handle.join().expect("ctl thread").expect("ctl ok");
        assert_eq!(served, 1);
        assert!(!sock_path.exists(), "CtlUnixServer must unlink socket on drop");
    }

    #[test]
    fn live_kvm_4way_ctl_tcp_loopback_roundtrip() {
        let mut controller = match WorldForkController::new(CtlServerConfig::default()) {
            Ok(c) => c,
            Err(CtlServerError::Pool(PoolError::KvmUnavailable(_))) => return,
            Err(err) => panic!("WorldForkController::new failed: {err}"),
        };

        let server = CtlTcpServer::bind("127.0.0.1:0").expect("bind ctl tcp");
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_srv = Arc::clone(&shutdown);
        let handle = thread::spawn(move || server.run(&mut controller, Some(1), &shutdown_srv));

        let stream = TcpStream::connect(addr).expect("connect ctl tcp");
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .expect("timeout");
        let mut writer = stream.try_clone().expect("clone");
        let mut reader = BufReader::new(stream);

        assert!(send_cmd(&mut reader, &mut writer, "PING").contains("\"ok\":true"));
        let fork = send_cmd(&mut reader, &mut writer, "FORK4 0 2 2 2 2");
        assert!(fork.contains("\"ok\":true"), "fork: {fork}");
        let bad = send_cmd(&mut reader, &mut writer, "UNKNOWN_OP");
        assert!(bad.contains("\"ok\":false"));
        assert!(send_cmd(&mut reader, &mut writer, "QUIT").contains("\"bye\":true"));
        drop(reader);
        drop(writer);

        assert_eq!(handle.join().expect("tcp ctl thread").expect("ok"), 1);
    }
}
