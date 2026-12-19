//! Live 4-way KVM CoW fork/rewind control plane server for `worldforkd`.
//!
//! Owns a pre-warmed 4-way [`el1_guest::CowForkPool`] (`4 × 36-bit IPA KVM VMs`, zero-copy
//! shared `KVM_MEM_READONLY` slab with `0 B` duplicated RAM and `0 B` AGX GPU VRAM impact)
//! and exposes line-oriented commands with single-line JSON replies over:
//! - `AF_UNIX` `SOCK_STREAM` (private `0700` runtime dir, atomic `0600` bind via `umask(0o177)`,
//!   symlink-safe unlinking on drop)
//! - Loopback TCP (`127.0.0.1:<port>` / `[::1]:<port>`, `TCP_NODELAY = true`, loopback enforced
//!   unless explicitly overridden)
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
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use cow_fork::{
    GuestMemoryArena, IPA_COW_RAM_BASE, MAX_COW_PAGES, PAGE_SIZE, ReadOnlyWeightSlab,
    SLOT_COW_RAM, SnapshotId,
};
use el1_guest::{
    BranchPatch, CellExit, CowForkPool, CowForkPoolConfig, POOL_WAYS, PoolAffinity, PoolError,
};
use worldfork_sep::{
    BridgeError, DEFAULT_RPC_TIMEOUT, DEFAULT_TRUSTD_SOCK, DirtyPageRef, MacKey,
    SEP_KEY_SEALED_MAX, SepTrustdClient, SnapshotAttestationBridge, SnapshotMac,
    SnapshotMerkleMac, SnapshotMetadata, compute_readonly_weights_hash, hash_dirty_bitmap,
    hex_encode,
};

use crate::gpu_audit::ProcessGpuAudit;
use crate::sys::{self, TcpBindError, ZeroizingBytes};

/// Default synthetic shared slab sentinel (zero LLM weights!).
pub const DEFAULT_SLAB_MAGIC: u64 = 0x414D_5857_4633_3030;

/// Maximum accepted byte length of a single control-plane command line (including `\n`).
pub const MAX_CTL_LINE_BYTES: usize = 8192;

/// Finite per-socket read/write poll timeout so active connections observe `shutdown` promptly.
pub const CTL_IO_POLL_TIMEOUT: Duration = Duration::from_millis(250);

/// Maximum idle time allowed for a control client before closing the connection.
pub const CTL_IDLE_TIMEOUT: Duration = Duration::from_secs(30);

/// Optional environment variable pointing to a `sep-trustd`-sealed capability blob (`1..=256 B`)
/// unsealed via [`SnapshotAttestationBridge::unseal_snapshot_key`] to derive the session [`MacKey`].
pub const ENV_SEALED_MAC_KEY_FILE: &str = "WORLDFORKD_SEALED_MAC_KEY_FILE";

/// Default per-user private runtime directory (`$XDG_RUNTIME_DIR/worldforkd`, mode `0700`).
#[must_use]
pub fn default_runtime_dir() -> PathBuf {
    sys::default_runtime_dir()
}

/// Default control `AF_UNIX` socket path (`$XDG_RUNTIME_DIR/worldforkd/ctl.sock`).
#[must_use]
pub fn default_ctl_unix_path() -> PathBuf {
    sys::default_ctl_unix_path()
}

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
    Bridge(BridgeError),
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

impl From<BridgeError> for CtlServerError {
    fn from(err: BridgeError) -> Self {
        Self::Bridge(err)
    }
}

impl From<TcpBindError> for CtlServerError {
    fn from(err: TcpBindError) -> Self {
        match err {
            TcpBindError::InvalidConfig(msg) => Self::InvalidConfig(msg),
            TcpBindError::Io(e) => Self::Io(e),
        }
    }
}

impl fmt::Display for CtlServerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid ctl server config: {msg}"),
            Self::Io(e) => write!(f, "ctl server I/O error: {e}"),
            Self::Pool(e) => write!(f, "4-way KVM CoW pool error: {e}"),
            Self::Bridge(e) => write!(f, "snapshot crypto/attestation error: {e}"),
        }
    }
}

impl std::error::Error for CtlServerError {}

/// Computes the canonical [`compute_readonly_weights_hash`] digest for a single default
/// `KVM_MEM_READONLY` Slot 1 (`IPA_RO_WEIGHTS_BASE`) slab so `SEAL` output verifies cleanly
/// against [`SnapshotMerkleMac::verify_arena`].
pub fn compute_slab_readonly_weights_hash(
    slab: &Arc<ReadOnlyWeightSlab>,
) -> Result<[u8; 32], CtlServerError> {
    let mut arena =
        GuestMemoryArena::new(PAGE_SIZE).map_err(|e| CtlServerError::Pool(PoolError::Arena(e)))?;
    arena
        .attach_default_weights(Arc::clone(slab))
        .map_err(|e| CtlServerError::Pool(PoolError::Arena(e)))?;
    Ok(compute_readonly_weights_hash(&arena))
}

/// Derives a 256-bit [`MacKey`] by reading a `sep-trustd`-sealed capability blob (`1..=256 B`)
/// and unsealing it via [`SnapshotAttestationBridge::unseal_snapshot_key`].
pub fn derive_mac_key_via_trustd(
    trustd_sock: &Path,
    sealed_blob_path: &Path,
    timeout_ms: u32,
) -> Result<MacKey, CtlServerError> {
    let mut sealed_blob = fs::read(sealed_blob_path)?;
    if !(1..=SEP_KEY_SEALED_MAX).contains(&sealed_blob.len()) {
        sys::zeroize_bytes(&mut sealed_blob);
        return Err(CtlServerError::InvalidConfig(
            "sealed MAC key blob must be 1..=256 bytes",
        ));
    }
    let client =
        SepTrustdClient::connect(trustd_sock, DEFAULT_RPC_TIMEOUT).map_err(BridgeError::from)?;
    let res = SnapshotAttestationBridge::unseal_snapshot_key(&client, &sealed_blob, timeout_ms);
    sys::zeroize_bytes(&mut sealed_blob);
    res.map_err(CtlServerError::Bridge)
}

/// Derives an ephemeral 256-bit [`MacKey`] from Linux `getrandom(2)` CSPRNG entropy,
/// volatile-zeroizing the temporary seed buffer immediately on drop.
pub fn derive_ephemeral_mac_key_from_os_csprng() -> Result<MacKey, CtlServerError> {
    let mut seed = ZeroizingBytes::new([0u8; 32]);
    sys::fill_os_random(seed.as_mut_slice())?;
    let key = MacKey::from_unsealed_secret(seed.as_slice())
        .map_err(|e| CtlServerError::Bridge(BridgeError::from(e)))?;
    drop(seed);
    Ok(key)
}

/// Derives the controller's session [`MacKey`]:
/// - Uses [`SnapshotAttestationBridge::unseal_snapshot_key`] when `WORLDFORKD_SEALED_MAC_KEY_FILE`
///   is configured (failing closed on error).
/// - Falls back to OS `getrandom(2)` CSPRNG entropy in dev mode (volatile-zeroizing `seed`).
pub fn derive_session_mac_key() -> Result<MacKey, CtlServerError> {
    if let Some(blob_path) = std::env::var_os(ENV_SEALED_MAC_KEY_FILE)
        && !blob_path.is_empty()
    {
        let trustd_sock = std::env::var_os("SEP_TRUSTD_SOCK")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(DEFAULT_TRUSTD_SOCK));
        return derive_mac_key_via_trustd(&trustd_sock, Path::new(&blob_path), 10_000);
    }
    derive_ephemeral_mac_key_from_os_csprng()
}

/// Live stateful 4-way KVM CoW daemon controller backing TCP & `AF_UNIX` control listeners.
pub struct WorldForkController {
    pool: CowForkPool,
    ram_pages: usize,
    mac_key: MacKey,
    seal_generation: u64,
    weights_hash: [u8; 32],
}

const _: () = {
    const fn assert_send<T: Send>() {}
    const fn assert_sync<T: Sync>() {}
    assert_send::<WorldForkController>();
    assert_send::<Arc<Mutex<WorldForkController>>>();
    assert_sync::<Arc<Mutex<WorldForkController>>>();
};

impl WorldForkController {
    /// Pre-warms a live 4-way `/dev/kvm` [`CowForkPool`] with a compact `16 KiB` synthetic
    /// read-only code+data slab (`0 B` LLM weights, `0 B` duplicated weights, `0 B` AGX GPU)
    /// and a CSPRNG/SEP-derived [`MacKey`].
    pub fn new(config: CtlServerConfig) -> Result<Self, CtlServerError> {
        let mac_key = derive_session_mac_key()?;
        Self::with_mac_key(config, mac_key)
    }

    /// Pre-warms a live 4-way `/dev/kvm` [`CowForkPool`] using a [`MacKey`] unsealed from
    /// `sep-trustd` via [`SnapshotAttestationBridge::unseal_snapshot_key`].
    pub fn new_with_sep_unseal(
        config: CtlServerConfig,
        client: &SepTrustdClient,
        sealed_blob: &[u8],
        timeout_ms: u32,
    ) -> Result<Self, CtlServerError> {
        let mac_key =
            SnapshotAttestationBridge::unseal_snapshot_key(client, sealed_blob, timeout_ms)?;
        Self::with_mac_key(config, mac_key)
    }

    /// Pre-warms a live 4-way `/dev/kvm` [`CowForkPool`] with an explicitly supplied [`MacKey`].
    pub fn with_mac_key(config: CtlServerConfig, mac_key: MacKey) -> Result<Self, CtlServerError> {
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

        let weights_hash = compute_slab_readonly_weights_hash(pool.weights_slab())?;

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

    /// Mutably borrows the live 4-way [`CowForkPool`].
    #[inline]
    pub fn pool_mut(&mut self) -> &mut CowForkPool {
        &mut self.pool
    }

    /// Returns the canonical `compute_readonly_weights_hash` digest bound into `SEAL` commitments.
    #[inline]
    #[must_use]
    pub const fn weights_hash(&self) -> &[u8; 32] {
        &self.weights_hash
    }

    /// Borrows the controller's redacted session [`MacKey`] (for in-process verification).
    #[inline]
    #[must_use]
    pub const fn mac_key(&self) -> &MacKey {
        &self.mac_key
    }

    /// Seals the dirty `16 KiB` pages of `cell_id` into a [`SnapshotMac`] verifiable via
    /// [`SnapshotMerkleMac::verify_arena`].
    pub fn seal_cell(&mut self, cell_id: usize) -> Result<SnapshotMac, CtlServerError> {
        if cell_id >= POOL_WAYS {
            return Err(CtlServerError::InvalidConfig("cell_id out of range 0..=3"));
        }
        let audit = self.pool.audit()?;
        let mut bm = self.pool.cell_dirty_bitmap(cell_id)?;
        bm.mask_to_pages(self.ram_pages);

        let dirty_indices: Vec<usize> = bm.iter_dirty().collect();
        let mut page_storage: Vec<[u8; PAGE_SIZE]> = Vec::with_capacity(dirty_indices.len());
        for &pidx in &dirty_indices {
            let raw = self
                .pool
                .read_cell_cow_bytes(cell_id, pidx * PAGE_SIZE, PAGE_SIZE)?;
            let mut arr = [0u8; PAGE_SIZE];
            arr.copy_from_slice(&raw);
            page_storage.push(arr);
        }
        let refs: Vec<DirtyPageRef<'_>> = dirty_indices
            .iter()
            .zip(page_storage.iter())
            .map(|(&page_idx, data)| DirtyPageRef { page_idx, data })
            .collect();

        self.seal_generation = self.seal_generation.saturating_add(1);
        let mut nonce = [0u8; 16];
        sys::fill_os_random(&mut nonce)?;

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

        SnapshotMerkleMac::seal_dirty_pages(&self.mac_key, &refs, meta)
            .map_err(|e| CtlServerError::Bridge(BridgeError::from(e)))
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
        match self.seal_cell(cell_id) {
            Ok(mac) => format!(
                "{{\"ok\":true,\"cell_id\":{cell_id},\"snapshot_id\":{},\"dirty_pages\":{},\"merkle_root\":\"{}\",\"commit_mac\":\"{}\",\"attestation_digest\":\"{}\"}}",
                mac.metadata.snapshot_id.0,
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

fn json_escape_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 || c == '\u{007F}' => {
                let _ = fmt::write(&mut out, format_args!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

fn json_err(msg: &str) -> String {
    format!("{{\"ok\":false,\"error\":\"{}\"}}", json_escape_str(msg))
}

enum BoundedLine {
    /// Complete command bytes (without trailing `\n`), guaranteed `<= MAX_CTL_LINE_BYTES`.
    Line,
    /// Input exceeded `MAX_CTL_LINE_BYTES`. If `close_stream` is true, no `\n` was present
    /// within the bounded read window, so the caller should emit `json_err` and close.
    TooLong { close_stream: bool },
    /// Clean peer EOF at a line boundary.
    Eof,
    /// Server shutdown flag set while waiting for input.
    Shutdown,
}

enum ChunkAction {
    Eof,
    CompleteLine,
    TooLong { close_stream: bool },
    Consumed,
}

fn read_bounded_line<R: io::Read>(
    buf_reader: &mut BufReader<R>,
    out: &mut Vec<u8>,
    shutdown: &AtomicBool,
    idle_timeout: Duration,
) -> io::Result<BoundedLine> {
    out.clear();
    let deadline = Instant::now() + idle_timeout;

    loop {
        if shutdown.load(Ordering::Relaxed) {
            return Ok(BoundedLine::Shutdown);
        }
        if Instant::now() >= deadline {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "control client idle timeout",
            ));
        }

        let (consume_len, action) = {
            let avail = match buf_reader.fill_buf() {
                Ok(slice) => slice,
                Err(err)
                    if err.kind() == io::ErrorKind::Interrupted
                        || matches!(
                            err.kind(),
                            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                        ) =>
                {
                    if shutdown.load(Ordering::Relaxed) {
                        return Ok(BoundedLine::Shutdown);
                    }
                    if Instant::now() >= deadline {
                        return Err(io::Error::new(
                            io::ErrorKind::TimedOut,
                            "control client idle timeout",
                        ));
                    }
                    continue;
                }
                Err(err) => return Err(err),
            };

            if avail.is_empty() {
                (0, ChunkAction::Eof)
            } else if let Some(nl_pos) = avail.iter().position(|&b| b == b'\n') {
                let line_total = out.len().saturating_add(nl_pos).saturating_add(1);
                if line_total > MAX_CTL_LINE_BYTES {
                    out.clear();
                    (
                        nl_pos + 1,
                        ChunkAction::TooLong {
                            close_stream: false,
                        },
                    )
                } else {
                    out.extend_from_slice(&avail[..nl_pos]);
                    (nl_pos + 1, ChunkAction::CompleteLine)
                }
            } else if out.len().saturating_add(avail.len()) > MAX_CTL_LINE_BYTES {
                out.clear();
                (avail.len(), ChunkAction::TooLong { close_stream: true })
            } else {
                out.extend_from_slice(avail);
                (avail.len(), ChunkAction::Consumed)
            }
        };

        if consume_len > 0 {
            buf_reader.consume(consume_len);
        }

        match action {
            ChunkAction::Eof => {
                return if out.is_empty() {
                    Ok(BoundedLine::Eof)
                } else {
                    Ok(BoundedLine::Line)
                };
            }
            ChunkAction::CompleteLine => return Ok(BoundedLine::Line),
            ChunkAction::TooLong { close_stream } => {
                return Ok(BoundedLine::TooLong { close_stream });
            }
            ChunkAction::Consumed => {}
        }
    }
}

fn write_all_checked<W: Write>(
    writer: &mut W,
    mut data: &[u8],
    shutdown: &AtomicBool,
    write_timeout: Duration,
) -> io::Result<bool> {
    let deadline = Instant::now() + write_timeout;
    while !data.is_empty() {
        if shutdown.load(Ordering::Relaxed) {
            return Ok(false);
        }
        if Instant::now() >= deadline {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "control client write timeout",
            ));
        }
        match writer.write(data) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "failed to write reply to control client",
                ));
            }
            Ok(n) => {
                data = &data[n..];
            }
            Err(err)
                if err.kind() == io::ErrorKind::Interrupted
                    || matches!(
                        err.kind(),
                        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                    ) =>
            {
                if shutdown.load(Ordering::Relaxed) {
                    return Ok(false);
                }
                if Instant::now() >= deadline {
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "control client write timeout",
                    ));
                }
            }
            Err(err) => return Err(err),
        }
    }

    loop {
        if shutdown.load(Ordering::Relaxed) {
            return Ok(false);
        }
        if Instant::now() >= deadline {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "control client flush timeout",
            ));
        }
        match writer.flush() {
            Ok(()) => return Ok(true),
            Err(err)
                if err.kind() == io::ErrorKind::Interrupted
                    || matches!(
                        err.kind(),
                        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                    ) =>
            {
                if shutdown.load(Ordering::Relaxed) {
                    return Ok(false);
                }
                if Instant::now() >= deadline {
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "control client flush timeout",
                    ));
                }
            }
            Err(err) => return Err(err),
        }
    }
}

fn handle_stream_with_handler<R, W, F>(
    reader: R,
    writer: &mut W,
    shutdown: &AtomicBool,
    idle_timeout: Duration,
    mut execute_cmd: F,
) -> io::Result<()>
where
    R: io::Read,
    W: Write,
    F: FnMut(&str) -> (String, bool, bool),
{
    let mut buf_reader = BufReader::with_capacity(MAX_CTL_LINE_BYTES, reader);
    let mut raw_line = Vec::with_capacity(256);

    while !shutdown.load(Ordering::Relaxed) {
        let (reply, close, stop_daemon) =
            match read_bounded_line(&mut buf_reader, &mut raw_line, shutdown, idle_timeout)? {
                BoundedLine::Eof | BoundedLine::Shutdown => break,
                BoundedLine::TooLong { close_stream } => (
                    json_err("command line exceeds 8192-byte limit"),
                    close_stream,
                    false,
                ),
                BoundedLine::Line => match core::str::from_utf8(&raw_line) {
                    Ok(text) => execute_cmd(text),
                    Err(_) => (json_err("invalid UTF-8 in command"), false, false),
                },
            };

        let mut framed = reply;
        framed.push('\n');
        if !write_all_checked(writer, framed.as_bytes(), shutdown, idle_timeout)? {
            break;
        }
        if stop_daemon {
            shutdown.store(true, Ordering::Relaxed);
        }
        if close || stop_daemon {
            break;
        }
    }
    Ok(())
}

/// Bound `AF_UNIX` `SOCK_STREAM` (`0600`) control server handle with exclusive `flock` and
/// inode-verified symlink-safe unlink on `Drop`.
pub struct CtlUnixServer {
    bound: sys::BoundUnixListener,
    path: PathBuf,
    failed_clients: AtomicUsize,
}

impl CtlUnixServer {
    /// Atomically binds a `0600` `AF_UNIX` control listener at `path` (under `umask(0o177)`,
    /// guarded by `<path>.lock` flock and non-blocking `connect()` liveness probe).
    pub fn bind(path: &Path) -> Result<Self, CtlServerError> {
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

    /// Number of client connections that terminated with an I/O or timeout error while this
    /// listener stayed alive and continued accepting.
    #[inline]
    #[must_use]
    pub fn failed_clients(&self) -> usize {
        self.failed_clients.load(Ordering::Relaxed)
    }

    pub fn run(
        &self,
        controller: &mut WorldForkController,
        max_connections: Option<usize>,
        shutdown: &Arc<AtomicBool>,
    ) -> Result<usize, CtlServerError> {
        self.run_with_handler(max_connections, shutdown, CTL_IDLE_TIMEOUT, |line| {
            controller.handle_command(line)
        })
    }

    /// Runs the accept loop backed by a shared `Arc<Mutex<WorldForkController>>`, acquiring the
    /// mutex only per command so an idle client on one transport cannot block another listener.
    pub fn run_shared(
        &self,
        controller: &Arc<Mutex<WorldForkController>>,
        max_connections: Option<usize>,
        shutdown: &Arc<AtomicBool>,
    ) -> Result<usize, CtlServerError> {
        self.run_with_handler(max_connections, shutdown, CTL_IDLE_TIMEOUT, |line| {
            let mut guard = controller.lock().unwrap_or_else(|e| e.into_inner());
            guard.handle_command(line)
        })
    }

    pub(crate) fn run_with_handler<F>(
        &self,
        max_connections: Option<usize>,
        shutdown: &Arc<AtomicBool>,
        idle_timeout: Duration,
        mut execute_cmd: F,
    ) -> Result<usize, CtlServerError>
    where
        F: FnMut(&str) -> (String, bool, bool),
    {
        let mut served = 0usize;
        while !shutdown.load(Ordering::Relaxed) {
            if let Some(max) = max_connections
                && served >= max
            {
                break;
            }
            match self.bound.listener.accept() {
                Ok((stream, _)) => {
                    match serve_unix_ctl_client(stream, shutdown, idle_timeout, &mut execute_cmd) {
                        Ok(()) => served += 1,
                        Err(err) => {
                            let failed = self.failed_clients.fetch_add(1, Ordering::Relaxed) + 1;
                            eprintln!(
                                "worldforkd ctl-unix: client error (failed_clients={failed}): {err}"
                            );
                        }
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
                        "worldforkd ctl-unix: accept peer reset (failed_clients={failed}): {err}"
                    );
                }
                Err(err) => return Err(CtlServerError::Io(err)),
            }
        }
        Ok(served)
    }
}

fn serve_unix_ctl_client<F>(
    stream: UnixStream,
    shutdown: &AtomicBool,
    idle_timeout: Duration,
    execute_cmd: &mut F,
) -> io::Result<()>
where
    F: FnMut(&str) -> (String, bool, bool),
{
    stream.set_nonblocking(false)?;
    stream.set_read_timeout(Some(CTL_IO_POLL_TIMEOUT))?;
    stream.set_write_timeout(Some(CTL_IO_POLL_TIMEOUT))?;
    let mut writer = stream.try_clone()?;
    handle_stream_with_handler(stream, &mut writer, shutdown, idle_timeout, execute_cmd)
}

/// Bound loopback TCP control server handle (`127.0.0.1:<port>` or `[::1]:<port>`).
pub struct CtlTcpServer {
    listener: TcpListener,
    local_addr: SocketAddr,
    failed_clients: AtomicUsize,
}

impl CtlTcpServer {
    /// Binds a loopback-only TCP control listener on `addr`.
    pub fn bind(addr: &str) -> Result<Self, CtlServerError> {
        Self::bind_with_policy(addr, false)
    }

    /// Binds a TCP control listener on `addr`, enforcing `ip.is_loopback()` unless
    /// `allow_non_loopback` is explicitly set to `true`.
    pub fn bind_with_policy(addr: &str, allow_non_loopback: bool) -> Result<Self, CtlServerError> {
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

    /// Number of client connections that terminated with an I/O or timeout error while this
    /// listener stayed alive and continued accepting.
    #[inline]
    #[must_use]
    pub fn failed_clients(&self) -> usize {
        self.failed_clients.load(Ordering::Relaxed)
    }

    pub fn run(
        &self,
        controller: &mut WorldForkController,
        max_connections: Option<usize>,
        shutdown: &Arc<AtomicBool>,
    ) -> Result<usize, CtlServerError> {
        self.run_with_handler(max_connections, shutdown, CTL_IDLE_TIMEOUT, |line| {
            controller.handle_command(line)
        })
    }

    /// Runs the accept loop backed by a shared `Arc<Mutex<WorldForkController>>`, acquiring the
    /// mutex only per command so an idle client on one transport cannot block another listener.
    pub fn run_shared(
        &self,
        controller: &Arc<Mutex<WorldForkController>>,
        max_connections: Option<usize>,
        shutdown: &Arc<AtomicBool>,
    ) -> Result<usize, CtlServerError> {
        self.run_with_handler(max_connections, shutdown, CTL_IDLE_TIMEOUT, |line| {
            let mut guard = controller.lock().unwrap_or_else(|e| e.into_inner());
            guard.handle_command(line)
        })
    }

    pub(crate) fn run_with_handler<F>(
        &self,
        max_connections: Option<usize>,
        shutdown: &Arc<AtomicBool>,
        idle_timeout: Duration,
        mut execute_cmd: F,
    ) -> Result<usize, CtlServerError>
    where
        F: FnMut(&str) -> (String, bool, bool),
    {
        let mut served = 0usize;
        while !shutdown.load(Ordering::Relaxed) {
            if let Some(max) = max_connections
                && served >= max
            {
                break;
            }
            match self.listener.accept() {
                Ok((stream, _)) => {
                    match serve_tcp_ctl_client(stream, shutdown, idle_timeout, &mut execute_cmd) {
                        Ok(()) => served += 1,
                        Err(err) => {
                            let failed = self.failed_clients.fetch_add(1, Ordering::Relaxed) + 1;
                            eprintln!(
                                "worldforkd ctl-tcp: client error (failed_clients={failed}): {err}"
                            );
                        }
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
                        "worldforkd ctl-tcp: accept peer reset (failed_clients={failed}): {err}"
                    );
                }
                Err(err) => return Err(CtlServerError::Io(err)),
            }
        }
        Ok(served)
    }
}

fn serve_tcp_ctl_client<F>(
    stream: TcpStream,
    shutdown: &AtomicBool,
    idle_timeout: Duration,
    execute_cmd: &mut F,
) -> io::Result<()>
where
    F: FnMut(&str) -> (String, bool, bool),
{
    stream.set_nonblocking(false)?;
    let _ = stream.set_nodelay(true);
    stream.set_read_timeout(Some(CTL_IO_POLL_TIMEOUT))?;
    stream.set_write_timeout(Some(CTL_IO_POLL_TIMEOUT))?;
    let mut writer = stream.try_clone()?;
    handle_stream_with_handler(stream, &mut writer, shutdown, idle_timeout, execute_cmd)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::Shutdown;
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::{PermissionsExt, symlink};
    use std::sync::atomic::AtomicU64;
    use std::thread;
    use worldfork_sep::{
        LoopbackTrustdListener, OP_STATUS, OP_UNSEAL_CAP, SEP_KEY_IFACE_VERSION, SEP_KEY_PUB_LEN,
        SepMacError, StatusPayload, recv_req_frame, send_resp_frame, wire_struct_bytes,
    };

    static CTL_SOCK_SEQ: AtomicU64 = AtomicU64::new(0);
    static LIVE_KVM_TEST_LOCK: Mutex<()> = Mutex::new(());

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

    fn mock_handler(line: &str) -> (String, bool, bool) {
        match line.trim() {
            "PING" => ("{\"ok\":true,\"pong\":true}".to_string(), false, false),
            "QUIT" => ("{\"ok\":true,\"bye\":true}".to_string(), true, false),
            "SHUTDOWN" => (
                "{\"ok\":true,\"shutting_down\":true}".to_string(),
                true,
                true,
            ),
            other => (json_err(&format!("unknown command: {other}")), false, false),
        }
    }

    #[test]
    fn json_err_escapes_all_ascii_control_chars_and_preserves_ndjson_framing() {
        let nasty = "bad\nline\r\t\x08\x0c\x00\x1b\x7f\"\\end";
        let encoded = json_err(nasty);
        assert!(
            !encoded.contains('\n') && !encoded.contains('\r'),
            "json_err must never emit raw CR/LF: {encoded:?}"
        );
        assert!(
            encoded
                .bytes()
                .all(|b| b >= 0x20 && b != 0x7f),
            "json_err must escape every ASCII control character: {encoded:?}"
        );
        assert!(encoded.contains("\\n"));
        assert!(encoded.contains("\\r"));
        assert!(encoded.contains("\\t"));
        assert!(encoded.contains("\\b"));
        assert!(encoded.contains("\\f"));
        assert!(encoded.contains("\\u0000"));
        assert!(encoded.contains("\\u001b"));
        assert!(encoded.contains("\\u007f"));
        assert!(encoded.contains("\\\""));
        assert!(encoded.contains("\\\\"));
    }

    #[test]
    fn ctl_tcp_enforces_loopback_and_unix_rejects_symlink() {
        assert!(matches!(
            CtlTcpServer::bind("0.0.0.0:0"),
            Err(CtlServerError::InvalidConfig(_))
        ));
        assert!(matches!(
            CtlTcpServer::bind("[::]:0"),
            Err(CtlServerError::InvalidConfig(_))
        ));
        let lo = CtlTcpServer::bind("127.0.0.1:0").expect("loopback tcp ok");
        assert!(lo.local_addr().ip().is_loopback());

        let dir = std::env::temp_dir().join(format!(
            "wfd-ctl-symlink-{}-{}",
            std::process::id(),
            CTL_SOCK_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).expect("mkdir");
        let victim = dir.join("victim.txt");
        fs::write(&victim, b"untouched").expect("write victim");
        let link = dir.join("ctl.sock");
        symlink(&victim, &link).expect("symlink");

        assert!(
            CtlUnixServer::bind(&link).is_err(),
            "CtlUnixServer::bind must refuse symlink target"
        );
        assert_eq!(fs::read(&victim).expect("victim preserved"), b"untouched");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ctl_tcp_survives_bad_utf8_oversize_dos_client_reset_and_idle_timeout() {
        let server = Arc::new(CtlTcpServer::bind("127.0.0.1:0").expect("bind ctl tcp"));
        let addr = server.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));
        let srv_ref = Arc::clone(&server);
        let sd_ref = Arc::clone(&shutdown);

        let handle = thread::spawn(move || {
            srv_ref.run_with_handler(
                None,
                &sd_ref,
                Duration::from_millis(400),
                mock_handler,
            )
        });

        // 1. Invalid UTF-8 + bounded oversized line with newline must return json_err, NOT crash.
        {
            let stream = TcpStream::connect(addr).expect("connect 1");
            stream
                .set_read_timeout(Some(Duration::from_secs(3)))
                .expect("timeout");
            let mut writer = stream.try_clone().expect("clone");
            let mut reader = BufReader::new(stream);

            writer.write_all(b"\xff\xfe\xfd\n").expect("write bad utf8");
            writer.flush().expect("flush");
            let mut reply = String::new();
            reader.read_line(&mut reply).expect("read bad utf8 reply");
            assert!(
                reply.contains("\"ok\":false") && reply.contains("invalid UTF-8"),
                "unexpected bad-utf8 reply: {reply}"
            );

            // Oversized line WITH newline stays framed and emits json_err.
            let mut big_with_nl = vec![b'A'; MAX_CTL_LINE_BYTES + 128];
            big_with_nl.push(b'\n');
            writer.write_all(&big_with_nl).expect("write oversize nl");
            writer.flush().expect("flush");
            reply.clear();
            reader.read_line(&mut reply).expect("read oversize reply");
            assert!(
                reply.contains("\"ok\":false") && reply.contains("8192"),
                "unexpected oversize reply: {reply}"
            );

            // Same client can still issue PING and QUIT!
            assert!(send_cmd(&mut reader, &mut writer, "PING").contains("\"ok\":true"));
            assert!(send_cmd(&mut reader, &mut writer, "QUIT").contains("\"bye\":true"));
        }

        // 2. Unbounded stream WITHOUT newline (OOM DoS) is rejected immediately and closed.
        {
            let stream = TcpStream::connect(addr).expect("connect 2");
            stream
                .set_read_timeout(Some(Duration::from_secs(3)))
                .expect("timeout");
            let mut writer = stream.try_clone().expect("clone");
            let mut reader = BufReader::new(stream);

            let flood = vec![b'X'; MAX_CTL_LINE_BYTES * 3];
            let _ = writer.write_all(&flood);
            let _ = writer.flush();
            let mut reply = String::new();
            let n = reader.read_line(&mut reply).expect("read dos reply");
            assert!(n > 0);
            assert!(
                reply.contains("\"ok\":false") && reply.contains("8192"),
                "unexpected unbounded-stream reply: {reply}"
            );
        }

        // 3. Abrupt client disconnect mid-stream does not kill the listener.
        {
            let mut stream = TcpStream::connect(addr).expect("connect 3");
            let _ = stream.write_all(b"PING\n");
            let _ = stream.shutdown(Shutdown::Both);
        }

        // 4. Idle client is evicted after idle_timeout (400 ms) without freezing the server.
        let _idle_client = TcpStream::connect(addr).expect("connect idle");
        thread::sleep(Duration::from_millis(20));
        // Connect a follow-up client immediately; it must be served once idle client times out!
        let t0 = Instant::now();
        let stream = TcpStream::connect(addr).expect("connect after idle");
        stream
            .set_read_timeout(Some(Duration::from_secs(3)))
            .expect("timeout");
        let mut writer = stream.try_clone().expect("clone");
        let mut reader = BufReader::new(stream);
        assert!(send_cmd(&mut reader, &mut writer, "PING").contains("\"ok\":true"));
        assert!(send_cmd(&mut reader, &mut writer, "SHUTDOWN").contains("\"shutting_down\":true"));
        assert!(
            t0.elapsed() < Duration::from_secs(3),
            "idle client must be evicted within idle_timeout"
        );
        drop(reader);
        drop(writer);
        drop(_idle_client);

        let served = handle.join().expect("server thread").expect("server ok");
        assert!(served >= 2, "expected healthy clients served, got {served}");
        assert!(
            server.failed_clients() >= 1,
            "idle timeout must be recorded in failed_clients"
        );
    }

    #[test]
    fn ctl_unix_shutdown_wakes_immediately_with_idle_client_connected() {
        let sock_path = temp_ctl_sock("idle-shutdown");
        let server = CtlUnixServer::bind(&sock_path).expect("bind unix");
        let shutdown = Arc::new(AtomicBool::new(false));
        let sd_srv = Arc::clone(&shutdown);

        let handle = thread::spawn(move || {
            let res = server.run_with_handler(None, &sd_srv, Duration::from_secs(60), mock_handler);
            drop(server);
            res
        });

        let _idle = UnixStream::connect(&sock_path).expect("connect idle unix");
        thread::sleep(Duration::from_millis(30));

        let t0 = Instant::now();
        shutdown.store(true, Ordering::Relaxed);
        let served = handle.join().expect("unix thread").expect("unix clean ok");
        assert!(
            t0.elapsed() < Duration::from_secs(2),
            "shutdown must interrupt idle client within poll timeout, took {:?}",
            t0.elapsed()
        );
        assert!(served <= 1);
        drop(_idle);
        assert!(!sock_path.exists());
    }

    #[test]
    fn shared_state_across_unix_and_tcp_listeners_without_split_brain() {
        let sock_path = temp_ctl_sock("shared-state");
        let unix_srv = CtlUnixServer::bind(&sock_path).expect("bind unix");
        let tcp_srv = CtlTcpServer::bind("127.0.0.1:0").expect("bind tcp");
        let tcp_addr = tcp_srv.local_addr();

        let shared_counter = Arc::new(Mutex::new(0u64));
        let shutdown = Arc::new(AtomicBool::new(false));

        let c_unix = Arc::clone(&shared_counter);
        let sd_unix = Arc::clone(&shutdown);
        let h_unix = thread::spawn(move || {
            let res = unix_srv.run_with_handler(
                Some(1),
                &sd_unix,
                Duration::from_secs(5),
                move |line| {
                    let mut guard = c_unix.lock().unwrap_or_else(|e| e.into_inner());
                    match line.trim() {
                        "INC" => {
                            *guard += 1;
                            (format!("{{\"ok\":true,\"val\":{}}}", *guard), false, false)
                        }
                        "GET" => (format!("{{\"ok\":true,\"val\":{}}}", *guard), false, false),
                        "QUIT" => ("{\"ok\":true,\"bye\":true}".to_string(), true, false),
                        _ => (json_err("bad"), false, false),
                    }
                },
            );
            drop(unix_srv);
            res
        });

        let c_tcp = Arc::clone(&shared_counter);
        let sd_tcp = Arc::clone(&shutdown);
        let h_tcp = thread::spawn(move || {
            tcp_srv.run_with_handler(Some(1), &sd_tcp, Duration::from_secs(5), move |line| {
                let mut guard = c_tcp.lock().unwrap_or_else(|e| e.into_inner());
                match line.trim() {
                    "INC" => {
                        *guard += 1;
                        (format!("{{\"ok\":true,\"val\":{}}}", *guard), false, false)
                    }
                    "GET" => (format!("{{\"ok\":true,\"val\":{}}}", *guard), false, false),
                    "QUIT" => ("{\"ok\":true,\"bye\":true}".to_string(), true, false),
                    _ => (json_err("bad"), false, false),
                }
            })
        });

        // Hold an open UNIX client, increment via UNIX, then read & increment via TCP concurrently!
        let u_stream = UnixStream::connect(&sock_path).expect("connect unix");
        let mut u_w = u_stream.try_clone().expect("u clone");
        let mut u_r = BufReader::new(u_stream);
        assert!(send_cmd(&mut u_r, &mut u_w, "INC").contains("\"val\":1"));

        let t_stream = TcpStream::connect(tcp_addr).expect("connect tcp");
        let mut t_w = t_stream.try_clone().expect("t clone");
        let mut t_r = BufReader::new(t_stream);
        assert!(send_cmd(&mut t_r, &mut t_w, "GET").contains("\"val\":1"));
        assert!(send_cmd(&mut t_r, &mut t_w, "INC").contains("\"val\":2"));
        assert!(send_cmd(&mut t_r, &mut t_w, "QUIT").contains("\"bye\":true"));

        assert!(send_cmd(&mut u_r, &mut u_w, "GET").contains("\"val\":2"));
        assert!(send_cmd(&mut u_r, &mut u_w, "QUIT").contains("\"bye\":true"));

        assert_eq!(h_unix.join().expect("h_unix").expect("ok"), 1);
        assert_eq!(h_tcp.join().expect("h_tcp").expect("ok"), 1);
    }

    #[test]
    fn mac_key_derivation_via_trustd_unseal_and_csprng_and_weights_hash_verify_arena() {
        // 1. Verify compute_slab_readonly_weights_hash matches SnapshotMerkleMac::verify_arena.
        let mut slab_bytes = vec![0x5Au8; PAGE_SIZE];
        slab_bytes[..8].copy_from_slice(&DEFAULT_SLAB_MAGIC.to_le_bytes());
        let slab = Arc::new(ReadOnlyWeightSlab::from_bytes(&slab_bytes).expect("slab"));

        let canonical_hash =
            compute_slab_readonly_weights_hash(&slab).expect("compute_slab_readonly_weights_hash");
        let raw_hash = worldfork_sep::hash(slab.as_mapped_bytes());
        assert_ne!(
            canonical_hash, raw_hash,
            "canonical compute_readonly_weights_hash differs from raw slab hash"
        );

        let mut arena = GuestMemoryArena::new(8 * PAGE_SIZE).expect("arena");
        arena
            .attach_default_weights(Arc::clone(&slab))
            .expect("attach weights");
        let dirty_page = [0xABu8; PAGE_SIZE];
        arena.cow_ram_mut().write_page(2, &dirty_page).expect("dirty p2");
        let bm = *arena.cow_ram().dirty_bitmap();

        // 2. Verify CSPRNG ephemeral key derivation produces distinct unpredictable keys.
        let k1 = derive_ephemeral_mac_key_from_os_csprng().expect("csprng k1");
        let k2 = derive_ephemeral_mac_key_from_os_csprng().expect("csprng k2");

        let meta_good = SnapshotMetadata {
            snapshot_id: SnapshotId(0),
            parent_id: None,
            generation: 1,
            slot_id: SLOT_COW_RAM,
            guest_phys_base: IPA_COW_RAM_BASE,
            ram_pages: 8,
            dirty_bitmap_hash: hash_dirty_bitmap(&bm),
            readonly_weights_hash: canonical_hash,
            nonce_128b: [0x11u8; 16],
        };
        let refs = [DirtyPageRef {
            page_idx: 2,
            data: &dirty_page,
        }];
        let mac1 = SnapshotMerkleMac::seal_dirty_pages(&k1, &refs, meta_good).expect("seal k1");
        let mac2 = SnapshotMerkleMac::seal_dirty_pages(&k2, &refs, meta_good).expect("seal k2");
        assert_ne!(
            mac1.commit_mac, mac2.commit_mac,
            "CSPRNG session keys must not be predictable or equal"
        );
        SnapshotMerkleMac::verify_arena(&k1, &arena, &bm, &mac1)
            .expect("canonical weights_hash must pass SnapshotMerkleMac::verify_arena");

        // Confirm raw slab hash would have been rejected with MetadataMismatch.
        let mut meta_bad = meta_good;
        meta_bad.readonly_weights_hash = raw_hash;
        let mac_bad = SnapshotMerkleMac::seal_dirty_pages(&k1, &refs, meta_bad).expect("seal bad");
        assert!(matches!(
            SnapshotMerkleMac::verify_arena(&k1, &arena, &bm, &mac_bad),
            Err(SepMacError::MetadataMismatch(_))
        ));

        // 3. Verify derive_mac_key_via_trustd uses SnapshotAttestationBridge::unseal_snapshot_key.
        let trustd_sock = temp_ctl_sock("trustd");
        let listener = LoopbackTrustdListener::bind(&trustd_sock).expect("bind mock trustd");
        let sealed_blob = b"mock-ecies-sealed-worldforkd-mac-key";
        let unsealed_secret = b"touchid-unsealed-32byte-session-secret!!";

        let blob_path = std::env::temp_dir().join(format!(
            "wfd-sealed-blob-{}-{}.bin",
            std::process::id(),
            CTL_SOCK_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::write(&blob_path, sealed_blob).expect("write blob");

        let srv = thread::spawn(move || {
            let conn = listener.accept().expect("accept");
            let fd = conn.as_raw_fd();
            let status = StatusPayload {
                abi_ver: SEP_KEY_IFACE_VERSION,
                lockout_flags: 0,
                lockout_locked: 0,
                kek_unlocked: 1,
                bio_pub_key: [0x04u8; SEP_KEY_PUB_LEN],
                _pad: [0u8; 2],
            };
            let (hdr1, _) = recv_req_frame(fd).expect("recv").expect("status");
            assert_eq!(hdr1.op, OP_STATUS);
            send_resp_frame(fd, 0, wire_struct_bytes(&status)).expect("send status");

            let (hdr2, payload2) = recv_req_frame(fd).expect("recv").expect("unseal");
            assert_eq!(hdr2.op, OP_UNSEAL_CAP);
            assert_eq!(payload2, sealed_blob);
            send_resp_frame(fd, 0, unsealed_secret).expect("send unsealed");
        });

        let sep_key = derive_mac_key_via_trustd(&trustd_sock, &blob_path, 5_000)
            .expect("derive_mac_key_via_trustd");
        srv.join().expect("mock trustd join");
        let _ = fs::remove_file(&blob_path);

        let expected_key = MacKey::from_unsealed_secret(unsealed_secret).expect("expected key");
        let mac_sep = SnapshotMerkleMac::seal_dirty_pages(&sep_key, &refs, meta_good).expect("seal");
        SnapshotMerkleMac::verify_arena(&expected_key, &arena, &bm, &mac_sep)
            .expect("SEP-unsealed MacKey must match expected key");
    }

    #[test]
    fn live_kvm_4way_ctl_unix_daemon_fork_promote_seal_rewind_and_zero_agx() {
        let _kvm_guard = LIVE_KVM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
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
            (res, controller)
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

        let (res, mut controller) = handle.join().expect("ctl thread");
        let served = res.expect("ctl ok");
        assert_eq!(served, 1);
        assert!(!sock_path.exists(), "CtlUnixServer must unlink socket on drop");

        // Verify live controller SEAL output verifies cleanly via SnapshotMerkleMac::verify_arena.
        let (fork_rep, _, _) = controller.handle_command("FORK4 0 1 2 3 1 42");
        assert!(fork_rep.contains("\"ok\":true"), "fork_rep: {fork_rep}");
        let mac = controller.seal_cell(2).expect("seal_cell 2");
        let bm = controller.pool().cell_dirty_bitmap(2).expect("bitmap 2");
        let mut verify_arena =
            GuestMemoryArena::new(CtlServerConfig::default().ram_pages * PAGE_SIZE)
                .expect("verify arena");
        verify_arena
            .attach_default_weights(Arc::clone(controller.pool().weights_slab()))
            .expect("attach weights");
        for pidx in bm.iter_dirty() {
            let bytes = controller
                .pool()
                .read_cell_cow_bytes(2, pidx * PAGE_SIZE, PAGE_SIZE)
                .expect("read page");
            let mut arr = [0u8; PAGE_SIZE];
            arr.copy_from_slice(&bytes);
            verify_arena
                .cow_ram_mut()
                .write_page(pidx, &arr)
                .expect("write page");
        }
        SnapshotMerkleMac::verify_arena(controller.mac_key(), &verify_arena, &bm, &mac)
            .expect("live WorldForkController::seal_cell must pass verify_arena");
    }

    #[test]
    fn live_kvm_4way_ctl_tcp_loopback_roundtrip() {
        let _kvm_guard = LIVE_KVM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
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

    #[test]
    fn live_kvm_shared_controller_serves_both_unix_and_tcp_with_single_4vm_pool() {
        let _kvm_guard = LIVE_KVM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let controller = match WorldForkController::new(CtlServerConfig::default()) {
            Ok(c) => Arc::new(Mutex::new(c)),
            Err(CtlServerError::Pool(PoolError::KvmUnavailable(_))) => return,
            Err(err) => panic!("WorldForkController::new failed: {err}"),
        };

        let sock_path = temp_ctl_sock("shared-kvm");
        let unix_srv = CtlUnixServer::bind(&sock_path).expect("bind unix");
        let tcp_srv = CtlTcpServer::bind("127.0.0.1:0").expect("bind tcp");
        let tcp_addr = tcp_srv.local_addr();
        let shutdown = Arc::new(AtomicBool::new(false));

        let c_unix = Arc::clone(&controller);
        let sd_unix = Arc::clone(&shutdown);
        let h_unix = thread::spawn(move || {
            let r = unix_srv.run_shared(&c_unix, Some(1), &sd_unix);
            drop(unix_srv);
            r
        });

        let c_tcp = Arc::clone(&controller);
        let sd_tcp = Arc::clone(&shutdown);
        let h_tcp = thread::spawn(move || tcp_srv.run_shared(&c_tcp, Some(1), &sd_tcp));

        // Promote a snapshot via UNIX, then verify TCP sees the exact same snapshot count & 4 VMs!
        {
            let stream = UnixStream::connect(&sock_path).expect("connect unix");
            let mut w = stream.try_clone().expect("clone");
            let mut r = BufReader::new(stream);
            assert!(send_cmd(&mut r, &mut w, "FORK4 0 1 1 1 1").contains("\"ok\":true"));
            assert!(send_cmd(&mut r, &mut w, "PROMOTE 1").contains("\"snapshot_id\":1"));
            assert!(send_cmd(&mut r, &mut w, "QUIT").contains("\"bye\":true"));
        }

        {
            let stream = TcpStream::connect(tcp_addr).expect("connect tcp");
            let mut w = stream.try_clone().expect("clone");
            let mut r = BufReader::new(stream);
            let audit = send_cmd(&mut r, &mut w, "AUDIT");
            assert!(audit.contains("\"snapshots\":2"), "shared snapshot tree: {audit}");
            assert!(
                audit.contains("\"shared_readonly_zero_copy\":true"),
                "single 4-VM zero-copy pool: {audit}"
            );
            assert!(send_cmd(&mut r, &mut w, "QUIT").contains("\"bye\":true"));
        }

        assert_eq!(h_unix.join().expect("unix").expect("ok"), 1);
        assert_eq!(h_tcp.join().expect("tcp").expect("ok"), 1);
        assert_eq!(
            controller
                .lock()
                .expect("lock controller")
                .pool()
                .snapshot_count(),
            2
        );
    }

    #[test]
    fn ctl_slowloris_trickle_evicted_within_idle_timeout_for_read_and_write() {
        // 1. `read_bounded_line` with a trickling peer (1 byte every 50 ms) vs 200 ms timeout.
        struct TrickleReader {
            interval: Duration,
        }
        impl io::Read for TrickleReader {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                thread::sleep(self.interval);
                if buf.is_empty() {
                    return Ok(0);
                }
                buf[0] = b' ';
                Ok(1)
            }
        }

        let shutdown = AtomicBool::new(false);
        let mut br = BufReader::with_capacity(
            64,
            TrickleReader {
                interval: Duration::from_millis(50),
            },
        );
        let mut line = Vec::new();
        let t0 = Instant::now();
        let err = read_bounded_line(&mut br, &mut line, &shutdown, Duration::from_millis(200))
            .err()
            .expect("trickle reader must time out");
        assert_eq!(err.kind(), io::ErrorKind::TimedOut);
        assert!(
            t0.elapsed() < Duration::from_millis(600),
            "trickle read should evict near 200 ms, took {:?}",
            t0.elapsed()
        );

        // 2. `write_all_checked` with a slow-draining writer (1 byte every 50 ms) vs 200 ms timeout.
        struct TrickleWriter {
            interval: Duration,
        }
        impl Write for TrickleWriter {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                thread::sleep(self.interval);
                Ok(buf.len().min(1))
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let mut tw = TrickleWriter {
            interval: Duration::from_millis(50),
        };
        let payload = vec![b'A'; 128];
        let t1 = Instant::now();
        let werr = write_all_checked(&mut tw, &payload, &shutdown, Duration::from_millis(200))
            .err()
            .expect("trickle writer must time out");
        assert_eq!(werr.kind(), io::ErrorKind::TimedOut);
        assert!(
            t1.elapsed() < Duration::from_millis(600),
            "trickle write should evict near 200 ms, took {:?}",
            t1.elapsed()
        );

        // 3. End-to-end TCP server evicts a trickling 1-byte/50ms client within 200 ms idle_timeout
        //    and immediately serves the next healthy client.
        let server = Arc::new(CtlTcpServer::bind("127.0.0.1:0").expect("bind ctl tcp"));
        let addr = server.local_addr();
        let sd = Arc::new(AtomicBool::new(false));
        let srv_ref = Arc::clone(&server);
        let sd_ref = Arc::clone(&sd);

        let srv_handle = thread::spawn(move || {
            srv_ref.run_with_handler(None, &sd_ref, Duration::from_millis(200), mock_handler)
        });

        let mut trickle_stream = TcpStream::connect(addr).expect("connect trickler");
        let trickler = thread::spawn(move || {
            for _ in 0..30 {
                if trickle_stream.write_all(b" ").is_err() || trickle_stream.flush().is_err() {
                    break;
                }
                thread::sleep(Duration::from_millis(50));
            }
        });
        thread::sleep(Duration::from_millis(20));

        let t2 = Instant::now();
        let stream = TcpStream::connect(addr).expect("connect healthy after trickler");
        stream
            .set_read_timeout(Some(Duration::from_secs(3)))
            .expect("timeout");
        let mut writer = stream.try_clone().expect("clone");
        let mut reader = BufReader::new(stream);
        assert!(send_cmd(&mut reader, &mut writer, "PING").contains("\"ok\":true"));
        assert!(send_cmd(&mut reader, &mut writer, "SHUTDOWN").contains("\"shutting_down\":true"));
        assert!(
            t2.elapsed() < Duration::from_millis(1200),
            "Slowloris trickle client must be evicted within ~200 ms, took {:?}",
            t2.elapsed()
        );
        drop(reader);
        drop(writer);

        let served = srv_handle.join().expect("srv join").expect("srv ok");
        assert!(served >= 1);
        assert!(server.failed_clients() >= 1);
        let _ = trickler.join();
    }

    #[test]
    fn ctl_promote_surfaces_snapshot_limit_exceeded_as_json_error() {
        let _kvm_guard = LIVE_KVM_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut controller = match WorldForkController::new(CtlServerConfig::default()) {
            Ok(c) => c,
            Err(CtlServerError::Pool(PoolError::KvmUnavailable(_))) => return,
            Err(err) => panic!("WorldForkController::new failed: {err}"),
        };

        // Allow only 2 snapshot nodes total (root + 1 promoted delta).
        controller.pool_mut().set_snapshot_limits(2, 64 * 1024 * 1024);

        let (fork1, _, _) = controller.handle_command("FORK4 0 1 1 1 1");
        assert!(fork1.contains("\"ok\":true"), "fork1: {fork1}");
        let (prom1, _, _) = controller.handle_command("PROMOTE 0");
        assert!(prom1.contains("\"ok\":true"), "prom1: {prom1}");
        assert!(prom1.contains("\"snapshot_id\":1"), "prom1: {prom1}");

        // Second promote hits SnapshotLimitExceeded and must return a clean JSON error.
        let (fork2, _, _) = controller.handle_command("FORK4 1 1 1 1 1");
        assert!(fork2.contains("\"ok\":true"), "fork2: {fork2}");
        let (prom2, _, _) = controller.handle_command("PROMOTE 1");
        assert!(prom2.contains("\"ok\":false"), "prom2 must fail: {prom2}");
        assert!(
            prom2.contains("snapshot tree reached node or delta-byte limit"),
            "unexpected prom2 error: {prom2}"
        );
        assert_eq!(controller.pool().snapshot_count(), 2);
    }
}
