//! Low-level Linux OS helpers for `worldforkd` (CSPRNG, volatile zeroization,
//! race-free `0600` `AF_UNIX` binding, private `0700` runtime dirs, and TCP loopback policy).
//!
//! Isolated here so `ctl_server` and `gdb_server` remain `#![forbid(unsafe_code)]`.

use core::ffi::{c_int, c_uint, c_void};
use core::mem::{offset_of, zeroed};
use core::ptr::write_volatile;
use core::sync::atomic::{Ordering, compiler_fence};
use std::ffi::OsStr;
use std::fs::{self, OpenOptions};
use std::io;
use std::net::{SocketAddr, TcpListener, ToSocketAddrs};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::fs::{DirBuilderExt, FileTypeExt, MetadataExt, OpenOptionsExt, PermissionsExt};
use std::os::unix::net::UnixListener;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Process-wide lock serializing temporary `umask(0o177)` windows around `AF_UNIX` `bind(2)`.
static UMASK_LOCK: Mutex<()> = Mutex::new(());

#[cfg(target_arch = "aarch64")]
const O_NOFOLLOW: c_int = 0x0000_8000;
#[cfg(not(target_arch = "aarch64"))]
const O_NOFOLLOW: c_int = 0x0002_0000;

const O_NONBLOCK: c_int = 0x0000_0800;
const O_CLOEXEC: c_int = 0x0008_0000;

const LOCK_EX: c_int = 2;
const LOCK_NB: c_int = 4;

const AF_UNIX: c_int = 1;
const SOCK_STREAM: c_int = 1;
const SOCK_NONBLOCK: c_int = 0x0000_0800;
const SOCK_CLOEXEC: c_int = 0x0008_0000;

const ENOENT: c_int = 2;
const EINTR: c_int = 4;
const EAGAIN: c_int = 11;
const ELOOP: c_int = 40;
const ECONNREFUSED: c_int = 111;
const EALREADY: c_int = 114;
const EINPROGRESS: c_int = 115;

#[repr(C)]
struct SockAddrUn {
    sun_family: u16,
    sun_path: [u8; 108],
}

unsafe extern "C" {
    fn getrandom(buf: *mut c_void, buflen: usize, flags: c_uint) -> isize;
    fn umask(mask: u32) -> u32;
    fn geteuid() -> u32;
    fn flock(fd: c_int, operation: c_int) -> c_int;
    fn socket(domain: c_int, ty: c_int, protocol: c_int) -> c_int;
    fn connect(sockfd: c_int, addr: *const c_void, addrlen: u32) -> c_int;
}

/// Fills `buf` with cryptographically secure random bytes directly from Linux `getrandom(2)`.
pub fn fill_os_random(buf: &mut [u8]) -> io::Result<()> {
    let mut filled = 0usize;
    while filled < buf.len() {
        let remaining = &mut buf[filled..];
        // SAFETY: `remaining` is a uniquely borrowed, valid writable slice.
        let rc = unsafe { getrandom(remaining.as_mut_ptr().cast(), remaining.len(), 0) };
        if rc > 0 {
            filled += rc as usize;
        } else if rc == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "getrandom(2) returned 0 bytes",
            ));
        } else {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
    }
    Ok(())
}

/// Volatile-zeroizes `buf` with a full compiler barrier to prevent dead-store elimination.
#[inline]
pub fn zeroize_bytes(buf: &mut [u8]) {
    for slot in buf {
        // SAFETY: `slot` is a valid, aligned, uniquely borrowed `&mut u8`.
        unsafe { write_volatile(slot, 0) };
    }
    compiler_fence(Ordering::SeqCst);
}

/// Fixed-size secret byte buffer that volatile-zeroizes its storage on `Drop`.
pub struct ZeroizingBytes<const N: usize>([u8; N]);

impl<const N: usize> ZeroizingBytes<N> {
    #[inline]
    #[must_use]
    pub const fn new(bytes: [u8; N]) -> Self {
        Self(bytes)
    }

    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        &self.0
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.0
    }
}

impl<const N: usize> Drop for ZeroizingBytes<N> {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.0);
    }
}

/// Returns the current process's effective UID (`geteuid(2)`).
#[inline]
#[must_use]
pub fn current_euid() -> u32 {
    // SAFETY: `geteuid(2)` is always safe and cannot fail.
    unsafe { geteuid() }
}

/// Computes the default private runtime directory from an explicit `$XDG_RUNTIME_DIR` value
/// and effective UID (`$XDG_RUNTIME_DIR/worldforkd`, or `<temp_dir>/worldforkd-<euid>` fallback).
#[must_use]
pub fn default_runtime_dir_from(xdg_runtime_dir: Option<&OsStr>, euid: u32) -> PathBuf {
    if let Some(xdg) = xdg_runtime_dir
        && !xdg.is_empty()
    {
        let base = PathBuf::from(xdg);
        if base.is_absolute() {
            return base.join("worldforkd");
        }
    }
    std::env::temp_dir().join(format!("worldforkd-{euid}"))
}

/// Default per-user private runtime directory (`$XDG_RUNTIME_DIR/worldforkd`, mode `0700`).
#[must_use]
pub fn default_runtime_dir() -> PathBuf {
    let xdg = std::env::var_os("XDG_RUNTIME_DIR");
    default_runtime_dir_from(xdg.as_deref(), current_euid())
}

/// Default control `AF_UNIX` socket path (`$XDG_RUNTIME_DIR/worldforkd/ctl.sock`).
#[must_use]
pub fn default_ctl_unix_path() -> PathBuf {
    default_runtime_dir().join("ctl.sock")
}

/// Ensures `dir` exists as a non-symlink directory owned by the current effective UID with
/// strict `0700` permissions.
pub fn ensure_private_dir_0700(dir: &Path) -> io::Result<()> {
    let euid = current_euid();
    match fs::symlink_metadata(dir) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "refusing to use symlink as private runtime directory",
                ));
            }
            if !meta.file_type().is_dir() {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    "runtime directory path exists and is not a directory",
                ));
            }
            if meta.uid() != euid {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "runtime directory is owned by another user",
                ));
            }
            if (meta.permissions().mode() & 0o777) != 0o700 {
                fs::set_permissions(dir, fs::Permissions::from_mode(0o700))?;
            }
            Ok(())
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            let mut builder = fs::DirBuilder::new();
            builder.recursive(true).mode(0o700);
            builder.create(dir)?;
            // Re-verify mode in case a restrictive process umask modified creation bits.
            let meta = fs::symlink_metadata(dir)?;
            if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "created runtime directory is invalid",
                ));
            }
            if (meta.permissions().mode() & 0o777) != 0o700 {
                fs::set_permissions(dir, fs::Permissions::from_mode(0o700))?;
            }
            Ok(())
        }
        Err(err) => Err(err),
    }
}

struct UmaskGuard {
    prev: u32,
}

impl UmaskGuard {
    fn enter(mask: u32) -> Self {
        // SAFETY: Caller holds `UMASK_LOCK`; `umask(2)` never fails.
        let prev = unsafe { umask(mask) };
        Self { prev }
    }
}

impl Drop for UmaskGuard {
    fn drop(&mut self) {
        // SAFETY: Restores previous process umask before `UMASK_LOCK` is released.
        unsafe {
            let _ = umask(self.prev);
        }
    }
}

fn lock_path_for(path: &Path) -> PathBuf {
    let mut os = path.as_os_str().to_os_string();
    os.push(".lock");
    PathBuf::from(os)
}

fn acquire_socket_lock(path: &Path, euid: u32) -> io::Result<fs::File> {
    let lock_path = lock_path_for(path);
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .mode(0o600)
        .custom_flags(O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK)
        .open(&lock_path)
        .map_err(|err| {
            if err.raw_os_error() == Some(ELOOP) {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "refusing to use symlink as AF_UNIX socket lock file",
                )
            } else {
                err
            }
        })?;

    let meta = file.metadata()?;
    if !meta.file_type().is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "AF_UNIX socket lock path is not a regular file",
        ));
    }
    if meta.uid() != euid {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "AF_UNIX socket lock file is owned by another user",
        ));
    }
    if (meta.permissions().mode() & 0o777) != 0o600 {
        let _ = file.set_permissions(fs::Permissions::from_mode(0o600));
    }

    loop {
        // SAFETY: `file` holds a valid open fd and `LOCK_EX | LOCK_NB` is a non-blocking flock op.
        let rc = unsafe { flock(file.as_raw_fd(), LOCK_EX | LOCK_NB) };
        if rc == 0 {
            return Ok(file);
        }
        let err = io::Error::last_os_error();
        match err.raw_os_error() {
            Some(EINTR) => continue,
            Some(EAGAIN) => {
                return Err(io::Error::new(
                    io::ErrorKind::AddrInUse,
                    "AF_UNIX socket lock is already held by a live listener",
                ));
            }
            _ => return Err(err),
        }
    }
}

/// Probes whether an existing `AF_UNIX` `SOCK_STREAM` socket at `path` has a live listener
/// via non-blocking `connect(2)`.
///
/// Returns `Ok(true)` if live (`connect` succeeded or returned `EAGAIN`/`EINPROGRESS`/
/// `EALREADY`), `Ok(false)` only if stale (`ECONNREFUSED` or `ENOENT`), and `Err` otherwise.
fn probe_unix_socket_live(path: &Path) -> io::Result<bool> {
    let bytes = path.as_os_str().as_encoded_bytes();
    if bytes.is_empty() || bytes.len() >= 108 || bytes.contains(&0) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "AF_UNIX socket path must be 1..=107 bytes without NUL",
        ));
    }
    // SAFETY: `SockAddrUn` is a POD `#[repr(C)]` struct; zero-init is valid.
    let mut addr: SockAddrUn = unsafe { zeroed() };
    addr.sun_family = AF_UNIX as u16;
    addr.sun_path[..bytes.len()].copy_from_slice(bytes);
    let addrlen = (offset_of!(SockAddrUn, sun_path) + bytes.len() + 1) as u32;

    // SAFETY: Valid `socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0)` call.
    let raw = unsafe { socket(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0) };
    if raw < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `raw` is a newly created open fd owned exclusively by `probe_fd`.
    let probe_fd = unsafe { OwnedFd::from_raw_fd(raw) };

    for _ in 0..4 {
        // SAFETY: `probe_fd` is open and `addr`/`addrlen` describe a valid `sockaddr_un`.
        let rc = unsafe { connect(probe_fd.as_raw_fd(), (&raw const addr).cast(), addrlen) };
        if rc == 0 {
            return Ok(true);
        }
        let err = io::Error::last_os_error();
        match err.raw_os_error() {
            Some(EINTR) => continue,
            Some(ECONNREFUSED | ENOENT) => return Ok(false),
            Some(EAGAIN | EINPROGRESS | EALREADY) => return Ok(true),
            _ => return Err(err),
        }
    }
    Ok(true)
}

/// Ownership and exclusive `flock` guard for a bound `AF_UNIX` listener.
///
/// On `Drop`, unlinks `path` ONLY if `lstat(path)` still confirms a non-symlink socket with
/// the exact owned `(st_dev, st_ino)`, then releases `<path>.lock`.
#[derive(Debug)]
pub struct UnixSocketGuard {
    path: PathBuf,
    dev: u64,
    ino: u64,
    _lock_file: fs::File,
}

impl Drop for UnixSocketGuard {
    fn drop(&mut self) {
        remove_unix_socket_if_owned(&self.path, self.dev, self.ino);
    }
}

/// Bound `0600` non-blocking `AF_UNIX` listener paired with its inode-verified ownership &
/// `flock` guard.
///
/// Field declaration order guarantees `listener` closes BEFORE `_guard` unlinks the owned
/// socket inode and releases `<path>.lock`.
#[derive(Debug)]
pub struct BoundUnixListener {
    pub listener: UnixListener,
    _guard: UnixSocketGuard,
}

/// Safely binds an `AF_UNIX` `SOCK_STREAM` listener at `path` with atomic `0600` creation,
/// exclusive `O_NOFOLLOW | O_CLOEXEC` `flock` on `<path>.lock`, non-blocking `connect()`
/// liveness probing (unlinking only stale `ECONNREFUSED` sockets), and inode-verified Drop cleanup.
pub fn bind_unix_listener_0600(path: &Path) -> io::Result<BoundUnixListener> {
    let euid = current_euid();

    // Fast pre-check before touching parent directories or `<path>.lock`:
    // never follow symlinks and never overwrite non-socket files or foreign-owned sockets.
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "refusing to bind AF_UNIX socket over symlink",
                ));
            }
            if !meta.file_type().is_socket() {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    "refusing to overwrite non-socket file at socket path",
                ));
            }
            if meta.uid() != euid {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "refusing to unlink AF_UNIX socket owned by another user",
                ));
            }
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        Err(err) => return Err(err),
    }

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        if parent == default_runtime_dir() {
            ensure_private_dir_0700(parent)?;
        } else {
            match fs::symlink_metadata(parent) {
                Ok(_) => {}
                Err(err) if err.kind() == io::ErrorKind::NotFound => {
                    let mut builder = fs::DirBuilder::new();
                    builder.recursive(true).mode(0o700);
                    builder.create(parent)?;
                }
                Err(err) => return Err(err),
            }
        }
    }

    // Hold exclusive non-blocking flock on `<path>.lock` across liveness probe, stale unlink,
    // bind, and the entire lifetime of the listener.
    let lock_file = acquire_socket_lock(path, euid)?;

    // Re-verify `path` under the held lock and unlink ONLY a stale `ECONNREFUSED` socket.
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "refusing to bind AF_UNIX socket over symlink",
                ));
            }
            if !meta.file_type().is_socket() {
                return Err(io::Error::new(
                    io::ErrorKind::AlreadyExists,
                    "refusing to overwrite non-socket file at socket path",
                ));
            }
            if meta.uid() != euid {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "refusing to unlink AF_UNIX socket owned by another user",
                ));
            }
            if probe_unix_socket_live(path)? {
                return Err(io::Error::new(
                    io::ErrorKind::AddrInUse,
                    "AF_UNIX socket already has a live listener",
                ));
            }
            match fs::remove_file(path) {
                Ok(()) => {}
                Err(err) if err.kind() == io::ErrorKind::NotFound => {}
                Err(err) => return Err(err),
            }
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        Err(err) => return Err(err),
    }

    let listener = {
        let _lock = UMASK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _umask = UmaskGuard::enter(0o177);
        let bound = UnixListener::bind(path);
        drop(_umask);
        drop(_lock);
        bound?
    };

    let meta = fs::symlink_metadata(path)?;
    if meta.file_type().is_symlink() || !meta.file_type().is_socket() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "bound AF_UNIX path is not a socket",
        ));
    }

    let bound = BoundUnixListener {
        listener,
        _guard: UnixSocketGuard {
            path: path.to_path_buf(),
            dev: meta.dev(),
            ino: meta.ino(),
            _lock_file: lock_file,
        },
    };

    if (meta.permissions().mode() & 0o777) != 0o600 {
        fs::set_permissions(path, fs::Permissions::from_mode(0o600))?;
    }

    bound.listener.set_nonblocking(true)?;
    Ok(bound)
}

/// Removes `path` on server drop ONLY if `lstat` confirms it is still a non-symlink
/// `AF_UNIX` socket matching the exact owned `(st_dev, st_ino)`.
pub fn remove_unix_socket_if_owned(path: &Path, expected_dev: u64, expected_ino: u64) {
    if let Ok(meta) = fs::symlink_metadata(path)
        && !meta.file_type().is_symlink()
        && meta.file_type().is_socket()
        && meta.dev() == expected_dev
        && meta.ino() == expected_ino
    {
        let _ = fs::remove_file(path);
    }
}

/// Errors returned by [`bind_tcp_listener`].
#[derive(Debug)]
pub enum TcpBindError {
    InvalidConfig(&'static str),
    Io(io::Error),
}

/// Binds a non-blocking TCP listener, enforcing `ip.is_loopback()` both before and after
/// `bind(2)` unless `allow_non_loopback` is explicitly set to `true`.
pub fn bind_tcp_listener(
    addr: &str,
    allow_non_loopback: bool,
) -> Result<(TcpListener, SocketAddr), TcpBindError> {
    let resolved: Vec<SocketAddr> = addr
        .to_socket_addrs()
        .map_err(TcpBindError::Io)?
        .collect();
    if resolved.is_empty() {
        return Err(TcpBindError::InvalidConfig(
            "TCP bind address resolved to no socket addresses",
        ));
    }
    if !allow_non_loopback && resolved.iter().any(|sa| !sa.ip().is_loopback()) {
        return Err(TcpBindError::InvalidConfig(
            "non-loopback TCP bind rejected (use --allow-non-loopback to override)",
        ));
    }

    let listener = TcpListener::bind(&resolved[..]).map_err(TcpBindError::Io)?;
    let local_addr = listener.local_addr().map_err(TcpBindError::Io)?;
    if !allow_non_loopback && !local_addr.ip().is_loopback() {
        return Err(TcpBindError::InvalidConfig(
            "bound TCP address is not loopback",
        ));
    }
    listener.set_nonblocking(true).map_err(TcpBindError::Io)?;
    Ok((listener, local_addr))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;
    use std::sync::atomic::AtomicU64;

    static SYS_TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir_path(tag: &str) -> PathBuf {
        let seq = SYS_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("wfd-sys-{tag}-{}-{seq}", std::process::id()))
    }

    #[test]
    fn os_random_fills_distinct_buffers_and_zeroize_clears_memory() {
        let mut a = [0u8; 32];
        let mut b = [0u8; 32];
        fill_os_random(&mut a).expect("getrandom a");
        fill_os_random(&mut b).expect("getrandom b");
        assert_ne!(a, [0u8; 32], "CSPRNG output must not be all zeros");
        assert_ne!(a, b, "consecutive 256-bit CSPRNG outputs must differ");

        zeroize_bytes(&mut a);
        assert_eq!(a, [0u8; 32], "zeroize_bytes must clear all secret bytes");

        let mut guarded = ZeroizingBytes::new([0xA5u8; 32]);
        assert_eq!(guarded.as_slice()[0], 0xA5);
        fill_os_random(guarded.as_mut_slice()).expect("fill guarded");
        drop(guarded);
    }

    #[test]
    fn default_runtime_dir_prefers_xdg_and_falls_back_to_uid_dir() {
        let xdg = default_runtime_dir_from(Some(OsStr::new("/run/user/1000")), 1000);
        assert_eq!(xdg, PathBuf::from("/run/user/1000/worldforkd"));

        let empty = default_runtime_dir_from(Some(OsStr::new("")), 1000);
        assert_eq!(empty.file_name(), Some(OsStr::new("worldforkd-1000")));

        let relative = default_runtime_dir_from(Some(OsStr::new("relative/path")), 1000);
        assert_eq!(relative.file_name(), Some(OsStr::new("worldforkd-1000")));

        let none = default_runtime_dir_from(None, 4242);
        assert_eq!(none.file_name(), Some(OsStr::new("worldforkd-4242")));
    }

    #[test]
    fn unix_bind_rejects_symlinks_and_regular_files_and_sets_0600_mode() {
        let dir = temp_dir_path("unix");
        fs::create_dir_all(&dir).expect("mkdir");
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o755)).expect("chmod 755");
        ensure_private_dir_0700(&dir).expect("tighten to 0700");
        assert_eq!(
            fs::symlink_metadata(&dir).expect("stat").permissions().mode() & 0o777,
            0o700
        );

        // Symlink at runtime directory path must be rejected.
        let dir_link = temp_dir_path("dirlink");
        symlink(&dir, &dir_link).expect("symlink dir");
        let dir_err = ensure_private_dir_0700(&dir_link).expect_err("symlink dir rejected");
        assert_eq!(dir_err.kind(), io::ErrorKind::InvalidInput);
        let _ = fs::remove_file(&dir_link);

        // Symlink at socket path must be rejected without deleting target or symlink.
        let canary = dir.join("canary.txt");
        fs::write(&canary, b"keep-me").expect("write canary");
        let sock_link = dir.join("link.sock");
        symlink(&canary, &sock_link).expect("symlink sock");
        let link_err = bind_unix_listener_0600(&sock_link).expect_err("symlink sock rejected");
        assert_eq!(link_err.kind(), io::ErrorKind::InvalidInput);
        assert_eq!(fs::read(&canary).expect("canary intact"), b"keep-me");
        assert!(fs::symlink_metadata(&sock_link).is_ok());

        // Regular file at socket path must be rejected without deleting it.
        let reg_err = bind_unix_listener_0600(&canary).expect_err("regular file rejected");
        assert_eq!(reg_err.kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(fs::read(&canary).expect("regular file intact"), b"keep-me");

        // Fresh socket path binds atomically with 0600 and cleans up safely on drop.
        let sock = dir.join("ctl.sock");
        let bound = bind_unix_listener_0600(&sock).expect("bind 0600");
        let meta = fs::symlink_metadata(&sock).expect("lstat sock");
        assert!(meta.file_type().is_socket());
        assert_eq!(meta.permissions().mode() & 0o777, 0o600);
        drop(bound);
        assert!(!sock.exists());

        // remove_unix_socket_if_owned must never delete regular files.
        let canary_meta = fs::symlink_metadata(&canary).expect("canary stat");
        remove_unix_socket_if_owned(&canary, canary_meta.dev(), canary_meta.ino());
        assert!(canary.exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn unix_bind_enforces_flock_live_connect_probe_stale_recovery_and_inode_verified_drop() {
        let dir = temp_dir_path("unix-lock");
        fs::create_dir_all(&dir).expect("mkdir");

        // 1. Live `BoundUnixListener` rejects concurrent bind with `AddrInUse` via exclusive flock
        //    and leaves the original socket intact.
        let sock1 = dir.join("live.sock");
        let bound1 = bind_unix_listener_0600(&sock1).expect("bind live1");
        let dup_err = bind_unix_listener_0600(&sock1)
            .err()
            .expect("second bind must fail");
        assert_eq!(dup_err.kind(), io::ErrorKind::AddrInUse);
        assert!(sock1.exists());
        drop(bound1);
        assert!(!sock1.exists());

        // 2. Live external `UnixListener` (without `.lock`) is detected via non-blocking `connect()`
        //    liveness probe and rejected with `AddrInUse` without unlinking it.
        let sock2 = dir.join("external.sock");
        let ext_live = UnixListener::bind(&sock2).expect("external live bind");
        let live_err = bind_unix_listener_0600(&sock2)
            .err()
            .expect("live external listener must be rejected");
        assert_eq!(live_err.kind(), io::ErrorKind::AddrInUse);
        assert!(sock2.exists());

        // Dropping the external listener without unlinking leaves a stale `ECONNREFUSED` socket;
        // `bind_unix_listener_0600` probes `ECONNREFUSED`, unlinks it, and binds cleanly.
        drop(ext_live);
        assert!(sock2.exists());
        let recovered = bind_unix_listener_0600(&sock2).expect("recover stale socket");
        assert!(sock2.exists());
        drop(recovered);
        assert!(!sock2.exists());

        // 3. Inode-verified Drop guard: if another listener replaces `path` with a different
        //    inode, dropping the original guard MUST NOT unlink the replacement socket.
        let sock3 = dir.join("replaced.sock");
        let orig = bind_unix_listener_0600(&sock3).expect("bind orig");
        let orig_meta = fs::symlink_metadata(&sock3).expect("orig stat");
        fs::remove_file(&sock3).expect("simulate external unlink");
        let replacement = UnixListener::bind(&sock3).expect("bind replacement");
        let rep_meta = fs::symlink_metadata(&sock3).expect("rep stat");
        assert_ne!(
            (orig_meta.dev(), orig_meta.ino()),
            (rep_meta.dev(), rep_meta.ino())
        );

        drop(orig);
        assert!(
            sock3.exists(),
            "dropping stale guard must NOT delete replacement socket with different inode"
        );
        let after_meta = fs::symlink_metadata(&sock3).expect("still present");
        assert_eq!(
            (after_meta.dev(), after_meta.ino()),
            (rep_meta.dev(), rep_meta.ino())
        );
        drop(replacement);

        // 4. Symlink planted at `<path>.lock` is rejected by `O_NOFOLLOW`.
        let sock4 = dir.join("symlink-lock.sock");
        let victim = dir.join("victim.txt");
        fs::write(&victim, b"preserve").expect("write victim");
        symlink(&victim, lock_path_for(&sock4)).expect("symlink lock");
        let lock_err = bind_unix_listener_0600(&sock4)
            .err()
            .expect("symlink lock rejected");
        assert_eq!(lock_err.kind(), io::ErrorKind::InvalidInput);
        assert_eq!(fs::read(&victim).expect("victim intact"), b"preserve");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn tcp_bind_enforces_loopback_unless_overridden() {
        assert!(matches!(
            bind_tcp_listener("0.0.0.0:0", false),
            Err(TcpBindError::InvalidConfig(_))
        ));
        assert!(matches!(
            bind_tcp_listener("[::]:0", false),
            Err(TcpBindError::InvalidConfig(_))
        ));

        let (_l_lo, addr_lo) = bind_tcp_listener("127.0.0.1:0", false).expect("loopback ok");
        assert!(addr_lo.ip().is_loopback());

        let (_l_any, addr_any) =
            bind_tcp_listener("0.0.0.0:0", true).expect("explicit override ok");
        assert!(!addr_any.ip().is_loopback());
    }
}
