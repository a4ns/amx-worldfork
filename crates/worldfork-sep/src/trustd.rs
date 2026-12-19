//! Clean `AF_UNIX` `SOCK_SEQPACKET` client matching live `sep-trustd.service` framing.
//!
//! Speaks ONLY the authenticated `sep-trustd` wire protocol (`"SEP1"` v1, `<= 4 KiB`
//! `SOCK_SEQPACKET` frames) over `/run/sep-trustd/sock` (or `$SEP_TRUSTD_SOCK`):
//! - `OP_STATUS` (`0x01`): touchless SEP lockout, ABI version, and pinned P-256 public key query
//! - `OP_UNSEAL_CAP` (`0x02`): Touch-ID `SEP_KEY_UNSEAL` of sealed MAC/capability blobs (`<= 256 B -> <= 64 B`)
//! - `OP_SIGN_OUTCOME` (`0x03`): Touch-ID `SEP_KEY_SIGN` over canonical 32-byte digest `H` (`DOMAIN_F11_VMSNAP = 2`)
//! - `OP_CHECKOUT_SECRET` (`0x04`): vault slot checkout when KEK is unlocked
//! - `OP_CANCEL` (`0x05`): abort in-flight Touch-ID hardware wait (`SEP_KEY_CANCEL`)
//!
//! Hard security invariants:
//! - Never opens `/dev/sep-*` kernel device nodes directly (`sep-trustd.service` is sole custodian).
//! - Exclusively uses hardware Touch-ID `SEP_KEY_UNSEAL` / `SEP_KEY_SIGN` RPCs via `sep-trustd`.
//! - Volatile-zeroizes every unsealed secret buffer on `Drop` and redacts `Debug` output.

use core::ffi::c_void;
use core::fmt;
use core::mem::{offset_of, size_of, zeroed};
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::sep_mac::zeroize_slice;

/// Live `sep-trustd.service` runtime `AF_UNIX` `SOCK_SEQPACKET` socket path.
pub const DEFAULT_TRUSTD_SOCK: &str = "/run/sep-trustd/sock";

/// Default per-RPC client timeout for non-interactive operations (`OP_STATUS`, `OP_CANCEL`).
pub const DEFAULT_RPC_TIMEOUT: Duration = Duration::from_secs(5);

/// Canonical wire protocol magic (`"SEP1"` in big-endian hex = `0x5345_5031`).
pub const TRUSTD_PROTO_MAGIC: u32 = 0x5345_5031;

/// Wire protocol version spoken by live `sep-trustd.service`.
pub const TRUSTD_PROTO_VERSION: u16 = 1;

/// Hard maximum `SOCK_SEQPACKET` frame size (`4 KiB`).
pub const TRUSTD_MAX_FRAME_LEN: usize = 4096;

/// Expected `/dev/sep-key` kernel interface version.
pub const SEP_KEY_IFACE_VERSION: u32 = 4;

/// Uncompressed SEC1 P-256 public key byte length (`0x04 || X[32] || Y[32]`).
pub const SEP_KEY_PUB_LEN: usize = 65;

/// Canonical digest byte length signed by `SEP_KEY_SIGN` (`32 B`).
pub const SEP_KEY_DIGEST_LEN: usize = 32;

/// Maximum DER-encoded ECDSA P-256 signature length (`72 B`).
pub const SEP_KEY_SIG_MAX: usize = 72;

/// Maximum plaintext secret length returned by `SEP_KEY_UNSEAL` (`64 B`).
pub const SEP_KEY_SECRET_MAX: usize = 64;

/// Maximum ECIES sealed capability blob accepted by `SEP_KEY_UNSEAL` (`256 B`).
pub const SEP_KEY_SEALED_MAX: usize = 256;

/// Fixed UTF-8 prompt summary buffer length in [`SignOutcomeReq`].
pub const SUMMARY_MAX_LEN: usize = 256;

/// `sep-trustd` opcodes matching `sep-abi` / live `sep-trustd.service`.
pub const OP_STATUS: u16 = 0x01;
pub const OP_UNSEAL_CAP: u16 = 0x02;
pub const OP_SIGN_OUTCOME: u16 = 0x03;
pub const OP_CHECKOUT_SECRET: u16 = 0x04;
pub const OP_CANCEL: u16 = 0x05;

/// Canonical signing domain separators matching `sep-abi` / locked SEP attestation contract.
pub const DOMAIN_F9_COMMIT: u8 = 1;
pub const DOMAIN_F11_VMSNAP: u8 = 2;
pub const DOMAIN_F23_ARTIFACT: u8 = 3;
pub const DOMAIN_SSH_AGENT: u8 = 4;
pub const DOMAIN_F21_VEROGLASS: u8 = 5;

const AF_UNIX: i32 = 1;
const SOCK_SEQPACKET: i32 = 5;
const SOCK_CLOEXEC: i32 = 0x80000;
const SOL_SOCKET: i32 = 1;
const SO_RCVTIMEO: i32 = 20;
const SO_SNDTIMEO: i32 = 21;
const MSG_NOSIGNAL: i32 = 0x4000;

const EINTR: i32 = 4;
const EAGAIN: i32 = 11;
const ETIMEDOUT: i32 = 110;

const POLLIN: i16 = 0x0001;
const POLLERR: i16 = 0x0008;
const POLLHUP: i16 = 0x0010;
const POLLNVAL: i16 = 0x0020;

#[repr(C)]
struct SockAddrUn {
    sun_family: u16,
    sun_path: [u8; 108],
}

#[repr(C)]
struct TimeVal {
    tv_sec: i64,
    tv_usec: i64,
}

#[repr(C)]
struct PollFd {
    fd: i32,
    events: i16,
    revents: i16,
}

unsafe extern "C" {
    fn socket(domain: i32, ty: i32, protocol: i32) -> i32;
    fn socketpair(domain: i32, ty: i32, protocol: i32, sv: *mut i32) -> i32;
    fn bind(sockfd: i32, addr: *const c_void, addrlen: u32) -> i32;
    fn listen(sockfd: i32, backlog: i32) -> i32;
    fn accept4(sockfd: i32, addr: *mut c_void, addrlen: *mut u32, flags: i32) -> i32;
    fn connect(sockfd: i32, addr: *const c_void, addrlen: u32) -> i32;
    fn chmod(path: *const u8, mode: u32) -> i32;
    fn setsockopt(
        sockfd: i32,
        level: i32,
        optname: i32,
        optval: *const c_void,
        optlen: u32,
    ) -> i32;
    fn send(sockfd: i32, buf: *const c_void, len: usize, flags: i32) -> isize;
    fn recv(sockfd: i32, buf: *mut c_void, len: usize, flags: i32) -> isize;
    fn poll(fds: *mut PollFd, nfds: u64, timeout_ms: i32) -> i32;
}

// ============================================================================
// Exact wire structs (byte-identical to live `sep-trustd.service` / `sep-abi`)
// ============================================================================

/// Fixed 16-byte request header sent over `AF_UNIX` `SOCK_SEQPACKET`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TrustReqHeader {
    pub magic: u32,
    pub version: u16,
    pub op: u16,
    pub payload_len: u32,
    pub flags: u32,
}

/// Fixed 16-byte response header returned by `sep-trustd`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TrustRespHeader {
    pub magic: u32,
    pub version: u16,
    /// `0` = success; non-zero = positive Linux errno (e.g. `13=EACCES`, `16=EBUSY`, `125=ECANCELED`).
    pub status: u16,
    pub payload_len: u32,
    pub flags: u32,
}

/// 80-byte response payload for `OP_STATUS`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StatusPayload {
    pub abi_ver: u32,
    pub lockout_flags: u32,
    pub lockout_locked: u32,
    pub kek_unlocked: u8,
    pub bio_pub_key: [u8; SEP_KEY_PUB_LEN],
    pub _pad: [u8; 2],
}

impl Default for StatusPayload {
    fn default() -> Self {
        Self {
            abi_ver: 0,
            lockout_flags: 0,
            lockout_locked: 0,
            kek_unlocked: 0,
            bio_pub_key: [0u8; SEP_KEY_PUB_LEN],
            _pad: [0u8; 2],
        }
    }
}

/// 296-byte request payload for `OP_SIGN_OUTCOME` (`SEP_KEY_SIGN`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SignOutcomeReq {
    pub digest_h: [u8; SEP_KEY_DIGEST_LEN],
    pub summary_utf8: [u8; SUMMARY_MAX_LEN],
    pub domain_sep: u8,
    pub _pad: [u8; 3],
    pub timeout_ms: u32,
}

/// 76-byte response payload for `OP_SIGN_OUTCOME` (`SEP_KEY_SIGN`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SignOutcomeResp {
    pub sig_len: u32,
    pub signature: [u8; SEP_KEY_SIG_MAX],
}

mod sealed {
    pub trait Sealed {}
}

/// Sealed marker trait for verified zero-padding `#[repr(C)]` wire types with no interior
/// mutability whose entire `size_of::<Self>()` byte representation is initialized.
///
/// # Safety
/// Every byte in `0..size_of::<Self>()` must be initialized with zero implicit padding and
/// zero interior mutability (`UnsafeCell`), and all fields must be plain `Copy` value data.
pub unsafe trait WirePod: Copy + sealed::Sealed {}

impl sealed::Sealed for TrustReqHeader {}
impl sealed::Sealed for TrustRespHeader {}
impl sealed::Sealed for StatusPayload {}
impl sealed::Sealed for SignOutcomeReq {}
impl sealed::Sealed for SignOutcomeResp {}

// SAFETY: All five wire types are `#[repr(C)]`, `Copy`, composed strictly of integer and
// byte-array fields with no interior mutability, and proven below to have zero implicit
// padding (`size_of::<T>()` equals the exact sum of explicit field sizes).
unsafe impl WirePod for TrustReqHeader {}
unsafe impl WirePod for TrustRespHeader {}
unsafe impl WirePod for StatusPayload {}
unsafe impl WirePod for SignOutcomeReq {}
unsafe impl WirePod for SignOutcomeResp {}

const _: () = {
    assert!(size_of::<TrustReqHeader>() == 16);
    assert!(
        size_of::<TrustReqHeader>()
            == size_of::<u32>()
                + size_of::<u16>()
                + size_of::<u16>()
                + size_of::<u32>()
                + size_of::<u32>()
    );
    assert!(offset_of!(TrustReqHeader, magic) == 0);
    assert!(offset_of!(TrustReqHeader, version) == 4);
    assert!(offset_of!(TrustReqHeader, op) == 6);
    assert!(offset_of!(TrustReqHeader, payload_len) == 8);
    assert!(offset_of!(TrustReqHeader, flags) == 12);

    assert!(size_of::<TrustRespHeader>() == 16);
    assert!(
        size_of::<TrustRespHeader>()
            == size_of::<u32>()
                + size_of::<u16>()
                + size_of::<u16>()
                + size_of::<u32>()
                + size_of::<u32>()
    );
    assert!(offset_of!(TrustRespHeader, magic) == 0);
    assert!(offset_of!(TrustRespHeader, version) == 4);
    assert!(offset_of!(TrustRespHeader, status) == 6);
    assert!(offset_of!(TrustRespHeader, payload_len) == 8);
    assert!(offset_of!(TrustRespHeader, flags) == 12);

    assert!(size_of::<StatusPayload>() == 80);
    assert!(
        size_of::<StatusPayload>()
            == size_of::<u32>()
                + size_of::<u32>()
                + size_of::<u32>()
                + size_of::<u8>()
                + size_of::<[u8; SEP_KEY_PUB_LEN]>()
                + size_of::<[u8; 2]>()
    );
    assert!(offset_of!(StatusPayload, abi_ver) == 0);
    assert!(offset_of!(StatusPayload, lockout_flags) == 4);
    assert!(offset_of!(StatusPayload, lockout_locked) == 8);
    assert!(offset_of!(StatusPayload, kek_unlocked) == 12);
    assert!(offset_of!(StatusPayload, bio_pub_key) == 13);
    assert!(offset_of!(StatusPayload, _pad) == 78);

    assert!(size_of::<SignOutcomeReq>() == 296);
    assert!(
        size_of::<SignOutcomeReq>()
            == size_of::<[u8; SEP_KEY_DIGEST_LEN]>()
                + size_of::<[u8; SUMMARY_MAX_LEN]>()
                + size_of::<u8>()
                + size_of::<[u8; 3]>()
                + size_of::<u32>()
    );
    assert!(offset_of!(SignOutcomeReq, digest_h) == 0);
    assert!(offset_of!(SignOutcomeReq, summary_utf8) == 32);
    assert!(offset_of!(SignOutcomeReq, domain_sep) == 288);
    assert!(offset_of!(SignOutcomeReq, _pad) == 289);
    assert!(offset_of!(SignOutcomeReq, timeout_ms) == 292);

    assert!(size_of::<SignOutcomeResp>() == 76);
    assert!(
        size_of::<SignOutcomeResp>() == size_of::<u32>() + size_of::<[u8; SEP_KEY_SIG_MAX]>()
    );
    assert!(offset_of!(SignOutcomeResp, sig_len) == 0);
    assert!(offset_of!(SignOutcomeResp, signature) == 4);

    assert!(size_of::<TrustReqHeader>() + size_of::<SignOutcomeReq>() <= TRUSTD_MAX_FRAME_LEN);
    assert!(size_of::<TrustReqHeader>() + SEP_KEY_SEALED_MAX <= TRUSTD_MAX_FRAME_LEN);
};

// ============================================================================
// Errors & typed response wrappers
// ============================================================================

/// Errors returned by [`SepTrustdClient`] RPCs.
#[derive(Debug)]
pub enum TrustdError {
    Io(io::Error),
    Timeout,
    Protocol(&'static str),
    InvalidInput(&'static str),
    /// Non-zero status code returned by `sep-trustd` (positive Linux errno).
    DaemonStatus { code: u16 },
}

impl fmt::Display for TrustdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "sep-trustd I/O error: {err}"),
            Self::Timeout => write!(f, "sep-trustd RPC timed out"),
            Self::Protocol(msg) => write!(f, "sep-trustd protocol error: {msg}"),
            Self::InvalidInput(msg) => write!(f, "invalid sep-trustd client input: {msg}"),
            Self::DaemonStatus { code } => write!(
                f,
                "sep-trustd rejected request with errno {code} ({})",
                io::Error::from_raw_os_error(i32::from(*code))
            ),
        }
    }
}

impl std::error::Error for TrustdError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for TrustdError {
    fn from(err: io::Error) -> Self {
        match err.raw_os_error() {
            Some(EAGAIN | ETIMEDOUT) => Self::Timeout,
            _ => Self::Io(err),
        }
    }
}

/// DER-encoded ECDSA P-256 signature returned by `OP_SIGN_OUTCOME` (`SEP_KEY_SIGN`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct DerSignature {
    pub bytes: [u8; SEP_KEY_SIG_MAX],
    pub len: usize,
}

impl DerSignature {
    /// Returns the populated DER signature byte slice (`0..=72 B`, clamped to `SEP_KEY_SIG_MAX`).
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        let len = self.len.min(SEP_KEY_SIG_MAX);
        &self.bytes[..len]
    }

    /// Validates strict canonical ASN.1 `SEQUENCE { INTEGER r, INTEGER s }` DER encoding
    /// with `1 <= r, s < n` for NIST P-256.
    #[must_use]
    pub fn is_plausible_ecdsa_der(&self) -> bool {
        if self.len < 8 || self.len > SEP_KEY_SIG_MAX {
            return false;
        }
        crate::p256::parse_p256_der_signature(&self.bytes[..self.len]).is_ok()
    }
}

impl fmt::Debug for DerSignature {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DerSignature")
            .field("len", &self.len)
            .finish()
    }
}

/// Plaintext capability/MAC secret returned by `OP_UNSEAL_CAP` (`SEP_KEY_UNSEAL`, `1..=64 B`).
///
/// Redacted in `Debug` output and volatile-zeroized on `Drop`.
pub struct UnsealedSecret {
    buf: [u8; SEP_KEY_SECRET_MAX],
    len: usize,
}

impl UnsealedSecret {
    fn from_slice(data: &[u8]) -> Result<Self, TrustdError> {
        if !(1..=SEP_KEY_SECRET_MAX).contains(&data.len()) {
            return Err(TrustdError::Protocol(
                "unsealed secret length outside 1..=64 bytes",
            ));
        }
        let mut buf = [0u8; SEP_KEY_SECRET_MAX];
        buf[..data.len()].copy_from_slice(data);
        Ok(Self {
            buf,
            len: data.len(),
        })
    }

    /// Borrowed slice of the unsealed secret bytes.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        &self.buf[..self.len]
    }

    /// Secret length in bytes (`1..=64`).
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Always `false` for validated unsealed secrets.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl fmt::Debug for UnsealedSecret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "UnsealedSecret(<redacted>, len={})", self.len)
    }
}

impl Drop for UnsealedSecret {
    fn drop(&mut self) {
        zeroize_slice(&mut self.buf);
        self.len = 0;
    }
}

// ============================================================================
// Socket & wire helpers
// ============================================================================

/// Creates a connected `AF_UNIX` `SOCK_SEQPACKET | SOCK_CLOEXEC` socketpair.
pub fn socketpair_seqpacket() -> io::Result<(OwnedFd, OwnedFd)> {
    let mut fds = [-1i32; 2];
    // SAFETY: `fds` is a valid 2-element mutable buffer for `socketpair(2)`.
    let rc = unsafe { socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0, fds.as_mut_ptr()) };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `socketpair(2)` succeeded and returned two newly allocated open fds.
    Ok(unsafe { (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1])) })
}

/// Encodes UTF-8 `summary` into a fixed 256-byte NUL-padded buffer without splitting codepoints.
#[must_use]
pub fn encode_summary_utf8(summary: &str) -> [u8; SUMMARY_MAX_LEN] {
    let mut out = [0u8; SUMMARY_MAX_LEN];
    let mut end = summary.len().min(out.len());
    while end > 0 && !summary.is_char_boundary(end) {
        end -= 1;
    }
    out[..end].copy_from_slice(&summary.as_bytes()[..end]);
    out
}

fn set_socket_timeouts(fd: RawFd, timeout: Duration) -> Result<(), TrustdError> {
    if timeout.is_zero() {
        return Err(TrustdError::InvalidInput("timeout must be non-zero"));
    }
    let tv_sec = timeout.as_secs().min(i64::MAX as u64) as i64;
    let mut tv_usec = i64::from(timeout.subsec_micros());
    if tv_sec == 0 && tv_usec == 0 {
        tv_usec = 1;
    }
    let tv = TimeVal { tv_sec, tv_usec };
    let tv_len = size_of::<TimeVal>() as u32;

    for opt in [SO_SNDTIMEO, SO_RCVTIMEO] {
        // SAFETY: `fd` is an open socket fd and `tv` matches `struct timeval`.
        let rc = unsafe { setsockopt(fd, SOL_SOCKET, opt, (&raw const tv).cast(), tv_len) };
        if rc != 0 {
            return Err(TrustdError::Io(io::Error::last_os_error()));
        }
    }
    Ok(())
}

fn build_unix_addr(sock_path: &Path) -> Result<(SockAddrUn, u32), TrustdError> {
    let bytes = sock_path.as_os_str().as_encoded_bytes();
    if bytes.is_empty() || bytes.len() >= 108 || bytes.contains(&0) {
        return Err(TrustdError::InvalidInput(
            "AF_UNIX socket path must be 1..=107 bytes without NUL",
        ));
    }
    // SAFETY: `SockAddrUn` is a POD `#[repr(C)]` struct; zero-init is valid.
    let mut addr: SockAddrUn = unsafe { zeroed() };
    addr.sun_family = AF_UNIX as u16;
    addr.sun_path[..bytes.len()].copy_from_slice(bytes);
    let addrlen = (2 + bytes.len() + 1) as u32;
    Ok((addr, addrlen))
}

#[inline]
fn struct_as_bytes<T: WirePod>(val: &T) -> &[u8] {
    // SAFETY: `T: WirePod` is sealed strictly to verified zero-padding, no-interior-mutability
    // `#[repr(C)]` wire types whose full `size_of::<T>()` byte representation is initialized.
    unsafe { core::slice::from_raw_parts(core::ptr::from_ref(val).cast::<u8>(), size_of::<T>()) }
}

/// Stack-allocated `4 KiB` SEQPACKET frame scratch buffer volatile-zeroized on every exit path.
struct ZeroizeFrameBuf {
    buf: [u8; TRUSTD_MAX_FRAME_LEN],
}

impl ZeroizeFrameBuf {
    #[inline]
    fn new() -> Self {
        Self {
            buf: [0u8; TRUSTD_MAX_FRAME_LEN],
        }
    }
}

impl Drop for ZeroizeFrameBuf {
    fn drop(&mut self) {
        zeroize_slice(&mut self.buf);
    }
}

fn open_unix_seqpacket(sock_path: &Path, timeout: Duration) -> Result<OwnedFd, TrustdError> {
    if timeout.is_zero() {
        return Err(TrustdError::InvalidInput("timeout must be non-zero"));
    }
    let (addr, addrlen) = build_unix_addr(sock_path)?;

    // SAFETY: Valid `socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0)` call.
    let raw = unsafe { socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0) };
    if raw < 0 {
        return Err(TrustdError::Io(io::Error::last_os_error()));
    }
    // SAFETY: `raw` is a newly created valid socket fd.
    let owned = unsafe { OwnedFd::from_raw_fd(raw) };
    set_socket_timeouts(owned.as_raw_fd(), timeout)?;

    // SAFETY: `addr` and `addrlen` describe a valid NUL-terminated `sockaddr_un`.
    let rc = unsafe { connect(owned.as_raw_fd(), (&raw const addr).cast(), addrlen) };
    if rc != 0 {
        return Err(TrustdError::Io(io::Error::last_os_error()));
    }
    Ok(owned)
}

// ============================================================================
// `SepTrustdClient`
// ============================================================================

struct TrustdConn {
    fd: Option<OwnedFd>,
    tainted: bool,
    sock_path: Option<PathBuf>,
}

/// Synchronous `AF_UNIX` `SOCK_SEQPACKET` client for `sep-trustd.service`.
///
/// Serializes all RPC exchanges through an internal [`Mutex`] across `send` + `poll` + `recv`,
/// volatile-zeroizes frame buffers on every exit path, and closes/taints the underlying socket
/// if a timeout or I/O error occurs after sending a request so stale replies can never poison
/// subsequent RPCs.
pub struct SepTrustdClient {
    conn: Mutex<TrustdConn>,
    default_timeout: Duration,
}

impl SepTrustdClient {
    /// Connects to `$SEP_TRUSTD_SOCK` if set, otherwise `/run/sep-trustd/sock`.
    pub fn connect_default() -> Result<Self, TrustdError> {
        let path = std::env::var_os("SEP_TRUSTD_SOCK")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(DEFAULT_TRUSTD_SOCK));
        Self::connect(&path, DEFAULT_RPC_TIMEOUT)
    }

    /// Connects an `AF_UNIX` `SOCK_SEQPACKET | SOCK_CLOEXEC` socket to `sock_path`.
    pub fn connect(sock_path: &Path, timeout: Duration) -> Result<Self, TrustdError> {
        let owned = open_unix_seqpacket(sock_path, timeout)?;
        Ok(Self {
            conn: Mutex::new(TrustdConn {
                fd: Some(owned),
                tainted: false,
                sock_path: Some(sock_path.to_path_buf()),
            }),
            default_timeout: timeout,
        })
    }

    /// Wraps an already-connected `AF_UNIX` `SOCK_SEQPACKET` fd (e.g. from [`socketpair_seqpacket`]).
    pub fn from_fd(fd: OwnedFd, timeout: Duration) -> Result<Self, TrustdError> {
        set_socket_timeouts(fd.as_raw_fd(), timeout)?;
        Ok(Self {
            conn: Mutex::new(TrustdConn {
                fd: Some(fd),
                tainted: false,
                sock_path: None,
            }),
            default_timeout: timeout,
        })
    }

    /// Returns the client's default per-RPC timeout.
    #[inline]
    #[must_use]
    pub const fn default_timeout(&self) -> Duration {
        self.default_timeout
    }

    /// Queries SEP ABI version, Touch-ID lockout flags, KEK unlock bit, and pinned P-256 public key.
    pub fn status(&self) -> Result<StatusPayload, TrustdError> {
        self.raw_rpc_with(OP_STATUS, 0, &[], self.default_timeout, |payload| {
            if payload.len() != size_of::<StatusPayload>() {
                return Err(TrustdError::Protocol("OP_STATUS payload size mismatch"));
            }
            // SAFETY: Length verified exact match for `StatusPayload: WirePod`.
            Ok(unsafe { core::ptr::read_unaligned(payload.as_ptr().cast::<StatusPayload>()) })
        })
    }

    /// Requests blocking Touch-ID `SEP_KEY_UNSEAL` (`OP_UNSEAL_CAP`) for a sealed blob (`1..=256 B`).
    pub fn unseal_cap(
        &self,
        sealed_blob: &[u8],
        timeout_ms: u32,
    ) -> Result<UnsealedSecret, TrustdError> {
        if !(1..=SEP_KEY_SEALED_MAX).contains(&sealed_blob.len()) {
            return Err(TrustdError::InvalidInput(
                "sealed_blob length must be in 1..=256 bytes",
            ));
        }
        let clamped_ms = timeout_ms.clamp(1_000, 30_000);
        let rpc_timeout =
            Duration::from_millis(u64::from(clamped_ms) + 2_000).max(self.default_timeout);
        self.raw_rpc_with(
            OP_UNSEAL_CAP,
            0,
            sealed_blob,
            rpc_timeout,
            UnsealedSecret::from_slice,
        )
    }

    /// Requests blocking Touch-ID `SEP_KEY_SIGN` (`OP_SIGN_OUTCOME`) over a 32-byte digest `H`.
    pub fn sign_outcome(
        &self,
        digest_h: [u8; SEP_KEY_DIGEST_LEN],
        summary: &str,
        domain_sep: u8,
        timeout_ms: u32,
    ) -> Result<DerSignature, TrustdError> {
        let clamped_ms = timeout_ms.clamp(1_000, 30_000);
        let req = SignOutcomeReq {
            digest_h,
            summary_utf8: encode_summary_utf8(summary),
            domain_sep,
            _pad: [0u8; 3],
            timeout_ms: clamped_ms,
        };
        let rpc_timeout =
            Duration::from_millis(u64::from(clamped_ms) + 2_000).max(self.default_timeout);
        self.raw_rpc_with(
            OP_SIGN_OUTCOME,
            0,
            struct_as_bytes(&req),
            rpc_timeout,
            |payload| {
                if payload.len() != size_of::<SignOutcomeResp>() {
                    return Err(TrustdError::Protocol(
                        "OP_SIGN_OUTCOME payload size mismatch",
                    ));
                }
                // SAFETY: Length verified exact match for `SignOutcomeResp: WirePod`.
                let resp = unsafe {
                    core::ptr::read_unaligned(payload.as_ptr().cast::<SignOutcomeResp>())
                };
                let sig_len = resp.sig_len as usize;
                if !(1..=SEP_KEY_SIG_MAX).contains(&sig_len) {
                    return Err(TrustdError::Protocol("invalid DER signature length"));
                }
                let sig = DerSignature {
                    bytes: resp.signature,
                    len: sig_len,
                };
                if !sig.is_plausible_ecdsa_der() {
                    return Err(TrustdError::Protocol(
                        "malformed ASN.1 DER ECDSA signature",
                    ));
                }
                Ok(sig)
            },
        )
    }

    /// Convenience helper signing an F11 VM snapshot commitment digest under [`DOMAIN_F11_VMSNAP`].
    pub fn sign_snapshot_commit(
        &self,
        digest_h: [u8; SEP_KEY_DIGEST_LEN],
        summary: &str,
        timeout_ms: u32,
    ) -> Result<DerSignature, TrustdError> {
        self.sign_outcome(digest_h, summary, DOMAIN_F11_VMSNAP, timeout_ms)
    }

    /// Checks out a named secret slot from `sep-trustd`'s unlocked vault (`OP_CHECKOUT_SECRET`).
    pub fn checkout_secret(&self, slot: &str) -> Result<UnsealedSecret, TrustdError> {
        if slot.is_empty() || slot.len() > 256 {
            return Err(TrustdError::InvalidInput("secret slot name length out of range"));
        }
        self.raw_rpc_with(
            OP_CHECKOUT_SECRET,
            0,
            slot.as_bytes(),
            self.default_timeout,
            UnsealedSecret::from_slice,
        )
    }

    /// Sends `OP_CANCEL` (`SEP_KEY_CANCEL`) to abort any in-flight Touch-ID wait.
    pub fn cancel(&self) -> Result<(), TrustdError> {
        self.raw_rpc_with(OP_CANCEL, 0, &[], self.default_timeout, |_| Ok(()))
    }

    /// Executes one framed `TrustReqHeader` -> `TrustRespHeader` exchange over `SOCK_SEQPACKET`.
    pub fn raw_rpc(
        &self,
        op: u16,
        flags: u32,
        payload: &[u8],
        timeout: Duration,
    ) -> Result<Vec<u8>, TrustdError> {
        self.raw_rpc_with(op, flags, payload, timeout, |resp| Ok(resp.to_vec()))
    }

    fn raw_rpc_with<T>(
        &self,
        op: u16,
        flags: u32,
        payload: &[u8],
        timeout: Duration,
        parse: impl FnOnce(&[u8]) -> Result<T, TrustdError>,
    ) -> Result<T, TrustdError> {
        if timeout.is_zero() {
            return Err(TrustdError::InvalidInput("timeout must be non-zero"));
        }
        let total_len = size_of::<TrustReqHeader>() + payload.len();
        if total_len > TRUSTD_MAX_FRAME_LEN {
            return Err(TrustdError::InvalidInput(
                "request exceeds 4 KiB SOCK_SEQPACKET frame cap",
            ));
        }

        let hdr = TrustReqHeader {
            magic: TRUSTD_PROTO_MAGIC,
            version: TRUSTD_PROTO_VERSION,
            op,
            payload_len: payload.len() as u32,
            flags,
        };

        let mut conn = self.conn.lock().unwrap_or_else(|e| e.into_inner());
        if conn.tainted || conn.fd.is_none() {
            if let Some(ref path) = conn.sock_path {
                let fresh = open_unix_seqpacket(path, self.default_timeout)?;
                conn.fd = Some(fresh);
                conn.tainted = false;
            } else {
                return Err(TrustdError::Protocol(
                    "connection tainted after incomplete RPC; reconnect required",
                ));
            }
        }

        let fd = conn
            .fd
            .as_ref()
            .ok_or(TrustdError::Protocol("missing trustd socket fd"))?
            .as_raw_fd();
        let deadline = Instant::now() + timeout;

        {
            let mut tx = ZeroizeFrameBuf::new();
            tx.buf[..size_of::<TrustReqHeader>()].copy_from_slice(struct_as_bytes(&hdr));
            tx.buf[size_of::<TrustReqHeader>()..total_len].copy_from_slice(payload);

            loop {
                // SAFETY: `fd` is owned under lock and `tx.buf[..total_len]` is valid contiguous memory.
                let sent = unsafe { send(fd, tx.buf.as_ptr().cast(), total_len, MSG_NOSIGNAL) };
                if sent >= 0 {
                    if sent as usize != total_len {
                        conn.fd = None;
                        conn.tainted = true;
                        return Err(TrustdError::Protocol("short SEQPACKET send"));
                    }
                    break;
                }
                let err = io::Error::last_os_error();
                if err.raw_os_error() == Some(EINTR) && Instant::now() < deadline {
                    continue;
                }
                conn.fd = None;
                conn.tainted = true;
                return Err(TrustdError::from(err));
            }
        }

        // Request is now in flight on `fd`. Any timeout or error before consuming the atomic
        // SEQPACKET response record closes & taints `conn` so stale replies can never desync
        // or cross-deliver onto a subsequent RPC.
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                conn.fd = None;
                conn.tainted = true;
                return Err(TrustdError::Timeout);
            }
            let wait_ms = remaining.as_millis().clamp(1, i32::MAX as u128) as i32;
            let mut pfd = PollFd {
                fd,
                events: POLLIN,
                revents: 0,
            };
            // SAFETY: Single valid `PollFd` pointer with `nfds = 1`.
            let prc = unsafe { poll(&raw mut pfd, 1, wait_ms) };
            if prc == 0 {
                conn.fd = None;
                conn.tainted = true;
                return Err(TrustdError::Timeout);
            }
            if prc < 0 {
                let err = io::Error::last_os_error();
                if err.raw_os_error() == Some(EINTR) {
                    continue;
                }
                conn.fd = None;
                conn.tainted = true;
                return Err(TrustdError::Io(err));
            }
            if (pfd.revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL)) != 0 {
                break;
            }
        }

        let mut rx = ZeroizeFrameBuf::new();
        let n = loop {
            // SAFETY: `fd` is owned under lock and `rx.buf` is writable for `rx.buf.len()` bytes.
            let r = unsafe { recv(fd, rx.buf.as_mut_ptr().cast(), rx.buf.len(), 0) };
            if r >= 0 {
                break r as usize;
            }
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(EINTR) && Instant::now() < deadline {
                continue;
            }
            conn.fd = None;
            conn.tainted = true;
            return Err(TrustdError::from(err));
        };

        if n == 0 {
            conn.fd = None;
            conn.tainted = true;
            return Err(TrustdError::Io(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "sep-trustd closed SEQPACKET connection",
            )));
        }
        if n < size_of::<TrustRespHeader>() {
            return Err(TrustdError::Protocol("short response frame"));
        }

        // SAFETY: `n >= size_of::<TrustRespHeader>()` verified above.
        let resp_hdr =
            unsafe { core::ptr::read_unaligned(rx.buf.as_ptr().cast::<TrustRespHeader>()) };
        if resp_hdr.magic != TRUSTD_PROTO_MAGIC {
            return Err(TrustdError::Protocol("bad response magic"));
        }
        if resp_hdr.version != TRUSTD_PROTO_VERSION {
            return Err(TrustdError::Protocol("unsupported response version"));
        }
        let expected = size_of::<TrustRespHeader>() + resp_hdr.payload_len as usize;
        if expected != n {
            return Err(TrustdError::Protocol("response payload_len mismatch"));
        }
        if resp_hdr.status != 0 {
            return Err(TrustdError::DaemonStatus {
                code: resp_hdr.status,
            });
        }

        parse(&rx.buf[size_of::<TrustRespHeader>()..n])
    }
}

// ============================================================================
// Loopback `AF_UNIX` `SOCK_SEQPACKET` server helpers (for deterministic tests)
// ============================================================================

/// Real `AF_UNIX` `SOCK_SEQPACKET` loopback listener matching `sep-trustd` framing,
/// automatically unlinking its socket path on drop.
pub struct LoopbackTrustdListener {
    fd: OwnedFd,
    path: PathBuf,
}

impl LoopbackTrustdListener {
    /// Binds a `0600` `AF_UNIX` `SOCK_SEQPACKET | SOCK_CLOEXEC` listener at `sock_path`.
    pub fn bind(sock_path: &Path) -> Result<Self, TrustdError> {
        if sock_path.exists() {
            let _ = std::fs::remove_file(sock_path);
        }
        let (addr, addrlen) = build_unix_addr(sock_path)?;

        // SAFETY: Valid `socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0)`.
        let raw = unsafe { socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0) };
        if raw < 0 {
            return Err(TrustdError::Io(io::Error::last_os_error()));
        }
        // SAFETY: `raw` is a newly created valid socket fd.
        let owned = unsafe { OwnedFd::from_raw_fd(raw) };

        // SAFETY: `addr` and `addrlen` match a valid `sockaddr_un`.
        if unsafe { bind(owned.as_raw_fd(), (&raw const addr).cast(), addrlen) } != 0 {
            return Err(TrustdError::Io(io::Error::last_os_error()));
        }
        let mut cpath = sock_path.as_os_str().as_encoded_bytes().to_vec();
        cpath.push(0);
        // SAFETY: `cpath` is a valid NUL-terminated path string.
        if unsafe { chmod(cpath.as_ptr(), 0o600) } != 0 {
            return Err(TrustdError::Io(io::Error::last_os_error()));
        }
        // SAFETY: `owned` is a bound `SOCK_SEQPACKET` socket.
        if unsafe { listen(owned.as_raw_fd(), 8) } != 0 {
            return Err(TrustdError::Io(io::Error::last_os_error()));
        }

        Ok(Self {
            fd: owned,
            path: sock_path.to_path_buf(),
        })
    }

    /// Returns the filesystem path of this loopback socket.
    #[inline]
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Accepts one incoming `SOCK_SEQPACKET | SOCK_CLOEXEC` client connection.
    pub fn accept(&self) -> io::Result<OwnedFd> {
        // SAFETY: `self.fd` is a listening `SOCK_SEQPACKET` socket.
        let fd = unsafe {
            accept4(
                self.fd.as_raw_fd(),
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                SOCK_CLOEXEC,
            )
        };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: `accept4` succeeded and returned a new owned fd.
        Ok(unsafe { OwnedFd::from_raw_fd(fd) })
    }
}

impl Drop for LoopbackTrustdListener {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Receives and validates one `sep-trustd` request frame on a loopback server fd.
pub fn recv_req_frame(fd: RawFd) -> io::Result<Option<(TrustReqHeader, Vec<u8>)>> {
    let mut buf = [0u8; TRUSTD_MAX_FRAME_LEN];
    // SAFETY: `fd` is open and `buf` has capacity `TRUSTD_MAX_FRAME_LEN`.
    let n = unsafe { recv(fd, buf.as_mut_ptr().cast(), buf.len(), 0) };
    if n == 0 {
        return Ok(None);
    }
    if n < 0 {
        return Err(io::Error::last_os_error());
    }
    let n = n as usize;
    if n < size_of::<TrustReqHeader>() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "short req frame"));
    }
    // SAFETY: `n >= size_of::<TrustReqHeader>()` verified above.
    let hdr = unsafe { core::ptr::read_unaligned(buf.as_ptr().cast::<TrustReqHeader>()) };
    if hdr.magic != TRUSTD_PROTO_MAGIC || hdr.version != TRUSTD_PROTO_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "bad req magic or version",
        ));
    }
    let expected = size_of::<TrustReqHeader>() + hdr.payload_len as usize;
    if expected != n {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "req payload_len mismatch",
        ));
    }
    Ok(Some((hdr, buf[size_of::<TrustReqHeader>()..n].to_vec())))
}

/// Sends one `sep-trustd` response frame over a loopback server fd.
pub fn send_resp_frame(fd: RawFd, status: u16, payload: &[u8]) -> io::Result<()> {
    let total = size_of::<TrustRespHeader>() + payload.len();
    if total > TRUSTD_MAX_FRAME_LEN {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "response exceeds 4 KiB frame cap",
        ));
    }
    let hdr = TrustRespHeader {
        magic: TRUSTD_PROTO_MAGIC,
        version: TRUSTD_PROTO_VERSION,
        status,
        payload_len: payload.len() as u32,
        flags: 0,
    };
    let mut frame = Vec::with_capacity(total);
    frame.extend_from_slice(struct_as_bytes(&hdr));
    frame.extend_from_slice(payload);

    // SAFETY: `fd` is open and `frame` is a valid contiguous buffer.
    let sent = unsafe { send(fd, frame.as_ptr().cast(), frame.len(), MSG_NOSIGNAL) };
    if sent < 0 || sent as usize != frame.len() {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Serializes a verified zero-padding `#[repr(C)]` [`WirePod`] struct to bytes.
///
/// Types with uninitialized padding or interior mutability are rejected at compile time:
///
/// ```compile_fail
/// let padded = (1u8, 2u64);
/// let _ = worldfork_sep::wire_struct_bytes(&padded);
/// ```
///
/// ```compile_fail
/// let cell = core::cell::Cell::new(0u8);
/// let _ = worldfork_sep::wire_struct_bytes(&cell);
/// ```
#[inline]
#[must_use]
pub fn wire_struct_bytes<T: WirePod>(val: &T) -> &[u8] {
    struct_as_bytes(val)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::thread;

    use super::*;

    static SOCK_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_sock_path(tag: &str) -> PathBuf {
        let n = SOCK_COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("wf-sep-{tag}-{}-{n}.sock", std::process::id()))
    }

    #[test]
    fn wire_abi_sizes_and_offsets_match_live_sep_trustd() {
        assert_eq!(size_of::<TrustReqHeader>(), 16);
        assert_eq!(size_of::<TrustRespHeader>(), 16);
        assert_eq!(size_of::<StatusPayload>(), 80);
        assert_eq!(size_of::<SignOutcomeReq>(), 296);
        assert_eq!(size_of::<SignOutcomeResp>(), 76);
        assert_eq!(TRUSTD_PROTO_MAGIC, 0x5345_5031);
        assert_eq!(DOMAIN_F11_VMSNAP, 2);
    }

    #[test]
    fn socketpair_loopback_roundtrip_all_trustd_ops() {
        let (client_fd, server_fd) = socketpair_seqpacket().expect("socketpair");
        let expected_pubkey = [0x04u8; SEP_KEY_PUB_LEN];
        let expected_digest = [0xCDu8; SEP_KEY_DIGEST_LEN];
        let expected_sig = [0x30u8, 0x06, 0x02, 0x01, 0x01, 0x02, 0x01, 0x02];
        let expected_sealed = b"ecies-sealed-f11-mac-key-v1";
        let expected_secret = b"0123456789abcdef0123456789abcdef";

        let server = thread::spawn(move || {
            let sfd = server_fd.as_raw_fd();

            // 1. OP_STATUS
            let (hdr, payload) = recv_req_frame(sfd).expect("recv").expect("status");
            assert_eq!(hdr.op, OP_STATUS);
            assert!(payload.is_empty());
            let st = StatusPayload {
                abi_ver: SEP_KEY_IFACE_VERSION,
                lockout_flags: 0,
                lockout_locked: 0,
                kek_unlocked: 1,
                bio_pub_key: expected_pubkey,
                _pad: [0u8; 2],
            };
            send_resp_frame(sfd, 0, wire_struct_bytes(&st)).expect("send status");

            // 2. OP_UNSEAL_CAP (SEP_KEY_UNSEAL)
            let (hdr, payload) = recv_req_frame(sfd).expect("recv").expect("unseal");
            assert_eq!(hdr.op, OP_UNSEAL_CAP);
            assert_eq!(payload, expected_sealed);
            send_resp_frame(sfd, 0, expected_secret).expect("send unseal");

            // 3. OP_SIGN_OUTCOME (SEP_KEY_SIGN with DOMAIN_F11_VMSNAP)
            let (hdr, payload) = recv_req_frame(sfd).expect("recv").expect("sign");
            assert_eq!(hdr.op, OP_SIGN_OUTCOME);
            assert_eq!(payload.len(), size_of::<SignOutcomeReq>());
            let req = unsafe { core::ptr::read_unaligned(payload.as_ptr().cast::<SignOutcomeReq>()) };
            assert_eq!(req.digest_h, expected_digest);
            assert_eq!(req.domain_sep, DOMAIN_F11_VMSNAP);
            assert_eq!(req.timeout_ms, 5_000);
            assert!(req.summary_utf8.starts_with(b"f11-snap#1"));
            let mut resp = SignOutcomeResp {
                sig_len: expected_sig.len() as u32,
                signature: [0u8; SEP_KEY_SIG_MAX],
            };
            resp.signature[..expected_sig.len()].copy_from_slice(&expected_sig);
            send_resp_frame(sfd, 0, wire_struct_bytes(&resp)).expect("send sign");

            // 4. OP_CHECKOUT_SECRET
            let (hdr, payload) = recv_req_frame(sfd).expect("recv").expect("checkout");
            assert_eq!(hdr.op, OP_CHECKOUT_SECRET);
            assert_eq!(payload, b"f11_snap_mac");
            send_resp_frame(sfd, 0, expected_secret).expect("send checkout");

            // 5. OP_CANCEL
            let (hdr, payload) = recv_req_frame(sfd).expect("recv").expect("cancel");
            assert_eq!(hdr.op, OP_CANCEL);
            assert!(payload.is_empty());
            send_resp_frame(sfd, 0, &[]).expect("send cancel");

            // 6. Daemon error status (ECANCELED = 125)
            let (hdr, _) = recv_req_frame(sfd).expect("recv").expect("err");
            assert_eq!(hdr.op, OP_SIGN_OUTCOME);
            send_resp_frame(sfd, 125, &[]).expect("send ecanceled");
        });

        let client = SepTrustdClient::from_fd(client_fd, Duration::from_secs(2)).expect("client");

        let st = client.status().expect("status");
        assert_eq!(st.abi_ver, SEP_KEY_IFACE_VERSION);
        assert_eq!(st.lockout_locked, 0);
        assert_eq!(st.bio_pub_key, expected_pubkey);

        let sec = client.unseal_cap(expected_sealed, 5_000).expect("unseal");
        assert_eq!(sec.as_slice(), expected_secret);
        assert_eq!(sec.len(), 32);
        assert!(!sec.is_empty());
        assert!(format!("{sec:?}").contains("<redacted>"));
        drop(sec);

        let sig = client
            .sign_snapshot_commit(expected_digest, "f11-snap#1 dirty=4p", 5_000)
            .expect("sign_snapshot_commit");
        assert_eq!(sig.as_slice(), &expected_sig);
        assert!(sig.is_plausible_ecdsa_der());

        let slot_sec = client.checkout_secret("f11_snap_mac").expect("checkout");
        assert_eq!(slot_sec.as_slice(), expected_secret);

        client.cancel().expect("cancel");

        let err = client
            .sign_snapshot_commit(expected_digest, "cancelled", 5_000)
            .expect_err("expected ECANCELED");
        assert!(matches!(err, TrustdError::DaemonStatus { code: 125 }));

        server.join().expect("server thread");
    }

    #[test]
    fn real_filesystem_af_unix_seqpacket_connect_roundtrip() {
        let sock_path = temp_sock_path("fs-connect");
        let listener = LoopbackTrustdListener::bind(&sock_path).expect("bind loopback");

        let server = thread::spawn(move || {
            let conn = listener.accept().expect("accept");
            let (hdr, payload) = recv_req_frame(conn.as_raw_fd())
                .expect("recv")
                .expect("status frame");
            assert_eq!(hdr.op, OP_STATUS);
            assert!(payload.is_empty());
            let st = StatusPayload {
                abi_ver: SEP_KEY_IFACE_VERSION,
                lockout_flags: 0,
                lockout_locked: 0,
                kek_unlocked: 1,
                bio_pub_key: [0x04u8; SEP_KEY_PUB_LEN],
                _pad: [0u8; 2],
            };
            send_resp_frame(conn.as_raw_fd(), 0, wire_struct_bytes(&st)).expect("send");
        });

        let client = SepTrustdClient::connect(&sock_path, Duration::from_secs(2)).expect("connect");
        let st = client.status().expect("status over fs AF_UNIX");
        assert_eq!(st.abi_ver, SEP_KEY_IFACE_VERSION);
        assert_eq!(st.kek_unlocked, 1);

        server.join().expect("server");
        assert!(!sock_path.exists());
    }

    #[test]
    fn timeout_protocol_hardening_and_input_validation() {
        // 1. Silent peer triggers clean timeout.
        let (client_fd, _silent_fd) = socketpair_seqpacket().expect("socketpair");
        let client =
            SepTrustdClient::from_fd(client_fd, Duration::from_millis(60)).expect("client");
        assert!(matches!(client.status(), Err(TrustdError::Timeout)));

        // 2. Input validation rejects empty/oversized blobs and frames.
        assert!(matches!(
            client.unseal_cap(&[], 1_000),
            Err(TrustdError::InvalidInput(_))
        ));
        assert!(matches!(
            client.unseal_cap(&[0xAA; SEP_KEY_SEALED_MAX + 1], 1_000),
            Err(TrustdError::InvalidInput(_))
        ));
        assert!(matches!(
            client.raw_rpc(OP_STATUS, 0, &[0u8; TRUSTD_MAX_FRAME_LEN], Duration::from_secs(1)),
            Err(TrustdError::InvalidInput(_))
        ));

        // 3. Corrupted magic, bad version, payload_len mismatch, and zero sig_len are rejected.
        let (c2_fd, s2_fd) = socketpair_seqpacket().expect("socketpair2");
        let server = thread::spawn(move || {
            let sfd = s2_fd.as_raw_fd();

            // Bad magic
            let _ = recv_req_frame(sfd);
            let bad_magic = TrustRespHeader {
                magic: 0xDEAD_BEEF,
                version: TRUSTD_PROTO_VERSION,
                status: 0,
                payload_len: 0,
                flags: 0,
            };
            let b = wire_struct_bytes(&bad_magic);
            let _ = unsafe { send(sfd, b.as_ptr().cast(), b.len(), MSG_NOSIGNAL) };

            // Bad version
            let _ = recv_req_frame(sfd);
            let bad_ver = TrustRespHeader {
                magic: TRUSTD_PROTO_MAGIC,
                version: 99,
                status: 0,
                payload_len: 0,
                flags: 0,
            };
            let b = wire_struct_bytes(&bad_ver);
            let _ = unsafe { send(sfd, b.as_ptr().cast(), b.len(), MSG_NOSIGNAL) };

            // payload_len mismatch
            let _ = recv_req_frame(sfd);
            let bad_len = TrustRespHeader {
                magic: TRUSTD_PROTO_MAGIC,
                version: TRUSTD_PROTO_VERSION,
                status: 0,
                payload_len: 123,
                flags: 0,
            };
            let b = wire_struct_bytes(&bad_len);
            let _ = unsafe { send(sfd, b.as_ptr().cast(), b.len(), MSG_NOSIGNAL) };

            // Zero sig_len in SignOutcomeResp
            let _ = recv_req_frame(sfd);
            let zero_sig = SignOutcomeResp {
                sig_len: 0,
                signature: [0u8; SEP_KEY_SIG_MAX],
            };
            send_resp_frame(sfd, 0, wire_struct_bytes(&zero_sig)).expect("send zero sig");
        });

        let c2 = SepTrustdClient::from_fd(c2_fd, Duration::from_secs(2)).expect("c2");
        assert!(matches!(c2.status(), Err(TrustdError::Protocol(_))));
        assert!(matches!(c2.status(), Err(TrustdError::Protocol(_))));
        assert!(matches!(c2.status(), Err(TrustdError::Protocol(_))));
        assert!(matches!(
            c2.sign_snapshot_commit([0x11; 32], "zero sig", 2_000),
            Err(TrustdError::Protocol(_))
        ));
        server.join().expect("server2");

        // 4. Peer closing mid-RPC returns UnexpectedEof cleanly.
        let (c3_fd, s3_fd) = socketpair_seqpacket().expect("socketpair3");
        drop(s3_fd);
        let c3 = SepTrustdClient::from_fd(c3_fd, Duration::from_secs(1)).expect("c3");
        assert!(matches!(c3.status(), Err(TrustdError::Io(_))));
    }

    #[test]
    fn utf8_summary_encoding_preserves_multibyte_codepoints() {
        let multi = "ә".repeat(200); // 2-byte UTF-8 chars -> 400 B total
        let encoded = encode_summary_utf8(&multi);
        let end = encoded.iter().position(|&b| b == 0).unwrap_or(encoded.len());
        let decoded = core::str::from_utf8(&encoded[..end]).expect("valid utf8");
        assert_eq!(decoded.len(), 256);
        assert_eq!(decoded.chars().count(), 128);

        // 4-byte emoji truncation at boundary (256 % 4 == 0, add 1-byte prefix so 255 fits).
        let emoji = format!("a{}", "🔐".repeat(70));
        let enc2 = encode_summary_utf8(&emoji);
        let end2 = enc2.iter().position(|&b| b == 0).unwrap_or(enc2.len());
        let dec2 = core::str::from_utf8(&enc2[..end2]).expect("valid emoji utf8");
        assert_eq!(dec2.len(), 253); // 1 + 63 * 4
    }

    #[test]
    fn wire_struct_bytes_matches_exact_le_layout_for_all_wire_pod_types() {
        let req_hdr = TrustReqHeader {
            magic: TRUSTD_PROTO_MAGIC,
            version: TRUSTD_PROTO_VERSION,
            op: OP_SIGN_OUTCOME,
            payload_len: 296,
            flags: 7,
        };
        let req_bytes = wire_struct_bytes(&req_hdr);
        assert_eq!(req_bytes.len(), 16);
        assert_eq!(&req_bytes[0..4], &TRUSTD_PROTO_MAGIC.to_le_bytes());
        assert_eq!(&req_bytes[4..6], &TRUSTD_PROTO_VERSION.to_le_bytes());
        assert_eq!(&req_bytes[6..8], &OP_SIGN_OUTCOME.to_le_bytes());
        assert_eq!(&req_bytes[8..12], &296u32.to_le_bytes());
        assert_eq!(&req_bytes[12..16], &7u32.to_le_bytes());

        let resp_hdr = TrustRespHeader {
            magic: TRUSTD_PROTO_MAGIC,
            version: TRUSTD_PROTO_VERSION,
            status: 13,
            payload_len: 0,
            flags: 1,
        };
        let resp_bytes = wire_struct_bytes(&resp_hdr);
        assert_eq!(resp_bytes.len(), 16);
        assert_eq!(&resp_bytes[6..8], &13u16.to_le_bytes());

        let status = StatusPayload {
            abi_ver: SEP_KEY_IFACE_VERSION,
            lockout_flags: 0xAA,
            lockout_locked: 1,
            kek_unlocked: 1,
            bio_pub_key: [0x04u8; SEP_KEY_PUB_LEN],
            _pad: [0u8; 2],
        };
        let st_bytes = wire_struct_bytes(&status);
        assert_eq!(st_bytes.len(), 80);
        assert_eq!(&st_bytes[0..4], &SEP_KEY_IFACE_VERSION.to_le_bytes());
        assert_eq!(st_bytes[12], 1);
        assert_eq!(&st_bytes[13..78], &[0x04u8; SEP_KEY_PUB_LEN]);

        let sign_req = SignOutcomeReq {
            digest_h: [0x5Au8; SEP_KEY_DIGEST_LEN],
            summary_utf8: encode_summary_utf8("wire-pod-test"),
            domain_sep: DOMAIN_F11_VMSNAP,
            _pad: [0u8; 3],
            timeout_ms: 5_000,
        };
        let sr_bytes = wire_struct_bytes(&sign_req);
        assert_eq!(sr_bytes.len(), 296);
        assert_eq!(sr_bytes[288], DOMAIN_F11_VMSNAP);
        assert_eq!(&sr_bytes[292..296], &5_000u32.to_le_bytes());

        let sign_resp = SignOutcomeResp {
            sig_len: 8,
            signature: [0x30u8; SEP_KEY_SIG_MAX],
        };
        let sresp_bytes = wire_struct_bytes(&sign_resp);
        assert_eq!(sresp_bytes.len(), 76);
        assert_eq!(&sresp_bytes[0..4], &8u32.to_le_bytes());
    }

    #[test]
    fn concurrent_shared_client_serializes_rpcs_without_cross_delivery() {
        use std::sync::Arc;

        let (client_fd, server_fd) = socketpair_seqpacket().expect("socketpair");
        let threads = 6usize;
        let iters = 25usize;
        let total = threads * iters;

        let server = thread::spawn(move || {
            let sfd = server_fd.as_raw_fd();
            for _ in 0..total {
                let (hdr, payload) = recv_req_frame(sfd).expect("recv").expect("req frame");
                assert_eq!(hdr.op, OP_CHECKOUT_SECRET);
                let mut secret = b"sec:".to_vec();
                secret.extend_from_slice(&payload);
                send_resp_frame(sfd, 0, &secret).expect("send secret");
            }
        });

        let client =
            Arc::new(SepTrustdClient::from_fd(client_fd, Duration::from_secs(5)).expect("client"));
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let c = Arc::clone(&client);
            handles.push(thread::spawn(move || {
                for iter in 0..iters {
                    let slot = format!("t{tid}-i{iter}");
                    let expected = format!("sec:{slot}");
                    let sec = c.checkout_secret(&slot).expect("checkout_secret");
                    assert_eq!(sec.as_slice(), expected.as_bytes());
                }
            }));
        }
        for h in handles {
            h.join().expect("caller thread");
        }
        drop(client);
        server.join().expect("server thread");
    }

    #[test]
    fn post_timeout_taints_fd_and_prevents_stale_reply_poisoning() {
        // 1. `from_fd` client: post-send timeout closes & taints fd so a late reply from the
        //    peer can NEVER be cross-delivered to a subsequent RPC.
        let (client_fd, server_fd) = socketpair_seqpacket().expect("socketpair");
        let client =
            SepTrustdClient::from_fd(client_fd, Duration::from_millis(50)).expect("client");

        let server = thread::spawn(move || {
            let sfd = server_fd.as_raw_fd();
            let (hdr, _) = recv_req_frame(sfd).expect("recv").expect("req1");
            assert_eq!(hdr.op, OP_CHECKOUT_SECRET);
            // Stall past client timeout, then attempt to inject a stale poison secret.
            thread::sleep(Duration::from_millis(120));
            let _ = send_resp_frame(sfd, 0, b"STALE_POISON_SECRET");
        });

        assert!(matches!(
            client.checkout_secret("slot-a"),
            Err(TrustdError::Timeout)
        ));
        server.join().expect("server");
        // Subsequent RPC on the tainted socketpair MUST fail closed (never read stale poison!).
        assert!(matches!(
            client.checkout_secret("slot-b"),
            Err(TrustdError::Protocol(_))
        ));

        // 2. `connect` client: post-send timeout drops the stale connection and transparently
        //    reconnects on a fresh socket for the next RPC, never reading conn #1's stale reply.
        let sock_path = temp_sock_path("taint-reconnect");
        let listener = LoopbackTrustdListener::bind(&sock_path).expect("bind");

        let server2 = thread::spawn(move || {
            // Connection #1: stall past timeout, then try sending stale poison.
            let conn1 = listener.accept().expect("accept1");
            let (hdr1, _) = recv_req_frame(conn1.as_raw_fd())
                .expect("recv1")
                .expect("req1");
            assert_eq!(hdr1.op, OP_CHECKOUT_SECRET);
            thread::sleep(Duration::from_millis(120));
            let _ = send_resp_frame(conn1.as_raw_fd(), 0, b"STALE_CONN1_SECRET");

            // Connection #2: serves fresh secret cleanly.
            let conn2 = listener.accept().expect("accept2");
            let (hdr2, payload2) = recv_req_frame(conn2.as_raw_fd())
                .expect("recv2")
                .expect("req2");
            assert_eq!(hdr2.op, OP_CHECKOUT_SECRET);
            assert_eq!(payload2, b"slot-fresh");
            send_resp_frame(conn2.as_raw_fd(), 0, b"FRESH_CONN2_SECRET").expect("send2");
        });

        let c2 = SepTrustdClient::connect(&sock_path, Duration::from_secs(2)).expect("connect");
        assert!(matches!(
            c2.raw_rpc(
                OP_CHECKOUT_SECRET,
                0,
                b"slot-stale",
                Duration::from_millis(50),
            ),
            Err(TrustdError::Timeout)
        ));
        let fresh = c2
            .checkout_secret("slot-fresh")
            .expect("reconnect and fetch fresh secret");
        assert_eq!(fresh.as_slice(), b"FRESH_CONN2_SECRET");
        drop(c2);
        server2.join().expect("server2");
    }

    #[test]
    fn zeroize_frame_buf_wipes_sensitive_bytes_on_drop() {
        let mut frame = ZeroizeFrameBuf::new();
        frame.buf[..32].fill(0xA5);
        assert!(frame.buf[..32].iter().all(|&b| b == 0xA5));
        zeroize_slice(&mut frame.buf);
        assert!(frame.buf.iter().all(|&b| b == 0));
    }
}
