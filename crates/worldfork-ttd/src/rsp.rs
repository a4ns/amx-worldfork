//! GDB Remote Serial Protocol (RSP) wire-format framer, command parser, and reply encoder.
//!
//! Supports the full cooperative EL1 time-travel debugging surface:
//! - Framing: `$<payload>#<xx>` checksum verification, `+`/`-` ACK/NAK, `QStartNoAckMode`,
//!   `0x03` Ctrl-C interrupts, binary escaping (`}` + `b ^ 0x20`), and RLE decoding.
//! - Reverse execution & `vCont`: `vCont?`, `vCont;c|C|s|S|r|t`, `bs` (reverse-step),
//!   `bc` (reverse-continue), `c`, `s`, `?`.
//! - Hardware watchpoints & breakpoints: `Z0`/`z0` (SW `BRK`), `Z1`/`z1` (HW `DBGBCR`),
//!   `Z2`/`z2` (write watchpoint), `Z3`/`z3` (read watchpoint), `Z4`/`z4` (access watchpoint).
//! - Register & memory inspection: `g`/`G`, `p`/`P`, `m`/`M`/`X`, `qXfer:features:read:target.xml`.
//! - Custom monitor commands (`qRcmd,<hex>`) for checkpoint inspection and manual rewind.

use core::fmt;

use crate::hw_debug::{BreakpointKind, WatchKind};

/// Maximum RSP packet payload advertised via `qSupported` (`PacketSize=4000` = `16 KiB`).
pub const RSP_MAX_PACKET_SIZE: usize = 0x4000;

/// Hard cap on buffered wire bytes inside [`RspFramer`] (`RSP_MAX_PACKET_SIZE * 2 + 16`).
pub const RSP_MAX_FRAME_BUFFER_SIZE: usize = RSP_MAX_PACKET_SIZE * 2 + 16;

/// Maximum guest memory read length (`m<addr>,<len>`) whose hex reply fits within [`RSP_MAX_PACKET_SIZE`].
pub const RSP_MAX_READ_MEMORY_LEN: usize = (RSP_MAX_PACKET_SIZE - 4) / 2;

/// GDB RSP `qSupported` server capability reply advertising time-travel & watchpoint support.
pub const RSP_SUPPORTED_FEATURES: &str = "PacketSize=4000;QStartNoAckMode+;hwbreak+;swbreak+;vContSupported+;ReverseStep+;ReverseContinue+;qXfer:features:read+";

/// GDB RSP `vCont?` reply listing supported `vCont` continuation actions.
pub const RSP_VCONT_SUPPORTED: &str = "vCont;c;C;s;S;r;t";

/// GDB RSP Ctrl-C asynchronous interrupt byte (`0x03`).
pub const RSP_INTERRUPT_BYTE: u8 = 0x03;

/// Standard GDB signal numbers used in `T`/`S`/`X` stop replies.
pub const GDB_SIG_INT: u8 = 2;
pub const GDB_SIG_TRAP: u8 = 5;
pub const GDB_SIG_KILL: u8 = 9;
pub const GDB_SIG_SEGV: u8 = 11;

/// Compute the GDB RSP 8-bit modulo-256 packet checksum over raw wire payload bytes.
#[inline]
#[must_use]
pub fn rsp_checksum(payload: &[u8]) -> u8 {
    let mut sum = 0u8;
    for &b in payload {
        sum = sum.wrapping_add(b);
    }
    sum
}

/// Encode raw bytes as lowercase ASCII hex.
#[must_use]
pub fn encode_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Decode ASCII hex (case-insensitive, even length) into raw bytes.
pub fn decode_hex(hex: &str) -> Result<Vec<u8>, RspError> {
    let raw = hex.as_bytes();
    if !raw.len().is_multiple_of(2) {
        return Err(RspError::InvalidHex);
    }
    let mut out = Vec::with_capacity(raw.len() / 2);
    let (pairs, _) = raw.as_chunks::<2>();
    for &[hi_b, lo_b] in pairs {
        let hi = decode_hex_nibble(hi_b).ok_or(RspError::InvalidHex)?;
        let lo = decode_hex_nibble(lo_b).ok_or(RspError::InvalidHex)?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

#[inline]
const fn decode_hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Parse an unsigned 64-bit hexadecimal integer (`0..=u64::MAX`, non-empty).
pub fn parse_hex_u64(hex: &str) -> Result<u64, RspError> {
    if hex.is_empty() {
        return Err(RspError::InvalidNumber);
    }
    u64::from_str_radix(hex, 16).map_err(|_| RspError::InvalidNumber)
}

/// Escape GDB RSP binary bytes (`$`, `#`, `}`, `*`) using `}` + `(byte ^ 0x20)`.
#[must_use]
pub fn escape_rsp_binary(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    for &b in data {
        if matches!(b, b'$' | b'#' | b'}' | b'*') {
            out.push(b'}');
            out.push(b ^ 0x20);
        } else {
            out.push(b);
        }
    }
    out
}

/// Unescape GDB RSP binary bytes (`}` followed by `b ^ 0x20`).
pub fn unescape_rsp_binary(data: &[u8]) -> Result<Vec<u8>, RspError> {
    let mut out = Vec::with_capacity(data.len());
    let mut idx = 0usize;
    while idx < data.len() {
        let b = data[idx];
        if b == b'}' {
            idx += 1;
            let escaped = *data.get(idx).ok_or(RspError::MalformedPacket)?;
            out.push(escaped ^ 0x20);
        } else {
            out.push(b);
        }
        idx += 1;
    }
    Ok(out)
}

/// Expand GDB RSP run-length encoding (`<ch>*<count_char>` where repeat count is `c - 29`).
pub fn decode_rsp_rle(data: &[u8]) -> Result<Vec<u8>, RspError> {
    let mut out = Vec::with_capacity(data.len());
    let mut idx = 0usize;
    while idx < data.len() {
        if data[idx] == b'*' {
            let prev = *out.last().ok_or(RspError::MalformedPacket)?;
            let count_byte = *data.get(idx + 1).ok_or(RspError::MalformedPacket)?;
            if !(32..=126).contains(&count_byte) || matches!(count_byte, b'$' | b'#') {
                return Err(RspError::MalformedPacket);
            }
            let repeat = (count_byte - 29) as usize;
            if out.len().saturating_add(repeat) > RSP_MAX_PACKET_SIZE * 2 {
                return Err(RspError::PacketTooLarge);
            }
            out.resize(out.len() + repeat, prev);
            idx += 2;
        } else {
            out.push(data[idx]);
            idx += 1;
        }
    }
    Ok(out)
}

/// Frame raw wire payload bytes into `$<payload>#<xx>`.
#[must_use]
pub fn frame_packet_bytes(payload: &[u8]) -> Vec<u8> {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let csum = rsp_checksum(payload);
    let mut out = Vec::with_capacity(payload.len() + 4);
    out.push(b'$');
    out.extend_from_slice(payload);
    out.push(b'#');
    out.push(HEX[(csum >> 4) as usize]);
    out.push(HEX[(csum & 0x0f) as usize]);
    out
}

/// Frame an ASCII RSP reply string into `$<payload>#<xx>`.
#[must_use]
pub fn frame_packet(payload: &str) -> String {
    let csum = rsp_checksum(payload.as_bytes());
    format!("${payload}#{csum:02x}")
}

/// Errors returned while framing or parsing GDB RSP packets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RspError {
    MalformedPacket,
    ChecksumMismatch { expected: u8, actual: u8 },
    InvalidHex,
    InvalidNumber,
    InvalidUtf8,
    InvalidBreakpointKind(u8),
    InvalidVContAction,
    PacketTooLarge,
}

impl fmt::Display for RspError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::MalformedPacket => write!(f, "malformed GDB RSP packet"),
            Self::ChecksumMismatch { expected, actual } => write!(
                f,
                "GDB RSP checksum mismatch: expected 0x{expected:02x}, got 0x{actual:02x}"
            ),
            Self::InvalidHex => write!(f, "invalid hexadecimal payload in GDB RSP packet"),
            Self::InvalidNumber => write!(f, "invalid numeric parameter in GDB RSP packet"),
            Self::InvalidUtf8 => write!(f, "invalid UTF-8 in GDB RSP ASCII packet"),
            Self::InvalidBreakpointKind(k) => write!(f, "unsupported GDB Z/z breakpoint type {k}"),
            Self::InvalidVContAction => write!(f, "invalid vCont continuation action"),
            Self::PacketTooLarge => write!(f, "GDB RSP packet exceeds maximum buffer size"),
        }
    }
}

impl std::error::Error for RspError {}

/// Wire-level event decoded from a byte stream by [`RspFramer`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RspFrameEvent {
    /// `+` acknowledgement received.
    Ack,
    /// `-` negative acknowledgement (retransmit request) received.
    Nak,
    /// `0x03` Ctrl-C interrupt received outside packet framing.
    Interrupt,
    /// Valid `$<payload>#<xx>` packet with verified checksum.
    Packet(Vec<u8>),
    /// Packet arrived with an invalid checksum (server should emit `-` if ACK mode active).
    BadChecksum { expected: u8, actual: u8 },
    /// Incoming frame exceeded [`RSP_MAX_FRAME_BUFFER_SIZE`] and was dropped.
    PacketTooLarge,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum DropState {
    #[default]
    None,
    /// Discarding body bytes of an oversized `$...` frame until `#` (end) or `$` (resync).
    Body,
    /// Discarding the remaining `1` or `2` checksum bytes after `#` unless interrupted by `$`.
    Checksum(u8),
}

/// Incremental streaming GDB RSP packet framer with bounded buffer memory.
#[derive(Clone, Debug, Default)]
pub struct RspFramer {
    buf: Vec<u8>,
    drop_state: DropState,
    oversized_pending: bool,
}

impl RspFramer {
    /// Create a fresh empty RSP stream framer.
    #[must_use]
    pub fn new() -> Self {
        Self {
            buf: Vec::new(),
            drop_state: DropState::None,
            oversized_pending: false,
        }
    }

    /// Number of unconsumed wire bytes currently held in the framer buffer.
    #[inline]
    #[must_use]
    pub fn buffered_len(&self) -> usize {
        self.buf.len()
    }

    /// If `self.buf` begins with `$` and another `$` precedes `#`, discard the truncated prefix
    /// up to the newer `$`. Returns `true` if any bytes were dropped.
    fn compact_truncated_prefix(&mut self) -> bool {
        if self.buf.first() != Some(&b'$') {
            return false;
        }
        if let Some(rel) = self.buf[1..].iter().position(|&b| b == b'$' || b == b'#')
            && self.buf[1 + rel] == b'$'
        {
            self.buf.drain(..1 + rel);
            return true;
        }
        false
    }

    /// Ingest as many bytes from `bytes` as fit within [`RSP_MAX_FRAME_BUFFER_SIZE`] without
    /// silently dropping valid pipelined packets when `self.buf` already holds unpopped complete
    /// event(s). Returns the exact number of bytes consumed from `bytes`.
    ///
    /// Callers streaming chunks should loop calling `push_partial` and draining
    /// `while let Some(ev) = framer.next_event()` until the entire chunk is consumed.
    pub fn push_partial(&mut self, bytes: &[u8]) -> usize {
        let total = bytes.len();
        let mut rem = bytes;

        while !rem.is_empty() {
            match self.drop_state {
                DropState::Body => {
                    if let Some(pos) = rem.iter().position(|&b| b == b'$' || b == b'#') {
                        if rem[pos] == b'$' {
                            self.drop_state = DropState::None;
                            rem = &rem[pos..];
                        } else {
                            self.drop_state = DropState::Checksum(2);
                            rem = &rem[pos + 1..];
                        }
                    } else {
                        rem = &[];
                        break;
                    }
                }
                DropState::Checksum(mut need) => {
                    let mut consumed = 0usize;
                    while need > 0 && consumed < rem.len() {
                        if rem[consumed] == b'$' {
                            need = 0;
                            break;
                        }
                        consumed += 1;
                        need -= 1;
                    }
                    rem = &rem[consumed..];
                    self.drop_state = if need == 0 {
                        DropState::None
                    } else {
                        DropState::Checksum(need)
                    };
                }
                DropState::None => {
                    // Discard any leading stray bytes already at the front of `self.buf`.
                    if let Some(&first) = self.buf.first()
                        && !matches!(first, b'+' | b'-' | RSP_INTERRUPT_BYTE | b'$')
                    {
                        let next_delim = self
                            .buf
                            .iter()
                            .position(|&b| matches!(b, b'+' | b'-' | RSP_INTERRUPT_BYTE | b'$'))
                            .unwrap_or(self.buf.len());
                        self.buf.drain(..next_delim);
                        continue;
                    }

                    // When no frame is buffered, skip leading stray bytes without allocating.
                    if self.buf.is_empty() {
                        let start = rem
                            .iter()
                            .position(|&b| matches!(b, b'+' | b'-' | RSP_INTERRUPT_BYTE | b'$'))
                            .unwrap_or(rem.len());
                        rem = &rem[start..];
                        if rem.is_empty() {
                            break;
                        }
                    }

                    let avail = RSP_MAX_FRAME_BUFFER_SIZE.saturating_sub(self.buf.len());
                    if rem.len() <= avail {
                        self.buf.extend_from_slice(rem);
                        rem = &[];
                        break;
                    }

                    // Adding all of `rem` would exceed the hard cap: first resync any truncated
                    // `$...$...` prefix already in `self.buf`.
                    if self.compact_truncated_prefix() {
                        continue;
                    }

                    if self.buf.is_empty() {
                        if rem[0] == b'$' {
                            let scan_limit = RSP_MAX_FRAME_BUFFER_SIZE.min(rem.len());
                            if let Some(rel) = rem[1..scan_limit]
                                .iter()
                                .position(|&b| b == b'$' || b == b'#')
                            {
                                if rem[1 + rel] == b'$' {
                                    rem = &rem[1 + rel..];
                                    continue;
                                }
                                let hash_pos = 1 + rel;
                                if hash_pos + 3 <= RSP_MAX_FRAME_BUFFER_SIZE {
                                    let frame_len = if rem.get(hash_pos + 1) == Some(&b'$') {
                                        hash_pos + 2
                                    } else {
                                        hash_pos + 3
                                    };
                                    if frame_len <= rem.len() {
                                        self.buf.extend_from_slice(&rem[..frame_len]);
                                        rem = &rem[frame_len..];
                                        continue;
                                    }
                                }
                            }
                            self.oversized_pending = true;
                            self.drop_state = DropState::Body;
                            rem = &rem[1..];
                            continue;
                        }
                        // `rem[0]` is `+`, `-`, or `0x03`, and `rem.len() > avail`: buffer up to
                        // `avail` bytes and let the caller drain `next_event()` before continuing.
                        self.buf.extend_from_slice(&rem[..avail]);
                        rem = &rem[avail..];
                        break;
                    }

                    if self.buf[0] == b'$' {
                        match self.buf[1..].iter().position(|&b| b == b'#') {
                            None => {
                                let scan_len = avail.min(rem.len());
                                if let Some(rel) = rem[..scan_len]
                                    .iter()
                                    .position(|&b| b == b'$' || b == b'#')
                                {
                                    if rem[rel] == b'$' {
                                        self.buf.clear();
                                        rem = &rem[rel..];
                                        continue;
                                    }
                                    if rel + 3 <= avail {
                                        let take = if rem.get(rel + 1) == Some(&b'$') {
                                            rel + 2
                                        } else {
                                            rel + 3
                                        };
                                        if take <= rem.len() {
                                            self.buf.extend_from_slice(&rem[..take]);
                                            rem = &rem[take..];
                                            continue;
                                        }
                                    }
                                    // `#` landed within `avail`, but its 2 checksum bytes exceed
                                    // `RSP_MAX_FRAME_BUFFER_SIZE`: drop this oversized frame and
                                    // discard its 2 trailing checksum bytes.
                                    self.buf.clear();
                                    self.oversized_pending = true;
                                    self.drop_state = DropState::Checksum(2);
                                    rem = &rem[rel + 1..];
                                    continue;
                                }
                                // Incomplete `$...` frame exceeded the hard cap.
                                self.buf.clear();
                                self.oversized_pending = true;
                                self.drop_state = DropState::Body;
                                continue;
                            }
                            Some(rel) => {
                                let hash_idx = 1 + rel;
                                if hash_idx + 3 > RSP_MAX_FRAME_BUFFER_SIZE {
                                    if self.buf.get(hash_idx + 1) == Some(&b'$') {
                                        self.buf.drain(..hash_idx + 1);
                                        self.oversized_pending = true;
                                        continue;
                                    }
                                    let need = (hash_idx + 3).saturating_sub(self.buf.len()) as u8;
                                    self.buf.clear();
                                    self.oversized_pending = true;
                                    self.drop_state = DropState::Checksum(need);
                                    continue;
                                }
                                if self.buf.len() < hash_idx + 3
                                    && self.buf.get(hash_idx + 1) != Some(&b'$')
                                {
                                    // `self.buf` holds a valid `$...#` or `$...#x` prefix whose
                                    // complete length fits within `RSP_MAX_FRAME_BUFFER_SIZE`:
                                    // append the remaining checksum bytes (stopping at any `$`
                                    // resync delimiter, including `$` itself so `next_event()`
                                    // emits `BadChecksum` and resyncs cleanly).
                                    let missing = (hash_idx + 3) - self.buf.len();
                                    let mut take = 0usize;
                                    while take < missing {
                                        if rem[take] == b'$' {
                                            take += 1;
                                            break;
                                        }
                                        take += 1;
                                    }
                                    self.buf.extend_from_slice(&rem[..take]);
                                    rem = &rem[take..];
                                    continue;
                                }
                            }
                        }
                    }

                    // `self.buf` already holds at least one complete unpopped event and `rem`
                    // does not fit in the remaining capacity: stop here so the caller can drain
                    // `next_event()` before pushing the remaining bytes.
                    break;
                }
            }
        }

        total - rem.len()
    }

    /// Append incoming bytes from a socket/pipe into the framer buffer while strictly
    /// enforcing the hard cap [`RSP_MAX_FRAME_BUFFER_SIZE`].
    ///
    /// Prefer [`Self::push_partial`] in streaming loops so pipelined packets following a near-cap
    /// frame can be drained between pushes instead of hitting the single-buffer saturation limit.
    pub fn push(&mut self, bytes: &[u8]) {
        let consumed = self.push_partial(bytes);
        let rem = &bytes[consumed..];
        if rem.is_empty() {
            return;
        }
        // `self.buf` already holds unpopped complete event(s). If `rem` begins an oversized
        // `$...` frame, drop only that frame while preserving buffered data.
        if rem[0] == b'$' {
            let scan_limit = RSP_MAX_FRAME_BUFFER_SIZE.min(rem.len());
            let completes_in_cap = rem[1..scan_limit]
                .iter()
                .position(|&b| b == b'$' || b == b'#')
                .is_some_and(|rel| {
                    rem[1 + rel] == b'$' || 1 + rel + 3 <= RSP_MAX_FRAME_BUFFER_SIZE
                });
            if !completes_in_cap {
                self.oversized_pending = true;
                self.drop_state = DropState::Body;
                let _ = self.push_partial(&rem[1..]);
                return;
            }
        }
        // Saturated with unpopped events; strictly refuse unbounded growth.
        self.oversized_pending = true;
    }

    /// Pop the next complete [`RspFrameEvent`], or `None` if more bytes are needed.
    pub fn next_event(&mut self) -> Option<RspFrameEvent> {
        if self.oversized_pending {
            self.oversized_pending = false;
            return Some(RspFrameEvent::PacketTooLarge);
        }
        loop {
            let first = *self.buf.first()?;
            match first {
                b'+' => {
                    self.buf.remove(0);
                    return Some(RspFrameEvent::Ack);
                }
                b'-' => {
                    self.buf.remove(0);
                    return Some(RspFrameEvent::Nak);
                }
                RSP_INTERRUPT_BYTE => {
                    self.buf.remove(0);
                    return Some(RspFrameEvent::Interrupt);
                }
                b'$' => {
                    // Locate `#` end delimiter or an intervening `$` packet resync delimiter.
                    let Some(delim_rel) =
                        self.buf[1..].iter().position(|&b| b == b'#' || b == b'$')
                    else {
                        if self.buf.len() + 3 > RSP_MAX_FRAME_BUFFER_SIZE {
                            self.buf.clear();
                            self.drop_state = DropState::Body;
                            return Some(RspFrameEvent::PacketTooLarge);
                        }
                        return None;
                    };
                    let delim_idx = 1 + delim_rel;
                    if self.buf[delim_idx] == b'$' {
                        // Discard truncated prefix up to the newer `$` per GDB RSP resync rules.
                        self.buf.drain(..delim_idx);
                        continue;
                    }

                    let hash_idx = delim_idx;
                    if self.buf.get(hash_idx + 1) == Some(&b'$') {
                        let actual = rsp_checksum(&self.buf[1..hash_idx]);
                        self.buf.drain(..hash_idx + 1);
                        return Some(RspFrameEvent::BadChecksum {
                            expected: 0,
                            actual,
                        });
                    }
                    if self.buf.get(hash_idx + 2) == Some(&b'$') {
                        let actual = rsp_checksum(&self.buf[1..hash_idx]);
                        self.buf.drain(..hash_idx + 2);
                        return Some(RspFrameEvent::BadChecksum {
                            expected: 0,
                            actual,
                        });
                    }
                    if self.buf.len() < hash_idx + 3 {
                        if hash_idx + 3 > RSP_MAX_FRAME_BUFFER_SIZE {
                            let rem = (hash_idx + 3 - self.buf.len()) as u8;
                            self.buf.clear();
                            self.drop_state = DropState::Checksum(rem);
                            return Some(RspFrameEvent::PacketTooLarge);
                        }
                        return None;
                    }
                    let payload = self.buf[1..hash_idx].to_vec();
                    let c1 = self.buf[hash_idx + 1];
                    let c2 = self.buf[hash_idx + 2];
                    self.buf.drain(..hash_idx + 3);

                    let actual = rsp_checksum(&payload);
                    match (decode_hex_nibble(c1), decode_hex_nibble(c2)) {
                        (Some(hi), Some(lo)) => {
                            let expected = (hi << 4) | lo;
                            if expected == actual {
                                return Some(RspFrameEvent::Packet(payload));
                            }
                            return Some(RspFrameEvent::BadChecksum { expected, actual });
                        }
                        _ => {
                            return Some(RspFrameEvent::BadChecksum {
                                expected: 0,
                                actual,
                            });
                        }
                    }
                }
                _ => {
                    // Discard stray garbage before next framing delimiter in a single drain.
                    let next_delim = self
                        .buf
                        .iter()
                        .position(|&b| matches!(b, b'+' | b'-' | RSP_INTERRUPT_BYTE | b'$'))
                        .unwrap_or(self.buf.len());
                    self.buf.drain(..next_delim);
                    if self.buf.is_empty() {
                        return None;
                    }
                }
            }
        }
    }
}

/// GDB thread identifier parsed from `H` or `vCont` (`-1` = all, `0` = any, `>0` = specific).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThreadId {
    All,
    Any,
    Specific(u64),
}

impl ThreadId {
    /// Parse a GDB thread ID (`-1`, `0`, `<hex>`, or multiprocess `p<pid>.<tid>`).
    pub fn parse(raw: &str) -> Result<Self, RspError> {
        let tid_str = if let Some(rest) = raw.strip_prefix('p') {
            match rest.split_once('.') {
                Some((_, tid)) => tid,
                None => rest,
            }
        } else {
            raw
        };
        if tid_str == "-1" {
            return Ok(Self::All);
        }
        let val = parse_hex_u64(tid_str)?;
        if val == 0 {
            Ok(Self::Any)
        } else {
            Ok(Self::Specific(val))
        }
    }
}

/// Action kind inside a `vCont;<action>[:<thread-id>]` packet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VContKind {
    /// `c`: continue execution.
    Continue,
    /// `C<sig>`: continue execution delivering signal `sig`.
    ContinueWithSignal(u8),
    /// `s`: single-step one instruction.
    Step,
    /// `S<sig>`: single-step delivering signal `sig`.
    StepWithSignal(u8),
    /// `r<start>,<end>`: step while `PC` stays within `[start, end)`.
    RangeStep { start: u64, end: u64 },
    /// `t`: stop thread.
    Stop,
}

/// Single parsed entry inside a `vCont` packet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VContAction {
    pub kind: VContKind,
    pub thread: Option<ThreadId>,
}

/// High-level GDB RSP command decoded from a verified wire packet.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RspCommand {
    /// `?`: query current halt reason.
    QueryStopReason,
    /// `qSupported[:...]`: negotiate server feature flags.
    QuerySupported(Vec<String>),
    /// `QStartNoAckMode`: disable `+`/`-` packet acknowledgements.
    StartNoAckMode,
    /// `qAttached`: report attached-to-existing-target status (`1`).
    QueryAttached,
    /// `qC`: query current thread ID (`QC1`).
    QueryCurrentThread,
    /// `qfThreadInfo`: begin thread list enumeration (`m1`).
    QueryFirstThreadInfo,
    /// `qsThreadInfo`: end thread list enumeration (`l`).
    QuerySubsequentThreadInfo,
    /// `qOffsets`: report text/data/bss section offsets.
    QueryOffsets,
    /// `qXfer:features:read:target.xml:<offset>,<length>`.
    QueryTargetXml { offset: usize, length: usize },
    /// `qRcmd,<hex>`: GDB `monitor <cmd>` custom TTD command.
    MonitorCommand(String),
    /// `H<op><tid>`: select thread for subsequent operations.
    SetThread { op: char, tid: ThreadId },
    /// `g`: read all core AArch64 registers (`268 B`).
    ReadRegisters,
    /// `G<hex>`: write all core AArch64 registers (`268 B`).
    WriteRegisters(Vec<u8>),
    /// `p<reg>`: read a single register by GDB index.
    ReadRegister(u32),
    /// `P<reg>=<hex>`: write a single register by GDB index.
    WriteRegister { reg: u32, data: Vec<u8> },
    /// `m<addr>,<len>`: read guest physical memory.
    ReadMemory { addr: u64, len: usize },
    /// `M<addr>,<len>:<hex>`: write guest physical memory (hex encoded).
    WriteMemoryHex { addr: u64, data: Vec<u8> },
    /// `X<addr>,<len>:<escaped-bytes>`: write guest physical memory (binary escaped).
    WriteMemoryBinary { addr: u64, data: Vec<u8> },
    /// `c[addr]`: forward continue (optionally jumping to `addr`).
    Continue { addr: Option<u64> },
    /// `s[addr]`: forward single-step (optionally jumping to `addr`).
    Step { addr: Option<u64> },
    /// `bc`: reverse-continue to last breakpoint/watchpoint hit (or beginning of log).
    ReverseContinue,
    /// `bs`: reverse-step back by one retired instruction.
    ReverseStep,
    /// `vCont?`: query supported `vCont` actions.
    VContQuery,
    /// `vCont;<actions...>`: execute structured continuation actions.
    VCont(Vec<VContAction>),
    /// `vMustReplyEmpty`: mandatory empty-reply probe from modern GDB.
    MustReplyEmpty,
    /// `Z<type>,<addr>,<kind>`: insert software/hardware breakpoint or watchpoint.
    InsertBreakpoint {
        kind: BreakpointKind,
        addr: u64,
        len: u64,
    },
    /// `z<type>,<addr>,<kind>`: remove software/hardware breakpoint or watchpoint.
    RemoveBreakpoint {
        kind: BreakpointKind,
        addr: u64,
        len: u64,
    },
    /// `D`: detach debugger cleanly.
    Detach,
    /// `k`: kill / terminate debugging session.
    Kill,
    /// `0x03`: asynchronous Ctrl-C interrupt.
    Interrupt,
    /// Unrecognized command (GDB RSP requires empty `$#00` reply).
    Unknown(String),
}

/// Parse a verified raw RSP packet payload (without `$` or `#xx`) into [`RspCommand`].
pub fn parse_command(payload: &[u8]) -> Result<RspCommand, RspError> {
    if payload.is_empty() {
        return Err(RspError::MalformedPacket);
    }

    // Binary memory write `X<addr>,<len>:<escaped-binary>` must be handled on raw bytes
    // before UTF-8 conversion because the payload after `:` is arbitrary binary data.
    if payload[0] == b'X' {
        let colon = payload
            .iter()
            .position(|&b| b == b':')
            .ok_or(RspError::MalformedPacket)?;
        let header = core::str::from_utf8(&payload[1..colon]).map_err(|_| RspError::InvalidUtf8)?;
        let (addr_s, len_s) = header.split_once(',').ok_or(RspError::MalformedPacket)?;
        let addr = parse_hex_u64(addr_s)?;
        let expected_len = parse_hex_u64(len_s)? as usize;
        let data = unescape_rsp_binary(&payload[colon + 1..])?;
        if data.len() != expected_len {
            return Err(RspError::MalformedPacket);
        }
        return Ok(RspCommand::WriteMemoryBinary { addr, data });
    }

    let text = core::str::from_utf8(payload).map_err(|_| RspError::InvalidUtf8)?;
    match text {
        "?" => return Ok(RspCommand::QueryStopReason),
        "g" => return Ok(RspCommand::ReadRegisters),
        "bc" => return Ok(RspCommand::ReverseContinue),
        "bs" => return Ok(RspCommand::ReverseStep),
        "vCont?" => return Ok(RspCommand::VContQuery),
        "vMustReplyEmpty" => return Ok(RspCommand::MustReplyEmpty),
        "QStartNoAckMode" => return Ok(RspCommand::StartNoAckMode),
        "qAttached" => return Ok(RspCommand::QueryAttached),
        "qC" => return Ok(RspCommand::QueryCurrentThread),
        "qfThreadInfo" => return Ok(RspCommand::QueryFirstThreadInfo),
        "qsThreadInfo" => return Ok(RspCommand::QuerySubsequentThreadInfo),
        "qOffsets" => return Ok(RspCommand::QueryOffsets),
        "D" => return Ok(RspCommand::Detach),
        "k" => return Ok(RspCommand::Kill),
        _ => {}
    }

    if let Some(rest) = text.strip_prefix("qSupported") {
        let features = rest
            .strip_prefix(':')
            .map(|list| {
                list.split(';')
                    .filter(|s| !s.is_empty())
                    .map(String::from)
                    .collect()
            })
            .unwrap_or_default();
        return Ok(RspCommand::QuerySupported(features));
    }

    if let Some(rest) = text.strip_prefix("qXfer:features:read:target.xml:") {
        let (off_s, len_s) = rest.split_once(',').ok_or(RspError::MalformedPacket)?;
        let offset = parse_hex_u64(off_s)? as usize;
        let length = parse_hex_u64(len_s)? as usize;
        return Ok(RspCommand::QueryTargetXml { offset, length });
    }

    if let Some(hex_cmd) = text.strip_prefix("qRcmd,") {
        let raw = decode_hex(hex_cmd)?;
        let cmd = String::from_utf8(raw).map_err(|_| RspError::InvalidUtf8)?;
        return Ok(RspCommand::MonitorCommand(cmd));
    }

    if let Some(rest) = text.strip_prefix("vCont;") {
        let actions = parse_vcont_actions(rest)?;
        return Ok(RspCommand::VCont(actions));
    }

    if let Some(rest) = text.strip_prefix('H') {
        let mut chars = rest.chars();
        let op = chars.next().ok_or(RspError::MalformedPacket)?;
        let tid = ThreadId::parse(chars.as_str())?;
        return Ok(RspCommand::SetThread { op, tid });
    }

    if let Some(hex) = text.strip_prefix('G') {
        let bytes = decode_hex(hex)?;
        return Ok(RspCommand::WriteRegisters(bytes));
    }

    if let Some(hex) = text.strip_prefix('p') {
        let reg = u32::try_from(parse_hex_u64(hex)?).map_err(|_| RspError::InvalidNumber)?;
        return Ok(RspCommand::ReadRegister(reg));
    }

    if let Some(rest) = text.strip_prefix('P') {
        let (reg_s, val_s) = rest.split_once('=').ok_or(RspError::MalformedPacket)?;
        let reg = u32::try_from(parse_hex_u64(reg_s)?).map_err(|_| RspError::InvalidNumber)?;
        let data = decode_hex(val_s)?;
        return Ok(RspCommand::WriteRegister { reg, data });
    }

    if let Some(rest) = text.strip_prefix('m') {
        let (addr_s, len_s) = rest.split_once(',').ok_or(RspError::MalformedPacket)?;
        let addr = parse_hex_u64(addr_s)?;
        let len = parse_hex_u64(len_s)? as usize;
        return Ok(RspCommand::ReadMemory { addr, len });
    }

    if let Some(rest) = text.strip_prefix('M') {
        let (hdr, hex_data) = rest.split_once(':').ok_or(RspError::MalformedPacket)?;
        let (addr_s, len_s) = hdr.split_once(',').ok_or(RspError::MalformedPacket)?;
        let addr = parse_hex_u64(addr_s)?;
        let expected_len = parse_hex_u64(len_s)? as usize;
        let data = decode_hex(hex_data)?;
        if data.len() != expected_len {
            return Err(RspError::MalformedPacket);
        }
        return Ok(RspCommand::WriteMemoryHex { addr, data });
    }

    if let Some(rest) = text.strip_prefix('c') {
        let addr = if rest.is_empty() {
            None
        } else {
            Some(parse_hex_u64(rest)?)
        };
        return Ok(RspCommand::Continue { addr });
    }

    if let Some(rest) = text.strip_prefix('s') {
        let addr = if rest.is_empty() {
            None
        } else {
            Some(parse_hex_u64(rest)?)
        };
        return Ok(RspCommand::Step { addr });
    }

    if let Some(rest) = text.strip_prefix('Z') {
        let (kind, addr, len) = parse_z_packet(rest)?;
        return Ok(RspCommand::InsertBreakpoint { kind, addr, len });
    }

    if let Some(rest) = text.strip_prefix('z') {
        let (kind, addr, len) = parse_z_packet(rest)?;
        return Ok(RspCommand::RemoveBreakpoint { kind, addr, len });
    }

    Ok(RspCommand::Unknown(text.to_string()))
}

fn parse_z_packet(rest: &str) -> Result<(BreakpointKind, u64, u64), RspError> {
    // Strip optional GDB condition/command suffix (`;cmds...` or `;X...`).
    let core = rest.split(';').next().unwrap_or(rest);
    let mut parts = core.split(',');
    let ty_s = parts.next().ok_or(RspError::MalformedPacket)?;
    let addr_s = parts.next().ok_or(RspError::MalformedPacket)?;
    let kind_s = parts.next().ok_or(RspError::MalformedPacket)?;
    if parts.next().is_some() {
        return Err(RspError::MalformedPacket);
    }

    let ty_num = u8::try_from(parse_hex_u64(ty_s)?).map_err(|_| RspError::InvalidNumber)?;
    let kind = BreakpointKind::from_rsp_type(ty_num)
        .ok_or(RspError::InvalidBreakpointKind(ty_num))?;
    let addr = parse_hex_u64(addr_s)?;
    let len = parse_hex_u64(kind_s)?;
    Ok((kind, addr, len))
}

fn parse_vcont_actions(rest: &str) -> Result<Vec<VContAction>, RspError> {
    let mut actions = Vec::new();
    for token in rest.split(';').filter(|t| !t.is_empty()) {
        let (act_s, thread) = match token.split_once(':') {
            Some((a, t)) => (a, Some(ThreadId::parse(t)?)),
            None => (token, None),
        };
        let kind = if act_s == "c" {
            VContKind::Continue
        } else if let Some(sig_s) = act_s.strip_prefix('C') {
            let sig = u8::try_from(parse_hex_u64(sig_s)?).map_err(|_| RspError::InvalidVContAction)?;
            VContKind::ContinueWithSignal(sig)
        } else if act_s == "s" {
            VContKind::Step
        } else if let Some(sig_s) = act_s.strip_prefix('S') {
            let sig = u8::try_from(parse_hex_u64(sig_s)?).map_err(|_| RspError::InvalidVContAction)?;
            VContKind::StepWithSignal(sig)
        } else if let Some(range_s) = act_s.strip_prefix('r') {
            let (start_s, end_s) = range_s.split_once(',').ok_or(RspError::InvalidVContAction)?;
            let start = parse_hex_u64(start_s)?;
            let end = parse_hex_u64(end_s)?;
            VContKind::RangeStep { start, end }
        } else if act_s == "t" {
            VContKind::Stop
        } else {
            return Err(RspError::InvalidVContAction);
        };
        actions.push(VContAction { kind, thread });
    }
    if actions.is_empty() {
        return Err(RspError::InvalidVContAction);
    }
    Ok(actions)
}

/// Typed GDB RSP stop-reply payload (`T05...`, `W00`, `X09`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReply {
    /// Generic trap / single-step stop (`T05thread:01;`).
    Trap,
    /// Software `BRK` breakpoint stop (`T05swbreak:;thread:01;`).
    SwBreak,
    /// Hardware execution breakpoint stop (`T05hwbreak:;thread:01;`).
    HwBreak,
    /// Hardware watchpoint hit (`T05watch|rwatch|awatch:<hex>;thread:01;`).
    Watchpoint { kind: WatchKind, addr: u64 },
    /// Reverse execution reached tick 0 (`T05replaylog:begin;thread:01;`).
    ReplayLogBegin,
    /// Execution reached recorded timeline boundary (`T05replaylog:end;thread:01;`).
    ReplayLogEnd,
    /// Asynchronous Ctrl-C interrupt (`T02thread:01;`).
    Interrupt,
    /// Cooperative `HVC` checkpoint yield stop (`T05thread:01;`).
    CooperativeYield { func_id: u64 },
    /// Clean guest exit (`W<status>`).
    Exited(u8),
    /// Fatal guest signal (`X<sig>`).
    Terminated(u8),
}

impl StopReply {
    /// Format as an unframed GDB RSP reply body (ready for [`frame_packet`]).
    #[must_use]
    pub fn to_rsp_body(&self) -> String {
        match *self {
            Self::Trap | Self::CooperativeYield { .. } => {
                format!("T{GDB_SIG_TRAP:02x}thread:01;")
            }
            Self::SwBreak => format!("T{GDB_SIG_TRAP:02x}swbreak:;thread:01;"),
            Self::HwBreak => format!("T{GDB_SIG_TRAP:02x}hwbreak:;thread:01;"),
            Self::Watchpoint { kind, addr } => {
                format!("T{GDB_SIG_TRAP:02x}{}:{addr:x};thread:01;", kind.gdb_stop_key())
            }
            Self::ReplayLogBegin => format!("T{GDB_SIG_TRAP:02x}replaylog:begin;thread:01;"),
            Self::ReplayLogEnd => format!("T{GDB_SIG_TRAP:02x}replaylog:end;thread:01;"),
            Self::Interrupt => format!("T{GDB_SIG_INT:02x}thread:01;"),
            Self::Exited(code) => format!("W{code:02x}"),
            Self::Terminated(sig) => format!("X{sig:02x}"),
        }
    }
}

/// High-level RSP response serialized to wire bytes by the server.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RspReply {
    /// Standard `"OK"` acknowledgement.
    Ok,
    /// Empty reply (`""`, meaning unsupported command per RSP spec).
    Empty,
    /// Error code reply (`"E<xx>"`).
    Error(u8),
    /// Stop status reply (`T05...`, `W00`, `X09`).
    Stop(StopReply),
    /// Raw ASCII reply body (e.g., hex memory/registers, `qSupported`, `vCont`).
    Text(String),
    /// Pre-escaped binary reply body (e.g., `qXfer`).
    Binary(Vec<u8>),
    /// Suppress wire reply (e.g., `k` kill).
    None,
}

impl RspReply {
    /// Encode this reply into framed `$<body...>#<xx>` wire bytes (empty `Vec` for `None`).
    #[must_use]
    pub fn to_wire_bytes(&self) -> Vec<u8> {
        match self {
            Self::Ok => frame_packet_bytes(b"OK"),
            Self::Empty => frame_packet_bytes(b""),
            Self::Error(code) => frame_packet_bytes(format!("E{code:02x}").as_bytes()),
            Self::Stop(stop) => frame_packet_bytes(stop.to_rsp_body().as_bytes()),
            Self::Text(s) => frame_packet_bytes(s.as_bytes()),
            Self::Binary(raw) => frame_packet_bytes(raw),
            Self::None => Vec::new(),
        }
    }
}

/// Format a `qXfer:features:read:target.xml` slice with GDB `l`/`m` prefix and binary escaping.
#[must_use]
pub fn format_qxfer_chunk(doc: &[u8], offset: usize, length: usize) -> Vec<u8> {
    if offset >= doc.len() {
        return vec![b'l'];
    }
    let end = offset.saturating_add(length).min(doc.len());
    let prefix = if end >= doc.len() { b'l' } else { b'm' };
    let escaped = escape_rsp_binary(&doc[offset..end]);
    let mut out = Vec::with_capacity(1 + escaped.len());
    out.push(prefix);
    out.extend_from_slice(&escaped);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn framing_checksum_ack_nak_interrupt_and_chunked_stream() {
        let mut framer = RspFramer::new();
        let pkt1 = frame_packet("qSupported:swbreak+;hwbreak+");
        let pkt2 = frame_packet("bs");
        let pkt3 = frame_packet("bc");
        let bad = "$g#00";

        let mut stream = Vec::new();
        stream.push(b'+');
        stream.extend_from_slice(pkt1.as_bytes());
        stream.push(RSP_INTERRUPT_BYTE);
        stream.extend_from_slice(pkt2.as_bytes());
        stream.extend_from_slice(bad.as_bytes());
        stream.push(b'-');
        stream.extend_from_slice(pkt3.as_bytes());

        // Feed 3 bytes at a time to stress partial framing boundaries.
        let mut events = Vec::new();
        for chunk in stream.chunks(3) {
            framer.push(chunk);
            while let Some(ev) = framer.next_event() {
                events.push(ev);
            }
        }

        assert_eq!(events.len(), 7);
        assert_eq!(events[0], RspFrameEvent::Ack);
        assert_eq!(
            events[1],
            RspFrameEvent::Packet(b"qSupported:swbreak+;hwbreak+".to_vec())
        );
        assert_eq!(events[2], RspFrameEvent::Interrupt);
        assert_eq!(events[3], RspFrameEvent::Packet(b"bs".to_vec()));
        assert_eq!(
            events[4],
            RspFrameEvent::BadChecksum {
                expected: 0x00,
                actual: b'g'
            }
        );
        assert_eq!(events[5], RspFrameEvent::Nak);
        assert_eq!(events[6], RspFrameEvent::Packet(b"bc".to_vec()));
    }

    #[test]
    fn parse_vcont_reverse_watchpoint_and_memory_commands() {
        assert_eq!(parse_command(b"vCont?").expect("vCont?"), RspCommand::VContQuery);
        assert_eq!(parse_command(b"bs").expect("bs"), RspCommand::ReverseStep);
        assert_eq!(parse_command(b"bc").expect("bc"), RspCommand::ReverseContinue);

        let vcont = parse_command(b"vCont;s:1;r40000000,40000020:p1.1;c:-1").expect("vCont");
        assert_eq!(
            vcont,
            RspCommand::VCont(vec![
                VContAction {
                    kind: VContKind::Step,
                    thread: Some(ThreadId::Specific(1)),
                },
                VContAction {
                    kind: VContKind::RangeStep {
                        start: 0x4000_0000,
                        end: 0x4000_0020,
                    },
                    thread: Some(ThreadId::Specific(1)),
                },
                VContAction {
                    kind: VContKind::Continue,
                    thread: Some(ThreadId::All),
                },
            ])
        );

        // Watchpoints Z2 (write), Z3 (read), Z4 (access), Z1 (hwbreak), Z0 (swbreak).
        assert_eq!(
            parse_command(b"Z2,40004000,8").expect("Z2"),
            RspCommand::InsertBreakpoint {
                kind: BreakpointKind::WriteWatch,
                addr: 0x4000_4000,
                len: 8,
            }
        );
        assert_eq!(
            parse_command(b"Z3,40004008,4").expect("Z3"),
            RspCommand::InsertBreakpoint {
                kind: BreakpointKind::ReadWatch,
                addr: 0x4000_4008,
                len: 4,
            }
        );
        assert_eq!(
            parse_command(b"z4,40004010,10").expect("z4"),
            RspCommand::RemoveBreakpoint {
                kind: BreakpointKind::AccessWatch,
                addr: 0x4000_4010,
                len: 16,
            }
        );
        assert_eq!(
            parse_command(b"Z1,40000010,4;cmds:0").expect("Z1 with suffix"),
            RspCommand::InsertBreakpoint {
                kind: BreakpointKind::Hardware,
                addr: 0x4000_0010,
                len: 4,
            }
        );

        // Escaped binary X write packet containing $, #, }, *.
        let raw_bytes = [0x24u8, 0x23, 0x7d, 0x2a, 0x00, 0xff];
        let mut x_pkt = b"X40004000,6:".to_vec();
        x_pkt.extend_from_slice(&escape_rsp_binary(&raw_bytes));
        assert_eq!(
            parse_command(&x_pkt).expect("X binary write"),
            RspCommand::WriteMemoryBinary {
                addr: 0x4000_4000,
                data: raw_bytes.to_vec(),
            }
        );

        // Monitor command qRcmd,<hex("timeline")>.
        let qrcmd = format!("qRcmd,{}", encode_hex(b"timeline"));
        assert_eq!(
            parse_command(qrcmd.as_bytes()).expect("qRcmd"),
            RspCommand::MonitorCommand("timeline".to_string())
        );

        // RLE expansion: "0*\"1" means '0' followed by ('"'=34 - 29 = 5) more '0's = 6 zeros + '1'.
        assert_eq!(decode_rsp_rle(b"0*\"1").expect("rle"), b"0000001");
        // Protocol delimiters '#' and '$' are forbidden as RLE count bytes per GDB RSP spec.
        assert_eq!(decode_rsp_rle(b"0*#1"), Err(RspError::MalformedPacket));
        assert_eq!(decode_rsp_rle(b"0*$1"), Err(RspError::MalformedPacket));
    }

    #[test]
    fn stop_replies_and_qxfer_format_correctly() {
        assert_eq!(
            StopReply::Watchpoint {
                kind: WatchKind::Write,
                addr: 0x4000_4000,
            }
            .to_rsp_body(),
            "T05watch:40004000;thread:01;"
        );
        assert_eq!(
            StopReply::Watchpoint {
                kind: WatchKind::Read,
                addr: 0x4000_4008,
            }
            .to_rsp_body(),
            "T05rwatch:40004008;thread:01;"
        );
        assert_eq!(
            StopReply::Watchpoint {
                kind: WatchKind::Access,
                addr: 0x4000_4010,
            }
            .to_rsp_body(),
            "T05awatch:40004010;thread:01;"
        );
        assert_eq!(
            StopReply::ReplayLogBegin.to_rsp_body(),
            "T05replaylog:begin;thread:01;"
        );
        assert_eq!(StopReply::HwBreak.to_rsp_body(), "T05hwbreak:;thread:01;");
        assert_eq!(StopReply::SwBreak.to_rsp_body(), "T05swbreak:;thread:01;");

        let doc = b"abcdef";
        assert_eq!(format_qxfer_chunk(doc, 0, 4), b"mabcd");
        assert_eq!(format_qxfer_chunk(doc, 4, 4), b"lef");
        assert_eq!(format_qxfer_chunk(doc, 6, 4), b"l");
    }

    #[test]
    fn rejects_malformed_rsp_packets_and_binary_escape_errors() {
        assert_eq!(parse_command(b""), Err(RspError::MalformedPacket));
        assert_eq!(parse_command(b"m40000000"), Err(RspError::MalformedPacket));
        assert_eq!(parse_command(b"mzzzz,4"), Err(RspError::InvalidNumber));
        assert_eq!(
            parse_command(b"Z9,40000000,4"),
            Err(RspError::InvalidBreakpointKind(9))
        );
        assert_eq!(parse_command(b"Z2,40004000,8,extra"), Err(RspError::MalformedPacket));
        assert_eq!(parse_command(b"vCont;"), Err(RspError::InvalidVContAction));
        assert_eq!(parse_command(b"vCont;z:1"), Err(RspError::InvalidVContAction));
        assert_eq!(parse_command(b"vCont;r4000"), Err(RspError::InvalidVContAction));
        assert_eq!(parse_command(b"M40004000,4:aabb"), Err(RspError::MalformedPacket));
        assert_eq!(parse_command(b"M40004000,1:abc"), Err(RspError::InvalidHex));
        assert_eq!(parse_command(b"X40004000,4:ab"), Err(RspError::MalformedPacket));
        assert_eq!(parse_command(b"X40004000,1:}"), Err(RspError::MalformedPacket));
        assert_eq!(parse_command(b"G123"), Err(RspError::InvalidHex));
        assert_eq!(parse_command(b"P20=123"), Err(RspError::InvalidHex));
        assert_eq!(
            parse_command(b"qSomeUnknownExtension"),
            Ok(RspCommand::Unknown("qSomeUnknownExtension".to_string()))
        );
    }

    #[test]
    fn framer_enforces_hard_cap_drops_oversized_frame_and_resyncs() {
        let mut framer = RspFramer::new();

        // 1. Streaming `$` + 100 KiB payload without `#` must never exceed hard cap and must
        //    emit exactly one `PacketTooLarge` for the dropped frame, then resync cleanly after `#00`.
        framer.push(b"$");
        let chunk = vec![b'a'; 4096];
        let mut oversized_count = 0usize;
        for _ in 0..25 {
            framer.push(&chunk);
            assert!(
                framer.buffered_len() <= RSP_MAX_FRAME_BUFFER_SIZE,
                "framer buffer {} exceeded hard cap {}",
                framer.buffered_len(),
                RSP_MAX_FRAME_BUFFER_SIZE
            );
            while let Some(ev) = framer.next_event() {
                assert_eq!(ev, RspFrameEvent::PacketTooLarge);
                oversized_count += 1;
            }
        }
        assert_eq!(oversized_count, 1);

        // Terminate the dropped oversized frame with `#00`, immediately followed by valid `$g#67`.
        let valid_g = frame_packet("g");
        let mut tail = b"#00".to_vec();
        tail.extend_from_slice(valid_g.as_bytes());
        framer.push(&tail);
        assert_eq!(framer.next_event(), Some(RspFrameEvent::Packet(b"g".to_vec())));
        assert_eq!(framer.next_event(), None);

        // 2. Single-shot push of oversized incomplete frame resynced via `$` (no `#`) before `$bs`.
        let mut burst = vec![b'$'];
        burst.resize(RSP_MAX_FRAME_BUFFER_SIZE + 8192, b'b');
        burst.extend_from_slice(frame_packet("bs").as_bytes());
        framer.push(&burst);
        assert!(framer.buffered_len() <= RSP_MAX_FRAME_BUFFER_SIZE);
        assert_eq!(framer.next_event(), Some(RspFrameEvent::PacketTooLarge));
        assert_eq!(framer.next_event(), Some(RspFrameEvent::Packet(b"bs".to_vec())));
        assert_eq!(framer.next_event(), None);

        // 3. Exact boundary where `#` lands at `RSP_MAX_FRAME_BUFFER_SIZE - 2` (so `#xx` would
        //    push frame length to `cap + 1`) split across two pushes without draining in between.
        let mut edge = vec![b'$'];
        edge.resize(RSP_MAX_FRAME_BUFFER_SIZE - 2, b'c');
        edge.push(b'#');
        framer.push(&edge);
        let mut edge_tail = b"00".to_vec();
        edge_tail.extend_from_slice(frame_packet("bc").as_bytes());
        framer.push(&edge_tail);
        assert!(framer.buffered_len() <= RSP_MAX_FRAME_BUFFER_SIZE);
        assert_eq!(framer.next_event(), Some(RspFrameEvent::PacketTooLarge));
        assert_eq!(framer.next_event(), Some(RspFrameEvent::Packet(b"bc".to_vec())));
        assert_eq!(framer.next_event(), None);

        // 4. Unframed stray garbage flood allocates zero bytes in the framer buffer.
        let garbage = vec![b'X'; 65_536];
        framer.push(&garbage);
        assert_eq!(framer.buffered_len(), 0);
        assert_eq!(framer.next_event(), None);
    }

    #[test]
    fn framer_resyncs_on_intervening_dollar_and_drains_stray_garbage() {
        let mut framer = RspFramer::new();

        // Stray prefix + truncated `$` packets followed by a valid `$g#67`.
        let mut stream = b"noise_prefix$trunc1$trunc2".to_vec();
        stream.extend_from_slice(frame_packet("g").as_bytes());
        framer.push(&stream);
        assert_eq!(framer.next_event(), Some(RspFrameEvent::Packet(b"g".to_vec())));
        assert_eq!(framer.next_event(), None);

        // Truncated checksums interrupted by `$` must preserve the newer valid packet.
        let mut truncated_csum = b"$bad#1".to_vec();
        truncated_csum.extend_from_slice(frame_packet("bs").as_bytes());
        truncated_csum.extend_from_slice(b"$bad2#");
        truncated_csum.extend_from_slice(frame_packet("bc").as_bytes());
        framer.push(&truncated_csum);

        assert!(matches!(
            framer.next_event(),
            Some(RspFrameEvent::BadChecksum { expected: 0, .. })
        ));
        assert_eq!(framer.next_event(), Some(RspFrameEvent::Packet(b"bs".to_vec())));
        assert!(matches!(
            framer.next_event(),
            Some(RspFrameEvent::BadChecksum { expected: 0, .. })
        ));
        assert_eq!(framer.next_event(), Some(RspFrameEvent::Packet(b"bc".to_vec())));
        assert_eq!(framer.next_event(), None);

        // Large stray garbage block followed by valid packet drains in O(N).
        let mut noisy = vec![b'!'; 16_384];
        noisy.extend_from_slice(frame_packet("?").as_bytes());
        framer.push(&noisy);
        assert_eq!(framer.next_event(), Some(RspFrameEvent::Packet(b"?".to_vec())));
        assert_eq!(framer.next_event(), None);
    }

    #[test]
    fn push_partial_preserves_near_cap_checksum_completion_and_pipelined_packets() {
        let mut framer = RspFramer::new();
        // Exact maximum-size valid packet: `$` + (cap - 4) payload bytes + `#` + 2-byte checksum.
        let payload = vec![b'a'; RSP_MAX_FRAME_BUFFER_SIZE - 4];
        let full_pkt = frame_packet_bytes(&payload);
        assert_eq!(full_pkt.len(), RSP_MAX_FRAME_BUFFER_SIZE);

        // 1. Split right after `#` (leaving avail == 2), then deliver checksum + pipelined `$g#67`.
        let split_at = full_pkt.len() - 2;
        assert_eq!(framer.push_partial(&full_pkt[..split_at]), split_at);
        assert_eq!(framer.next_event(), None);

        let mut chunk2 = full_pkt[split_at..].to_vec();
        chunk2.extend_from_slice(frame_packet("g").as_bytes());
        let mut rem = chunk2.as_slice();
        let mut events = Vec::new();
        while !rem.is_empty() {
            let n = framer.push_partial(rem);
            assert!(n > 0, "push_partial must make forward progress");
            rem = &rem[n..];
            while let Some(ev) = framer.next_event() {
                events.push(ev);
            }
        }
        assert_eq!(events.len(), 2);
        assert_eq!(events[0], RspFrameEvent::Packet(payload.clone()));
        assert_eq!(events[1], RspFrameEvent::Packet(b"g".to_vec()));

        // 2. Split mid-payload before `#`, then finish Packet 1 + pipeline Packet 2 in one chunk.
        let mid = full_pkt.len() - 12;
        assert_eq!(framer.push_partial(&full_pkt[..mid]), mid);
        assert_eq!(framer.next_event(), None);
        let mut tail = full_pkt[mid..].to_vec();
        tail.extend_from_slice(frame_packet("qC").as_bytes());
        let mut rem2 = tail.as_slice();
        let mut events2 = Vec::new();
        while !rem2.is_empty() {
            let n = framer.push_partial(rem2);
            assert!(n > 0);
            rem2 = &rem2[n..];
            while let Some(ev) = framer.next_event() {
                events2.push(ev);
            }
        }
        assert_eq!(events2.len(), 2);
        assert_eq!(events2[0], RspFrameEvent::Packet(payload));
        assert_eq!(events2[1], RspFrameEvent::Packet(b"qC".to_vec()));

        // 3. Interrupting `$` right after `#` at near-cap boundary emits BadChecksum and resyncs.
        assert_eq!(framer.push_partial(&full_pkt[..split_at]), split_at);
        let resync = frame_packet("bs");
        let mut rem3 = resync.as_bytes();
        let mut events3 = Vec::new();
        while !rem3.is_empty() {
            let n = framer.push_partial(rem3);
            assert!(n > 0);
            rem3 = &rem3[n..];
            while let Some(ev) = framer.next_event() {
                events3.push(ev);
            }
        }
        assert_eq!(events3.len(), 2);
        assert!(matches!(
            events3[0],
            RspFrameEvent::BadChecksum { expected: 0, .. }
        ));
        assert_eq!(events3[1], RspFrameEvent::Packet(b"bs".to_vec()));
    }
}
