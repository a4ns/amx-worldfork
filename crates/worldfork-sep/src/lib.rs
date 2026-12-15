//! F11 AMX-WorldFork Snapshot BLAKE3 Merkle MAC & `sep-trustd` Attestation Bridge.
//!
//! Combines:
//! - [`blake3`]: Zero-dependency, specification-exact pure-Rust BLAKE3 hash / keyed MAC / KDF.
//! - [`sep_mac`]: Deterministic `16 KiB` page-granularity keyed BLAKE3 Merkle MAC over KVM guest
//!   dirty snapshots (`cow-fork`'s `1 KiB` [`cow_fork::DirtyBitmap`] + `KVM_MEM_READONLY` weight
//!   slab binding + `O(log N)` [`PageInclusionProof`] single-page proofs).
//! - [`trustd`]: Clean `AF_UNIX` `SOCK_SEQPACKET` client matching live `sep-trustd.service`
//!   framing (`OP_STATUS`, Touch-ID `SEP_KEY_UNSEAL` via `OP_UNSEAL_CAP`, Touch-ID `SEP_KEY_SIGN`
//!   via `OP_SIGN_OUTCOME` under `DOMAIN_F11_VMSNAP = 2`, `OP_CHECKOUT_SECRET`, `OP_CANCEL`).
//! - [`SnapshotAttestationBridge`]: End-to-end unseal -> seal -> Touch-ID commit attestation
//!   and constant-time post-rewind MAC verification.

pub mod blake3;
pub mod sep_mac;
pub mod trustd;

use core::fmt;

use cow_fork::{DirtyBitmap, GuestMemoryArena, SnapshotId};

pub use blake3::{Hasher as Blake3Hasher, KEY_LEN, OUT_LEN, ct_eq_32, derive_key, hash, hex_encode, keyed_hash};
pub use sep_mac::{
    DirtyPageRef, MAC_KEY_KDF_CONTEXT, MAX_UNSEALED_SECRET_LEN, MacKey, PageInclusionProof,
    ProofStep, SepMacError, SnapshotMac, SnapshotMerkleMac, SnapshotMerkleTree, SnapshotMetadata,
    compute_readonly_weights_hash, hash_dirty_bitmap,
};
pub use trustd::{
    DEFAULT_RPC_TIMEOUT, DEFAULT_TRUSTD_SOCK, DOMAIN_F9_COMMIT, DOMAIN_F11_VMSNAP,
    DOMAIN_F23_ARTIFACT, DerSignature, LoopbackTrustdListener, OP_CANCEL, OP_CHECKOUT_SECRET,
    OP_SIGN_OUTCOME, OP_STATUS, OP_UNSEAL_CAP, SEP_KEY_DIGEST_LEN, SEP_KEY_IFACE_VERSION,
    SEP_KEY_PUB_LEN, SEP_KEY_SEALED_MAX, SEP_KEY_SECRET_MAX, SEP_KEY_SIG_MAX, SUMMARY_MAX_LEN,
    SepTrustdClient, SignOutcomeReq, SignOutcomeResp, StatusPayload, TRUSTD_MAX_FRAME_LEN,
    TRUSTD_PROTO_MAGIC, TRUSTD_PROTO_VERSION, TrustReqHeader, TrustRespHeader, TrustdError,
    UnsealedSecret, encode_summary_utf8, recv_req_frame, send_resp_frame, socketpair_seqpacket,
    wire_struct_bytes,
};

/// Errors produced by end-to-end [`SnapshotAttestationBridge`] operations.
#[derive(Debug)]
pub enum BridgeError {
    Mac(SepMacError),
    Trustd(TrustdError),
    /// Touch-ID biometry is currently locked out in the SEP (`lockout_locked != 0`).
    BiometryLockedOut { flags: u32 },
    /// `sep-trustd` reported an unsupported `/dev/sep-key` kernel ABI version (`< 4`).
    UnsupportedSepAbi { actual: u32, minimum: u32 },
    /// Attested commit record failed domain or signature framing validation.
    InvalidAttestation(&'static str),
}

impl From<SepMacError> for BridgeError {
    #[inline]
    fn from(err: SepMacError) -> Self {
        Self::Mac(err)
    }
}

impl From<TrustdError> for BridgeError {
    #[inline]
    fn from(err: TrustdError) -> Self {
        Self::Trustd(err)
    }
}

impl fmt::Display for BridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Mac(err) => write!(f, "snapshot Merkle MAC error: {err}"),
            Self::Trustd(err) => write!(f, "sep-trustd bridge error: {err}"),
            Self::BiometryLockedOut { flags } => {
                write!(f, "SEP Touch-ID biometry locked out (flags=0x{flags:x})")
            }
            Self::UnsupportedSepAbi { actual, minimum } => {
                write!(f, "unsupported SEP ABI v{actual} (need v{minimum}+)")
            }
            Self::InvalidAttestation(reason) => {
                write!(f, "invalid snapshot attestation record: {reason}")
            }
        }
    }
}

impl std::error::Error for BridgeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Mac(err) => Some(err),
            Self::Trustd(err) => Some(err),
            _ => None,
        }
    }
}

/// Complete Touch-ID attested F11 KVM snapshot commitment returned by
/// [`SnapshotAttestationBridge::attest_dirty_snapshot`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttestedSnapshotCommit {
    /// Deterministic `16 KiB` BLAKE3 Merkle MAC over the guest dirty snapshot.
    pub mac: SnapshotMac,
    /// Signing domain separator enforced on the wire (always [`DOMAIN_F11_VMSNAP`]).
    pub domain_sep: u8,
    /// `/dev/sep-key` interface version reported by `sep-trustd` during preflight.
    pub sep_abi_ver: u32,
    /// Pinned uncompressed SEC1 P-256 public key (`65 B`) reported by `sep-trustd`.
    pub signer_pubkey: [u8; SEP_KEY_PUB_LEN],
    /// Hardware ECDSA P-256 DER signature over `mac.attestation_digest` (`SEP_KEY_SIGN`).
    pub signature_der: DerSignature,
}

/// High-level coordinator pairing `16 KiB` BLAKE3 Merkle MAC sealing with `sep-trustd`
/// Touch-ID `SEP_KEY_UNSEAL` and `SEP_KEY_SIGN` RPCs.
pub struct SnapshotAttestationBridge;

impl SnapshotAttestationBridge {
    /// Preflights `sep-trustd` via `OP_STATUS`, rejecting locked biometry or legacy ABI versions.
    pub fn preflight_status(client: &SepTrustdClient) -> Result<StatusPayload, BridgeError> {
        let st = client.status()?;
        if st.abi_ver < SEP_KEY_IFACE_VERSION {
            return Err(BridgeError::UnsupportedSepAbi {
                actual: st.abi_ver,
                minimum: SEP_KEY_IFACE_VERSION,
            });
        }
        if st.lockout_locked != 0 {
            return Err(BridgeError::BiometryLockedOut {
                flags: st.lockout_flags,
            });
        }
        Ok(st)
    }

    /// Unseals a Touch-ID-protected capability blob (`OP_UNSEAL_CAP` -> `SEP_KEY_UNSEAL`)
    /// and derives a volatile-zeroized 256-bit [`MacKey`] for F11 snapshot Merkle MACs.
    pub fn unseal_snapshot_key(
        client: &SepTrustdClient,
        sealed_blob: &[u8],
        timeout_ms: u32,
    ) -> Result<MacKey, BridgeError> {
        let _ = Self::preflight_status(client)?;
        let secret = client.unseal_cap(sealed_blob, timeout_ms)?;
        let key = MacKey::from_unsealed_secret(secret.as_slice())?;
        drop(secret);
        Ok(key)
    }

    /// Seals the dirty `16 KiB` pages in `arena` indicated by `dirty_bitmap`, then requests a
    /// blocking Touch-ID `SEP_KEY_SIGN` commit signature (`OP_SIGN_OUTCOME`, `DOMAIN_F11_VMSNAP`).
    pub fn attest_dirty_snapshot(
        client: &SepTrustdClient,
        key: &MacKey,
        arena: &GuestMemoryArena,
        dirty_bitmap: &DirtyBitmap,
        metadata: SnapshotMetadata,
        timeout_ms: u32,
    ) -> Result<AttestedSnapshotCommit, BridgeError> {
        let st = Self::preflight_status(client)?;
        let mac = SnapshotMerkleMac::seal_arena_with_bitmap(key, arena, dirty_bitmap, metadata)?;
        let summary = mac.summary_line();
        let signature_der =
            client.sign_snapshot_commit(mac.attestation_digest, &summary, timeout_ms)?;
        Ok(AttestedSnapshotCommit {
            mac,
            domain_sep: DOMAIN_F11_VMSNAP,
            sep_abi_ver: st.abi_ver,
            signer_pubkey: st.bio_pub_key,
            signature_der,
        })
    }

    /// Ergonomic wrapper sealing `arena.cow_ram().dirty_bitmap()` and requesting Touch-ID
    /// commit attestation in one call.
    #[allow(clippy::too_many_arguments)]
    pub fn attest_arena_dirty(
        client: &SepTrustdClient,
        key: &MacKey,
        arena: &GuestMemoryArena,
        snapshot_id: SnapshotId,
        parent_id: Option<SnapshotId>,
        generation: u64,
        nonce_128b: [u8; 16],
        timeout_ms: u32,
    ) -> Result<AttestedSnapshotCommit, BridgeError> {
        let bitmap = *arena.cow_ram().dirty_bitmap();
        let metadata = SnapshotMetadata::from_arena(
            arena,
            &bitmap,
            snapshot_id,
            parent_id,
            generation,
            nonce_128b,
        );
        Self::attest_dirty_snapshot(client, key, arena, &bitmap, metadata, timeout_ms)
    }

    /// Verifies domain metadata, signature framing, RO weight slab hash, and constant-time
    /// `16 KiB` BLAKE3 Merkle MAC of an [`AttestedSnapshotCommit`] against live guest RAM.
    pub fn verify_attested_snapshot(
        key: &MacKey,
        arena: &GuestMemoryArena,
        dirty_bitmap: &DirtyBitmap,
        commit: &AttestedSnapshotCommit,
    ) -> Result<(), BridgeError> {
        if commit.domain_sep != DOMAIN_F11_VMSNAP {
            return Err(BridgeError::InvalidAttestation(
                "commit domain_sep is not DOMAIN_F11_VMSNAP",
            ));
        }
        if commit.sep_abi_ver < SEP_KEY_IFACE_VERSION {
            return Err(BridgeError::UnsupportedSepAbi {
                actual: commit.sep_abi_ver,
                minimum: SEP_KEY_IFACE_VERSION,
            });
        }
        if commit.signature_der.len == 0 || commit.signature_der.len > SEP_KEY_SIG_MAX {
            return Err(BridgeError::InvalidAttestation(
                "missing or out-of-range DER signature",
            ));
        }
        SnapshotMerkleMac::verify_arena(key, arena, dirty_bitmap, &commit.mac)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::os::fd::AsRawFd;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::thread;
    use std::time::Duration;

    use cow_fork::{PAGE_SIZE, ReadOnlyWeightSlab, SnapshotTree};

    use super::*;

    static BRIDGE_SOCK_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_bridge_sock(tag: &str) -> std::path::PathBuf {
        let seq = BRIDGE_SOCK_SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("wf-bridge-{tag}-{}-{seq}.sock", std::process::id()))
    }

    fn fill_page(buf: &mut [u8; PAGE_SIZE], seed: u64) {
        let mut x = seed ^ 0xA5A5_5A5A_F110_2026;
        let (chunks, _) = buf.as_chunks_mut::<8>();
        for chunk in chunks {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            *chunk = x.to_le_bytes();
        }
    }

    #[test]
    fn end_to_end_unseal_merkle_mac_commit_attestation_and_rewind_recovery() {
        let sock_path = temp_bridge_sock("e2e");
        let listener = LoopbackTrustdListener::bind(&sock_path).expect("bind mock sep-trustd");

        let sealed_blob = b"mock-ecies-sealed-f11-key-handle-blob";
        let unsealed_secret = b"f11-touchid-unsealed-ephemeral-32b-secret!";
        let mock_pubkey = [0x04u8; SEP_KEY_PUB_LEN];
        let mock_der_sig = [0x30u8, 0x06, 0x02, 0x01, 0x2A, 0x02, 0x01, 0x7F];

        let server = thread::spawn(move || {
            let conn = listener.accept().expect("accept");
            let fd = conn.as_raw_fd();

            let status = StatusPayload {
                abi_ver: SEP_KEY_IFACE_VERSION,
                lockout_flags: 0,
                lockout_locked: 0,
                kek_unlocked: 1,
                bio_pub_key: mock_pubkey,
                _pad: [0u8; 2],
            };

            // 1. Preflight OP_STATUS before OP_UNSEAL_CAP
            let (hdr, _) = recv_req_frame(fd).expect("recv").expect("status1");
            assert_eq!(hdr.op, OP_STATUS);
            send_resp_frame(fd, 0, wire_struct_bytes(&status)).expect("resp status1");

            // 2. OP_UNSEAL_CAP (SEP_KEY_UNSEAL)
            let (hdr, payload) = recv_req_frame(fd).expect("recv").expect("unseal");
            assert_eq!(hdr.op, OP_UNSEAL_CAP);
            assert_eq!(payload, sealed_blob);
            send_resp_frame(fd, 0, unsealed_secret).expect("resp unseal");

            // 3. Preflight OP_STATUS before OP_SIGN_OUTCOME
            let (hdr, _) = recv_req_frame(fd).expect("recv").expect("status2");
            assert_eq!(hdr.op, OP_STATUS);
            send_resp_frame(fd, 0, wire_struct_bytes(&status)).expect("resp status2");

            // 4. OP_SIGN_OUTCOME (SEP_KEY_SIGN with DOMAIN_F11_VMSNAP)
            let (hdr, payload) = recv_req_frame(fd).expect("recv").expect("sign");
            assert_eq!(hdr.op, OP_SIGN_OUTCOME);
            assert_eq!(payload.len(), core::mem::size_of::<SignOutcomeReq>());
            let req = unsafe { core::ptr::read_unaligned(payload.as_ptr().cast::<SignOutcomeReq>()) };
            assert_eq!(req.domain_sep, DOMAIN_F11_VMSNAP);
            assert_eq!(req.timeout_ms, 8_000);
            let nul = req
                .summary_utf8
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(req.summary_utf8.len());
            let summary = core::str::from_utf8(&req.summary_utf8[..nul]).expect("utf8 summary");
            assert!(summary.contains("f11-snap#1"));
            assert!(summary.contains("dirty=5p(80KiB)"));

            let mut resp = SignOutcomeResp {
                sig_len: mock_der_sig.len() as u32,
                signature: [0u8; SEP_KEY_SIG_MAX],
            };
            resp.signature[..mock_der_sig.len()].copy_from_slice(&mock_der_sig);
            send_resp_frame(fd, 0, wire_struct_bytes(&resp)).expect("resp sign");
            req.digest_h
        });

        // Client side: connect over real AF_UNIX SOCK_SEQPACKET socket.
        let client = SepTrustdClient::connect(&sock_path, Duration::from_secs(2)).expect("connect");
        let mac_key =
            SnapshotAttestationBridge::unseal_snapshot_key(&client, sealed_blob, 5_000)
                .expect("unseal_snapshot_key");

        // Build a KVM arena with shared RO weights and 5 dirty 16 KiB pages.
        let weights = Arc::new(
            ReadOnlyWeightSlab::from_bytes(&[0x5Au8; 4 * PAGE_SIZE]).expect("weights"),
        );
        let mut arena = GuestMemoryArena::new(64 * PAGE_SIZE).expect("arena");
        arena
            .attach_default_weights(weights)
            .expect("attach weights");

        let mut page = [0u8; PAGE_SIZE];
        fill_page(&mut page, 10);
        arena.cow_ram_mut().write_page(0, &page).expect("base page");
        let mut snap_tree = SnapshotTree::from_arena(&mut arena).expect("snapshot tree");

        for (i, &pidx) in [1usize, 2, 7, 19, 63].iter().enumerate() {
            fill_page(&mut page, 100 + i as u64);
            arena.cow_ram_mut().write_page(pidx, &page).expect("dirty write");
        }
        let dirty_bm = *arena.cow_ram().dirty_bitmap();

        let commit = SnapshotAttestationBridge::attest_arena_dirty(
            &client,
            &mac_key,
            &arena,
            SnapshotId(1),
            Some(snap_tree.root()),
            42,
            [0xABu8; 16],
            8_000,
        )
        .expect("attest_arena_dirty");

        let signed_digest = server.join().expect("mock daemon");
        assert_eq!(signed_digest, commit.mac.attestation_digest);
        assert_eq!(commit.domain_sep, DOMAIN_F11_VMSNAP);
        assert_eq!(commit.signer_pubkey, mock_pubkey);
        assert_eq!(commit.signature_der.as_slice(), &mock_der_sig);
        assert!(commit.signature_der.is_plausible_ecdsa_der());

        // Capture delta into SnapshotTree, verify intact, tamper, verify failure, rewind, verify ok.
        let s1 = snap_tree
            .capture_delta(snap_tree.root(), &mut arena)
            .expect("capture_delta");
        SnapshotAttestationBridge::verify_attested_snapshot(&mac_key, &arena, &dirty_bm, &commit)
            .expect("verify intact");

        arena
            .cow_ram_mut()
            .write_bytes(19 * PAGE_SIZE + 123, b"TAMPERED")
            .expect("tamper");
        assert!(matches!(
            SnapshotAttestationBridge::verify_attested_snapshot(
                &mac_key, &arena, &dirty_bm, &commit
            ),
            Err(BridgeError::Mac(SepMacError::MacMismatch))
        ));

        snap_tree
            .rewind_in_place(&mut arena, s1, s1)
            .expect("rewind to s1");
        SnapshotAttestationBridge::verify_attested_snapshot(&mac_key, &arena, &dirty_bm, &commit)
            .expect("verify post-rewind");

        // Reject domain_sep spoofing and empty signature framing.
        let mut wrong_domain = commit.clone();
        wrong_domain.domain_sep = DOMAIN_F9_COMMIT;
        assert!(matches!(
            SnapshotAttestationBridge::verify_attested_snapshot(
                &mac_key,
                &arena,
                &dirty_bm,
                &wrong_domain
            ),
            Err(BridgeError::InvalidAttestation(_))
        ));

        let mut empty_sig = commit;
        empty_sig.signature_der.len = 0;
        assert!(matches!(
            SnapshotAttestationBridge::verify_attested_snapshot(
                &mac_key,
                &arena,
                &dirty_bm,
                &empty_sig
            ),
            Err(BridgeError::InvalidAttestation(_))
        ));
    }

    #[test]
    fn lockout_and_legacy_abi_fail_fast_before_touch_id_rpcs() {
        // 1. Biometry locked out -> fails at preflight OP_STATUS without sending OP_UNSEAL_CAP.
        let (c_fd, s_fd) = socketpair_seqpacket().expect("socketpair");
        let server = thread::spawn(move || {
            let sfd = s_fd.as_raw_fd();
            let (hdr, _) = recv_req_frame(sfd).expect("recv").expect("status");
            assert_eq!(hdr.op, OP_STATUS);
            let locked = StatusPayload {
                abi_ver: SEP_KEY_IFACE_VERSION,
                lockout_flags: 0x04, // FAILED_ATTEMPTS
                lockout_locked: 1,
                kek_unlocked: 0,
                bio_pub_key: [0u8; SEP_KEY_PUB_LEN],
                _pad: [0u8; 2],
            };
            send_resp_frame(sfd, 0, wire_struct_bytes(&locked)).expect("send locked");
            // Client must NOT send a second request; connection closes cleanly.
            assert!(recv_req_frame(sfd).expect("eof check").is_none());
        });

        let client = SepTrustdClient::from_fd(c_fd, Duration::from_secs(2)).expect("client");
        let err = SnapshotAttestationBridge::unseal_snapshot_key(&client, b"sealed", 5_000)
            .expect_err("locked out must fail");
        assert!(matches!(err, BridgeError::BiometryLockedOut { flags: 0x04 }));
        drop(client);
        server.join().expect("server");

        // 2. Legacy ABI version (< 4) rejected cleanly.
        let (c2_fd, s2_fd) = socketpair_seqpacket().expect("socketpair2");
        let server2 = thread::spawn(move || {
            let sfd = s2_fd.as_raw_fd();
            let _ = recv_req_frame(sfd);
            let legacy = StatusPayload {
                abi_ver: 3,
                lockout_flags: 0,
                lockout_locked: 0,
                kek_unlocked: 0,
                bio_pub_key: [0u8; SEP_KEY_PUB_LEN],
                _pad: [0u8; 2],
            };
            send_resp_frame(sfd, 0, wire_struct_bytes(&legacy)).expect("send legacy");
        });

        let c2 = SepTrustdClient::from_fd(c2_fd, Duration::from_secs(2)).expect("c2");
        let err2 = SnapshotAttestationBridge::preflight_status(&c2).expect_err("legacy abi");
        assert!(matches!(
            err2,
            BridgeError::UnsupportedSepAbi {
                actual: 3,
                minimum: 4
            }
        ));
        server2.join().expect("server2");
    }
}
