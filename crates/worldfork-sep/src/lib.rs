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
pub mod p256;
pub mod sep_mac;
pub mod sha256;
pub mod trustd;

use core::fmt;

use cow_fork::{DirtyBitmap, GuestMemoryArena, SnapshotId};

pub use blake3::{Hasher as Blake3Hasher, KEY_LEN, OUT_LEN, ct_eq_32, derive_key, hash, hex_encode, keyed_hash};
pub use p256::{
    P256_DER_SIG_MAX, P256_PUBKEY_LEN, P256Error, parse_p256_der_signature, validate_p256_pubkey,
    verify_p256_ecdsa_der,
};
pub use sep_mac::{
    DirtyPageRef, MAC_KEY_KDF_CONTEXT, MAX_UNSEALED_SECRET_LEN, MacKey, PageInclusionProof,
    ProofStep, SepMacError, SnapshotMac, SnapshotMerkleMac, SnapshotMerkleTree, SnapshotMetadata,
    compute_readonly_weights_hash, hash_dirty_bitmap,
};
pub use sha256::{Sha256, sha256_bytes};
pub use trustd::{
    DEFAULT_RPC_TIMEOUT, DEFAULT_TRUSTD_SOCK, DOMAIN_F9_COMMIT, DOMAIN_F11_VMSNAP,
    DOMAIN_F21_VEROGLASS, DOMAIN_F23_ARTIFACT, DOMAIN_SSH_AGENT, DerSignature,
    LoopbackTrustdListener, OP_CANCEL, OP_CHECKOUT_SECRET, OP_SIGN_OUTCOME, OP_STATUS,
    OP_UNSEAL_CAP, SEP_KEY_DIGEST_LEN, SEP_KEY_IFACE_VERSION, SEP_KEY_PUB_LEN, SEP_KEY_SEALED_MAX,
    SEP_KEY_SECRET_MAX, SEP_KEY_SIG_MAX, SUMMARY_MAX_LEN, SepTrustdClient, SignOutcomeReq,
    SignOutcomeResp, StatusPayload, TRUSTD_MAX_FRAME_LEN, TRUSTD_PROTO_MAGIC, TRUSTD_PROTO_VERSION,
    TrustReqHeader, TrustRespHeader, TrustdError, UnsealedSecret, WirePod, encode_summary_utf8,
    recv_req_frame, send_resp_frame, socketpair_seqpacket, wire_struct_bytes,
};

/// Computes the canonical `sep-trustd` domain-separated attestation signing digest
/// `SHA-256([domain_sep] || digest_h)` (exact 33-byte preimage) signed by `sep-trustd`
/// under `commit_key` domains (`DOMAIN_F9_COMMIT=1`, `DOMAIN_F11_VMSNAP=2`,
/// `DOMAIN_F23_ARTIFACT=3`, `DOMAIN_F21_VEROGLASS=5`).
#[must_use]
pub fn domain_separated_attestation_digest(
    domain_sep: u8,
    digest_h: &[u8; SEP_KEY_DIGEST_LEN],
) -> [u8; SEP_KEY_DIGEST_LEN] {
    let mut preimage = [0u8; 1 + SEP_KEY_DIGEST_LEN];
    preimage[0] = domain_sep;
    preimage[1..].copy_from_slice(digest_h);
    sha256::sha256_bytes(&preimage)
}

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
    /// Hardware ECDSA P-256 DER signature over
    /// `SHA-256([domain_sep] || mac.attestation_digest)` (`SEP_KEY_SIGN`).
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

    /// Verifies domain metadata, pinned SEP P-256 public key (constant-time), canonical
    /// ASN.1 DER ECDSA P-256 signature over `SHA-256([commit.domain_sep] || commit.mac.attestation_digest)`,
    /// RO weight slab hash, and constant-time `16 KiB` BLAKE3 Merkle MAC of an
    /// [`AttestedSnapshotCommit`] against live guest RAM.
    pub fn verify_attested_snapshot(
        key: &MacKey,
        arena: &GuestMemoryArena,
        dirty_bitmap: &DirtyBitmap,
        commit: &AttestedSnapshotCommit,
        expected_pubkey: &[u8; SEP_KEY_PUB_LEN],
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
        if !ct_eq_pubkey(&commit.signer_pubkey, expected_pubkey) {
            return Err(BridgeError::InvalidAttestation(
                "commit signer_pubkey does not match pinned SEP public key",
            ));
        }
        if commit.signature_der.len == 0
            || commit.signature_der.len > SEP_KEY_SIG_MAX
            || !commit.signature_der.is_plausible_ecdsa_der()
        {
            return Err(BridgeError::InvalidAttestation(
                "missing or malformed ASN.1 DER ECDSA P-256 signature",
            ));
        }
        let signed_digest =
            domain_separated_attestation_digest(commit.domain_sep, &commit.mac.attestation_digest);
        p256::verify_p256_ecdsa_der(
            expected_pubkey,
            &signed_digest,
            commit.signature_der.as_slice(),
        )
        .map_err(|err| match err {
            P256Error::InvalidPublicKey(msg) | P256Error::InvalidDerSignature(msg) => {
                BridgeError::InvalidAttestation(msg)
            }
            P256Error::PointNotOnCurve => {
                BridgeError::InvalidAttestation("pinned SEP public key is not on NIST P-256")
            }
            P256Error::SignatureVerificationFailed => BridgeError::InvalidAttestation(
                "ECDSA P-256 signature verification failed over domain-separated attestation_digest",
            ),
        })?;
        SnapshotMerkleMac::verify_arena(key, arena, dirty_bitmap, &commit.mac)?;
        Ok(())
    }
}

#[inline]
fn ct_eq_pubkey(a: &[u8; SEP_KEY_PUB_LEN], b: &[u8; SEP_KEY_PUB_LEN]) -> bool {
    let mut diff: u8 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    core::hint::black_box(diff) == 0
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
        let test_priv = [0x33u8; 32];
        let test_nonce = [0x44u8; 32];
        let mock_pubkey = p256::test_signer::pubkey_from_scalar(&test_priv);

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

            // Match live `sep-trustd::broker::domain_separated_attestation_digest`:
            // sign `SHA-256([req.domain_sep] || req.digest_h)` (exact 33-byte preimage).
            let dom_digest = domain_separated_attestation_digest(req.domain_sep, &req.digest_h);
            let der_sig =
                p256::test_signer::sign_der_with_nonce(&test_priv, &test_nonce, &dom_digest);
            let mut resp = SignOutcomeResp {
                sig_len: der_sig.len() as u32,
                signature: [0u8; SEP_KEY_SIG_MAX],
            };
            resp.signature[..der_sig.len()].copy_from_slice(&der_sig);
            send_resp_frame(fd, 0, wire_struct_bytes(&resp)).expect("resp sign");
            (req.digest_h, der_sig)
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

        let (signed_digest, expected_der_sig) = server.join().expect("mock daemon");
        assert_eq!(signed_digest, commit.mac.attestation_digest);
        assert_eq!(commit.domain_sep, DOMAIN_F11_VMSNAP);
        assert_eq!(commit.signer_pubkey, mock_pubkey);
        assert_eq!(commit.signature_der.as_slice(), expected_der_sig.as_slice());
        assert!(commit.signature_der.is_plausible_ecdsa_der());

        // Capture delta into SnapshotTree, verify intact, tamper, verify failure, rewind, verify ok.
        let s1 = snap_tree
            .capture_delta(snap_tree.root(), &mut arena)
            .expect("capture_delta");
        SnapshotAttestationBridge::verify_attested_snapshot(
            &mac_key,
            &arena,
            &dirty_bm,
            &commit,
            &mock_pubkey,
        )
        .expect("verify intact");

        arena
            .cow_ram_mut()
            .write_bytes(19 * PAGE_SIZE + 123, b"TAMPERED")
            .expect("tamper");
        assert!(matches!(
            SnapshotAttestationBridge::verify_attested_snapshot(
                &mac_key,
                &arena,
                &dirty_bm,
                &commit,
                &mock_pubkey,
            ),
            Err(BridgeError::Mac(SepMacError::MacMismatch))
        ));

        snap_tree
            .rewind_in_place(&mut arena, s1, s1)
            .expect("rewind to s1");
        SnapshotAttestationBridge::verify_attested_snapshot(
            &mac_key,
            &arena,
            &dirty_bm,
            &commit,
            &mock_pubkey,
        )
        .expect("verify post-rewind");

        // Reject domain_sep spoofing, empty/garbage signature, wrong pinned pubkey, and forged ECDSA sig.
        let mut wrong_domain = commit.clone();
        wrong_domain.domain_sep = DOMAIN_F9_COMMIT;
        assert!(matches!(
            SnapshotAttestationBridge::verify_attested_snapshot(
                &mac_key,
                &arena,
                &dirty_bm,
                &wrong_domain,
                &mock_pubkey,
            ),
            Err(BridgeError::InvalidAttestation(_))
        ));

        let mut garbage_sig_zero_pub = commit.clone();
        garbage_sig_zero_pub.signer_pubkey = [0u8; SEP_KEY_PUB_LEN];
        garbage_sig_zero_pub.signature_der = DerSignature {
            bytes: [0u8; SEP_KEY_SIG_MAX],
            len: 1,
        };
        assert!(matches!(
            SnapshotAttestationBridge::verify_attested_snapshot(
                &mac_key,
                &arena,
                &dirty_bm,
                &garbage_sig_zero_pub,
                &[0u8; SEP_KEY_PUB_LEN],
            ),
            Err(BridgeError::InvalidAttestation(_))
        ));

        let other_priv = [0x55u8; 32];
        let other_pubkey = p256::test_signer::pubkey_from_scalar(&other_priv);
        assert!(matches!(
            SnapshotAttestationBridge::verify_attested_snapshot(
                &mac_key,
                &arena,
                &dirty_bm,
                &commit,
                &other_pubkey,
            ),
            Err(BridgeError::InvalidAttestation(_))
        ));

        // Valid DER signature created by a different private key over the domain-separated digest
        // must fail ECDSA verification.
        let mut wrong_key_sig = commit.clone();
        let dom_digest =
            domain_separated_attestation_digest(commit.domain_sep, &commit.mac.attestation_digest);
        let forged_der =
            p256::test_signer::sign_der_with_nonce(&other_priv, &test_nonce, &dom_digest);
        wrong_key_sig.signature_der = DerSignature {
            bytes: [0u8; SEP_KEY_SIG_MAX],
            len: forged_der.len(),
        };
        wrong_key_sig.signature_der.bytes[..forged_der.len()].copy_from_slice(&forged_der);
        assert!(matches!(
            SnapshotAttestationBridge::verify_attested_snapshot(
                &mac_key,
                &arena,
                &dirty_bm,
                &wrong_key_sig,
                &mock_pubkey,
            ),
            Err(BridgeError::InvalidAttestation(_))
        ));

        // Signature over RAW `attestation_digest` (without `SHA-256([DOMAIN_F11_VMSNAP] || digest)`)
        // MUST fail verification (enforces live `sep-trustd` wire parity).
        let mut raw_digest_sig = commit.clone();
        let raw_der = p256::test_signer::sign_der_with_nonce(
            &test_priv,
            &test_nonce,
            &commit.mac.attestation_digest,
        );
        raw_digest_sig.signature_der = DerSignature {
            bytes: [0u8; SEP_KEY_SIG_MAX],
            len: raw_der.len(),
        };
        raw_digest_sig.signature_der.bytes[..raw_der.len()].copy_from_slice(&raw_der);
        assert!(matches!(
            SnapshotAttestationBridge::verify_attested_snapshot(
                &mac_key,
                &arena,
                &dirty_bm,
                &raw_digest_sig,
                &mock_pubkey,
            ),
            Err(BridgeError::InvalidAttestation(_))
        ));

        // Signature computed under a different domain separator (`DOMAIN_F9_COMMIT`) inside
        // SHA-256 MUST fail even when `commit.domain_sep` claims `DOMAIN_F11_VMSNAP`.
        let mut cross_domain_sig = commit.clone();
        let f9_digest =
            domain_separated_attestation_digest(DOMAIN_F9_COMMIT, &commit.mac.attestation_digest);
        let f9_der = p256::test_signer::sign_der_with_nonce(&test_priv, &test_nonce, &f9_digest);
        cross_domain_sig.signature_der = DerSignature {
            bytes: [0u8; SEP_KEY_SIG_MAX],
            len: f9_der.len(),
        };
        cross_domain_sig.signature_der.bytes[..f9_der.len()].copy_from_slice(&f9_der);
        assert!(matches!(
            SnapshotAttestationBridge::verify_attested_snapshot(
                &mac_key,
                &arena,
                &dirty_bm,
                &cross_domain_sig,
                &mock_pubkey,
            ),
            Err(BridgeError::InvalidAttestation(_))
        ));

        // Single-bit flip in attestation_digest must fail ECDSA verification before MAC check.
        let mut bad_digest = commit.clone();
        bad_digest.mac.attestation_digest[0] ^= 0x01;
        assert!(matches!(
            SnapshotAttestationBridge::verify_attested_snapshot(
                &mac_key,
                &arena,
                &dirty_bm,
                &bad_digest,
                &mock_pubkey,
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
                &empty_sig,
                &mock_pubkey,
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
