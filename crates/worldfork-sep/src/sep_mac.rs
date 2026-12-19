//! Deterministic `16 KiB` page-granularity BLAKE3 Merkle MAC over KVM guest dirty snapshots.
//!
//! Designed for Apple Silicon M2 (`J415`) running stock `linux-aurora 7.3`
//! (`CONFIG_ARM64_16K_PAGES=y`) with `cow-fork`'s `1 KiB` (`[u64; 128]`) dirty bitmap:
//! - Keys are derived from Touch-ID unsealed capability material (`SEP_KEY_UNSEAL`)
//!   with strict domain separation across leaf MACs, internal Merkle nodes, and the
//!   final snapshot commit MAC.
//! - Every dirty `16 KiB` page binds `(slot_id, page_idx, page_ipa, PAGE_SIZE, page_bytes)`
//!   in ascending page-index order, preventing page-swap/relocation and second-preimage attacks.
//! - Supports `O(log N)` selective single-page Merkle inclusion proofs ([`PageInclusionProof`])
//!   and constant-time MAC verification ([`SnapshotMerkleMac::verify_arena`]).

use core::fmt;
use core::ptr::write_volatile;
use core::sync::atomic::{Ordering, compiler_fence};

use cow_fork::{
    DirtyBitmap, GuestMemoryArena, MAX_COW_PAGES, PAGE_SHIFT, PAGE_SIZE, SnapshotId,
};

use crate::blake3::{self, Hasher, KEY_LEN, OUT_LEN, ct_eq_32, hex_encode};

/// Canonical KDF context string deriving the root 32-byte snapshot MAC key from an
/// unsealed Touch-ID capability secret (`1..=64 B`).
pub const MAC_KEY_KDF_CONTEXT: &str = "AMX-WorldFork F11 v0.2 Snapshot Merkle MAC Root Key";

const LEAF_SUBKEY_CONTEXT: &str = "AMX-WorldFork F11 v0.2 16KiB Page Leaf MAC Subkey";
const NODE_SUBKEY_CONTEXT: &str = "AMX-WorldFork F11 v0.2 Merkle Internal Node Subkey";
const ROOT_SUBKEY_CONTEXT: &str = "AMX-WorldFork F11 v0.2 Snapshot Commit MAC Subkey";

const PAGE_LEAF_TAG: &[u8] = b"AMX-WF-F11-16K-LEAF-v1\0";
const MERKLE_NODE_TAG: &[u8] = b"AMX-WF-F11-16K-NODE-v1\0";
const MERKLE_ODD_TAG: &[u8] = b"AMX-WF-F11-16K-ODD-v1\0";
const MERKLE_EMPTY_TAG: &[u8] = b"AMX-WF-F11-16K-EMPTY-v1\0";
const COMMIT_MAC_TAG: &[u8] = b"AMX-WF-F11-COMMIT-v1\0";
const ATTEST_DIGEST_TAG: &[u8] = b"AMX-WF-F11-ATTEST-H-v1\0";
const RO_WEIGHTS_TAG: &[u8] = b"AMX-WF-F11-RO-WEIGHTS-v1\0";
const BITMAP_HASH_TAG: &[u8] = b"AMX-WF-F11-BITMAP-v1\0";

/// Maximum accepted unsealed secret length from `sep-trustd` (`SEP_KEY_SECRET_MAX = 64`).
pub const MAX_UNSEALED_SECRET_LEN: usize = 64;

/// Volatile zeroization helper preventing dead-store elimination on secret key material.
#[inline]
pub(crate) fn zeroize_slice(buf: &mut [u8]) {
    for slot in buf {
        // SAFETY: `slot` is a valid, aligned, uniquely borrowed `&mut u8`.
        unsafe { write_volatile(slot, 0) };
    }
    compiler_fence(Ordering::SeqCst);
}

/// Errors produced by snapshot Merkle MAC sealing, verification, and inclusion proofs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SepMacError {
    /// Unsealed key material was empty or exceeded `64` bytes.
    InvalidSecretLength { len: usize },
    /// Guest RAM page count is zero or exceeds `MAX_COW_PAGES` (`8,192`).
    InvalidRamPages { ram_pages: usize },
    /// Guest physical base address is not `16 KiB`-aligned or overflows `u64`.
    InvalidGuestPhysBase { guest_phys_base: u64, ram_pages: usize },
    /// A dirty page index exceeded `ram_pages` or `MAX_COW_PAGES`.
    PageOutOfBounds { page_idx: usize, ram_pages: usize },
    /// Explicit dirty page slice was not sorted strictly ascending with unique indices.
    UnsortedOrDuplicatePage { prev_page: usize, page_idx: usize },
    /// Arena slot metadata does not match the provided [`SnapshotMetadata`].
    MetadataMismatch(&'static str),
    /// Dirty bitmap hash or page index list does not match the expected [`SnapshotMac`].
    BitmapMismatch,
    /// Constant-time Merkle root, commit MAC, or attestation digest verification failed.
    MacMismatch,
    /// Requested page index is not part of the snapshot's dirty page set.
    PageNotDirty { page_idx: usize },
    /// Merkle inclusion proof structure or hash path failed verification.
    InvalidProof(&'static str),
}

impl fmt::Display for SepMacError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSecretLength { len } => {
                write!(f, "unsealed MAC secret length {len} outside 1..={MAX_UNSEALED_SECRET_LEN}")
            }
            Self::InvalidRamPages { ram_pages } => {
                write!(f, "invalid ram_pages={ram_pages} (expected 1..={MAX_COW_PAGES})")
            }
            Self::InvalidGuestPhysBase {
                guest_phys_base,
                ram_pages,
            } => write!(
                f,
                "invalid guest_phys_base=0x{guest_phys_base:x} for {ram_pages} 16 KiB pages"
            ),
            Self::PageOutOfBounds {
                page_idx,
                ram_pages,
            } => write!(f, "dirty page index {page_idx} out of bounds for {ram_pages} pages"),
            Self::UnsortedOrDuplicatePage {
                prev_page,
                page_idx,
            } => write!(
                f,
                "dirty page list must be strictly ascending (saw {page_idx} after {prev_page})"
            ),
            Self::MetadataMismatch(reason) => write!(f, "snapshot metadata mismatch: {reason}"),
            Self::BitmapMismatch => write!(f, "dirty bitmap does not match sealed snapshot MAC"),
            Self::MacMismatch => write!(f, "snapshot BLAKE3 Merkle MAC verification failed"),
            Self::PageNotDirty { page_idx } => {
                write!(f, "page {page_idx} is not present in snapshot dirty set")
            }
            Self::InvalidProof(reason) => write!(f, "invalid Merkle inclusion proof: {reason}"),
        }
    }
}

impl std::error::Error for SepMacError {}

/// 256-bit snapshot Merkle MAC key, redacted in `Debug` and volatile-zeroized on `Drop`.
pub struct MacKey {
    bytes: [u8; KEY_LEN],
}

impl MacKey {
    /// Constructs a [`MacKey`] directly from a 32-byte secret key.
    #[inline]
    #[must_use]
    pub const fn from_bytes(bytes: [u8; KEY_LEN]) -> Self {
        Self { bytes }
    }

    /// Derives a uniform 32-byte [`MacKey`] from Touch-ID unsealed secret material (`1..=64 B`).
    pub fn from_unsealed_secret(secret: &[u8]) -> Result<Self, SepMacError> {
        if secret.is_empty() || secret.len() > MAX_UNSEALED_SECRET_LEN {
            return Err(SepMacError::InvalidSecretLength { len: secret.len() });
        }
        let derived = blake3::derive_key(MAC_KEY_KDF_CONTEXT, secret);
        Ok(Self { bytes: derived })
    }

    fn derive_subkeys(&self) -> DerivedSubkeys {
        DerivedSubkeys {
            leaf_key: blake3::derive_key(LEAF_SUBKEY_CONTEXT, &self.bytes),
            node_key: blake3::derive_key(NODE_SUBKEY_CONTEXT, &self.bytes),
            root_key: blake3::derive_key(ROOT_SUBKEY_CONTEXT, &self.bytes),
        }
    }
}

impl fmt::Debug for MacKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("MacKey(<redacted>)")
    }
}

impl Drop for MacKey {
    fn drop(&mut self) {
        zeroize_slice(&mut self.bytes);
    }
}

struct DerivedSubkeys {
    leaf_key: [u8; KEY_LEN],
    node_key: [u8; KEY_LEN],
    root_key: [u8; KEY_LEN],
}

impl Drop for DerivedSubkeys {
    fn drop(&mut self) {
        zeroize_slice(&mut self.leaf_key);
        zeroize_slice(&mut self.node_key);
        zeroize_slice(&mut self.root_key);
    }
}

/// Borrowed reference to a single dirty `16 KiB` KVM guest page.
#[derive(Clone, Copy, Debug)]
pub struct DirtyPageRef<'a> {
    pub page_idx: usize,
    pub data: &'a [u8; PAGE_SIZE],
}

/// Canonical metadata cryptographically bound into every [`SnapshotMac`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapshotMetadata {
    /// Snapshot node ID inside the `cow-fork` [`cow_fork::SnapshotTree`].
    pub snapshot_id: SnapshotId,
    /// Optional parent snapshot ID (`None` for root golden snapshots).
    pub parent_id: Option<SnapshotId>,
    /// Monotonic anti-rollback generation counter.
    pub generation: u64,
    /// KVM memory slot ID for the CoW RAM region (canonical Slot `0`).
    pub slot_id: u32,
    /// `16 KiB`-aligned guest physical base address (canonical `0x4000_0000`).
    pub guest_phys_base: u64,
    /// Total number of `16 KiB` pages in the CoW RAM slot (`1..=8192`).
    pub ram_pages: u32,
    /// Domain-separated BLAKE3 hash of the masked `1 KiB` [`DirtyBitmap`].
    pub dirty_bitmap_hash: [u8; OUT_LEN],
    /// Domain-separated BLAKE3 digest binding all attached `KVM_MEM_READONLY` weight slabs.
    pub readonly_weights_hash: [u8; OUT_LEN],
    /// Fresh 128-bit anti-replay attestation nonce.
    pub nonce_128b: [u8; 16],
}

impl SnapshotMetadata {
    /// Builds canonical [`SnapshotMetadata`] directly from a live [`GuestMemoryArena`] and
    /// dirty bitmap (e.g., `arena.cow_ram().dirty_bitmap()` or a `KVM_GET_DIRTY_LOG` bitmap).
    #[must_use]
    pub fn from_arena(
        arena: &GuestMemoryArena,
        dirty_bitmap: &DirtyBitmap,
        snapshot_id: SnapshotId,
        parent_id: Option<SnapshotId>,
        generation: u64,
        nonce_128b: [u8; 16],
    ) -> Self {
        let cow = arena.cow_ram();
        let page_count = cow.page_count();
        let mut masked = *dirty_bitmap;
        masked.mask_to_pages(page_count);

        Self {
            snapshot_id,
            parent_id,
            generation,
            slot_id: cow.slot_id(),
            guest_phys_base: cow.guest_phys_addr(),
            ram_pages: page_count as u32,
            dirty_bitmap_hash: hash_dirty_bitmap(&masked),
            readonly_weights_hash: compute_readonly_weights_hash(arena),
            nonce_128b,
        }
    }

    fn validate(&self) -> Result<(), SepMacError> {
        let ram_pages = self.ram_pages as usize;
        if ram_pages == 0 || ram_pages > MAX_COW_PAGES {
            return Err(SepMacError::InvalidRamPages { ram_pages });
        }
        let ram_bytes = (ram_pages as u64) << PAGE_SHIFT;
        if !self.guest_phys_base.is_multiple_of(PAGE_SIZE as u64)
            || self.guest_phys_base.checked_add(ram_bytes).is_none()
        {
            return Err(SepMacError::InvalidGuestPhysBase {
                guest_phys_base: self.guest_phys_base,
                ram_pages,
            });
        }
        Ok(())
    }
}

/// Sealed cryptographic commitment over a KVM guest dirty snapshot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SnapshotMac {
    /// Keyed BLAKE3 binary Merkle root over all dirty `16 KiB` pages (ascending page order).
    pub merkle_root: [u8; OUT_LEN],
    /// Keyed BLAKE3 MAC binding [`SnapshotMetadata`] + `dirty_page_count` + `merkle_root`.
    pub commit_mac: [u8; OUT_LEN],
    /// Canonical 32-byte digest `H` passed to `sep-trustd` `OP_SIGN_OUTCOME` (`DOMAIN_F11_VMSNAP`).
    pub attestation_digest: [u8; OUT_LEN],
    /// Number of dirty `16 KiB` pages covered by `merkle_root`.
    pub dirty_page_count: usize,
    /// Total dirty byte volume (`dirty_page_count * 16_384`).
    pub total_dirty_bytes: usize,
    /// Sorted ascending list of dirty `16 KiB` page indices included in the Merkle tree.
    pub dirty_pages: Vec<u16>,
    /// Metadata bound into `commit_mac` and `attestation_digest`.
    pub metadata: SnapshotMetadata,
}

impl SnapshotMac {
    /// Formats a compact UTF-8 summary (`<= 256 B`) suitable for `sep-trustd` Touch-ID prompts.
    #[must_use]
    pub fn summary_line(&self) -> String {
        let short_root = hex_encode(&self.merkle_root[..8]);
        let short_mac = hex_encode(&self.commit_mac[..8]);
        let kib = self.total_dirty_bytes / 1024;
        format!(
            "f11-snap#{} gen={} slot={} dirty={}p({}KiB) root={} mac={}",
            self.metadata.snapshot_id.0,
            self.metadata.generation,
            self.metadata.slot_id,
            self.dirty_page_count,
            kib,
            short_root,
            short_mac,
        )
    }

    /// Deterministic little-endian binary encoding of the snapshot commitment for audit trails.
    #[must_use]
    pub fn to_canonical_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(208 + self.dirty_pages.len() * 2);
        out.extend_from_slice(COMMIT_MAC_TAG);
        out.extend_from_slice(&self.metadata.snapshot_id.0.to_le_bytes());
        match self.metadata.parent_id {
            Some(pid) => {
                out.push(1);
                out.extend_from_slice(&pid.0.to_le_bytes());
            }
            None => {
                out.push(0);
                out.extend_from_slice(&0u32.to_le_bytes());
            }
        }
        out.extend_from_slice(&self.metadata.generation.to_le_bytes());
        out.extend_from_slice(&self.metadata.slot_id.to_le_bytes());
        out.extend_from_slice(&self.metadata.guest_phys_base.to_le_bytes());
        out.extend_from_slice(&self.metadata.ram_pages.to_le_bytes());
        out.extend_from_slice(&(self.dirty_page_count as u32).to_le_bytes());
        out.extend_from_slice(&self.metadata.dirty_bitmap_hash);
        out.extend_from_slice(&self.metadata.readonly_weights_hash);
        out.extend_from_slice(&self.metadata.nonce_128b);
        out.extend_from_slice(&self.merkle_root);
        out.extend_from_slice(&self.commit_mac);
        out.extend_from_slice(&self.attestation_digest);
        for &page_idx in &self.dirty_pages {
            out.extend_from_slice(&page_idx.to_le_bytes());
        }
        out
    }
}

/// One step along a bottom-up binary Merkle inclusion proof path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProofStep {
    /// Current node is the left child; combine with the given right sibling hash.
    SiblingRight([u8; OUT_LEN]),
    /// Current node is the right child; combine with the given left sibling hash.
    SiblingLeft([u8; OUT_LEN]),
    /// Current node is the trailing unpaired odd node at this level (domain-separated promotion).
    OddPromote,
}

/// Compact `O(log N)` inclusion proof for a single dirty `16 KiB` guest page.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PageInclusionProof {
    pub page_idx: usize,
    pub leaf_position: usize,
    pub steps: Vec<ProofStep>,
}

/// Retained Merkle tree levels enabling `O(log N)` [`PageInclusionProof`] generation for
/// any dirty `16 KiB` page in a sealed snapshot.
#[derive(Clone, Debug)]
pub struct SnapshotMerkleTree {
    mac: SnapshotMac,
    levels: Vec<Vec<[u8; OUT_LEN]>>,
}

impl SnapshotMerkleTree {
    /// Returns the sealed [`SnapshotMac`] summary for this tree.
    #[inline]
    #[must_use]
    pub const fn snapshot_mac(&self) -> &SnapshotMac {
        &self.mac
    }

    /// Generates an `O(log N)` inclusion proof for dirty page `page_idx`.
    pub fn prove_page(&self, page_idx: usize) -> Result<PageInclusionProof, SepMacError> {
        let key = u16::try_from(page_idx).map_err(|_| SepMacError::PageNotDirty { page_idx })?;
        let leaf_position = self
            .mac
            .dirty_pages
            .binary_search(&key)
            .map_err(|_| SepMacError::PageNotDirty { page_idx })?;

        let mut steps = Vec::with_capacity(self.levels.len().saturating_sub(1));
        let mut pos = leaf_position;
        for level in &self.levels {
            if level.len() <= 1 {
                break;
            }
            if pos.is_multiple_of(2) {
                if pos + 1 < level.len() {
                    steps.push(ProofStep::SiblingRight(level[pos + 1]));
                } else {
                    steps.push(ProofStep::OddPromote);
                }
            } else {
                steps.push(ProofStep::SiblingLeft(level[pos - 1]));
            }
            pos /= 2;
        }

        Ok(PageInclusionProof {
            page_idx,
            leaf_position,
            steps,
        })
    }
}

/// Computes the canonical domain-separated BLAKE3 digest of a `1 KiB` [`DirtyBitmap`].
#[must_use]
pub fn hash_dirty_bitmap(bitmap: &DirtyBitmap) -> [u8; OUT_LEN] {
    let raw = bitmap.to_le_bytes();
    let mut h = Hasher::new();
    h.update(BITMAP_HASH_TAG);
    h.update(&raw);
    h.finalize()
}

/// Computes a deterministic BLAKE3 digest binding every `KVM_MEM_READONLY` weight slab
/// attached to `arena` (sorted by KVM slot ID).
#[must_use]
pub fn compute_readonly_weights_hash(arena: &GuestMemoryArena) -> [u8; OUT_LEN] {
    let mut slots: Vec<_> = arena.readonly_slots().iter().collect();
    slots.sort_by_key(|s| s.descriptor().slot);

    let mut h = Hasher::new();
    h.update(RO_WEIGHTS_TAG);
    h.update(&(slots.len() as u32).to_le_bytes());
    for mapped in slots {
        let desc = mapped.descriptor();
        let slab = mapped.slab();
        let slab_digest = blake3::hash(slab.as_mapped_bytes());
        h.update(&desc.slot.to_le_bytes());
        h.update(&desc.guest_phys_addr.to_le_bytes());
        h.update(&(slab.payload_len() as u64).to_le_bytes());
        h.update(&(slab.mapped_len() as u64).to_le_bytes());
        h.update(&slab_digest);
    }
    h.finalize()
}

#[inline]
fn mac_page_leaf(
    leaf_key: &[u8; KEY_LEN],
    slot_id: u32,
    guest_phys_base: u64,
    page_idx: usize,
    page_bytes: &[u8; PAGE_SIZE],
) -> [u8; OUT_LEN] {
    let page_ipa = guest_phys_base.wrapping_add((page_idx as u64) << PAGE_SHIFT);
    let mut h = Hasher::new_keyed(leaf_key);
    h.update(PAGE_LEAF_TAG);
    h.update(&slot_id.to_le_bytes());
    h.update(&(page_idx as u32).to_le_bytes());
    h.update(&page_ipa.to_le_bytes());
    h.update(&(PAGE_SIZE as u32).to_le_bytes());
    h.update(page_bytes);
    h.finalize()
}

#[inline]
fn mac_merkle_pair(
    node_key: &[u8; KEY_LEN],
    level: u32,
    pair_idx: u32,
    left: &[u8; OUT_LEN],
    right: &[u8; OUT_LEN],
) -> [u8; OUT_LEN] {
    let mut h = Hasher::new_keyed(node_key);
    h.update(MERKLE_NODE_TAG);
    h.update(&level.to_le_bytes());
    h.update(&pair_idx.to_le_bytes());
    h.update(left);
    h.update(right);
    h.finalize()
}

#[inline]
fn mac_merkle_odd(
    node_key: &[u8; KEY_LEN],
    level: u32,
    pair_idx: u32,
    only_child: &[u8; OUT_LEN],
) -> [u8; OUT_LEN] {
    let mut h = Hasher::new_keyed(node_key);
    h.update(MERKLE_ODD_TAG);
    h.update(&level.to_le_bytes());
    h.update(&pair_idx.to_le_bytes());
    h.update(only_child);
    h.finalize()
}

fn reduce_merkle_levels(
    node_key: &[u8; KEY_LEN],
    leaves: Vec<[u8; OUT_LEN]>,
) -> ([u8; OUT_LEN], Vec<Vec<[u8; OUT_LEN]>>) {
    if leaves.is_empty() {
        let empty_root = blake3::keyed_hash(node_key, MERKLE_EMPTY_TAG);
        return (empty_root, Vec::new());
    }
    if leaves.len() == 1 {
        let root = leaves[0];
        return (root, vec![leaves]);
    }

    let mut levels: Vec<Vec<[u8; OUT_LEN]>> = Vec::new();
    let mut current = leaves;
    let mut level_idx: u32 = 0;

    while current.len() > 1 {
        let mut next = Vec::with_capacity(current.len().div_ceil(2));
        for (pair_idx, pair) in current.chunks(2).enumerate() {
            let parent = if pair.len() == 2 {
                mac_merkle_pair(node_key, level_idx, pair_idx as u32, &pair[0], &pair[1])
            } else {
                mac_merkle_odd(node_key, level_idx, pair_idx as u32, &pair[0])
            };
            next.push(parent);
        }
        levels.push(current);
        current = next;
        level_idx += 1;
    }

    let root = current[0];
    levels.push(current);
    (root, levels)
}

fn compute_commit_and_attestation(
    root_key: &[u8; KEY_LEN],
    meta: &SnapshotMetadata,
    dirty_page_count: usize,
    merkle_root: &[u8; OUT_LEN],
) -> ([u8; OUT_LEN], [u8; OUT_LEN]) {
    let mut cm = Hasher::new_keyed(root_key);
    cm.update(COMMIT_MAC_TAG);
    cm.update(&meta.snapshot_id.0.to_le_bytes());
    match meta.parent_id {
        Some(pid) => {
            cm.update(&[1u8]);
            cm.update(&pid.0.to_le_bytes());
        }
        None => {
            cm.update(&[0u8]);
            cm.update(&0u32.to_le_bytes());
        }
    }
    cm.update(&meta.generation.to_le_bytes());
    cm.update(&meta.slot_id.to_le_bytes());
    cm.update(&meta.guest_phys_base.to_le_bytes());
    cm.update(&meta.ram_pages.to_le_bytes());
    cm.update(&(dirty_page_count as u32).to_le_bytes());
    cm.update(&meta.dirty_bitmap_hash);
    cm.update(&meta.readonly_weights_hash);
    cm.update(merkle_root);
    cm.update(&meta.nonce_128b);
    let commit_mac = cm.finalize();

    // Canonical unkeyed domain-separated 32-byte digest `H` signed by SEP P-256 key
    // via `sep-trustd` `OP_SIGN_OUTCOME` (`DOMAIN_F11_VMSNAP`).
    let mut att = Hasher::new();
    att.update(ATTEST_DIGEST_TAG);
    att.update(&commit_mac);
    att.update(merkle_root);
    att.update(&meta.dirty_bitmap_hash);
    att.update(&meta.readonly_weights_hash);
    att.update(&meta.snapshot_id.0.to_le_bytes());
    att.update(&meta.generation.to_le_bytes());
    att.update(&meta.nonce_128b);
    let attestation_digest = att.finalize();

    (commit_mac, attestation_digest)
}

/// Stateless entry point for sealing, proving, and verifying `16 KiB` KVM snapshot Merkle MACs.
pub struct SnapshotMerkleMac;

impl SnapshotMerkleMac {
    /// Seals all pages marked dirty in `arena.cow_ram().dirty_bitmap()`.
    pub fn seal_arena(
        key: &MacKey,
        arena: &GuestMemoryArena,
        snapshot_id: SnapshotId,
        parent_id: Option<SnapshotId>,
        generation: u64,
        nonce_128b: [u8; 16],
    ) -> Result<SnapshotMac, SepMacError> {
        let bitmap = *arena.cow_ram().dirty_bitmap();
        let meta = SnapshotMetadata::from_arena(
            arena,
            &bitmap,
            snapshot_id,
            parent_id,
            generation,
            nonce_128b,
        );
        Self::seal_arena_with_bitmap(key, arena, &bitmap, meta)
    }

    /// Seals ONLY the `16 KiB` pages indicated by `dirty_bitmap` in `arena`, verifying that
    /// `metadata` agrees with `arena` and the masked `dirty_bitmap`.
    pub fn seal_arena_with_bitmap(
        key: &MacKey,
        arena: &GuestMemoryArena,
        dirty_bitmap: &DirtyBitmap,
        metadata: SnapshotMetadata,
    ) -> Result<SnapshotMac, SepMacError> {
        Ok(Self::build_proof_tree(key, arena, dirty_bitmap, metadata)?.mac)
    }

    /// Seals a caller-supplied slice of dirty `16 KiB` pages (must be strictly ascending and unique).
    pub fn seal_dirty_pages(
        key: &MacKey,
        pages: &[DirtyPageRef<'_>],
        metadata: SnapshotMetadata,
    ) -> Result<SnapshotMac, SepMacError> {
        Ok(Self::build_proof_tree_from_pages(key, pages, metadata)?.mac)
    }

    /// Builds a retained [`SnapshotMerkleTree`] over `arena` + `dirty_bitmap` so individual
    /// `16 KiB` pages can be proven in `O(log N)` via [`SnapshotMerkleTree::prove_page`].
    pub fn build_proof_tree(
        key: &MacKey,
        arena: &GuestMemoryArena,
        dirty_bitmap: &DirtyBitmap,
        metadata: SnapshotMetadata,
    ) -> Result<SnapshotMerkleTree, SepMacError> {
        metadata.validate()?;
        let cow = arena.cow_ram();
        if cow.slot_id() != metadata.slot_id {
            return Err(SepMacError::MetadataMismatch("slot_id mismatch"));
        }
        if cow.guest_phys_addr() != metadata.guest_phys_base {
            return Err(SepMacError::MetadataMismatch("guest_phys_base mismatch"));
        }
        if cow.page_count() != metadata.ram_pages as usize {
            return Err(SepMacError::MetadataMismatch("ram_pages mismatch"));
        }
        let live_ro_hash = compute_readonly_weights_hash(arena);
        if !ct_eq_32(&live_ro_hash, &metadata.readonly_weights_hash) {
            return Err(SepMacError::MetadataMismatch(
                "readonly weight slab digest mismatch",
            ));
        }

        let mut masked = *dirty_bitmap;
        masked.mask_to_pages(cow.page_count());
        let expected_bm_hash = hash_dirty_bitmap(&masked);
        if !ct_eq_32(&expected_bm_hash, &metadata.dirty_bitmap_hash) {
            return Err(SepMacError::BitmapMismatch);
        }

        let subkeys = key.derive_subkeys();
        let dirty_count = masked.count_dirty();
        let mut dirty_pages = Vec::with_capacity(dirty_count);
        let mut leaves = Vec::with_capacity(dirty_count);

        for page_idx in masked.iter_dirty() {
            let page = cow
                .read_page(page_idx)
                .map_err(|_| SepMacError::PageOutOfBounds {
                    page_idx,
                    ram_pages: cow.page_count(),
                })?;
            dirty_pages.push(page_idx as u16);
            leaves.push(mac_page_leaf(
                &subkeys.leaf_key,
                metadata.slot_id,
                metadata.guest_phys_base,
                page_idx,
                page,
            ));
        }

        let (merkle_root, levels) = reduce_merkle_levels(&subkeys.node_key, leaves);
        let (commit_mac, attestation_digest) =
            compute_commit_and_attestation(&subkeys.root_key, &metadata, dirty_pages.len(), &merkle_root);

        let dirty_page_count = dirty_pages.len();
        Ok(SnapshotMerkleTree {
            mac: SnapshotMac {
                merkle_root,
                commit_mac,
                attestation_digest,
                dirty_page_count,
                total_dirty_bytes: dirty_page_count << PAGE_SHIFT,
                dirty_pages,
                metadata,
            },
            levels,
        })
    }

    /// Builds a retained [`SnapshotMerkleTree`] directly from explicit [`DirtyPageRef`] slices.
    pub fn build_proof_tree_from_pages(
        key: &MacKey,
        pages: &[DirtyPageRef<'_>],
        metadata: SnapshotMetadata,
    ) -> Result<SnapshotMerkleTree, SepMacError> {
        metadata.validate()?;
        let ram_pages = metadata.ram_pages as usize;
        let mut derived_bitmap = DirtyBitmap::new();
        let mut prev: Option<usize> = None;

        for p in pages {
            if p.page_idx >= ram_pages {
                return Err(SepMacError::PageOutOfBounds {
                    page_idx: p.page_idx,
                    ram_pages,
                });
            }
            if let Some(prev_page) = prev
                && p.page_idx <= prev_page
            {
                return Err(SepMacError::UnsortedOrDuplicatePage {
                    prev_page,
                    page_idx: p.page_idx,
                });
            }
            prev = Some(p.page_idx);
            derived_bitmap.set(p.page_idx);
        }

        let derived_bm_hash = hash_dirty_bitmap(&derived_bitmap);
        if !ct_eq_32(&derived_bm_hash, &metadata.dirty_bitmap_hash) {
            return Err(SepMacError::BitmapMismatch);
        }

        let subkeys = key.derive_subkeys();
        let mut dirty_pages = Vec::with_capacity(pages.len());
        let mut leaves = Vec::with_capacity(pages.len());

        for p in pages {
            dirty_pages.push(p.page_idx as u16);
            leaves.push(mac_page_leaf(
                &subkeys.leaf_key,
                metadata.slot_id,
                metadata.guest_phys_base,
                p.page_idx,
                p.data,
            ));
        }

        let (merkle_root, levels) = reduce_merkle_levels(&subkeys.node_key, leaves);
        let (commit_mac, attestation_digest) =
            compute_commit_and_attestation(&subkeys.root_key, &metadata, dirty_pages.len(), &merkle_root);

        let dirty_page_count = dirty_pages.len();
        Ok(SnapshotMerkleTree {
            mac: SnapshotMac {
                merkle_root,
                commit_mac,
                attestation_digest,
                dirty_page_count,
                total_dirty_bytes: dirty_page_count << PAGE_SHIFT,
                dirty_pages,
                metadata,
            },
            levels,
        })
    }

    /// Recomputes and constant-time verifies `expected` against `arena` + `dirty_bitmap`.
    ///
    /// Also recomputes the `KVM_MEM_READONLY` weight slab hash to ensure shared weights
    /// have not changed underneath the snapshot.
    pub fn verify_arena(
        key: &MacKey,
        arena: &GuestMemoryArena,
        dirty_bitmap: &DirtyBitmap,
        expected: &SnapshotMac,
    ) -> Result<(), SepMacError> {
        let recomputed = Self::seal_arena_with_bitmap(key, arena, dirty_bitmap, expected.metadata)?;
        verify_equal_mac(&recomputed, expected)
    }

    /// Recomputes and constant-time verifies `expected` against explicit [`DirtyPageRef`] slices.
    pub fn verify_dirty_pages(
        key: &MacKey,
        pages: &[DirtyPageRef<'_>],
        expected: &SnapshotMac,
    ) -> Result<(), SepMacError> {
        let recomputed = Self::seal_dirty_pages(key, pages, expected.metadata)?;
        verify_equal_mac(&recomputed, expected)
    }

    /// Verifies a single `16 KiB` guest page against a sealed [`SnapshotMac`] in `O(log N)`
    /// time using its [`PageInclusionProof`].
    pub fn verify_page_proof(
        key: &MacKey,
        expected: &SnapshotMac,
        proof: &PageInclusionProof,
        page_bytes: &[u8; PAGE_SIZE],
    ) -> Result<(), SepMacError> {
        expected.metadata.validate()?;
        if expected.dirty_page_count == 0 {
            return Err(SepMacError::InvalidProof("cannot prove page in empty dirty set"));
        }
        if expected.dirty_pages.len() != expected.dirty_page_count {
            return Err(SepMacError::InvalidProof(
                "snapshot dirty_pages length disagrees with dirty_page_count",
            ));
        }
        if expected.dirty_page_count.checked_mul(PAGE_SIZE) != Some(expected.total_dirty_bytes) {
            return Err(SepMacError::InvalidProof(
                "snapshot total_dirty_bytes disagrees with dirty_page_count",
            ));
        }
        let expected_idx = expected
            .dirty_pages
            .get(proof.leaf_position)
            .copied()
            .ok_or(SepMacError::InvalidProof("leaf_position out of bounds"))?;
        if usize::from(expected_idx) != proof.page_idx {
            return Err(SepMacError::InvalidProof(
                "proof page_idx does not match dirty_pages[leaf_position]",
            ));
        }

        let subkeys = key.derive_subkeys();
        let mut cur = mac_page_leaf(
            &subkeys.leaf_key,
            expected.metadata.slot_id,
            expected.metadata.guest_phys_base,
            proof.page_idx,
            page_bytes,
        );

        let mut pos = proof.leaf_position;
        let mut width = expected.dirty_page_count;

        for (level, step) in (0_u32..).zip(proof.steps.iter()) {
            if width <= 1 {
                return Err(SepMacError::InvalidProof("proof has trailing extra steps"));
            }
            let pair_idx = (pos / 2) as u32;
            match step {
                ProofStep::SiblingRight(right) => {
                    if !pos.is_multiple_of(2) || pos + 1 >= width {
                        return Err(SepMacError::InvalidProof(
                            "unexpected SiblingRight step at odd or trailing position",
                        ));
                    }
                    cur = mac_merkle_pair(&subkeys.node_key, level, pair_idx, &cur, right);
                }
                ProofStep::SiblingLeft(left) => {
                    if pos.is_multiple_of(2) {
                        return Err(SepMacError::InvalidProof(
                            "unexpected SiblingLeft step at even position",
                        ));
                    }
                    cur = mac_merkle_pair(&subkeys.node_key, level, pair_idx, left, &cur);
                }
                ProofStep::OddPromote => {
                    if !pos.is_multiple_of(2) || pos + 1 != width {
                        return Err(SepMacError::InvalidProof(
                            "unexpected OddPromote step at non-trailing position",
                        ));
                    }
                    cur = mac_merkle_odd(&subkeys.node_key, level, pair_idx, &cur);
                }
            }
            pos /= 2;
            width = width.div_ceil(2);
        }

        if width != 1 {
            return Err(SepMacError::InvalidProof("proof terminated before reaching root"));
        }

        let (recomputed_commit, recomputed_attest) = compute_commit_and_attestation(
            &subkeys.root_key,
            &expected.metadata,
            expected.dirty_page_count,
            &cur,
        );
        if !ct_eq_32(&cur, &expected.merkle_root)
            || !ct_eq_32(&recomputed_commit, &expected.commit_mac)
            || !ct_eq_32(&recomputed_attest, &expected.attestation_digest)
        {
            return Err(SepMacError::MacMismatch);
        }
        Ok(())
    }
}

fn verify_equal_mac(recomputed: &SnapshotMac, expected: &SnapshotMac) -> Result<(), SepMacError> {
    if recomputed.dirty_page_count != expected.dirty_page_count
        || recomputed.total_dirty_bytes != expected.total_dirty_bytes
        || recomputed.dirty_pages != expected.dirty_pages
    {
        return Err(SepMacError::BitmapMismatch);
    }
    let ok_root = ct_eq_32(&recomputed.merkle_root, &expected.merkle_root);
    let ok_commit = ct_eq_32(&recomputed.commit_mac, &expected.commit_mac);
    let ok_attest = ct_eq_32(&recomputed.attestation_digest, &expected.attestation_digest);
    if ok_root && ok_commit && ok_attest {
        Ok(())
    } else {
        Err(SepMacError::MacMismatch)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use cow_fork::{ReadOnlyWeightSlab, SnapshotTree};

    use super::*;

    fn fill_page(buf: &mut [u8; PAGE_SIZE], seed: u64) {
        let mut x = seed ^ 0x9E37_79B9_7F4A_7C15;
        let (chunks, _) = buf.as_chunks_mut::<8>();
        for chunk in chunks {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            *chunk = x.to_le_bytes();
        }
    }

    fn test_key() -> MacKey {
        MacKey::from_unsealed_secret(b"ephemeral-touch-id-unsealed-32b-mac-key!").expect("key")
    }

    #[test]
    fn deterministic_seal_and_verify_empty_and_multiword_dirty_sets() {
        let key = test_key();
        let mut arena = GuestMemoryArena::new(256 * PAGE_SIZE).expect("arena");
        let nonce = [0x42u8; 16];

        // 1. Empty dirty bitmap seals deterministically.
        let empty_mac =
            SnapshotMerkleMac::seal_arena(&key, &arena, SnapshotId(0), None, 0, nonce)
                .expect("seal empty");
        assert_eq!(empty_mac.dirty_page_count, 0);
        assert_eq!(empty_mac.total_dirty_bytes, 0);
        assert!(empty_mac.dirty_pages.is_empty());
        SnapshotMerkleMac::verify_arena(&key, &arena, arena.cow_ram().dirty_bitmap(), &empty_mac)
            .expect("verify empty");

        // 2. Multi-word sparse dirty set crossing 64-page bitmap boundaries.
        let indices = [0usize, 1, 63, 64, 127, 128, 255];
        let mut page = [0u8; PAGE_SIZE];
        for &idx in &indices {
            fill_page(&mut page, 500 + idx as u64);
            arena.cow_ram_mut().write_page(idx, &page).expect("write");
        }
        let mac1 =
            SnapshotMerkleMac::seal_arena(&key, &arena, SnapshotId(1), Some(SnapshotId(0)), 1, nonce)
                .expect("seal1");
        let mac2 =
            SnapshotMerkleMac::seal_arena(&key, &arena, SnapshotId(1), Some(SnapshotId(0)), 1, nonce)
                .expect("seal2");
        assert_eq!(mac1, mac2);
        assert_eq!(mac1.dirty_page_count, indices.len());
        assert_eq!(mac1.total_dirty_bytes, indices.len() * PAGE_SIZE);
        assert_ne!(mac1.merkle_root, empty_mac.merkle_root);
        assert!(mac1.summary_line().len() <= 256);
        assert!(!mac1.to_canonical_bytes().is_empty());

        SnapshotMerkleMac::verify_arena(&key, &arena, arena.cow_ram().dirty_bitmap(), &mac1)
            .expect("verify intact");

        // Wrong key must be rejected.
        let other_key = MacKey::from_bytes([0x11u8; KEY_LEN]);
        assert_eq!(
            SnapshotMerkleMac::verify_arena(
                &other_key,
                &arena,
                arena.cow_ram().dirty_bitmap(),
                &mac1
            ),
            Err(SepMacError::MacMismatch)
        );
    }

    #[test]
    fn detects_single_bit_tamper_page_swap_and_metadata_forgery() {
        let key = test_key();
        let mut arena = GuestMemoryArena::new(32 * PAGE_SIZE).expect("arena");
        let mut page = [0u8; PAGE_SIZE];
        fill_page(&mut page, 11);
        arena.cow_ram_mut().write_page(2, &page).expect("write p2");
        fill_page(&mut page, 22);
        arena.cow_ram_mut().write_page(5, &page).expect("write p5");

        let bm = *arena.cow_ram().dirty_bitmap();
        let mac =
            SnapshotMerkleMac::seal_arena(&key, &arena, SnapshotId(3), Some(SnapshotId(1)), 9, [7u8; 16])
                .expect("seal");

        // Single bit flip in the very last byte of page 5 must fail verification.
        arena
            .cow_ram_mut()
            .page_mut_untracked(5)
            .expect("p5")[PAGE_SIZE - 1] ^= 0x01;
        assert_eq!(
            SnapshotMerkleMac::verify_arena(&key, &arena, &bm, &mac),
            Err(SepMacError::MacMismatch)
        );
        // Flip back -> passes again.
        arena
            .cow_ram_mut()
            .page_mut_untracked(5)
            .expect("p5")[PAGE_SIZE - 1] ^= 0x01;
        SnapshotMerkleMac::verify_arena(&key, &arena, &bm, &mac).expect("restored");

        // Page-swap attack (moving identical content from page 2 to page 3) produces distinct root.
        let p2_copy = *arena.cow_ram().read_page(2).expect("read p2");
        let mut arena_swapped = GuestMemoryArena::new(32 * PAGE_SIZE).expect("arena2");
        arena_swapped
            .cow_ram_mut()
            .write_page(3, &p2_copy)
            .expect("write p3");
        let mut arena_orig = GuestMemoryArena::new(32 * PAGE_SIZE).expect("arena1");
        arena_orig
            .cow_ram_mut()
            .write_page(2, &p2_copy)
            .expect("write p2");
        let m_orig = SnapshotMerkleMac::seal_arena(&key, &arena_orig, SnapshotId(1), None, 1, [0; 16])
            .expect("orig");
        let m_swap = SnapshotMerkleMac::seal_arena(&key, &arena_swapped, SnapshotId(1), None, 1, [0; 16])
            .expect("swap");
        assert_ne!(m_orig.merkle_root, m_swap.merkle_root);

        // Metadata forgery (bumping generation or nonce without recomputing MAC) fails.
        let mut forged = mac.clone();
        forged.metadata.generation += 1;
        assert_eq!(
            SnapshotMerkleMac::verify_arena(&key, &arena, &bm, &forged),
            Err(SepMacError::MacMismatch)
        );

        let mut forged_nonce = mac;
        forged_nonce.metadata.nonce_128b[0] ^= 0x80;
        assert_eq!(
            SnapshotMerkleMac::verify_arena(&key, &arena, &bm, &forged_nonce),
            Err(SepMacError::MacMismatch)
        );
    }

    #[test]
    fn merkle_inclusion_proofs_verify_every_leaf_across_odd_and_even_tree_sizes() {
        let key = test_key();
        for count in [1usize, 2, 3, 4, 5, 7, 8, 9, 17] {
            let mut arena = GuestMemoryArena::new(64 * PAGE_SIZE).expect("arena");
            let mut page = [0u8; PAGE_SIZE];
            for i in 0..count {
                let page_idx = i * 3 + 1;
                fill_page(&mut page, 1000 + (count as u64) * 100 + i as u64);
                arena
                    .cow_ram_mut()
                    .write_page(page_idx, &page)
                    .expect("write");
            }
            let bm = *arena.cow_ram().dirty_bitmap();
            let meta = SnapshotMetadata::from_arena(
                &arena,
                &bm,
                SnapshotId(count as u32),
                Some(SnapshotId(0)),
                count as u64,
                [count as u8; 16],
            );
            let tree = SnapshotMerkleMac::build_proof_tree(&key, &arena, &bm, meta)
                .expect("build_proof_tree");

            for i in 0..count {
                let page_idx = i * 3 + 1;
                let proof = tree.prove_page(page_idx).expect("prove_page");
                let page_bytes = arena.cow_ram().read_page(page_idx).expect("read");
                SnapshotMerkleMac::verify_page_proof(&key, tree.snapshot_mac(), &proof, page_bytes)
                    .expect("verify_page_proof");

                // Tampered byte must fail proof verification.
                let mut bad_page = *page_bytes;
                bad_page[777] ^= 0x40;
                assert_eq!(
                    SnapshotMerkleMac::verify_page_proof(
                        &key,
                        tree.snapshot_mac(),
                        &proof,
                        &bad_page
                    ),
                    Err(SepMacError::MacMismatch)
                );

                // Truncated proof must fail when count > 1.
                if count > 1 {
                    let mut short_proof = proof.clone();
                    short_proof.steps.pop();
                    assert!(matches!(
                        SnapshotMerkleMac::verify_page_proof(
                            &key,
                            tree.snapshot_mac(),
                            &short_proof,
                            page_bytes
                        ),
                        Err(SepMacError::InvalidProof(_))
                    ));
                }
            }

            // Clean page cannot be proven.
            assert_eq!(
                tree.prove_page(0),
                Err(SepMacError::PageNotDirty { page_idx: 0 })
            );
        }
    }

    #[test]
    fn readonly_weight_slab_binding_and_cow_rewind_recovery() {
        let key = test_key();
        let weights_a = Arc::new(
            ReadOnlyWeightSlab::from_bytes(&[0xAAu8; 2 * PAGE_SIZE]).expect("weights_a"),
        );
        let weights_b = Arc::new(
            ReadOnlyWeightSlab::from_bytes(&[0xBBu8; 2 * PAGE_SIZE]).expect("weights_b"),
        );

        let mut arena = GuestMemoryArena::new(32 * PAGE_SIZE).expect("arena");
        arena
            .attach_default_weights(Arc::clone(&weights_a))
            .expect("attach a");

        let mut page = [0u8; PAGE_SIZE];
        fill_page(&mut page, 1);
        arena.cow_ram_mut().write_page(0, &page).expect("base p0");
        let mut tree = SnapshotTree::from_arena(&mut arena).expect("snapshot tree");

        // Mutate pages 1 & 2, capture delta snapshot s1, and seal MAC over s1's dirty bitmap.
        fill_page(&mut page, 2);
        arena.cow_ram_mut().write_page(1, &page).expect("s1 p1");
        fill_page(&mut page, 3);
        arena.cow_ram_mut().write_page(2, &page).expect("s1 p2");

        let s1_mac = SnapshotMerkleMac::seal_arena(
            &key,
            &arena,
            SnapshotId(1),
            Some(tree.root()),
            1,
            [0x55; 16],
        )
        .expect("seal s1");
        let s1_id = tree.capture_delta(tree.root(), &mut arena).expect("capture s1");
        let s1_dirty = *tree.dirty_since_parent(s1_id).expect("dirty s1");

        // Corrupt page 1, verify MAC catches corruption, then rewind to s1 -> MAC passes again!
        arena.cow_ram_mut().write_bytes(PAGE_SIZE, b"CORRUPT").expect("corrupt");
        assert_eq!(
            SnapshotMerkleMac::verify_arena(&key, &arena, &s1_dirty, &s1_mac),
            Err(SepMacError::MacMismatch)
        );
        tree.rewind_in_place(&mut arena, s1_id, s1_id).expect("rewind");
        SnapshotMerkleMac::verify_arena(&key, &arena, &s1_dirty, &s1_mac)
            .expect("post-rewind MAC matches");

        // Swapping RO weight slabs must fail verification even if CoW RAM is identical.
        let mut arena_other_weights = GuestMemoryArena::new(32 * PAGE_SIZE).expect("arena b");
        arena_other_weights
            .attach_default_weights(weights_b)
            .expect("attach b");
        tree.materialize_into_zeroed_arena(s1_id, &mut arena_other_weights)
            .expect("materialize");
        assert!(matches!(
            SnapshotMerkleMac::verify_arena(&key, &arena_other_weights, &s1_dirty, &s1_mac),
            Err(SepMacError::MetadataMismatch(_))
        ));
    }

    #[test]
    fn rejects_unsorted_duplicate_and_oob_explicit_dirty_pages() {
        let key = test_key();
        let page = [0x11u8; PAGE_SIZE];
        let mut bm = DirtyBitmap::new();
        bm.set(1);
        bm.set(3);
        let meta = SnapshotMetadata {
            snapshot_id: SnapshotId(1),
            parent_id: None,
            generation: 1,
            slot_id: 0,
            guest_phys_base: cow_fork::IPA_COW_RAM_BASE,
            ram_pages: 8,
            dirty_bitmap_hash: hash_dirty_bitmap(&bm),
            readonly_weights_hash: [0u8; 32],
            nonce_128b: [0u8; 16],
        };

        // Sorted unique works.
        let ok_pages = [
            DirtyPageRef { page_idx: 1, data: &page },
            DirtyPageRef { page_idx: 3, data: &page },
        ];
        let mac = SnapshotMerkleMac::seal_dirty_pages(&key, &ok_pages, meta).expect("seal");
        SnapshotMerkleMac::verify_dirty_pages(&key, &ok_pages, &mac).expect("verify");

        // Unsorted rejected.
        let unsorted = [
            DirtyPageRef { page_idx: 3, data: &page },
            DirtyPageRef { page_idx: 1, data: &page },
        ];
        assert!(matches!(
            SnapshotMerkleMac::seal_dirty_pages(&key, &unsorted, meta),
            Err(SepMacError::UnsortedOrDuplicatePage { .. })
        ));

        // Duplicate rejected.
        let dup = [
            DirtyPageRef { page_idx: 1, data: &page },
            DirtyPageRef { page_idx: 1, data: &page },
        ];
        assert!(matches!(
            SnapshotMerkleMac::seal_dirty_pages(&key, &dup, meta),
            Err(SepMacError::UnsortedOrDuplicatePage { .. })
        ));

        // Out-of-bounds page rejected.
        let oob = [DirtyPageRef { page_idx: 8, data: &page }];
        assert!(matches!(
            SnapshotMerkleMac::seal_dirty_pages(&key, &oob, meta),
            Err(SepMacError::PageOutOfBounds { page_idx: 8, ram_pages: 8 })
        ));

        // Redacted debug check on MacKey.
        assert_eq!(format!("{key:?}"), "MacKey(<redacted>)");
    }

    #[test]
    fn build_proof_tree_rejects_mismatched_readonly_weights_hash() {
        let key = test_key();
        let weights = Arc::new(
            ReadOnlyWeightSlab::from_bytes(&[0xCCu8; 2 * PAGE_SIZE]).expect("weights"),
        );
        let mut arena = GuestMemoryArena::new(16 * PAGE_SIZE).expect("arena");
        arena.attach_default_weights(weights).expect("attach");

        let mut page = [0u8; PAGE_SIZE];
        fill_page(&mut page, 77);
        arena.cow_ram_mut().write_page(1, &page).expect("write");
        let bm = *arena.cow_ram().dirty_bitmap();

        let mut meta = SnapshotMetadata::from_arena(
            &arena,
            &bm,
            SnapshotId(1),
            None,
            1,
            [0x12u8; 16],
        );
        // Valid metadata seals cleanly.
        SnapshotMerkleMac::build_proof_tree(&key, &arena, &bm, meta).expect("valid ro hash");

        // Flip 1 bit in readonly_weights_hash -> both build_proof_tree and seal_arena_with_bitmap must reject.
        meta.readonly_weights_hash[0] ^= 0x01;
        assert_eq!(
            SnapshotMerkleMac::build_proof_tree(&key, &arena, &bm, meta).unwrap_err(),
            SepMacError::MetadataMismatch("readonly weight slab digest mismatch")
        );
        assert_eq!(
            SnapshotMerkleMac::seal_arena_with_bitmap(&key, &arena, &bm, meta).unwrap_err(),
            SepMacError::MetadataMismatch("readonly weight slab digest mismatch")
        );
    }

    #[test]
    fn verify_equal_mac_and_page_proof_reject_forged_total_dirty_bytes() {
        let key = test_key();
        let mut arena = GuestMemoryArena::new(16 * PAGE_SIZE).expect("arena");
        let mut page = [0u8; PAGE_SIZE];
        fill_page(&mut page, 99);
        arena.cow_ram_mut().write_page(2, &page).expect("write");
        let bm = *arena.cow_ram().dirty_bitmap();

        let meta = SnapshotMetadata::from_arena(
            &arena,
            &bm,
            SnapshotId(1),
            None,
            1,
            [0x34u8; 16],
        );
        let tree = SnapshotMerkleMac::build_proof_tree(&key, &arena, &bm, meta).expect("tree");
        let proof = tree.prove_page(2).expect("proof");
        let mut forged = tree.snapshot_mac().clone();
        forged.total_dirty_bytes = forged.total_dirty_bytes.wrapping_add(1);

        assert_eq!(
            SnapshotMerkleMac::verify_arena(&key, &arena, &bm, &forged),
            Err(SepMacError::BitmapMismatch)
        );
        let p2 = arena.cow_ram().read_page(2).expect("read p2");
        let refs = [DirtyPageRef { page_idx: 2, data: p2 }];
        assert_eq!(
            SnapshotMerkleMac::verify_dirty_pages(&key, &refs, &forged),
            Err(SepMacError::BitmapMismatch)
        );
        assert!(matches!(
            SnapshotMerkleMac::verify_page_proof(&key, &forged, &proof, p2),
            Err(SepMacError::InvalidProof(_))
        ));
    }
}
