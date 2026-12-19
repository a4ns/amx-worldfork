//! Zero-`userfaultfd` `<4 ms` incremental dirty-page rewind & 4-way fork snapshot tree.
//!
//! Copies **ONLY** dirty `16 KiB` pages recorded in the `1 KiB` (`[u64; 128]`) dirty bitmap:
//! - Golden base pages (`base_pages`) are stored in a sparse, demand-zero `16 KiB`-aligned
//!   hardware-`PROT_READ` mapping (`0 B` physical RSS for untouched pages).
//! - Each incremental [`SnapshotId`] node packs ONLY pages dirty since its parent into a
//!   single contiguous buffer indexed by ascending `u16` page numbers.
//! - Rewinding between any `(current, target)` pair computes the minimal LCA symmetric-diff
//!   bitmap (`live_dirty | path(current..LCA) | path(target..LCA)`), restores populated pages
//!   via `16 KiB` slice copies, and scrubs zero-baseline dirty runs with `explicit_bzero`
//!   followed by `madvise(MADV_DONTNEED)`.
//! - Pooled 4-way World-Fork ([`WarmShellPool`] + [`SnapshotTree::fork_4way`]) materializes
//!   4 isolated [`WorldShell`]s sharing `0 B`-duplicated `KVM_MEM_READONLY` weight slabs and
//!   copying ONLY active dirty pages from the `1 KiB` bitmap.

use core::fmt;
use std::time::Instant;

use crate::arena::{AlignedMmap, ArenaError, GuestMemoryArena};
use crate::bitmap::DirtyBitmap;
use crate::{MAX_FORK_WAYS, PAGE_SHIFT, PAGE_SIZE};

/// Identifier of a snapshot node inside a [`SnapshotTree`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SnapshotId(pub u32);

/// Default hard cap on snapshot nodes retained by one [`SnapshotTree`] (including root).
pub const DEFAULT_MAX_SNAPSHOT_NODES: usize = 512;

/// Default hard cap on cumulative delta page bytes retained by one [`SnapshotTree`] (`64 MiB`).
pub const DEFAULT_MAX_TOTAL_DELTA_BYTES: usize = 64 * 1024 * 1024;

/// Errors returned by snapshot capture, incremental rewind, and 4-way fork operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnapshotError {
    Arena(ArenaError),
    InvalidSnapshot(SnapshotId),
    ArenaSizeMismatch { expected: usize, actual: usize },
    EmptyPool,
    InsufficientShells { required: usize, available: usize },
    SnapshotLimitExceeded,
}

impl From<ArenaError> for SnapshotError {
    #[inline]
    fn from(err: ArenaError) -> Self {
        Self::Arena(err)
    }
}

impl fmt::Display for SnapshotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Arena(err) => write!(f, "arena error: {err}"),
            Self::InvalidSnapshot(id) => write!(f, "invalid snapshot id {}", id.0),
            Self::ArenaSizeMismatch { expected, actual } => {
                write!(f, "arena CoW RAM size mismatch: expected {expected} bytes, got {actual}")
            }
            Self::EmptyPool => write!(f, "warm shell pool is empty"),
            Self::InsufficientShells {
                required,
                available,
            } => write!(
                f,
                "warm shell pool has {available} shells, but fork requires {required}"
            ),
            Self::SnapshotLimitExceeded => {
                write!(f, "snapshot tree reached node or delta-byte limit")
            }
        }
    }
}

impl std::error::Error for SnapshotError {}

/// Read-only metadata summary for a snapshot node in [`SnapshotTree`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapshotMeta {
    pub id: SnapshotId,
    pub parent: Option<SnapshotId>,
    pub depth: u32,
    pub delta_pages: usize,
    pub cumulative_dirty_pages: usize,
    pub child_count: usize,
}

/// Performance & accounting telemetry for an incremental rewind or shell materialization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RewindStats {
    pub dirty_pages_restored: usize,
    pub restored_from_delta: usize,
    pub restored_from_base: usize,
    pub zero_scrubbed_pages: usize,
    pub bytes_copied: usize,
    pub elapsed_ns: u64,
}

#[derive(Debug)]
struct SnapshotNode {
    id: SnapshotId,
    parent: Option<SnapshotId>,
    children: Vec<SnapshotId>,
    depth: u32,
    dirty_since_parent: DirtyBitmap,
    cumulative_dirty: DirtyBitmap,
    page_indices: Vec<u16>,
    page_bytes: Vec<u8>,
}

impl SnapshotNode {
    fn root() -> Self {
        Self {
            id: SnapshotId(0),
            parent: None,
            children: Vec::new(),
            depth: 0,
            dirty_since_parent: DirtyBitmap::new(),
            cumulative_dirty: DirtyBitmap::new(),
            page_indices: Vec::new(),
            page_bytes: Vec::new(),
        }
    }

    #[inline]
    fn page_slice(&self, page_idx: usize) -> Option<&[u8; PAGE_SIZE]> {
        if !self.dirty_since_parent.is_set(page_idx) {
            return None;
        }
        let target_key = u16::try_from(page_idx).ok()?;
        let pos = self.page_indices.binary_search(&target_key).ok()?;
        let offset = pos << PAGE_SHIFT;
        let slice = &self.page_bytes[offset..(offset + PAGE_SIZE)];
        slice.try_into().ok()
    }
}

/// Multi-generation CoW snapshot tree rooted at a `16 KiB`-aligned immutable base image.
pub struct SnapshotTree {
    ram_size: usize,
    page_count: usize,
    base_populated: DirtyBitmap,
    base_pages: AlignedMmap,
    nodes: Vec<SnapshotNode>,
    total_delta_bytes: usize,
    max_nodes: usize,
    max_total_delta_bytes: usize,
}

impl fmt::Debug for SnapshotTree {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SnapshotTree")
            .field("ram_size", &self.ram_size)
            .field("page_count", &self.page_count)
            .field("base_populated_pages", &self.base_populated.count_dirty())
            .field("node_count", &self.nodes.len())
            .field("total_delta_bytes", &self.total_delta_bytes)
            .field("max_nodes", &self.max_nodes)
            .field("max_total_delta_bytes", &self.max_total_delta_bytes)
            .finish()
    }
}

impl SnapshotTree {
    /// Captures the arena's currently dirty/populated pages into a hardware-`PROT_READ`
    /// golden base image (`SnapshotId(0)`) and clears the arena's dirty bitmap.
    pub fn from_arena(arena: &mut GuestMemoryArena) -> Result<Self, SnapshotError> {
        let populated = *arena.cow_ram().dirty_bitmap();
        Self::from_arena_with_populated(arena, &populated)
    }

    /// Captures ONLY the pages marked in `populated` from `arena` as the golden base
    /// image (`SnapshotId(0)`), sealing it `PROT_READ` and clearing `arena`'s dirty bitmap.
    ///
    /// Untouched pages remain demand-zero (`0 B` physical RSS) in `base_pages`.
    pub fn from_arena_with_populated(
        arena: &mut GuestMemoryArena,
        populated: &DirtyBitmap,
    ) -> Result<Self, SnapshotError> {
        let ram_size = arena.cow_ram().len();
        let page_count = arena.cow_ram().page_count();

        let mut base_populated = *populated;
        base_populated.mask_to_pages(page_count);

        let mut base_pages = AlignedMmap::new_zeroed(ram_size)?;
        let src_slice = arena.cow_ram().as_slice();
        let dst_slice = base_pages.as_mut_slice();
        for run in base_populated.iter_runs() {
            let start = run.byte_offset();
            let end = start + run.byte_len();
            dst_slice[start..end].copy_from_slice(&src_slice[start..end]);
        }
        base_pages.protect_readonly()?;
        arena.cow_ram_mut().clear_dirty_bitmap();

        Ok(Self {
            ram_size,
            page_count,
            base_populated,
            base_pages,
            nodes: vec![SnapshotNode::root()],
            total_delta_bytes: 0,
            max_nodes: DEFAULT_MAX_SNAPSHOT_NODES,
            max_total_delta_bytes: DEFAULT_MAX_TOTAL_DELTA_BYTES,
        })
    }

    /// Returns the root golden snapshot ID (`SnapshotId(0)`).
    #[inline]
    #[must_use]
    pub const fn root(&self) -> SnapshotId {
        SnapshotId(0)
    }

    /// Total number of snapshot nodes in the tree (including root).
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Returns `true` only if the tree has no nodes (always `false` after construction).
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// CoW RAM capacity in bytes governed by this snapshot tree.
    #[inline]
    #[must_use]
    pub const fn ram_size(&self) -> usize {
        self.ram_size
    }

    /// Number of `16 KiB` pages governed by this snapshot tree.
    #[inline]
    #[must_use]
    pub const fn page_count(&self) -> usize {
        self.page_count
    }

    /// `1 KiB` bitmap of non-zero pages captured in the golden base image.
    #[inline]
    #[must_use]
    pub const fn base_populated(&self) -> &DirtyBitmap {
        &self.base_populated
    }

    /// Cumulative delta page bytes currently retained across all snapshot nodes.
    #[inline]
    #[must_use]
    pub const fn total_delta_bytes(&self) -> usize {
        self.total_delta_bytes
    }

    /// Hard maximum number of snapshot nodes (including root) allowed in this tree.
    #[inline]
    #[must_use]
    pub const fn max_nodes(&self) -> usize {
        self.max_nodes
    }

    /// Hard maximum cumulative delta page bytes allowed across all nodes in this tree.
    #[inline]
    #[must_use]
    pub const fn max_total_delta_bytes(&self) -> usize {
        self.max_total_delta_bytes
    }

    /// Configures node-count and cumulative delta-byte caps (`max_nodes` clamped to `>= 1`).
    pub fn set_limits(&mut self, max_nodes: usize, max_total_delta_bytes: usize) {
        self.max_nodes = max_nodes.max(1);
        self.max_total_delta_bytes = max_total_delta_bytes;
    }

    fn node(&self, id: SnapshotId) -> Result<&SnapshotNode, SnapshotError> {
        self.nodes
            .get(id.0 as usize)
            .ok_or(SnapshotError::InvalidSnapshot(id))
    }

    fn check_arena_size(&self, arena: &GuestMemoryArena) -> Result<(), SnapshotError> {
        let actual = arena.cow_ram().len();
        if actual != self.ram_size {
            return Err(SnapshotError::ArenaSizeMismatch {
                expected: self.ram_size,
                actual,
            });
        }
        Ok(())
    }

    /// Returns metadata for `id`.
    pub fn meta(&self, id: SnapshotId) -> Result<SnapshotMeta, SnapshotError> {
        let n = self.node(id)?;
        Ok(SnapshotMeta {
            id: n.id,
            parent: n.parent,
            depth: n.depth,
            delta_pages: n.page_indices.len(),
            cumulative_dirty_pages: n.cumulative_dirty.count_dirty(),
            child_count: n.children.len(),
        })
    }

    /// Returns the child snapshot IDs branched directly from `id`.
    pub fn children(&self, id: SnapshotId) -> Result<&[SnapshotId], SnapshotError> {
        Ok(&self.node(id)?.children)
    }

    /// Returns the `1 KiB` bitmap of pages dirtied strictly between `id`'s parent and `id`.
    pub fn dirty_since_parent(&self, id: SnapshotId) -> Result<&DirtyBitmap, SnapshotError> {
        Ok(&self.node(id)?.dirty_since_parent)
    }

    /// Returns the cumulative `1 KiB` bitmap of all pages modified from root up to `id`.
    pub fn cumulative_dirty(&self, id: SnapshotId) -> Result<&DirtyBitmap, SnapshotError> {
        Ok(&self.node(id)?.cumulative_dirty)
    }

    /// Computes the Lowest Common Ancestor of snapshots `a` and `b` in `O(depth)` time.
    pub fn lca(&self, mut a: SnapshotId, mut b: SnapshotId) -> Result<SnapshotId, SnapshotError> {
        let mut da = self.node(a)?.depth;
        let mut db = self.node(b)?.depth;

        while da > db {
            let Some(p) = self.nodes[a.0 as usize].parent else {
                break;
            };
            a = p;
            da -= 1;
        }
        while db > da {
            let Some(p) = self.nodes[b.0 as usize].parent else {
                break;
            };
            b = p;
            db -= 1;
        }
        while a != b {
            let (Some(pa), Some(pb)) = (
                self.nodes[a.0 as usize].parent,
                self.nodes[b.0 as usize].parent,
            ) else {
                break;
            };
            a = pa;
            b = pb;
        }
        Ok(a)
    }

    /// Captures an incremental child snapshot under `parent`, copying **ONLY** the dirty
    /// `16 KiB` pages recorded in `arena`'s `1 KiB` dirty bitmap, then clears the bitmap.
    pub fn capture_delta(
        &mut self,
        parent: SnapshotId,
        arena: &mut GuestMemoryArena,
    ) -> Result<SnapshotId, SnapshotError> {
        let delta_bitmap = *arena.cow_ram().dirty_bitmap();
        self.capture_delta_with_bitmap(parent, arena, &delta_bitmap)
    }

    /// Captures an incremental child snapshot under `parent` using an explicit `delta` bitmap
    /// of pages modified relative to `parent`, enforcing hard node-count and cumulative
    /// delta-byte caps BEFORE allocating `page_bytes`, then clears `arena`'s dirty bitmap.
    pub fn capture_delta_with_bitmap(
        &mut self,
        parent: SnapshotId,
        arena: &mut GuestMemoryArena,
        delta: &DirtyBitmap,
    ) -> Result<SnapshotId, SnapshotError> {
        self.check_arena_size(arena)?;
        let parent_node = self.node(parent)?;
        let parent_depth = parent_node.depth;
        let mut cumulative_dirty = parent_node.cumulative_dirty;

        if self.nodes.len() >= self.max_nodes {
            return Err(SnapshotError::SnapshotLimitExceeded);
        }
        let new_raw_id =
            u32::try_from(self.nodes.len()).map_err(|_| SnapshotError::SnapshotLimitExceeded)?;
        let new_id = SnapshotId(new_raw_id);

        let mut delta_bitmap = *delta;
        delta_bitmap.mask_to_pages(self.page_count);
        cumulative_dirty.union_with(&delta_bitmap);

        let dirty_count = delta_bitmap.count_dirty();
        let delta_bytes = dirty_count
            .checked_shl(PAGE_SHIFT as u32)
            .ok_or(SnapshotError::SnapshotLimitExceeded)?;
        let next_total_delta_bytes = self
            .total_delta_bytes
            .checked_add(delta_bytes)
            .ok_or(SnapshotError::SnapshotLimitExceeded)?;
        if next_total_delta_bytes > self.max_total_delta_bytes {
            return Err(SnapshotError::SnapshotLimitExceeded);
        }

        let mut page_indices = Vec::with_capacity(dirty_count);
        let mut page_bytes = Vec::with_capacity(delta_bytes);

        for page_idx in delta_bitmap.iter_dirty() {
            page_indices.push(page_idx as u16);
            page_bytes.extend_from_slice(arena.cow_ram().read_page(page_idx)?);
        }

        self.nodes.push(SnapshotNode {
            id: new_id,
            parent: Some(parent),
            children: Vec::new(),
            depth: parent_depth + 1,
            dirty_since_parent: delta_bitmap,
            cumulative_dirty,
            page_indices,
            page_bytes,
        });
        self.nodes[parent.0 as usize].children.push(new_id);
        self.total_delta_bytes = next_total_delta_bytes;
        arena.cow_ram_mut().clear_dirty_bitmap();

        Ok(new_id)
    }

    fn ancestor_mask(&self, live_ids: &[SnapshotId]) -> Result<Vec<bool>, SnapshotError> {
        let mut keep = vec![false; self.nodes.len()];
        if !keep.is_empty() {
            keep[0] = true;
        }
        for &id in live_ids {
            let _ = self.node(id)?;
            let mut cursor = Some(id);
            while let Some(cur) = cursor {
                let idx = cur.0 as usize;
                if keep[idx] {
                    break;
                }
                keep[idx] = true;
                cursor = self.nodes[idx].parent;
            }
        }
        Ok(keep)
    }

    /// Computes `(retained_node_count, retained_delta_bytes)` for the ancestor closure of
    /// `live_ids` (always including root `SnapshotId(0)`).
    pub fn retained_footprint(
        &self,
        live_ids: &[SnapshotId],
    ) -> Result<(usize, usize), SnapshotError> {
        let keep = self.ancestor_mask(live_ids)?;
        let mut node_count = 0usize;
        let mut delta_bytes = 0usize;
        for (idx, &kept) in keep.iter().enumerate() {
            if kept {
                node_count += 1;
                delta_bytes = delta_bytes.saturating_add(self.nodes[idx].page_bytes.len());
            }
        }
        Ok((node_count, delta_bytes))
    }

    /// Prunes all snapshot nodes not reachable as ancestors of `live_ids` (always keeping
    /// root `SnapshotId(0)` at index `0`), reclaiming orphaned `page_bytes` and node slots.
    ///
    /// Returns a remapping table `old_id.0 as usize -> Option<SnapshotId>` so callers can
    /// update retained [`SnapshotId`] handles.
    pub fn compact_reachable(
        &mut self,
        live_ids: &[SnapshotId],
    ) -> Result<Vec<Option<SnapshotId>>, SnapshotError> {
        let keep = self.ancestor_mask(live_ids)?;
        let mut remap: Vec<Option<SnapshotId>> = vec![None; self.nodes.len()];
        let mut next_idx = 0u32;
        for (old_idx, &kept) in keep.iter().enumerate() {
            if kept {
                remap[old_idx] = Some(SnapshotId(next_idx));
                next_idx += 1;
            }
        }

        if next_idx as usize == self.nodes.len() {
            return Ok(remap);
        }

        let mut new_nodes = Vec::with_capacity(next_idx as usize);
        let mut new_total_delta_bytes = 0usize;
        for (old_idx, mut node) in self.nodes.drain(..).enumerate() {
            if let Some(new_id) = remap[old_idx] {
                node.id = new_id;
                node.parent = node.parent.and_then(|p| remap[p.0 as usize]);
                node.children = node
                    .children
                    .into_iter()
                    .filter_map(|c| remap[c.0 as usize])
                    .collect();
                new_total_delta_bytes =
                    new_total_delta_bytes.saturating_add(node.page_bytes.len());
                new_nodes.push(node);
            }
        }
        self.nodes = new_nodes;
        self.total_delta_bytes = new_total_delta_bytes;
        Ok(remap)
    }

    /// Rewinds `arena` in-place from `(current, arena.dirty_bitmap())` to `target`,
    /// restoring **ONLY** the minimal set of dirty `16 KiB` pages.
    ///
    /// When `current == target` (the common hot in-place rewind path), zero tree-diff
    /// pages are added and ONLY `arena.cow_ram().dirty_bitmap()` is touched.
    pub fn rewind_in_place(
        &self,
        arena: &mut GuestMemoryArena,
        current: SnapshotId,
        target: SnapshotId,
    ) -> Result<RewindStats, SnapshotError> {
        let t0 = Instant::now();
        self.check_arena_size(arena)?;
        let _ = self.node(current)?;
        let _ = self.node(target)?;

        let mut pages_to_restore = *arena.cow_ram().dirty_bitmap();
        if current != target {
            let ancestor = self.lca(current, target)?;
            let mut cur = current;
            while cur != ancestor {
                let n = &self.nodes[cur.0 as usize];
                pages_to_restore.union_with(&n.dirty_since_parent);
                let Some(p) = n.parent else {
                    break;
                };
                cur = p;
            }
            let mut tgt = target;
            while tgt != ancestor {
                let n = &self.nodes[tgt.0 as usize];
                pages_to_restore.union_with(&n.dirty_since_parent);
                let Some(p) = n.parent else {
                    break;
                };
                tgt = p;
            }
        }
        pages_to_restore.mask_to_pages(self.page_count);

        self.restore_masked_bitmap(arena, target, &pages_to_restore, t0)
    }

    /// Materializes `target` into a freshly zeroed [`GuestMemoryArena`], copying ONLY
    /// pages in `base_populated | cumulative_dirty(target)` (leaving all clean zero
    /// pages unallocated at `0 B` RSS).
    pub fn materialize_into_zeroed_arena(
        &self,
        target: SnapshotId,
        arena: &mut GuestMemoryArena,
    ) -> Result<RewindStats, SnapshotError> {
        let t0 = Instant::now();
        self.check_arena_size(arena)?;
        let target_node = self.node(target)?;

        let mut active = self.base_populated;
        active.union_with(&target_node.cumulative_dirty);
        active.mask_to_pages(self.page_count);

        self.restore_masked_bitmap(arena, target, &active, t0)
    }

    fn restore_masked_bitmap(
        &self,
        arena: &mut GuestMemoryArena,
        target: SnapshotId,
        pages_to_restore: &DirtyBitmap,
        t0: Instant,
    ) -> Result<RewindStats, SnapshotError> {
        let target_node = &self.nodes[target.0 as usize];
        let target_cum = &target_node.cumulative_dirty;

        // Collect ancestor delta chain (target -> root, excluding root) only if needed.
        let mut chain: Vec<usize> = Vec::new();
        if target_cum.any() {
            let mut cursor = Some(target);
            while let Some(id) = cursor {
                let idx = id.0 as usize;
                let node = &self.nodes[idx];
                if node.dirty_since_parent.any() {
                    chain.push(idx);
                }
                cursor = node.parent;
            }
        }

        let base_slice = self.base_pages.as_slice();
        let mut stats = RewindStats::default();
        let mut zero_run: Option<(usize, usize)> = None;

        for page_idx in pages_to_restore.iter_dirty() {
            stats.dirty_pages_restored += 1;

            if target_cum.is_set(page_idx) {
                if let Some((start, count)) = zero_run.take() {
                    arena.cow_ram_mut().scrub_and_release_pages(start, count)?;
                }
                let mut copied = false;
                for &node_idx in &chain {
                    if let Some(src) = self.nodes[node_idx].page_slice(page_idx) {
                        arena
                            .cow_ram_mut()
                            .page_mut_untracked(page_idx)?
                            .copy_from_slice(src);
                        stats.restored_from_delta += 1;
                        stats.bytes_copied += PAGE_SIZE;
                        copied = true;
                        break;
                    }
                }
                if !copied {
                    // Defensive fallback: should never happen when cumulative_dirty holds.
                    arena.cow_ram_mut().scrub_and_release_pages(page_idx, 1)?;
                    stats.zero_scrubbed_pages += 1;
                }
            } else if self.base_populated.is_set(page_idx) {
                if let Some((start, count)) = zero_run.take() {
                    arena.cow_ram_mut().scrub_and_release_pages(start, count)?;
                }
                let offset = page_idx << PAGE_SHIFT;
                let src = &base_slice[offset..(offset + PAGE_SIZE)];
                arena
                    .cow_ram_mut()
                    .page_mut_untracked(page_idx)?
                    .copy_from_slice(src);
                stats.restored_from_base += 1;
                stats.bytes_copied += PAGE_SIZE;
            } else {
                stats.zero_scrubbed_pages += 1;
                match zero_run {
                    Some((start, count)) if start + count == page_idx => {
                        zero_run = Some((start, count + 1));
                    }
                    Some((start, count)) => {
                        arena.cow_ram_mut().scrub_and_release_pages(start, count)?;
                        zero_run = Some((page_idx, 1));
                    }
                    None => {
                        zero_run = Some((page_idx, 1));
                    }
                }
            }
        }

        if let Some((start, count)) = zero_run {
            arena.cow_ram_mut().scrub_and_release_pages(start, count)?;
        }

        arena.cow_ram_mut().clear_dirty_bitmap();
        stats.elapsed_ns = t0.elapsed().as_nanos() as u64;
        Ok(stats)
    }

    /// Forks `live_parent` into `ways` pre-warmed [`WorldShell`]s drawn from `pool`,
    /// copying **ONLY** active dirty `16 KiB` pages recorded in the `1 KiB` bitmap into
    /// each warm shell while sharing `0 B`-duplicated `KVM_MEM_READONLY` weight slabs.
    pub fn fork_n(
        &mut self,
        parent: SnapshotId,
        live_parent: &mut GuestMemoryArena,
        pool: &mut WarmShellPool,
        ways: usize,
    ) -> Result<ForkBatch, SnapshotError> {
        let t0 = Instant::now();
        let _ = self.node(parent)?;
        self.check_arena_size(live_parent)?;

        if pool.len() < ways {
            return Err(SnapshotError::InsufficientShells {
                required: ways,
                available: pool.len(),
            });
        }

        let fork_root = if live_parent.cow_ram().dirty_bitmap().any() {
            self.capture_delta(parent, live_parent)?
        } else {
            parent
        };

        let mut worlds = Vec::with_capacity(ways);
        let mut stats = Vec::with_capacity(ways);
        for _ in 0..ways {
            let mut shell = pool.acquire()?;
            let st = shell.rewind_to(self, fork_root)?;
            worlds.push(shell);
            stats.push(st);
        }

        Ok(ForkBatch {
            fork_root,
            worlds,
            stats,
            total_elapsed_ns: t0.elapsed().as_nanos() as u64,
        })
    }

    /// Performs a pooled 4-way World-Fork (`MAX_FORK_WAYS = 4`) matching the `q-cell`
    /// speculative hive topology on M2's 4 Blizzard E-cores.
    pub fn fork_4way(
        &mut self,
        parent: SnapshotId,
        live_parent: &mut GuestMemoryArena,
        pool: &mut WarmShellPool,
    ) -> Result<Fork4Result, SnapshotError> {
        let batch = self.fork_n(parent, live_parent, pool, MAX_FORK_WAYS)?;
        let worlds: [WorldShell; MAX_FORK_WAYS] = batch
            .worlds
            .try_into()
            .map_err(|_| SnapshotError::InsufficientShells {
                required: MAX_FORK_WAYS,
                available: 0,
            })?;
        let stats: [RewindStats; MAX_FORK_WAYS] = batch
            .stats
            .try_into()
            .map_err(|_| SnapshotError::InsufficientShells {
                required: MAX_FORK_WAYS,
                available: 0,
            })?;
        Ok(Fork4Result {
            fork_root: batch.fork_root,
            worlds,
            stats,
            total_elapsed_ns: batch.total_elapsed_ns,
        })
    }
}

/// A live forked VM memory shell tracking its current [`SnapshotId`] position in a [`SnapshotTree`].
#[derive(Debug)]
pub struct WorldShell {
    pub arena: GuestMemoryArena,
    snapshot: SnapshotId,
}

impl WorldShell {
    /// Current committed snapshot baseline of this shell.
    #[inline]
    #[must_use]
    pub const fn snapshot(&self) -> SnapshotId {
        self.snapshot
    }

    /// Rewinds this shell in-place to `target` using minimal dirty-bitmap restoration.
    pub fn rewind_to(
        &mut self,
        tree: &SnapshotTree,
        target: SnapshotId,
    ) -> Result<RewindStats, SnapshotError> {
        let stats = tree.rewind_in_place(&mut self.arena, self.snapshot, target)?;
        self.snapshot = target;
        Ok(stats)
    }

    /// Commits this shell's uncommitted dirty pages as a child snapshot in `tree`.
    pub fn commit(&mut self, tree: &mut SnapshotTree) -> Result<SnapshotId, SnapshotError> {
        let next = tree.capture_delta(self.snapshot, &mut self.arena)?;
        self.snapshot = next;
        Ok(next)
    }
}

/// Pool of pre-warmed [`WorldShell`]s seeded at `SnapshotId(0)` (`mem.snap` equivalent)
/// with `0 B`-duplicated `KVM_MEM_READONLY` weight slabs.
#[derive(Debug)]
pub struct WarmShellPool {
    shells: Vec<WorldShell>,
}

impl WarmShellPool {
    /// Pre-warms `count` shells from `template` seeded at `tree.root()`.
    pub fn new(
        tree: &SnapshotTree,
        template: &GuestMemoryArena,
        count: usize,
    ) -> Result<Self, SnapshotError> {
        tree.check_arena_size(template)?;
        let mut shells = Vec::with_capacity(count);
        for _ in 0..count {
            let mut arena = template.clone_shell_sharing_weights()?;
            let _ = tree.materialize_into_zeroed_arena(tree.root(), &mut arena)?;
            shells.push(WorldShell {
                arena,
                snapshot: tree.root(),
            });
        }
        Ok(Self { shells })
    }

    /// Pre-warms the canonical 4-slot pool (`MAX_FORK_WAYS = 4`) for 4-way World-Forks.
    pub fn new_4way(
        tree: &SnapshotTree,
        template: &GuestMemoryArena,
    ) -> Result<Self, SnapshotError> {
        Self::new(tree, template, MAX_FORK_WAYS)
    }

    /// Number of currently idle warm shells ready in the pool.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.shells.len()
    }

    /// Returns `true` if no idle warm shells remain in the pool.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.shells.is_empty()
    }

    /// Pops one warm shell from the pool.
    pub fn acquire(&mut self) -> Result<WorldShell, SnapshotError> {
        self.shells.pop().ok_or(SnapshotError::EmptyPool)
    }

    /// Rewinds `shell` back to `tree.root()` (scrubbing dirty scratch pages with
    /// `explicit_bzero` + `MADV_DONTNEED`) and returns it to the warm pool.
    pub fn recycle(
        &mut self,
        tree: &SnapshotTree,
        mut shell: WorldShell,
    ) -> Result<RewindStats, SnapshotError> {
        let stats = shell.rewind_to(tree, tree.root())?;
        self.shells.push(shell);
        Ok(stats)
    }
}

/// Output of a general `N`-way fork from [`SnapshotTree::fork_n`].
#[derive(Debug)]
pub struct ForkBatch {
    pub fork_root: SnapshotId,
    pub worlds: Vec<WorldShell>,
    pub stats: Vec<RewindStats>,
    pub total_elapsed_ns: u64,
}

/// Output of a 4-way speculative hive fork from [`SnapshotTree::fork_4way`].
#[derive(Debug)]
pub struct Fork4Result {
    pub fork_root: SnapshotId,
    pub worlds: [WorldShell; MAX_FORK_WAYS],
    pub stats: [RewindStats; MAX_FORK_WAYS],
    pub total_elapsed_ns: u64,
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::arena::ReadOnlyWeightSlab;
    use crate::{IPA_RO_WEIGHTS_BASE, MAX_COW_RAM_BYTES};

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

    #[test]
    fn byte_exact_full_arena_restoration_and_zero_scrub() {
        const PAGES: usize = 256; // 4 MiB full byte-by-byte verification
        let mut arena = GuestMemoryArena::new(PAGES * PAGE_SIZE).expect("arena");
        let mut page_buf = [0u8; PAGE_SIZE];

        // Populate 64 baseline pages with unique deterministic payloads.
        for p in 0..64 {
            fill_deterministic_page(&mut page_buf, 1_000 + p as u64);
            arena.cow_ram_mut().write_page(p * 2, &page_buf).expect("base write");
        }
        let reference = arena.cow_ram().as_slice().to_vec();

        let tree = SnapshotTree::from_arena(&mut arena).expect("base snapshot");
        assert!(arena.cow_ram().dirty_bitmap().is_empty());
        assert_eq!(tree.base_populated().count_dirty(), 64);

        // Dirty 32 populated golden pages + 32 zero-baseline scratch pages (= 64 dirty pages / 1 MiB).
        for i in 0..32 {
            fill_deterministic_page(&mut page_buf, 9_000 + i as u64);
            arena
                .cow_ram_mut()
                .write_page(i * 2, &page_buf)
                .expect("mutate golden");
            fill_deterministic_page(&mut page_buf, 19_000 + i as u64);
            arena
                .cow_ram_mut()
                .write_page(128 + i, &page_buf)
                .expect("mutate scratch");
        }
        assert_eq!(arena.cow_ram().dirty_bitmap().count_dirty(), 64);
        assert_ne!(arena.cow_ram().as_slice(), reference.as_slice());

        let stats = tree
            .rewind_in_place(&mut arena, tree.root(), tree.root())
            .expect("rewind");
        assert_eq!(stats.dirty_pages_restored, 64);
        assert_eq!(stats.restored_from_base, 32);
        assert_eq!(stats.zero_scrubbed_pages, 32);
        assert_eq!(stats.restored_from_delta, 0);
        assert_eq!(stats.bytes_copied, 32 * PAGE_SIZE);
        assert!(arena.cow_ram().dirty_bitmap().is_empty());

        // Every single byte of all 4 MiB must match byte-for-byte.
        assert_eq!(arena.cow_ram().as_slice(), reference.as_slice());
    }

    #[test]
    fn four_way_fork_tree_isolation_and_cross_branch_rewind() {
        const PAGES: usize = 512; // 8 MiB arena
        let weights = Arc::new(
            ReadOnlyWeightSlab::from_bytes(&[0x3Cu8; 4 * PAGE_SIZE]).expect("weights"),
        );

        let mut parent = GuestMemoryArena::new(PAGES * PAGE_SIZE).expect("parent");
        parent
            .attach_default_weights(Arc::clone(&weights))
            .expect("attach weights");

        let mut page_buf = [0u8; PAGE_SIZE];
        for p in 0..24 {
            fill_deterministic_page(&mut page_buf, 100 + p as u64);
            parent.cow_ram_mut().write_page(p, &page_buf).expect("seed s0");
        }
        let s0_ref = parent.cow_ram().as_slice().to_vec();

        let mut tree = SnapshotTree::from_arena(&mut parent).expect("tree");
        let mut pool = WarmShellPool::new_4way(&tree, &parent).expect("pool");
        assert_eq!(pool.len(), MAX_FORK_WAYS);

        // Parent mutates 16 pages (8 existing + 8 new) before 4-way fork.
        for i in 0..8 {
            fill_deterministic_page(&mut page_buf, 200 + i as u64);
            parent.cow_ram_mut().write_page(i, &page_buf).expect("s1 override");
            fill_deterministic_page(&mut page_buf, 300 + i as u64);
            parent
                .cow_ram_mut()
                .write_page(100 + i, &page_buf)
                .expect("s1 new");
        }
        let s1_ref = parent.cow_ram().as_slice().to_vec();

        let mut fork = tree
            .fork_4way(tree.root(), &mut parent, &mut pool)
            .expect("4-way fork");
        assert!(pool.is_empty());
        assert_eq!(tree.meta(fork.fork_root).expect("meta").delta_pages, 16);

        let parent_weight_hva = parent.readonly_slots()[0].descriptor().userspace_addr;
        for (world, st) in fork.worlds.iter().zip(fork.stats.iter()) {
            // Each warm shell copied ONLY the 16 dirty pages from the 1 KiB bitmap.
            assert_eq!(st.dirty_pages_restored, 16);
            assert_eq!(st.restored_from_delta, 16);
            assert_eq!(st.bytes_copied, 16 * PAGE_SIZE);
            // Zero-copy RO weight slab sharing across all 4 forks.
            assert_eq!(
                world.arena.readonly_slots()[0]
                    .descriptor()
                    .userspace_addr,
                parent_weight_hva
            );
            assert_eq!(
                world
                    .arena
                    .resolve_guest_read(IPA_RO_WEIGHTS_BASE, 4 * PAGE_SIZE)
                    .expect("RO read"),
                weights.as_bytes()
            );
            assert_eq!(world.arena.cow_ram().as_slice(), s1_ref.as_slice());
        }

        // All 4 forks diverge independently and commit child snapshots under fork_root.
        let mut child_ids = [SnapshotId(0); MAX_FORK_WAYS];
        let mut child_refs: Vec<Vec<u8>> = Vec::with_capacity(MAX_FORK_WAYS);
        for (i, world) in fork.worlds.iter_mut().enumerate() {
            // Shared page 4 diverges differently in every fork, plus disjoint pages 200 + i*10.
            fill_deterministic_page(&mut page_buf, 5_000 + i as u64);
            world.arena.cow_ram_mut().write_page(4, &page_buf).expect("diverge p4");
            fill_deterministic_page(&mut page_buf, 6_000 + i as u64);
            world
                .arena
                .cow_ram_mut()
                .write_page(200 + i * 10, &page_buf)
                .expect("diverge unique");
            child_refs.push(world.arena.cow_ram().as_slice().to_vec());
            child_ids[i] = world.commit(&mut tree).expect("commit child");
        }
        assert_eq!(tree.children(fork.fork_root).expect("children"), &child_ids);
        assert_eq!(tree.lca(child_ids[0], child_ids[2]).expect("lca"), fork.fork_root);

        // Dirty extra scratch page on world 0, then cross-branch jump C0 -> C2 -> S1 -> S0!
        fill_deterministic_page(&mut page_buf, 99_999);
        fork.worlds[0]
            .arena
            .cow_ram_mut()
            .write_page(400, &page_buf)
            .expect("extra dirty");

        let jump_c2 = fork.worlds[0]
            .rewind_to(&tree, child_ids[2])
            .expect("jump C0 -> C2");
        // Minimal LCA symmetric diff: {400 (live)} U {4, 200 (C0)} U {4, 220 (C2)} = 4 pages!
        assert_eq!(jump_c2.dirty_pages_restored, 4);
        assert_eq!(
            fork.worlds[0].arena.cow_ram().as_slice(),
            child_refs[2].as_slice()
        );

        let back_s1 = fork.worlds[0]
            .rewind_to(&tree, fork.fork_root)
            .expect("rewind C2 -> S1");
        assert_eq!(back_s1.dirty_pages_restored, 2); // pages 4 and 220 only
        assert_eq!(fork.worlds[0].arena.cow_ram().as_slice(), s1_ref.as_slice());

        let back_s0 = fork.worlds[0]
            .rewind_to(&tree, tree.root())
            .expect("rewind S1 -> S0");
        assert_eq!(back_s0.dirty_pages_restored, 16);
        assert_eq!(fork.worlds[0].arena.cow_ram().as_slice(), s0_ref.as_slice());

        // Recycle all 4 worlds back into the warm pool.
        for world in fork.worlds {
            let _ = pool.recycle(&tree, world).expect("recycle");
        }
        assert_eq!(pool.len(), MAX_FORK_WAYS);
    }

    #[test]
    fn kvm_dirty_log_ingestion_drives_incremental_rewind() {
        const PAGES: usize = 128; // 2 MiB
        let mut arena = GuestMemoryArena::new(PAGES * PAGE_SIZE).expect("arena");
        let mut page_buf = [0u8; PAGE_SIZE];
        fill_deterministic_page(&mut page_buf, 42);
        arena.cow_ram_mut().write_page(7, &page_buf).expect("seed p7");
        let golden_p7 = page_buf;

        let tree = SnapshotTree::from_arena(&mut arena).expect("tree");

        // Simulate KVM guest writes via untracked page pointers + KVM_GET_DIRTY_LOG bitmap.
        arena.cow_ram_mut().page_mut_untracked(7).expect("p7").fill(0xEE);
        arena.cow_ram_mut().page_mut_untracked(99).expect("p99").fill(0x77);

        let mut kvm_log = DirtyBitmap::new();
        kvm_log.set(7);
        kvm_log.set(99);
        kvm_log.set(8191); // Out of range for 128-page slot; must be safely masked.
        arena.cow_ram_mut().ingest_kvm_dirty_bitmap(&kvm_log);
        assert_eq!(
            arena.cow_ram().dirty_bitmap().iter_dirty().collect::<Vec<_>>(),
            [7, 99]
        );

        let stats = tree
            .rewind_in_place(&mut arena, tree.root(), tree.root())
            .expect("rewind");
        assert_eq!(stats.dirty_pages_restored, 2);
        assert_eq!(stats.restored_from_base, 1);
        assert_eq!(stats.zero_scrubbed_pages, 1);
        assert_eq!(arena.cow_ram().read_page(7).expect("p7"), &golden_p7);
        assert!(arena.cow_ram().read_page(99).expect("p99").iter().all(|&b| b == 0));
    }

    #[test]
    fn benchmark_sub_4ms_rewind_64_dirty_pages_1mib() {
        // Full 128 MiB (8,192 × 16 KiB pages) CoW slot matching the exact 1 KiB dirty bitmap.
        let weights = Arc::new(
            ReadOnlyWeightSlab::from_bytes(&[0x7Au8; 8 * PAGE_SIZE]).expect("weights"),
        );
        let mut arena = GuestMemoryArena::new(MAX_COW_RAM_BYTES).expect("128 MiB CoW arena");
        arena
            .attach_default_weights(Arc::clone(&weights))
            .expect("attach RO weights");

        // Populate 96 golden pages scattered across the entire 0..8192 page span.
        let golden_pages: Vec<usize> = (0..96).map(|i| (i * 85) % 8192).collect();
        let mut golden_data = Vec::with_capacity(golden_pages.len());
        for (idx, &p) in golden_pages.iter().enumerate() {
            let mut buf = [0u8; PAGE_SIZE];
            fill_deterministic_page(&mut buf, 0xBEEF_0000 + idx as u64);
            arena.cow_ram_mut().write_page(p, &buf).expect("write golden");
            golden_data.push(buf);
        }

        let tree = SnapshotTree::from_arena(&mut arena).expect("golden 128 MiB base");

        // 64 dirty pages (1 MiB total): 48 populated golden pages + 16 zero-baseline scratch pages
        // (including page 8191, the final bit of the 128th u64 word in the 1 KiB bitmap).
        let dirty_populated: Vec<usize> = golden_pages[..48].to_vec();
        let mut dirty_scratch: Vec<usize> = (0..15).map(|i| 4_000 + i).collect();
        dirty_scratch.push(8_191);
        assert!(dirty_scratch.iter().all(|p| !golden_pages.contains(p)));
        let mut scratch_payload = [0u8; PAGE_SIZE];
        fill_deterministic_page(&mut scratch_payload, 0xDEAD_C0DE);

        let mut samples_ns = Vec::with_capacity(10);
        for iter in 0..11 {
            // Dirty exactly 64 × 16 KiB = 1 MiB across the 128 MiB guest address space.
            for &p in &dirty_populated {
                arena
                    .cow_ram_mut()
                    .write_page(p, &scratch_payload)
                    .expect("dirty pop");
            }
            for &p in &dirty_scratch {
                arena
                    .cow_ram_mut()
                    .write_page(p, &scratch_payload)
                    .expect("dirty scratch");
            }
            assert_eq!(arena.cow_ram().dirty_bitmap().count_dirty(), 64);

            let stats = tree
                .rewind_in_place(&mut arena, tree.root(), tree.root())
                .expect("rewind 64 dirty pages");
            assert_eq!(stats.dirty_pages_restored, 64);
            assert_eq!(stats.restored_from_base, 48);
            assert_eq!(stats.zero_scrubbed_pages, 16);
            assert_eq!(stats.bytes_copied, 48 * PAGE_SIZE);
            assert!(arena.cow_ram().dirty_bitmap().is_empty());

            // Skip iter 0 (warmup), record 10 timed iterations.
            if iter > 0 {
                samples_ns.push(stats.elapsed_ns);
            }
        }

        // Verify byte-exact restoration of all 96 golden pages (48 rewound + 48 untouched)
        // and zero-residue scrubbing of all 16 scratch pages.
        for (&p, expected) in golden_pages.iter().zip(golden_data.iter()) {
            assert_eq!(arena.cow_ram().read_page(p).expect("verify golden"), expected);
        }
        for &p in &dirty_scratch {
            assert!(
                arena
                    .cow_ram()
                    .read_page(p)
                    .expect("verify zero")
                    .iter()
                    .all(|&b| b == 0)
            );
        }

        samples_ns.sort_unstable();
        let p50_us = samples_ns[samples_ns.len() / 2] as f64 / 1_000.0;
        let p50_ms = p50_us / 1_000.0;
        let max_ns = *samples_ns.last().expect("samples");
        let max_us = max_ns as f64 / 1_000.0;
        let max_ms = max_us / 1_000.0;
        let mean_us =
            (samples_ns.iter().sum::<u64>() as f64 / samples_ns.len() as f64) / 1_000.0;
        eprintln!(
            "[cow-fork bench] 128 MiB arena, 64 dirty pages (1 MiB) rewind: p50={p50_us:.1} us ({p50_ms:.3} ms), mean={mean_us:.1} us, max={max_us:.1} us ({max_ms:.3} ms) [budget <4.000 ms]",
        );

        assert!(
            max_ns < 4_000_000,
            "rewind of 64 dirty pages (1 MiB) exceeded 4 ms budget: max={max_us:.1} us"
        );
    }

    #[test]
    fn benchmark_4way_fork_64_dirty_pages_1mib() {
        let weights = Arc::new(
            ReadOnlyWeightSlab::from_bytes(&[0x55u8; 4 * PAGE_SIZE]).expect("weights"),
        );
        let mut parent = GuestMemoryArena::new(MAX_COW_RAM_BYTES).expect("128 MiB parent");
        parent
            .attach_default_weights(Arc::clone(&weights))
            .expect("attach weights");

        let mut tree = SnapshotTree::from_arena(&mut parent).expect("tree");
        let mut pool = WarmShellPool::new_4way(&tree, &parent).expect("4-way warm pool");

        // Parent dirties 64 pages (1 MiB) before 4-way fork.
        let mut expected_pages = Vec::with_capacity(64);
        for i in 0..64 {
            let page_idx = i * 127; // spread across all 128 u64 words (0..8001)
            let mut buf = [0u8; PAGE_SIZE];
            fill_deterministic_page(&mut buf, 77_000 + i as u64);
            parent
                .cow_ram_mut()
                .write_page(page_idx, &buf)
                .expect("parent dirty");
            expected_pages.push((page_idx, buf));
        }

        let fork = tree
            .fork_4way(tree.root(), &mut parent, &mut pool)
            .expect("4-way fork");
        let total_ms = fork.total_elapsed_ns as f64 / 1_000_000.0;
        eprintln!(
            "[cow-fork bench] 128 MiB 4-way fork (64 dirty pages = 1 MiB/world, 0 B dup RO weights): total={total_ms:.3} ms [budget <15.000 ms]"
        );

        assert!(
            fork.total_elapsed_ns < 15_000_000,
            "4-way fork exceeded 15 ms ceiling: {total_ms:.3} ms"
        );

        let weight_hva = parent.readonly_slots()[0].descriptor().userspace_addr;
        for (world, st) in fork.worlds.iter().zip(fork.stats.iter()) {
            assert_eq!(st.dirty_pages_restored, 64);
            assert_eq!(st.bytes_copied, 64 * PAGE_SIZE);
            assert_eq!(
                world.arena.readonly_slots()[0]
                    .descriptor()
                    .userspace_addr,
                weight_hva
            );
            for (page_idx, expected) in &expected_pages {
                assert_eq!(
                    world
                        .arena
                        .cow_ram()
                        .read_page(*page_idx)
                        .expect("fork page"),
                    expected
                );
            }
        }
    }

    #[test]
    fn multi_gen_same_page_overwrite_noop_rewind_and_error_guards() {
        const PAGES: usize = 32;
        let mut arena = GuestMemoryArena::new(PAGES * PAGE_SIZE).expect("arena");
        let mut p_base = [0u8; PAGE_SIZE];
        let mut p_s1 = [0u8; PAGE_SIZE];
        let mut p_s2 = [0u8; PAGE_SIZE];
        let mut p_s3 = [0u8; PAGE_SIZE];
        let mut p_branch = [0u8; PAGE_SIZE];
        fill_deterministic_page(&mut p_base, 1);
        fill_deterministic_page(&mut p_s1, 2);
        fill_deterministic_page(&mut p_s2, 3);
        fill_deterministic_page(&mut p_s3, 4);
        fill_deterministic_page(&mut p_branch, 5);

        // S0: page 3 populated with p_base.
        arena.cow_ram_mut().write_page(3, &p_base).expect("base");
        let mut tree = SnapshotTree::from_arena(&mut arena).expect("tree");
        let s0 = tree.root();

        // No-op rewind on clean arena touches 0 pages.
        let noop = tree
            .rewind_in_place(&mut arena, s0, s0)
            .expect("noop rewind");
        assert_eq!(noop.dirty_pages_restored, 0);
        assert_eq!(noop.bytes_copied, 0);
        assert_eq!(noop.zero_scrubbed_pages, 0);

        // S0 -> S1 -> S2 -> S3 all overwriting page 3 (+ disjoint scratch page per gen).
        arena.cow_ram_mut().write_page(3, &p_s1).expect("s1 p3");
        arena.cow_ram_mut().write_page(10, &p_s1).expect("s1 p10");
        let s1 = tree.capture_delta(s0, &mut arena).expect("s1");

        arena.cow_ram_mut().write_page(3, &p_s2).expect("s2 p3");
        arena.cow_ram_mut().write_page(11, &p_s2).expect("s2 p11");
        let s2 = tree.capture_delta(s1, &mut arena).expect("s2");

        arena.cow_ram_mut().write_page(3, &p_s3).expect("s3 p3");
        let s3 = tree.capture_delta(s2, &mut arena).expect("s3");

        // Rewind S3 -> S1 and branch off B1 overwriting page 3 differently.
        let _ = tree.rewind_in_place(&mut arena, s3, s1).expect("s3->s1");
        assert_eq!(arena.cow_ram().read_page(3).expect("p3"), &p_s1);
        assert!(arena.cow_ram().read_page(11).expect("p11 scrubbed").iter().all(|&b| b == 0));

        arena.cow_ram_mut().write_page(3, &p_branch).expect("b1 p3");
        let b1 = tree.capture_delta(s1, &mut arena).expect("b1");
        assert_eq!(tree.lca(s3, b1).expect("lca"), s1);

        // Jump B1 -> S3 -> S2 -> S0 -> B1 verifying newest ancestor delta wins every time.
        let _ = tree.rewind_in_place(&mut arena, b1, s3).expect("b1->s3");
        assert_eq!(arena.cow_ram().read_page(3).expect("p3=s3"), &p_s3);
        assert_eq!(arena.cow_ram().read_page(11).expect("p11=s2"), &p_s2);

        let _ = tree.rewind_in_place(&mut arena, s3, s2).expect("s3->s2");
        assert_eq!(arena.cow_ram().read_page(3).expect("p3=s2"), &p_s2);

        let _ = tree.rewind_in_place(&mut arena, s2, s0).expect("s2->s0");
        assert_eq!(arena.cow_ram().read_page(3).expect("p3=base"), &p_base);
        assert!(arena.cow_ram().read_page(10).expect("p10=0").iter().all(|&b| b == 0));

        let _ = tree.rewind_in_place(&mut arena, s0, b1).expect("s0->b1");
        assert_eq!(arena.cow_ram().read_page(3).expect("p3=branch"), &p_branch);
        assert_eq!(arena.cow_ram().read_page(10).expect("p10=s1"), &p_s1);

        // Error guards: ArenaSizeMismatch, InvalidSnapshot, InsufficientShells (without mutating parent).
        let mut wrong_arena = GuestMemoryArena::new(16 * PAGE_SIZE).expect("wrong");
        assert_eq!(
            tree.rewind_in_place(&mut wrong_arena, s0, s0).unwrap_err(),
            SnapshotError::ArenaSizeMismatch {
                expected: PAGES * PAGE_SIZE,
                actual: 16 * PAGE_SIZE,
            }
        );
        assert_eq!(
            tree.rewind_in_place(&mut arena, s0, SnapshotId(999)).unwrap_err(),
            SnapshotError::InvalidSnapshot(SnapshotId(999))
        );

        let mut small_pool = WarmShellPool::new(&tree, &arena, 1).expect("1-shell pool");
        let nodes_before = tree.len();
        arena.cow_ram_mut().write_page(20, &p_s1).expect("dirty p20");
        assert_eq!(
            tree.fork_n(b1, &mut arena, &mut small_pool, 2).unwrap_err(),
            SnapshotError::InsufficientShells {
                required: 2,
                available: 1,
            }
        );
        // Failed fork_n must NOT capture a spurious node or clear parent's dirty bitmap.
        assert_eq!(tree.len(), nodes_before);
        assert!(arena.cow_ram().dirty_bitmap().is_set(20));

        // fork_n with ways == 0 succeeds cleanly without consuming shells.
        let empty_batch = tree.fork_n(b1, &mut arena, &mut small_pool, 0).expect("0-way");
        assert!(empty_batch.worlds.is_empty());
        assert_eq!(small_pool.len(), 1);
    }

    #[test]
    fn enforces_node_and_delta_byte_caps_and_reclaims_orphans_on_compact() {
        const PAGES: usize = 16;
        let mut arena = GuestMemoryArena::new(PAGES * PAGE_SIZE).expect("arena");
        let mut tree = SnapshotTree::from_arena(&mut arena).expect("tree");
        assert_eq!(tree.max_nodes(), DEFAULT_MAX_SNAPSHOT_NODES);
        assert_eq!(tree.max_total_delta_bytes(), DEFAULT_MAX_TOTAL_DELTA_BYTES);
        assert_eq!(tree.total_delta_bytes(), 0);

        // 1. Node cap: allow 3 nodes total (root + 2 deltas); 3rd delta fails without clearing dirty bitmap.
        tree.set_limits(3, DEFAULT_MAX_TOTAL_DELTA_BYTES);
        let mut buf = [0u8; PAGE_SIZE];
        fill_deterministic_page(&mut buf, 11);
        arena.cow_ram_mut().write_page(1, &buf).expect("p1");
        let s1 = tree.capture_delta(tree.root(), &mut arena).expect("s1");

        fill_deterministic_page(&mut buf, 22);
        arena.cow_ram_mut().write_page(2, &buf).expect("p2");
        let s2 = tree.capture_delta(s1, &mut arena).expect("s2");
        assert_eq!(tree.len(), 3);
        assert_eq!(tree.total_delta_bytes(), 2 * PAGE_SIZE);

        fill_deterministic_page(&mut buf, 33);
        arena.cow_ram_mut().write_page(3, &buf).expect("p3");
        assert_eq!(
            tree.capture_delta(s2, &mut arena).unwrap_err(),
            SnapshotError::SnapshotLimitExceeded
        );
        assert_eq!(tree.len(), 3);
        assert!(arena.cow_ram().dirty_bitmap().is_set(3));

        // 2. Compaction retaining only `s1` frees `s2` (reclaiming both node slot and 16 KiB bytes).
        let remap = tree.compact_reachable(&[s1]).expect("compact");
        let s1_new = remap[s1.0 as usize].expect("s1 kept");
        assert!(remap[s2.0 as usize].is_none());
        assert_eq!(tree.len(), 2);
        assert_eq!(tree.total_delta_bytes(), PAGE_SIZE);

        // Now capturing under `s1_new` succeeds cleanly within the 3-node cap!
        let _ = tree.rewind_in_place(&mut arena, s1_new, s1_new).expect("rewind");
        fill_deterministic_page(&mut buf, 44);
        arena.cow_ram_mut().write_page(4, &buf).expect("p4");
        let s3 = tree.capture_delta(s1_new, &mut arena).expect("s3 after compact");
        assert_eq!(tree.len(), 3);
        assert_eq!(tree.total_delta_bytes(), 2 * PAGE_SIZE);

        // 3. Cumulative delta-byte cap: cap at 2 * PAGE_SIZE; dirtying 1 more page must fail before allocation.
        tree.set_limits(64, 2 * PAGE_SIZE);
        fill_deterministic_page(&mut buf, 55);
        arena.cow_ram_mut().write_page(5, &buf).expect("p5");
        assert_eq!(
            tree.capture_delta(s3, &mut arena).unwrap_err(),
            SnapshotError::SnapshotLimitExceeded
        );
        assert_eq!(tree.len(), 3);
        assert_eq!(tree.total_delta_bytes(), 2 * PAGE_SIZE);
        assert!(arena.cow_ram().dirty_bitmap().is_set(5));
    }
}
