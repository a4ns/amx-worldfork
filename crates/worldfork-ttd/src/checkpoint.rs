//! CoW Page Checkpoint Timeline & `1 KiB` Dirty-Bitmap Watchpoint Pruning Index.
//!
//! Wraps [`cow_fork::SnapshotTree`] so every cooperative EL1 checkpoint stores ONLY
//! the dirty `16 KiB` pages recorded since the prior checkpoint alongside the exact
//! [`Arm64Regs`] architectural snapshot (with mandatory Apple AMX quiescence barrier).
//!
//! During reverse-continue (`bc`) over write watchpoints (`Z2`), each checkpoint record
//! carries `dirty_since_prev: DirtyBitmap` (`1 KiB` L1-resident bitmap), enabling O(1)
//! page-granularity interval pruning before replaying a single guest instruction.

use core::fmt;
use cow_fork::{
    DirtyBitmap, GuestMemoryArena, PAGE_SHIFT, RewindStats, SnapshotError, SnapshotId,
    SnapshotTree,
};

use crate::hw_debug::{WatchKind, WatchpointSpec};
use crate::regs::Arm64Regs;

/// Target rewind latency ceiling (`25 ms` = `25,000,000 ns`).
pub const DEFAULT_REWIND_BUDGET_NS: u64 = 25_000_000;

/// Sequential identifier for a checkpoint along the active TTD timeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CheckpointId(pub u64);

/// Trigger that produced a [`CheckpointRecord`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckpointReason {
    /// Initial baseline checkpoint at `tick = 0`.
    Initial,
    /// Cooperative EL1 guest yield (`HVC` / MMIO doorbell).
    CooperativeYield,
    /// Automatic periodic checkpoint after `N` retired instructions.
    PeriodicInterval,
    /// Explicit debugger `monitor checkpoint` / API call.
    Manual,
    /// Timeline branch created after debugger modified state while rewound.
    TimelineBranch,
}

/// Immutable checkpoint metadata & architectural state anchored to a [`SnapshotId`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckpointRecord {
    pub id: CheckpointId,
    pub tick: u64,
    pub snapshot_id: SnapshotId,
    pub regs: Arm64Regs,
    /// Exact `1 KiB` bitmap of `16 KiB` pages modified strictly during `(prev.tick, self.tick]`.
    pub dirty_since_prev: DirtyBitmap,
    pub reason: CheckpointReason,
}

/// Telemetry emitted after every reverse-step (`bs`), reverse-continue (`bc`), or explicit rewind.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TtdRewindMetrics {
    pub from_tick: u64,
    pub target_tick: u64,
    pub checkpoint_id: u64,
    pub checkpoint_tick: u64,
    pub intervals_scanned: usize,
    pub intervals_pruned: usize,
    pub replayed_steps: u64,
    pub cow_stats: RewindStats,
    pub total_elapsed_ns: u64,
    pub within_25ms_budget: bool,
}

/// Errors produced by CoW checkpoint capture or timeline rewind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CheckpointError {
    Snapshot(SnapshotError),
    AmxNotQuiescent { amx_state_t: u64 },
    InvalidCheckpoint(CheckpointId),
    NonMonotonicTick { last_tick: u64, requested_tick: u64 },
}

impl From<SnapshotError> for CheckpointError {
    #[inline]
    fn from(err: SnapshotError) -> Self {
        Self::Snapshot(err)
    }
}

impl fmt::Display for CheckpointError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Snapshot(err) => write!(f, "CoW snapshot tree error: {err}"),
            Self::AmxNotQuiescent { amx_state_t } => write!(
                f,
                "cannot capture EL1 checkpoint while Apple AMX is active (AMX_STATE_T=0x{amx_state_t:x})"
            ),
            Self::InvalidCheckpoint(id) => write!(f, "invalid checkpoint id {}", id.0),
            Self::NonMonotonicTick {
                last_tick,
                requested_tick,
            } => write!(
                f,
                "non-monotonic checkpoint tick {requested_tick} < last checkpoint tick {last_tick}"
            ),
        }
    }
}

impl std::error::Error for CheckpointError {}

/// Compute the `1 KiB` dirty-page mask covering all `16 KiB` pages overlapped by `watchpoints`
/// inside `[cow_ram_base, cow_ram_base + cow_ram_len)`.
///
/// Returns `(mask, has_unmapped_or_non_write)` where `has_unmapped_or_non_write` is `true` if
/// any watchpoint reads/accesses memory (`Z3`/`Z4`) or falls outside the dirty-tracked CoW slot,
/// in which case dirty-bitmap pruning must NOT skip intervals.
#[must_use]
pub fn build_write_watchpoint_page_mask(
    watchpoints: &[WatchpointSpec],
    cow_ram_base: u64,
    cow_ram_len: usize,
) -> (DirtyBitmap, bool) {
    let mut mask = DirtyBitmap::new();
    let Some(cow_end) = cow_ram_base.checked_add(cow_ram_len as u64) else {
        return (mask, true);
    };
    let page_count = cow_ram_len >> PAGE_SHIFT;

    for wp in watchpoints {
        if wp.kind != WatchKind::Write {
            return (mask, true);
        }
        let Some(wp_end) = wp.addr.checked_add(wp.len) else {
            return (mask, true);
        };
        if wp.len == 0 || wp.addr < cow_ram_base || wp_end > cow_end {
            return (mask, true);
        }
        let byte_offset = (wp.addr - cow_ram_base) as usize;
        mask.mark_byte_range(byte_offset, wp.len as usize);
    }
    mask.mask_to_pages(page_count);
    (mask, false)
}

/// Fast `O(1)` (128-word L1D bitwise AND) overlap test between two `1 KiB` dirty bitmaps.
#[inline]
#[must_use]
pub fn bitmaps_intersect(a: &DirtyBitmap, b: &DirtyBitmap) -> bool {
    let aw = a.words();
    let bw = b.words();
    let mut acc = 0u64;
    for i in 0..aw.len() {
        acc |= aw[i] & bw[i];
    }
    acc != 0
}

/// Ordered CoW checkpoint timeline backed by [`cow_fork::SnapshotTree`].
#[derive(Debug)]
pub struct CheckpointTimeline {
    tree: SnapshotTree,
    records: Vec<CheckpointRecord>,
    active_snapshot: SnapshotId,
    cow_ram_base: u64,
    cow_ram_len: usize,
    next_id: u64,
}

impl CheckpointTimeline {
    /// Initialize a timeline by capturing `arena`'s initial state as `CheckpointId(0)` at `tick = 0`.
    pub fn new(
        arena: &mut GuestMemoryArena,
        initial_regs: Arm64Regs,
    ) -> Result<Self, CheckpointError> {
        if !initial_regs.is_amx_quiescent() {
            return Err(CheckpointError::AmxNotQuiescent {
                amx_state_t: initial_regs.amx_state_t,
            });
        }
        let cow_ram_base = arena.cow_ram().guest_phys_addr();
        let cow_ram_len = arena.cow_ram().len();
        let tree = SnapshotTree::from_arena(arena)?;
        let root = tree.root();

        let initial = CheckpointRecord {
            id: CheckpointId(0),
            tick: 0,
            snapshot_id: root,
            regs: initial_regs,
            dirty_since_prev: DirtyBitmap::new(),
            reason: CheckpointReason::Initial,
        };

        Ok(Self {
            tree,
            records: vec![initial],
            active_snapshot: root,
            cow_ram_base,
            cow_ram_len,
            next_id: 1,
        })
    }

    /// Borrow the underlying `cow-fork` [`SnapshotTree`].
    #[inline]
    #[must_use]
    pub const fn snapshot_tree(&self) -> &SnapshotTree {
        &self.tree
    }

    /// Configures the underlying [`SnapshotTree`]'s node-count and cumulative delta-byte caps.
    pub fn set_snapshot_limits(&mut self, max_nodes: usize, max_total_delta_bytes: usize) {
        self.tree.set_limits(max_nodes, max_total_delta_bytes);
    }

    /// Currently materialized [`SnapshotId`] inside the live guest arena.
    #[inline]
    #[must_use]
    pub const fn active_snapshot(&self) -> SnapshotId {
        self.active_snapshot
    }

    /// Base guest IPA of the dirty-tracked CoW RAM slot.
    #[inline]
    #[must_use]
    pub const fn cow_ram_base(&self) -> u64 {
        self.cow_ram_base
    }

    /// Byte length of the dirty-tracked CoW RAM slot.
    #[inline]
    #[must_use]
    pub const fn cow_ram_len(&self) -> usize {
        self.cow_ram_len
    }

    /// Ordered slice of all active timeline checkpoints (ascending by `tick`).
    #[inline]
    #[must_use]
    pub fn records(&self) -> &[CheckpointRecord] {
        &self.records
    }

    /// Number of active timeline checkpoints (always `>= 1`).
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Always `false` because `CheckpointId(0)` is always present.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Lookup a checkpoint record by its [`CheckpointId`].
    #[must_use]
    pub fn get(&self, id: CheckpointId) -> Option<&CheckpointRecord> {
        self.records.iter().find(|r| r.id == id)
    }

    /// Latest checkpoint on the active timeline.
    #[must_use]
    pub fn latest(&self) -> &CheckpointRecord {
        self.records
            .last()
            .expect("CheckpointTimeline always has root checkpoint 0")
    }

    /// Return the index (and record) of the latest checkpoint with `record.tick <= tick` in O(log N).
    #[must_use]
    pub fn latest_index_at_or_before(&self, tick: u64) -> usize {
        let pos = self.records.partition_point(|r| r.tick <= tick);
        pos.saturating_sub(1)
    }

    /// Return the latest [`CheckpointRecord`] with `record.tick <= tick`.
    #[must_use]
    pub fn latest_at_or_before(&self, tick: u64) -> &CheckpointRecord {
        &self.records[self.latest_index_at_or_before(tick)]
    }

    /// Compute the symmetric-difference dirty-page bitmap between two snapshot nodes in `self.tree`.
    fn snapshot_diff_bitmap(
        &self,
        a: SnapshotId,
        b: SnapshotId,
    ) -> Result<DirtyBitmap, CheckpointError> {
        let mut diff = DirtyBitmap::new();
        if a != b {
            let lca = self.tree.lca(a, b)?;
            let mut cur = a;
            while cur != lca {
                diff.union_with(self.tree.dirty_since_parent(cur)?);
                let Some(p) = self.tree.meta(cur)?.parent else {
                    break;
                };
                cur = p;
            }
            let mut tgt = b;
            while tgt != lca {
                diff.union_with(self.tree.dirty_since_parent(tgt)?);
                let Some(p) = self.tree.meta(tgt)?.parent else {
                    break;
                };
                tgt = p;
            }
        }
        diff.mask_to_pages(self.tree.page_count());
        Ok(diff)
    }

    /// Capture an incremental CoW checkpoint at `tick`, copying ONLY dirty `16 KiB` pages
    /// recorded in `arena.cow_ram().dirty_bitmap()` and enforcing AMX quiescence.
    ///
    /// If `tick` equals an already-recorded checkpoint tick, returns that existing checkpoint ID
    /// without duplicating delta pages (unless the timeline was explicitly truncated first).
    pub fn capture(
        &mut self,
        arena: &mut GuestMemoryArena,
        tick: u64,
        regs: Arm64Regs,
        reason: CheckpointReason,
    ) -> Result<CheckpointId, CheckpointError> {
        if !regs.is_amx_quiescent() {
            return Err(CheckpointError::AmxNotQuiescent {
                amx_state_t: regs.amx_state_t,
            });
        }

        let last_tick = self.latest().tick;
        if tick < last_tick {
            return Err(CheckpointError::NonMonotonicTick {
                last_tick,
                requested_tick: tick,
            });
        }
        if tick == last_tick {
            return Ok(self.latest().id);
        }

        let prev_snap = self.latest().snapshot_id;
        let mut dirty_since_prev = *arena.cow_ram().dirty_bitmap();
        dirty_since_prev.union_with(&self.snapshot_diff_bitmap(prev_snap, self.active_snapshot)?);
        dirty_since_prev.mask_to_pages(self.tree.page_count());

        let parent_snap = self.active_snapshot;
        let new_snap = self.tree.capture_delta(parent_snap, arena)?;
        let id = CheckpointId(self.next_id);
        self.next_id = self.next_id.saturating_add(1);

        self.records.push(CheckpointRecord {
            id,
            tick,
            snapshot_id: new_snap,
            regs,
            dirty_since_prev,
            reason,
        });
        self.active_snapshot = new_snap;
        Ok(id)
    }

    /// Truncate all timeline records at `record.tick >= tick` (replacing the root checkpoint when
    /// `tick == 0`) and capture a fresh [`CheckpointReason::TimelineBranch`] checkpoint at `tick`.
    ///
    /// Rebases the delta directly onto the surviving predecessor snapshot (or root when
    /// `tick == 0`) using `arena.dirty_bitmap | diff(parent_snap, active_snapshot)`, then prunes
    /// unreachable truncated/replaced nodes from `self.tree` so repeated mutations never leak
    /// orphaned `SnapshotNode`s or `page_bytes`.
    pub fn capture_branch(
        &mut self,
        arena: &mut GuestMemoryArena,
        tick: u64,
        regs: Arm64Regs,
    ) -> Result<CheckpointId, CheckpointError> {
        if !regs.is_amx_quiescent() {
            return Err(CheckpointError::AmxNotQuiescent {
                amx_state_t: regs.amx_state_t,
            });
        }

        if arena.cow_ram().len() != self.tree.ram_size() {
            return Err(SnapshotError::ArenaSizeMismatch {
                expected: self.tree.ram_size(),
                actual: arena.cow_ram().len(),
            }
            .into());
        }

        let keep = self.records.partition_point(|r| r.tick < tick);
        let prev_snap = if keep > 0 {
            Some(self.records[keep - 1].snapshot_id)
        } else {
            None
        };
        let parent_snap = prev_snap.unwrap_or_else(|| self.tree.root());

        let mut delta_from_parent = *arena.cow_ram().dirty_bitmap();
        delta_from_parent
            .union_with(&self.snapshot_diff_bitmap(parent_snap, self.active_snapshot)?);
        delta_from_parent.mask_to_pages(self.tree.page_count());

        let dirty_since_prev = if prev_snap.is_some() {
            delta_from_parent
        } else {
            DirtyBitmap::new()
        };

        // Pre-flight node-count and cumulative delta-byte caps against the post-compaction
        // footprint BEFORE mutating `self.tree` or `self.records`, so failures leave state intact.
        let keep_snaps: Vec<SnapshotId> = self.records[..keep]
            .iter()
            .map(|r| r.snapshot_id)
            .collect();
        let (kept_nodes, kept_delta_bytes) = self.tree.retained_footprint(&keep_snaps)?;
        let new_delta_bytes = delta_from_parent
            .count_dirty()
            .checked_shl(PAGE_SHIFT as u32)
            .ok_or(SnapshotError::SnapshotLimitExceeded)?;
        let projected_bytes = kept_delta_bytes
            .checked_add(new_delta_bytes)
            .ok_or(SnapshotError::SnapshotLimitExceeded)?;
        if kept_nodes >= self.tree.max_nodes()
            || projected_bytes > self.tree.max_total_delta_bytes()
        {
            return Err(SnapshotError::SnapshotLimitExceeded.into());
        }

        let remap = self.tree.compact_reachable(&keep_snaps)?;
        for rec in &mut self.records[..keep] {
            rec.snapshot_id = remap[rec.snapshot_id.0 as usize]
                .expect("retained timeline record snapshot must survive compaction");
        }
        let remapped_parent = remap[parent_snap.0 as usize]
            .expect("branch parent snapshot must survive compaction");

        let new_snap =
            self.tree
                .capture_delta_with_bitmap(remapped_parent, arena, &delta_from_parent)?;

        self.records.truncate(keep);
        let id = CheckpointId(self.next_id);
        self.next_id = self.next_id.saturating_add(1);

        self.records.push(CheckpointRecord {
            id,
            tick,
            snapshot_id: new_snap,
            regs,
            dirty_since_prev,
            reason: CheckpointReason::TimelineBranch,
        });
        self.active_snapshot = new_snap;
        Ok(id)
    }

    /// Rewind `arena` in-place to checkpoint `idx` (`0..self.records.len()`), returning the
    /// restored [`Arm64Regs`], [`RewindStats`], and the exact bitmap of restored pages.
    pub fn rewind_to_index(
        &mut self,
        arena: &mut GuestMemoryArena,
        idx: usize,
    ) -> Result<(Arm64Regs, RewindStats, DirtyBitmap), CheckpointError> {
        let record = self
            .records
            .get(idx)
            .ok_or(CheckpointError::InvalidCheckpoint(CheckpointId(idx as u64)))?;
        let target_snap = record.snapshot_id;
        let regs = record.regs;

        // Compute the superset of pages that will be touched in `arena` so KVM backends
        // know which pages need `KVM_CLEAR_DIRTY_LOG` re-arming.
        let mut restored_pages = *arena.cow_ram().dirty_bitmap();
        restored_pages.union_with(&self.snapshot_diff_bitmap(self.active_snapshot, target_snap)?);
        restored_pages.mask_to_pages(self.tree.page_count());

        let stats = self
            .tree
            .rewind_in_place(arena, self.active_snapshot, target_snap)?;
        self.active_snapshot = target_snap;
        Ok((regs, stats, restored_pages))
    }

    /// Rewind `arena` in-place to the checkpoint identified by `id`.
    pub fn rewind_to_id(
        &mut self,
        arena: &mut GuestMemoryArena,
        id: CheckpointId,
    ) -> Result<(Arm64Regs, RewindStats, DirtyBitmap), CheckpointError> {
        let idx = self
            .records
            .iter()
            .position(|r| r.id == id)
            .ok_or(CheckpointError::InvalidCheckpoint(id))?;
        self.rewind_to_index(arena, idx)
    }

    /// Discard all timeline records strictly newer than `tick` (used when the debugger mutates
    /// guest registers or memory while positioned in the past, starting a new history branch).
    ///
    /// Underlying `SnapshotTree` nodes and `self.active_snapshot` remain intact so `arena`'s
    /// live dirty bitmap stays reconciled with its true snapshot baseline across subsequent
    /// captures or rewinds.
    pub fn truncate_after_tick(&mut self, tick: u64) {
        let keep = self.records.partition_point(|r| r.tick <= tick).max(1);
        self.records.truncate(keep);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cow_fork::{IPA_COW_RAM_BASE, PAGE_SIZE};

    #[test]
    fn incremental_cow_checkpoints_rewind_byte_exact_under_25ms() {
        const PAGES: usize = 64;
        let mut arena = GuestMemoryArena::new(PAGES * PAGE_SIZE).expect("arena");
        arena
            .cow_ram_mut()
            .write_bytes(0, &0xDEAD_BEEF_CAFE_BABEu64.to_le_bytes())
            .expect("seed page 0");

        let regs0 = Arm64Regs::new_el1h(IPA_COW_RAM_BASE, IPA_COW_RAM_BASE + 2 * PAGE_SIZE as u64);
        let mut tl = CheckpointTimeline::new(&mut arena, regs0).expect("timeline");
        let snap0_bytes = arena.cow_ram().as_slice().to_vec();

        // Checkpoint 1 at tick 10: dirty page 1 only.
        arena
            .cow_ram_mut()
            .write_bytes(PAGE_SIZE, &0x1111_2222_3333_4444u64.to_le_bytes())
            .expect("write page 1");
        let mut regs1 = regs0;
        regs1.pc += 40;
        regs1.x[5] = 0x1111;
        let cp1 = tl
            .capture(&mut arena, 10, regs1, CheckpointReason::CooperativeYield)
            .expect("cp1");
        let snap1_bytes = arena.cow_ram().as_slice().to_vec();

        // Checkpoint 2 at tick 25: dirty page 3 only.
        arena
            .cow_ram_mut()
            .write_bytes(3 * PAGE_SIZE, &0x5555_6666_7777_8888u64.to_le_bytes())
            .expect("write page 3");
        let mut regs2 = regs1;
        regs2.pc += 60;
        regs2.x[5] = 0x5555;
        let cp2 = tl
            .capture(&mut arena, 25, regs2, CheckpointReason::PeriodicInterval)
            .expect("cp2");

        // Dirty page 7 live after cp2.
        arena
            .cow_ram_mut()
            .write_bytes(7 * PAGE_SIZE, &0x9999_AAAA_BBBB_CCCCu64.to_le_bytes())
            .expect("write page 7");

        // Verify write watchpoint page mask pruning:
        // Watching page 1 intersects cp1.dirty_since_prev, NOT cp2.dirty_since_prev!
        let (wp_mask, bypass) = build_write_watchpoint_page_mask(
            &[WatchpointSpec {
                addr: IPA_COW_RAM_BASE + PAGE_SIZE as u64 + 4,
                len: 4,
                kind: WatchKind::Write,
            }],
            IPA_COW_RAM_BASE,
            PAGES * PAGE_SIZE,
        );
        assert!(!bypass);
        assert!(bitmaps_intersect(
            &tl.get(cp1).expect("cp1").dirty_since_prev,
            &wp_mask
        ));
        assert!(!bitmaps_intersect(
            &tl.get(cp2).expect("cp2").dirty_since_prev,
            &wp_mask
        ));

        // Rewind to cp1 and confirm byte-exact RAM, exact registers, and <25ms latency.
        let (restored_regs1, stats1, restored_bm1) = tl.rewind_to_id(&mut arena, cp1).expect("rw1");
        assert_eq!(restored_regs1, regs1);
        assert_eq!(arena.cow_ram().as_slice(), snap1_bytes.as_slice());
        assert!(restored_bm1.is_set(3));
        assert!(restored_bm1.is_set(7));
        assert!(
            stats1.elapsed_ns < DEFAULT_REWIND_BUDGET_NS,
            "rewind exceeded 25ms budget: {} ns",
            stats1.elapsed_ns
        );

        // Rewind all the way back to CheckpointId(0).
        let (restored_regs0, stats0, _) = tl
            .rewind_to_id(&mut arena, CheckpointId(0))
            .expect("rw0");
        assert_eq!(restored_regs0, regs0);
        assert_eq!(arena.cow_ram().as_slice(), snap0_bytes.as_slice());
        assert!(stats0.elapsed_ns < DEFAULT_REWIND_BUDGET_NS);
    }

    #[test]
    fn rejects_non_quiescent_amx_checkpoint() {
        let mut arena = GuestMemoryArena::new(4 * PAGE_SIZE).expect("arena");
        let mut bad_regs = Arm64Regs::new_el1h(IPA_COW_RAM_BASE, IPA_COW_RAM_BASE + 2 * PAGE_SIZE as u64);
        bad_regs.amx_state_t = 1; // AMX active!
        assert_eq!(
            CheckpointTimeline::new(&mut arena, bad_regs).unwrap_err(),
            CheckpointError::AmxNotQuiescent { amx_state_t: 1 }
        );
    }

    #[test]
    fn monotonic_ticks_truncate_branching_and_watchpoint_page_boundary_masks() {
        const PAGES: usize = 16;
        let mut arena = GuestMemoryArena::new(PAGES * PAGE_SIZE).expect("arena");
        let regs0 = Arm64Regs::new_el1h(IPA_COW_RAM_BASE, IPA_COW_RAM_BASE + 2 * PAGE_SIZE as u64);
        let mut tl = CheckpointTimeline::new(&mut arena, regs0).expect("tl");

        // Capture cp1 at tick 10 (Page 1) and cp2 at tick 20 (Page 2).
        arena
            .cow_ram_mut()
            .write_bytes(PAGE_SIZE, &0xAAAAu64.to_le_bytes())
            .expect("p1");
        let mut r1 = regs0;
        r1.pc += 16;
        let cp1 = tl
            .capture(&mut arena, 10, r1, CheckpointReason::CooperativeYield)
            .expect("cp1");
        // Idempotent capture at same tick returns existing checkpoint ID.
        assert_eq!(
            tl.capture(&mut arena, 10, r1, CheckpointReason::Manual)
                .expect("idempotent"),
            cp1
        );
        // Non-monotonic tick rejected cleanly.
        assert_eq!(
            tl.capture(&mut arena, 5, r1, CheckpointReason::Manual)
                .unwrap_err(),
            CheckpointError::NonMonotonicTick {
                last_tick: 10,
                requested_tick: 5,
            }
        );

        arena
            .cow_ram_mut()
            .write_bytes(2 * PAGE_SIZE, &0xBBBBu64.to_le_bytes())
            .expect("p2");
        let mut r2 = r1;
        r2.pc += 16;
        let _cp2 = tl
            .capture(&mut arena, 20, r2, CheckpointReason::PeriodicInterval)
            .expect("cp2");
        assert_eq!(tl.len(), 3);

        // Rewind to cp1, truncate timeline after tick 10, branch with new Page 3 state at tick 15.
        let _ = tl.rewind_to_id(&mut arena, cp1).expect("rewind cp1");
        tl.truncate_after_tick(10);
        assert_eq!(tl.len(), 2);
        arena
            .cow_ram_mut()
            .write_bytes(3 * PAGE_SIZE, &0xCCCCu64.to_le_bytes())
            .expect("p3");
        let mut r_branch = r1;
        r_branch.pc += 8;
        let cp_branch = tl
            .capture(&mut arena, 15, r_branch, CheckpointReason::TimelineBranch)
            .expect("cp_branch");
        assert_eq!(tl.len(), 3);
        assert_eq!(tl.latest().id, cp_branch);

        // Invalid checkpoint lookups fail cleanly.
        assert_eq!(
            tl.rewind_to_index(&mut arena, 99).unwrap_err(),
            CheckpointError::InvalidCheckpoint(CheckpointId(99))
        );
        assert_eq!(
            tl.rewind_to_id(&mut arena, CheckpointId(999)).unwrap_err(),
            CheckpointError::InvalidCheckpoint(CheckpointId(999))
        );

        // Watchpoint spanning Page 1 -> Page 2 boundary sets BOTH bits in the mask.
        let (cross_mask, bypass) = build_write_watchpoint_page_mask(
            &[WatchpointSpec {
                addr: IPA_COW_RAM_BASE + (2 * PAGE_SIZE as u64) - 4,
                len: 8,
                kind: WatchKind::Write,
            }],
            IPA_COW_RAM_BASE,
            PAGES * PAGE_SIZE,
        );
        assert!(!bypass);
        assert_eq!(cross_mask.iter_dirty().collect::<Vec<_>>(), [1, 2]);

        // Read watchpoints, zero-length watchpoints, and out-of-range watchpoints must bypass pruning.
        let (_, bypass_read) = build_write_watchpoint_page_mask(
            &[WatchpointSpec {
                addr: IPA_COW_RAM_BASE + PAGE_SIZE as u64,
                len: 8,
                kind: WatchKind::Read,
            }],
            IPA_COW_RAM_BASE,
            PAGES * PAGE_SIZE,
        );
        assert!(bypass_read);

        let (_, bypass_oob) = build_write_watchpoint_page_mask(
            &[WatchpointSpec {
                addr: IPA_COW_RAM_BASE + (PAGES * PAGE_SIZE) as u64,
                len: 8,
                kind: WatchKind::Write,
            }],
            IPA_COW_RAM_BASE,
            PAGES * PAGE_SIZE,
        );
        assert!(bypass_oob);
    }

    #[test]
    fn truncate_after_tick_without_rewind_preserves_active_snapshot_and_ram_fidelity() {
        const PAGES: usize = 16;
        let mut arena = GuestMemoryArena::new(PAGES * PAGE_SIZE).expect("arena");
        let regs0 = Arm64Regs::new_el1h(IPA_COW_RAM_BASE, IPA_COW_RAM_BASE + 2 * PAGE_SIZE as u64);
        let mut tl = CheckpointTimeline::new(&mut arena, regs0).expect("tl");

        // cp1 at tick 10: dirty Page 1 = 0x1111.
        arena
            .cow_ram_mut()
            .write_bytes(PAGE_SIZE, &0x1111u64.to_le_bytes())
            .expect("p1");
        let cp1 = tl
            .capture(&mut arena, 10, regs0, CheckpointReason::CooperativeYield)
            .expect("cp1");

        // cp2 at tick 20: dirty Page 2 = 0x2222.
        arena
            .cow_ram_mut()
            .write_bytes(2 * PAGE_SIZE, &0x2222u64.to_le_bytes())
            .expect("p2");
        let cp2 = tl
            .capture(&mut arena, 20, regs0, CheckpointReason::PeriodicInterval)
            .expect("cp2");
        let cp2_snap = tl.get(cp2).expect("cp2 rec").snapshot_id;

        // Truncate directly after tick 10 WITHOUT rewinding first: active_snapshot must stay at
        // cp2_snap so Page 2's divergence from cp1 is not silently lost.
        tl.truncate_after_tick(10);
        assert_eq!(tl.len(), 2);
        assert_eq!(tl.active_snapshot(), cp2_snap);

        // Dirty Page 3 = 0x3333 and capture a new checkpoint at tick 15.
        arena
            .cow_ram_mut()
            .write_bytes(3 * PAGE_SIZE, &0x3333u64.to_le_bytes())
            .expect("p3");
        let cp_new = tl
            .capture(&mut arena, 15, regs0, CheckpointReason::TimelineBranch)
            .expect("cp_new");
        let rec_new = tl.get(cp_new).expect("rec_new");
        assert!(rec_new.dirty_since_prev.is_set(2));
        assert!(rec_new.dirty_since_prev.is_set(3));

        // Rewind to cp1: BOTH Page 2 and Page 3 must be zero-scrubbed, Page 1 intact.
        let _ = tl.rewind_to_id(&mut arena, cp1).expect("rewind cp1");
        assert_eq!(
            arena.cow_ram().read_bytes(PAGE_SIZE, 8).expect("r1"),
            0x1111u64.to_le_bytes().as_slice()
        );
        assert_eq!(
            arena.cow_ram().read_bytes(2 * PAGE_SIZE, 8).expect("r2"),
            0u64.to_le_bytes().as_slice()
        );
        assert_eq!(
            arena.cow_ram().read_bytes(3 * PAGE_SIZE, 8).expect("r3"),
            0u64.to_le_bytes().as_slice()
        );

        // Rewind forward to cp_new: Page 1, Page 2, and Page 3 must all match byte-for-byte.
        let _ = tl.rewind_to_id(&mut arena, cp_new).expect("rewind cp_new");
        assert_eq!(
            arena.cow_ram().read_bytes(PAGE_SIZE, 8).expect("r1"),
            0x1111u64.to_le_bytes().as_slice()
        );
        assert_eq!(
            arena.cow_ram().read_bytes(2 * PAGE_SIZE, 8).expect("r2"),
            0x2222u64.to_le_bytes().as_slice()
        );
        assert_eq!(
            arena.cow_ram().read_bytes(3 * PAGE_SIZE, 8).expect("r3"),
            0x3333u64.to_le_bytes().as_slice()
        );
    }

    #[test]
    fn capture_branch_replaces_same_tick_and_root_checkpoints_cleanly() {
        const PAGES: usize = 16;
        let mut arena = GuestMemoryArena::new(PAGES * PAGE_SIZE).expect("arena");
        arena
            .cow_ram_mut()
            .write_bytes(0, &0xDEAD_BEEFu64.to_le_bytes())
            .expect("seed base page 0");
        let regs0 = Arm64Regs::new_el1h(IPA_COW_RAM_BASE, IPA_COW_RAM_BASE + 2 * PAGE_SIZE as u64);
        let mut tl = CheckpointTimeline::new(&mut arena, regs0).expect("tl");

        arena
            .cow_ram_mut()
            .write_bytes(PAGE_SIZE, &0x1111u64.to_le_bytes())
            .expect("p1");
        let mut regs1 = regs0;
        regs1.x[5] = 0x1111;
        let cp1 = tl
            .capture(&mut arena, 10, regs1, CheckpointReason::CooperativeYield)
            .expect("cp1");

        arena
            .cow_ram_mut()
            .write_bytes(2 * PAGE_SIZE, &0x2222u64.to_le_bytes())
            .expect("p2");
        let _ = tl
            .capture(&mut arena, 20, regs1, CheckpointReason::PeriodicInterval)
            .expect("cp2");

        // Rewind to cp1 (tick 10), mutate Page 1 and x5, capture branch replacing tick 10.
        let _ = tl.rewind_to_id(&mut arena, cp1).expect("rw cp1");
        arena
            .cow_ram_mut()
            .write_bytes(PAGE_SIZE, &0x9999u64.to_le_bytes())
            .expect("mutate p1");
        let mut regs1_mut = regs1;
        regs1_mut.x[5] = 0x9999;
        let br10 = tl
            .capture_branch(&mut arena, 10, regs1_mut)
            .expect("branch at 10");
        assert_eq!(tl.len(), 2);
        assert_eq!(tl.latest().id, br10);
        assert_eq!(tl.latest().tick, 10);
        assert_eq!(tl.latest().reason, CheckpointReason::TimelineBranch);
        assert!(tl.latest().dirty_since_prev.is_set(1));

        // Step forward (dirty Page 4) and rewind back to br10: mutation must persist.
        arena
            .cow_ram_mut()
            .write_bytes(4 * PAGE_SIZE, &0x4444u64.to_le_bytes())
            .expect("p4");
        let _ = tl
            .capture(&mut arena, 15, regs1_mut, CheckpointReason::Manual)
            .expect("cp15");
        let (restored_r10, _, _) = tl.rewind_to_id(&mut arena, br10).expect("rw br10");
        assert_eq!(restored_r10.x[5], 0x9999);
        assert_eq!(
            arena.cow_ram().read_bytes(PAGE_SIZE, 8).expect("p1"),
            0x9999u64.to_le_bytes().as_slice()
        );
        assert_eq!(
            arena.cow_ram().read_bytes(4 * PAGE_SIZE, 8).expect("p4"),
            0u64.to_le_bytes().as_slice()
        );

        // Rewind to root (index 0), mutate Page 1 and x0, replace root via capture_branch(0).
        let _ = tl.rewind_to_index(&mut arena, 0).expect("rw root");
        arena
            .cow_ram_mut()
            .write_bytes(PAGE_SIZE, &0x5555u64.to_le_bytes())
            .expect("mutate root p1");
        let mut regs0_mut = regs0;
        regs0_mut.x[0] = 0x5555;
        let br0 = tl
            .capture_branch(&mut arena, 0, regs0_mut)
            .expect("branch at 0");
        assert_eq!(tl.len(), 1);
        assert_eq!(tl.records()[0].id, br0);
        assert_eq!(tl.records()[0].tick, 0);
        assert_eq!(tl.records()[0].reason, CheckpointReason::TimelineBranch);

        // Dirty Page 0 and Page 3, then rewind to index 0: golden Page 0 AND mutated Page 1 survive!
        arena
            .cow_ram_mut()
            .write_bytes(0, &0xBAD0_BAD0u64.to_le_bytes())
            .expect("clobber p0");
        arena
            .cow_ram_mut()
            .write_bytes(3 * PAGE_SIZE, &0x3333u64.to_le_bytes())
            .expect("dirty p3");
        let (restored_r0, _, _) = tl.rewind_to_index(&mut arena, 0).expect("rw br0");
        assert_eq!(restored_r0.x[0], 0x5555);
        assert_eq!(
            arena.cow_ram().read_bytes(0, 8).expect("p0"),
            0xDEAD_BEEFu64.to_le_bytes().as_slice()
        );
        assert_eq!(
            arena.cow_ram().read_bytes(PAGE_SIZE, 8).expect("p1"),
            0x5555u64.to_le_bytes().as_slice()
        );
        assert_eq!(
            arena.cow_ram().read_bytes(3 * PAGE_SIZE, 8).expect("p3"),
            0u64.to_le_bytes().as_slice()
        );
    }

    #[test]
    fn repeated_capture_branch_compacts_orphans_and_fails_closed_on_snapshot_limit() {
        const PAGES: usize = 16;
        let mut arena = GuestMemoryArena::new(PAGES * PAGE_SIZE).expect("arena");
        let regs0 = Arm64Regs::new_el1h(IPA_COW_RAM_BASE, IPA_COW_RAM_BASE + 2 * PAGE_SIZE as u64);
        let mut tl = CheckpointTimeline::new(&mut arena, regs0).expect("tl");

        // Perform 1,000 repeated mutations at tick 0 (exceeding DEFAULT_MAX_SNAPSHOT_NODES = 512):
        // compaction MUST keep node count == 2 and total_delta_bytes == PAGE_SIZE (zero leak!).
        for i in 0u64..1_000 {
            arena
                .cow_ram_mut()
                .write_bytes(PAGE_SIZE, &i.to_le_bytes())
                .expect("write p1");
            let mut r = regs0;
            r.x[0] = i;
            let _ = tl.capture_branch(&mut arena, 0, r).expect("branch 0");
            assert_eq!(tl.len(), 1);
            assert_eq!(tl.snapshot_tree().len(), 2);
            assert_eq!(tl.snapshot_tree().total_delta_bytes(), PAGE_SIZE);
        }

        // Mutate a second page at tick 0: BOTH Page 1 (999) and Page 2 (0xCAFE) must survive!
        arena
            .cow_ram_mut()
            .write_bytes(2 * PAGE_SIZE, &0xCAFEu64.to_le_bytes())
            .expect("write p2");
        let _ = tl.capture_branch(&mut arena, 0, regs0).expect("branch p2");
        assert_eq!(tl.snapshot_tree().len(), 2);
        assert_eq!(tl.snapshot_tree().total_delta_bytes(), 2 * PAGE_SIZE);

        // Clobber Page 1 & Page 2 live, then rewind to index 0 -> both mutations restored intact.
        arena
            .cow_ram_mut()
            .write_bytes(PAGE_SIZE, &0u64.to_le_bytes())
            .expect("clobber p1");
        arena
            .cow_ram_mut()
            .write_bytes(2 * PAGE_SIZE, &0u64.to_le_bytes())
            .expect("clobber p2");
        let _ = tl.rewind_to_index(&mut arena, 0).expect("rewind 0");
        assert_eq!(
            arena.cow_ram().read_bytes(PAGE_SIZE, 8).expect("r1"),
            999u64.to_le_bytes().as_slice()
        );
        assert_eq!(
            arena.cow_ram().read_bytes(2 * PAGE_SIZE, 8).expect("r2"),
            0xCAFEu64.to_le_bytes().as_slice()
        );

        // Enforce hard delta-byte limit cleanly without corrupting existing timeline records.
        tl.set_snapshot_limits(8, 2 * PAGE_SIZE);
        arena
            .cow_ram_mut()
            .write_bytes(3 * PAGE_SIZE, &0xBEEFu64.to_le_bytes())
            .expect("write p3");
        assert_eq!(
            tl.capture_branch(&mut arena, 10, regs0).unwrap_err(),
            CheckpointError::Snapshot(SnapshotError::SnapshotLimitExceeded)
        );
        assert_eq!(tl.len(), 1);
        assert_eq!(tl.snapshot_tree().len(), 2);
    }
}
