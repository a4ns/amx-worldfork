//! Cooperative EL1 Time-Travel Debugger (TTD) Engine, Rewind State Machine & GDB RSP Session.
//!
//! Coordinates [`CheckpointTimeline`] (`16 KiB` CoW snapshots + `1 KiB` dirty bitmaps),
//! [`DebugRegPlan`] (ARMv8-A `DBGBCR`/`DBGWCR` + `BRK #0`), and GDB RSP command dispatch
//! (`vCont`, `bs`, `bc`, `Z0`..`Z4`, `g`/`G`, `p`/`P`, `m`/`M`/`X`, `qSupported`, `qRcmd`).

use core::fmt;
use std::collections::BTreeSet;
use std::io::{self, Read, Write};
use std::time::Instant;

use cow_fork::{ArenaError, DirtyBitmap, GuestMemoryArena, RewindStats};
use kvm_m2::KvmGuestDebug;

use crate::checkpoint::{
    CheckpointError, CheckpointId, CheckpointReason, CheckpointTimeline, DEFAULT_REWIND_BUDGET_NS,
    TtdRewindMetrics, bitmaps_intersect, build_write_watchpoint_page_mask,
};
use crate::hw_debug::{
    BreakpointKind, DebugRegPlan, HwDebugCaps, HwDebugError, WatchKind, WatchpointSpec,
};
use crate::regs::{AARCH64_TARGET_XML, Arm64Regs, RegError};
use crate::rsp::{
    GDB_SIG_SEGV, RSP_SUPPORTED_FEATURES, RSP_VCONT_SUPPORTED, RspCommand, RspError,
    RspFrameEvent, RspFramer, RspReply, StopReply, VContAction, VContKind, encode_hex,
    format_qxfer_chunk, parse_command,
};

/// POSIX errno codes formatted into GDB RSP `E<xx>` replies.
const GDB_ERR_EIO: u8 = 0x05;
const GDB_ERR_EFAULT: u8 = 0x0e;
const GDB_ERR_EINVAL: u8 = 0x16;
const GDB_ERR_ENOSPC: u8 = 0x1c;

/// Execution mode passed to [`TtdTarget::run_steps`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunMode {
    /// Execute exactly 1 instruction (`KVM_GUESTDBG_SINGLESTEP`).
    SingleStep,
    /// Execute up to `max_steps` instructions until trap, yield, exit, or step limit.
    Continue,
}

/// Low-level stop reason returned by a [`TtdTarget`] backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetStop {
    /// Single instruction retired in [`RunMode::SingleStep`].
    SingleStep,
    /// Retired `max_steps` instructions without hitting a trap.
    StepLimit,
    /// Software `BRK` breakpoint hit (`PC` points at the `BRK` address; instruction not retired).
    SwBreak,
    /// Hardware execution breakpoint hit (`PC` points at matched address; instruction not retired).
    HwBreak,
    /// Hardware watchpoint trap (`PC` points at offending load/store; access not yet retired).
    HwWatchpoint { far: u64, is_write: bool },
    /// Cooperative EL1 guest `HVC` / MMIO checkpoint yield (after AMX quiescence barrier).
    CooperativeYield { func_id: u64 },
    /// Guest exited cleanly.
    Exited(u8),
    /// Unhandled guest fault / abort.
    Fault(u8),
}

/// Result of one [`TtdTarget::run_steps`] execution quantum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetStepOutcome {
    /// Exact number of EL1 instructions retired during this quantum.
    pub steps_retired: u64,
    /// Reason execution paused.
    pub stop: TargetStop,
}

/// Unified error type for the cooperative EL1 TTD engine.
#[derive(Debug)]
pub enum TtdError {
    Arena(ArenaError),
    Checkpoint(CheckpointError),
    HwDebug(HwDebugError),
    Reg(RegError),
    Rsp(RspError),
    Backend(String),
}

impl From<ArenaError> for TtdError {
    fn from(err: ArenaError) -> Self {
        Self::Arena(err)
    }
}

impl From<CheckpointError> for TtdError {
    fn from(err: CheckpointError) -> Self {
        Self::Checkpoint(err)
    }
}

impl From<HwDebugError> for TtdError {
    fn from(err: HwDebugError) -> Self {
        Self::HwDebug(err)
    }
}

impl From<RegError> for TtdError {
    fn from(err: RegError) -> Self {
        Self::Reg(err)
    }
}

impl From<RspError> for TtdError {
    fn from(err: RspError) -> Self {
        Self::Rsp(err)
    }
}

impl fmt::Display for TtdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Arena(e) => write!(f, "guest memory error: {e}"),
            Self::Checkpoint(e) => write!(f, "checkpoint error: {e}"),
            Self::HwDebug(e) => write!(f, "hardware debug error: {e}"),
            Self::Reg(e) => write!(f, "register codec error: {e}"),
            Self::Rsp(e) => write!(f, "GDB RSP error: {e}"),
            Self::Backend(msg) => write!(f, "target backend error: {msg}"),
        }
    }
}

impl std::error::Error for TtdError {}

/// Pluggable EL1 execution backend (implemented by both [`crate::SimEl1Target`] and
/// live Apple M2 [`crate::KvmEl1Target`]).
pub trait TtdTarget {
    /// Hardware debug register slot limits (e.g. Apple M2 `BRPs = 6, WRPs = 4`).
    fn hw_debug_caps(&self) -> HwDebugCaps;

    /// Immutable reference to the `16 KiB`-aligned CoW guest memory arena.
    fn arena(&self) -> &GuestMemoryArena;

    /// Mutable reference to the `16 KiB`-aligned CoW guest memory arena.
    fn arena_mut(&mut self) -> &mut GuestMemoryArena;

    /// Read full AArch64 EL1 architectural registers (including `SYS_IMP_APL_AMX_STATE_T`).
    fn read_regs(&mut self) -> Result<Arm64Regs, TtdError>;

    /// Restore full AArch64 EL1 architectural registers (used on rewind and `G`/`P` writes).
    fn write_regs(&mut self, regs: &Arm64Regs) -> Result<(), TtdError>;

    /// Apply compiled `KVM_SET_GUEST_DEBUG` register state (no-op for mock backends).
    fn apply_kvm_debug(&mut self, _dbg: &KvmGuestDebug) -> Result<(), TtdError> {
        Ok(())
    }

    /// Pull hardware dirty-page log (`KVM_GET_DIRTY_LOG`) into `arena.cow_ram_mut()` and
    /// return the current dirty-page bitmap since the last checkpoint/rewind.
    fn sync_dirty_log(&mut self) -> Result<DirtyBitmap, TtdError>;

    /// Re-arm Stage-2 dirty-log write protection (`KVM_CLEAR_DIRTY_LOG`) after CoW rewind.
    fn sync_after_rewind(&mut self, restored_pages: &DirtyBitmap) -> Result<(), TtdError>;

    /// Execute EL1 instructions deterministically under `mode`, stopping after at most
    /// `max_steps` retired instructions or upon hitting any trap in `debug_plan`.
    fn run_steps(
        &mut self,
        mode: RunMode,
        max_steps: u64,
        debug_plan: &DebugRegPlan,
    ) -> Result<TargetStepOutcome, TtdError>;
}

/// Tuning parameters for [`TtdEngine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TtdConfig {
    /// Capture an automatic CoW checkpoint every `N` forward steps (`0` disables periodic checkpoints).
    pub checkpoint_interval_steps: u64,
    /// Safety ceiling on instructions retired by a single forward `c` / `vCont;c` command.
    pub max_continue_steps: u64,
    /// If `true`, cooperative `HVC` yields pause the debugger (`T05`) after checkpointing;
    /// if `false`, yields transparently capture a CoW checkpoint and continue execution.
    pub stop_on_cooperative_yield: bool,
    /// Rewind latency SLA target in nanoseconds (default `25_000_000` ns = `25 ms`).
    pub rewind_budget_ns: u64,
}

impl Default for TtdConfig {
    fn default() -> Self {
        Self {
            checkpoint_interval_steps: 64,
            max_continue_steps: 100_000,
            stop_on_cooperative_yield: false,
            rewind_budget_ns: DEFAULT_REWIND_BUDGET_NS,
        }
    }
}

/// Core cooperative EL1 GDB Time-Travel Debugger engine.
pub struct TtdEngine<T: TtdTarget> {
    target: T,
    timeline: CheckpointTimeline,
    config: TtdConfig,
    current_tick: u64,
    max_observed_tick: u64,
    sw_breakpoints: BTreeSet<u64>,
    hw_breakpoints: BTreeSet<u64>,
    hw_watchpoints: BTreeSet<WatchpointSpec>,
    last_stop: StopReply,
    pending_trap_step_over: bool,
    last_rewind_metrics: Option<TtdRewindMetrics>,
}

impl<T: TtdTarget> TtdEngine<T> {
    /// Initialize a new TTD engine, capturing `CheckpointId(0)` at `tick = 0` from `target`.
    pub fn new(mut target: T, config: TtdConfig) -> Result<Self, TtdError> {
        let initial_regs = target.read_regs()?;
        let _ = target.sync_dirty_log()?;
        let timeline = CheckpointTimeline::new(target.arena_mut(), initial_regs)?;
        let empty = DirtyBitmap::new();
        target.sync_after_rewind(&empty)?;
        Ok(Self {
            target,
            timeline,
            config,
            current_tick: 0,
            max_observed_tick: 0,
            sw_breakpoints: BTreeSet::new(),
            hw_breakpoints: BTreeSet::new(),
            hw_watchpoints: BTreeSet::new(),
            last_stop: StopReply::Trap,
            pending_trap_step_over: false,
            last_rewind_metrics: None,
        })
    }

    /// Borrow the underlying target backend.
    #[inline]
    #[must_use]
    pub const fn target(&self) -> &T {
        &self.target
    }

    /// Mutably borrow the underlying target backend.
    #[inline]
    pub const fn target_mut(&mut self) -> &mut T {
        &mut self.target
    }

    /// Borrow the CoW checkpoint timeline.
    #[inline]
    #[must_use]
    pub const fn timeline(&self) -> &CheckpointTimeline {
        &self.timeline
    }

    /// Current exact instruction-retirement tick (`0` = beginning of recorded history).
    #[inline]
    #[must_use]
    pub const fn current_tick(&self) -> u64 {
        self.current_tick
    }

    /// Highest forward tick observed on the active timeline branch.
    #[inline]
    #[must_use]
    pub const fn max_observed_tick(&self) -> u64 {
        self.max_observed_tick
    }

    /// Most recent stop reason reported to GDB.
    #[inline]
    #[must_use]
    pub const fn last_stop(&self) -> StopReply {
        self.last_stop
    }

    /// Telemetry from the most recent `bs`, `bc`, or explicit rewind operation.
    #[inline]
    #[must_use]
    pub const fn last_rewind_metrics(&self) -> Option<TtdRewindMetrics> {
        self.last_rewind_metrics
    }

    /// Compile the currently armed breakpoints & hardware watchpoints into a [`DebugRegPlan`].
    #[must_use]
    pub fn build_debug_plan(&self) -> DebugRegPlan {
        DebugRegPlan {
            sw_breakpoints: self.sw_breakpoints.iter().copied().collect(),
            hw_breakpoints: self.hw_breakpoints.iter().copied().collect(),
            hw_watchpoints: self.hw_watchpoints.iter().copied().collect(),
        }
    }

    /// Capture an explicit CoW checkpoint at `current_tick` (enforcing AMX quiescence).
    pub fn capture_checkpoint(
        &mut self,
        reason: CheckpointReason,
    ) -> Result<CheckpointId, TtdError> {
        let _ = self.target.sync_dirty_log()?;
        let regs = self.target.read_regs()?;
        if self.current_tick < self.timeline.latest().tick {
            // Rewound without divergence: checkpoint already exists at or after current_tick.
            return Ok(self.timeline.latest_at_or_before(self.current_tick).id);
        }
        let id = self
            .timeline
            .capture(self.target.arena_mut(), self.current_tick, regs, reason)?;
        Ok(id)
    }

    /// Insert a software breakpoint (`Z0`), hardware breakpoint (`Z1`), or hardware watchpoint (`Z2`..`Z4`).
    pub fn insert_breakpoint(
        &mut self,
        kind: BreakpointKind,
        addr: u64,
        len: u64,
    ) -> Result<(), TtdError> {
        let caps = self.target.hw_debug_caps();
        match kind {
            BreakpointKind::Software => {
                if (addr & 0x3) != 0 {
                    return Err(HwDebugError::UnalignedInstructionAddr { addr }.into());
                }
                // Verify target instruction address is mapped.
                let _ = self.target.arena().resolve_guest_read(addr, 4)?;
                self.sw_breakpoints.insert(addr);
                Ok(())
            }
            BreakpointKind::Hardware => {
                // Validate alignment & capacity via DebugRegPlan compilation.
                let mut next_plan = self.build_debug_plan();
                if !self.hw_breakpoints.contains(&addr) {
                    next_plan.hw_breakpoints.push(addr);
                }
                let _ = next_plan.to_kvm_guest_debug(false, caps)?;
                self.hw_breakpoints.insert(addr);
                Ok(())
            }
            BreakpointKind::WriteWatch | BreakpointKind::ReadWatch | BreakpointKind::AccessWatch => {
                let watch_kind = match kind {
                    BreakpointKind::WriteWatch => WatchKind::Write,
                    BreakpointKind::ReadWatch => WatchKind::Read,
                    BreakpointKind::AccessWatch => WatchKind::Access,
                    _ => unreachable!(),
                };
                let spec = WatchpointSpec {
                    addr,
                    len: if len == 0 { 1 } else { len },
                    kind: watch_kind,
                };
                let mut next_plan = self.build_debug_plan();
                if !self.hw_watchpoints.contains(&spec) {
                    next_plan.hw_watchpoints.push(spec);
                }
                let _ = next_plan.to_kvm_guest_debug(false, caps)?;
                self.hw_watchpoints.insert(spec);
                Ok(())
            }
        }
    }

    /// Remove a previously inserted breakpoint or watchpoint (`z0`..`z4`).
    pub fn remove_breakpoint(&mut self, kind: BreakpointKind, addr: u64, len: u64) -> bool {
        match kind {
            BreakpointKind::Software => self.sw_breakpoints.remove(&addr),
            BreakpointKind::Hardware => self.hw_breakpoints.remove(&addr),
            BreakpointKind::WriteWatch | BreakpointKind::ReadWatch | BreakpointKind::AccessWatch => {
                let watch_kind = match kind {
                    BreakpointKind::WriteWatch => WatchKind::Write,
                    BreakpointKind::ReadWatch => WatchKind::Read,
                    BreakpointKind::AccessWatch => WatchKind::Access,
                    _ => unreachable!(),
                };
                let spec = WatchpointSpec {
                    addr,
                    len: if len == 0 { 1 } else { len },
                    kind: watch_kind,
                };
                self.hw_watchpoints.remove(&spec)
            }
        }
    }

    /// Forward single-step (`s` / `vCont;s`) by 1 EL1 instruction.
    pub fn step_forward(&mut self) -> Result<StopReply, TtdError> {
        let empty = DebugRegPlan::default();
        let outcome = self.target.run_steps(RunMode::SingleStep, 1, &empty)?;
        self.current_tick = self.current_tick.saturating_add(outcome.steps_retired);
        self.max_observed_tick = self.max_observed_tick.max(self.current_tick);
        self.pending_trap_step_over = false;

        let stop = match outcome.stop {
            TargetStop::SingleStep | TargetStop::StepLimit => StopReply::Trap,
            TargetStop::CooperativeYield { func_id } => {
                self.maybe_capture_forward_checkpoint(CheckpointReason::CooperativeYield)?;
                StopReply::CooperativeYield { func_id }
            }
            TargetStop::SwBreak => StopReply::SwBreak,
            TargetStop::HwBreak => StopReply::HwBreak,
            TargetStop::HwWatchpoint { far, is_write } => StopReply::Watchpoint {
                kind: if is_write {
                    WatchKind::Write
                } else {
                    WatchKind::Read
                },
                addr: far,
            },
            TargetStop::Exited(code) => StopReply::Exited(code),
            TargetStop::Fault(sig) => StopReply::Terminated(sig),
        };

        self.maybe_capture_periodic_checkpoint()?;
        self.last_stop = stop;
        Ok(stop)
    }

    /// Forward continue (`c` / `vCont;c`) until hitting a breakpoint, watchpoint, exit, or step limit.
    pub fn continue_forward(&mut self) -> Result<StopReply, TtdError> {
        let mut remaining = self.config.max_continue_steps.max(1);

        // If currently paused on a before-execution watchpoint/breakpoint, step past that
        // exact single instruction first so execution makes forward progress.
        if self.pending_trap_step_over {
            let empty = DebugRegPlan::default();
            let step_out = self.target.run_steps(RunMode::SingleStep, 1, &empty)?;
            self.current_tick = self.current_tick.saturating_add(step_out.steps_retired);
            self.max_observed_tick = self.max_observed_tick.max(self.current_tick);
            self.pending_trap_step_over = false;
            remaining = remaining.saturating_sub(step_out.steps_retired);
            if let TargetStop::CooperativeYield { func_id } = step_out.stop {
                self.maybe_capture_forward_checkpoint(CheckpointReason::CooperativeYield)?;
                if self.config.stop_on_cooperative_yield {
                    self.last_stop = StopReply::CooperativeYield { func_id };
                    return Ok(self.last_stop);
                }
            }
            if let TargetStop::Exited(code) = step_out.stop {
                self.last_stop = StopReply::Exited(code);
                return Ok(self.last_stop);
            }
            if let TargetStop::Fault(sig) = step_out.stop {
                self.last_stop = StopReply::Terminated(sig);
                return Ok(self.last_stop);
            }
            self.maybe_capture_periodic_checkpoint()?;
        }

        let plan = self.build_debug_plan();
        while remaining > 0 {
            let quantum = self.next_checkpoint_quantum(remaining);
            let outcome = self.target.run_steps(RunMode::Continue, quantum, &plan)?;
            self.current_tick = self.current_tick.saturating_add(outcome.steps_retired);
            self.max_observed_tick = self.max_observed_tick.max(self.current_tick);
            remaining = remaining.saturating_sub(outcome.steps_retired);

            match outcome.stop {
                TargetStop::SwBreak => {
                    self.pending_trap_step_over = true;
                    self.last_stop = StopReply::SwBreak;
                    return Ok(self.last_stop);
                }
                TargetStop::HwBreak => {
                    self.pending_trap_step_over = true;
                    self.last_stop = StopReply::HwBreak;
                    return Ok(self.last_stop);
                }
                TargetStop::HwWatchpoint { far, is_write } => {
                    if let Some(wp) = plan.match_watchpoint_fault(far, is_write) {
                        self.pending_trap_step_over = true;
                        self.last_stop = StopReply::Watchpoint {
                            kind: wp.kind,
                            addr: far,
                        };
                        return Ok(self.last_stop);
                    }
                    // Widened ARMv8 DBGWCR MASK false positive: transparently step past.
                    let empty = DebugRegPlan::default();
                    let pass = self.target.run_steps(RunMode::SingleStep, 1, &empty)?;
                    self.current_tick = self.current_tick.saturating_add(pass.steps_retired);
                    self.max_observed_tick = self.max_observed_tick.max(self.current_tick);
                    remaining = remaining.saturating_sub(pass.steps_retired);
                }
                TargetStop::CooperativeYield { func_id } => {
                    self.maybe_capture_forward_checkpoint(CheckpointReason::CooperativeYield)?;
                    if self.config.stop_on_cooperative_yield {
                        self.last_stop = StopReply::CooperativeYield { func_id };
                        return Ok(self.last_stop);
                    }
                }
                TargetStop::StepLimit | TargetStop::SingleStep => {
                    self.maybe_capture_periodic_checkpoint()?;
                    if outcome.steps_retired == 0 {
                        break;
                    }
                }
                TargetStop::Exited(code) => {
                    self.last_stop = StopReply::Exited(code);
                    return Ok(self.last_stop);
                }
                TargetStop::Fault(sig) => {
                    self.last_stop = StopReply::Terminated(sig);
                    return Ok(self.last_stop);
                }
            }
        }

        self.last_stop = StopReply::Trap;
        Ok(self.last_stop)
    }

    /// Forward range-step (`vCont;r<start>,<end>`): step while `PC` remains within `[start, end)`.
    pub fn range_step_forward(&mut self, start: u64, end: u64) -> Result<StopReply, TtdError> {
        let mut budget = self.config.max_continue_steps.max(1);
        let plan = self.build_debug_plan();

        while budget > 0 {
            let stop = self.step_forward()?;
            budget -= 1;
            if !matches!(stop, StopReply::Trap) {
                return Ok(stop);
            }
            let regs = self.target.read_regs()?;
            if plan.sw_breakpoints.contains(&regs.pc) {
                self.pending_trap_step_over = true;
                self.last_stop = StopReply::SwBreak;
                return Ok(self.last_stop);
            }
            if plan.hw_breakpoints.contains(&regs.pc) {
                self.pending_trap_step_over = true;
                self.last_stop = StopReply::HwBreak;
                return Ok(self.last_stop);
            }
            if regs.pc < start || regs.pc >= end {
                self.last_stop = StopReply::Trap;
                return Ok(self.last_stop);
            }
        }
        self.last_stop = StopReply::Trap;
        Ok(self.last_stop)
    }

    /// Reverse-step (`bs`) back by exactly 1 retired EL1 instruction via nearest CoW checkpoint
    /// + deterministic forward replay.
    pub fn reverse_step(&mut self) -> Result<StopReply, TtdError> {
        if self.current_tick == 0 {
            self.last_rewind_metrics = Some(TtdRewindMetrics {
                from_tick: 0,
                target_tick: 0,
                within_25ms_budget: true,
                ..TtdRewindMetrics::default()
            });
            self.last_stop = StopReply::ReplayLogBegin;
            return Ok(self.last_stop);
        }

        let target_tick = self.current_tick - 1;
        let _metrics = self.rewind_exact_to_tick(target_tick)?;
        self.last_stop = StopReply::Trap;
        Ok(self.last_stop)
    }

    /// Rewind directly to any recorded `target_tick <= max_observed_tick` via CoW checkpoint
    /// restoration + deterministic forward replay.
    pub fn rewind_exact_to_tick(&mut self, target_tick: u64) -> Result<TtdRewindMetrics, TtdError> {
        let t0 = Instant::now();
        let from_tick = self.current_tick;
        let clamped_target = target_tick.min(self.max_observed_tick);

        // Ensure live hardware dirty bitmap is synced before CoW in-place rewind.
        let _ = self.target.sync_dirty_log()?;
        let cp_idx = self.timeline.latest_index_at_or_before(clamped_target);
        let cp_id = self.timeline.records()[cp_idx].id;
        let cp_tick = self.timeline.records()[cp_idx].tick;

        let cow_stats = self.rewind_to_checkpoint_index(cp_idx)?;
        let steps_needed = clamped_target.saturating_sub(cp_tick);
        let replayed = self.replay_exact_steps_untrapped(steps_needed)?;

        self.current_tick = cp_tick.saturating_add(replayed);
        self.pending_trap_step_over = false;

        let total_elapsed_ns = t0.elapsed().as_nanos() as u64;
        let metrics = TtdRewindMetrics {
            from_tick,
            target_tick: self.current_tick,
            checkpoint_id: cp_id.0,
            checkpoint_tick: cp_tick,
            intervals_scanned: 1,
            intervals_pruned: 0,
            replayed_steps: replayed,
            cow_stats,
            total_elapsed_ns,
            within_25ms_budget: total_elapsed_ns <= self.config.rewind_budget_ns,
        };
        self.last_rewind_metrics = Some(metrics);
        Ok(metrics)
    }

    /// Reverse-continue (`bc`) to the **most recent** breakpoint (`Z0`/`Z1`) or hardware
    /// watchpoint (`Z2`/`Z3`/`Z4`) hit strictly before `current_tick`, or to tick `0`
    /// (`T05replaylog:begin;`) if no earlier trap triggered.
    ///
    /// When only write watchpoints (`Z2`) inside CoW RAM are active, skips untouched checkpoint
    /// intervals in O(1) using each checkpoint's `1 KiB` `dirty_since_prev` bitmap.
    pub fn reverse_continue(&mut self) -> Result<StopReply, TtdError> {
        let start_tick = self.current_tick;
        if start_tick == 0 {
            self.last_rewind_metrics = Some(TtdRewindMetrics {
                from_tick: 0,
                target_tick: 0,
                within_25ms_budget: true,
                ..TtdRewindMetrics::default()
            });
            self.last_stop = StopReply::ReplayLogBegin;
            return Ok(self.last_stop);
        }

        let t0 = Instant::now();
        let live_dirty = self.target.sync_dirty_log()?;
        let active_snap_at_start = self.timeline.active_snapshot();
        let plan = self.build_debug_plan();

        let mut total_cow = RewindStats::default();
        let mut intervals_scanned = 0usize;
        let mut intervals_pruned = 0usize;
        let mut total_replayed = 0u64;

        // If no traps are armed at all, rewind straight to tick 0 in a single CoW restoration.
        if !plan.has_any_traps() {
            let cow = self.rewind_to_checkpoint_index(0)?;
            self.current_tick = 0;
            self.pending_trap_step_over = false;
            self.last_stop = StopReply::ReplayLogBegin;
            let elapsed_ns = t0.elapsed().as_nanos() as u64;
            self.last_rewind_metrics = Some(TtdRewindMetrics {
                from_tick: start_tick,
                target_tick: 0,
                checkpoint_id: 0,
                checkpoint_tick: 0,
                intervals_scanned: 0,
                intervals_pruned: self.timeline.len(),
                replayed_steps: 0,
                cow_stats: cow,
                total_elapsed_ns: elapsed_ns,
                within_25ms_budget: elapsed_ns <= self.config.rewind_budget_ns,
            });
            return Ok(self.last_stop);
        }

        let (wp_mask, bypass_pruning) = build_write_watchpoint_page_mask(
            &plan.hw_watchpoints,
            self.timeline.cow_ram_base(),
            self.timeline.cow_ram_len(),
        );
        let can_prune_by_dirty_bitmap = !bypass_pruning
            && plan.sw_breakpoints.is_empty()
            && plan.hw_breakpoints.is_empty()
            && !plan.hw_watchpoints.is_empty();

        // Walk checkpoint intervals covering `[0, start_tick)` strictly backwards.
        let top_idx = self
            .timeline
            .latest_index_at_or_before(start_tick.saturating_sub(1));

        for idx in (0..=top_idx).rev() {
            let lower_tick = self.timeline.records()[idx].tick;
            let next_record_matches = self
                .timeline
                .records()
                .get(idx + 1)
                .filter(|r| r.tick <= start_tick);
            let upper_tick = next_record_matches.map_or(start_tick, |r| r.tick);
            if upper_tick <= lower_tick {
                continue;
            }

            // Determine exact dirty bitmap covering `(lower_tick, upper_tick]` if available.
            let interval_dirty: Option<DirtyBitmap> = if let Some(next_rec) = next_record_matches {
                Some(next_rec.dirty_since_prev)
            } else if idx == top_idx
                && upper_tick == start_tick
                && self.timeline.records()[idx].snapshot_id == active_snap_at_start
            {
                Some(live_dirty)
            } else {
                None
            };

            if can_prune_by_dirty_bitmap
                && let Some(ref bm) = interval_dirty
                && !bitmaps_intersect(bm, &wp_mask)
            {
                intervals_pruned += 1;
                continue;
            }

            intervals_scanned += 1;
            let cow = self.rewind_to_checkpoint_index(idx)?;
            accumulate_cow_stats(&mut total_cow, cow);

            // Replay forward over `[lower_tick, upper_tick)` recording the LAST trap hit `< upper_tick`.
            let mut replay_tick = lower_tick;
            let mut last_hit: Option<(u64, StopReply)> = None;
            let empty_plan = DebugRegPlan::default();

            while replay_tick < upper_tick {
                let remaining = upper_tick - replay_tick;
                let outcome = self.target.run_steps(RunMode::Continue, remaining, &plan)?;
                replay_tick = replay_tick.saturating_add(outcome.steps_retired);
                total_replayed = total_replayed.saturating_add(outcome.steps_retired);

                match outcome.stop {
                    TargetStop::SwBreak => {
                        if replay_tick < upper_tick {
                            last_hit = Some((replay_tick, StopReply::SwBreak));
                        }
                        let pass = self.target.run_steps(RunMode::SingleStep, 1, &empty_plan)?;
                        replay_tick = replay_tick.saturating_add(pass.steps_retired);
                        total_replayed = total_replayed.saturating_add(pass.steps_retired);
                        if pass.steps_retired == 0 {
                            break;
                        }
                    }
                    TargetStop::HwBreak => {
                        if replay_tick < upper_tick {
                            last_hit = Some((replay_tick, StopReply::HwBreak));
                        }
                        let pass = self.target.run_steps(RunMode::SingleStep, 1, &empty_plan)?;
                        replay_tick = replay_tick.saturating_add(pass.steps_retired);
                        total_replayed = total_replayed.saturating_add(pass.steps_retired);
                        if pass.steps_retired == 0 {
                            break;
                        }
                    }
                    TargetStop::HwWatchpoint { far, is_write } => {
                        if replay_tick < upper_tick
                            && let Some(wp) = plan.match_watchpoint_fault(far, is_write)
                        {
                            last_hit = Some((
                                replay_tick,
                                StopReply::Watchpoint {
                                    kind: wp.kind,
                                    addr: far,
                                },
                            ));
                        }
                        let pass = self.target.run_steps(RunMode::SingleStep, 1, &empty_plan)?;
                        replay_tick = replay_tick.saturating_add(pass.steps_retired);
                        total_replayed = total_replayed.saturating_add(pass.steps_retired);
                        if pass.steps_retired == 0 {
                            break;
                        }
                    }
                    TargetStop::CooperativeYield { .. }
                    | TargetStop::SingleStep
                    | TargetStop::StepLimit => {
                        if outcome.steps_retired == 0 {
                            break;
                        }
                    }
                    TargetStop::Exited(_) | TargetStop::Fault(_) => break,
                }
            }

            if let Some((hit_tick, stop_reply)) = last_hit {
                // Rewind cleanly to `idx` and position guest state at exact `hit_tick`.
                let _ = self.target.sync_dirty_log()?;
                let cow_pos = self.rewind_to_checkpoint_index(idx)?;
                accumulate_cow_stats(&mut total_cow, cow_pos);
                let steps_to_hit = hit_tick.saturating_sub(lower_tick);
                let replayed_pos = self.replay_exact_steps_untrapped(steps_to_hit)?;
                total_replayed = total_replayed.saturating_add(replayed_pos);

                let cp_id = self.timeline.records()[idx].id;
                self.current_tick = lower_tick.saturating_add(replayed_pos);
                self.pending_trap_step_over = true;
                self.last_stop = stop_reply;

                let elapsed_ns = t0.elapsed().as_nanos() as u64;
                self.last_rewind_metrics = Some(TtdRewindMetrics {
                    from_tick: start_tick,
                    target_tick: self.current_tick,
                    checkpoint_id: cp_id.0,
                    checkpoint_tick: lower_tick,
                    intervals_scanned,
                    intervals_pruned,
                    replayed_steps: total_replayed,
                    cow_stats: total_cow,
                    total_elapsed_ns: elapsed_ns,
                    within_25ms_budget: elapsed_ns <= self.config.rewind_budget_ns,
                });
                return Ok(stop_reply);
            }
        }

        // No trap hit before `start_tick` -> position cleanly at beginning of history (`tick = 0`).
        let _ = self.target.sync_dirty_log()?;
        let cow0 = self.rewind_to_checkpoint_index(0)?;
        accumulate_cow_stats(&mut total_cow, cow0);
        self.current_tick = 0;
        self.pending_trap_step_over = false;
        self.last_stop = StopReply::ReplayLogBegin;

        let elapsed_ns = t0.elapsed().as_nanos() as u64;
        self.last_rewind_metrics = Some(TtdRewindMetrics {
            from_tick: start_tick,
            target_tick: 0,
            checkpoint_id: 0,
            checkpoint_tick: 0,
            intervals_scanned,
            intervals_pruned,
            replayed_steps: total_replayed,
            cow_stats: total_cow,
            total_elapsed_ns: elapsed_ns,
            within_25ms_budget: elapsed_ns <= self.config.rewind_budget_ns,
        });
        Ok(self.last_stop)
    }

    /// Execute a parsed [`RspCommand`] against this TTD engine and produce an [`RspReply`].
    pub fn handle_rsp_command(&mut self, cmd: RspCommand) -> RspReply {
        match cmd {
            RspCommand::QueryStopReason => RspReply::Stop(self.last_stop),
            RspCommand::QuerySupported(_) => RspReply::Text(RSP_SUPPORTED_FEATURES.to_string()),
            RspCommand::StartNoAckMode => RspReply::Ok,
            RspCommand::QueryAttached => RspReply::Text("1".to_string()),
            RspCommand::QueryCurrentThread => RspReply::Text("QC1".to_string()),
            RspCommand::QueryFirstThreadInfo => RspReply::Text("m1".to_string()),
            RspCommand::QuerySubsequentThreadInfo => RspReply::Text("l".to_string()),
            RspCommand::QueryOffsets => RspReply::Text("Text=0;Data=0;Bss=0".to_string()),
            RspCommand::QueryTargetXml { offset, length } => {
                RspReply::Binary(format_qxfer_chunk(AARCH64_TARGET_XML.as_bytes(), offset, length))
            }
            RspCommand::MonitorCommand(text) => self.handle_monitor_command(&text),
            RspCommand::SetThread { .. } => RspReply::Ok,
            RspCommand::ReadRegisters => match self.target.read_regs() {
                Ok(regs) => RspReply::Text(encode_hex(&regs.to_gdb_g_bytes())),
                Err(_) => RspReply::Error(GDB_ERR_EIO),
            },
            RspCommand::WriteRegisters(bytes) => {
                let Ok(mut regs) = self.target.read_regs() else {
                    return RspReply::Error(GDB_ERR_EIO);
                };
                if regs.apply_gdb_g_bytes(&bytes).is_err() {
                    return RspReply::Error(GDB_ERR_EINVAL);
                }
                if self.target.write_regs(&regs).is_err() {
                    return RspReply::Error(GDB_ERR_EIO);
                }
                self.invalidate_future_timeline_on_mutation();
                RspReply::Ok
            }
            RspCommand::ReadRegister(regno) => match self.target.read_regs() {
                Ok(regs) => match regs.read_gdb_reg(regno) {
                    Some(bytes) => RspReply::Text(encode_hex(&bytes)),
                    None => RspReply::Error(GDB_ERR_EINVAL),
                },
                Err(_) => RspReply::Error(GDB_ERR_EIO),
            },
            RspCommand::WriteRegister { reg, data } => {
                let Ok(mut regs) = self.target.read_regs() else {
                    return RspReply::Error(GDB_ERR_EIO);
                };
                if regs.write_gdb_reg(reg, &data).is_err() {
                    return RspReply::Error(GDB_ERR_EINVAL);
                }
                if self.target.write_regs(&regs).is_err() {
                    return RspReply::Error(GDB_ERR_EIO);
                }
                self.invalidate_future_timeline_on_mutation();
                RspReply::Ok
            }
            RspCommand::ReadMemory { addr, len } => {
                match self.target.arena().resolve_guest_read(addr, len) {
                    Ok(bytes) => RspReply::Text(encode_hex(bytes)),
                    Err(_) => RspReply::Error(GDB_ERR_EFAULT),
                }
            }
            RspCommand::WriteMemoryHex { addr, data }
            | RspCommand::WriteMemoryBinary { addr, data } => {
                match self.target.arena_mut().resolve_guest_write(addr, &data) {
                    Ok(()) => {
                        self.invalidate_future_timeline_on_mutation();
                        RspReply::Ok
                    }
                    Err(_) => RspReply::Error(GDB_ERR_EFAULT),
                }
            }
            RspCommand::Continue { addr } => {
                if let Some(new_pc) = addr
                    && self.set_pc(new_pc).is_err()
                {
                    return RspReply::Error(GDB_ERR_EIO);
                }
                match self.continue_forward() {
                    Ok(stop) => RspReply::Stop(stop),
                    Err(_) => RspReply::Stop(StopReply::Terminated(GDB_SIG_SEGV)),
                }
            }
            RspCommand::Step { addr } => {
                if let Some(new_pc) = addr
                    && self.set_pc(new_pc).is_err()
                {
                    return RspReply::Error(GDB_ERR_EIO);
                }
                match self.step_forward() {
                    Ok(stop) => RspReply::Stop(stop),
                    Err(_) => RspReply::Stop(StopReply::Terminated(GDB_SIG_SEGV)),
                }
            }
            RspCommand::ReverseStep => match self.reverse_step() {
                Ok(stop) => RspReply::Stop(stop),
                Err(_) => RspReply::Error(GDB_ERR_EIO),
            },
            RspCommand::ReverseContinue => match self.reverse_continue() {
                Ok(stop) => RspReply::Stop(stop),
                Err(_) => RspReply::Error(GDB_ERR_EIO),
            },
            RspCommand::VContQuery => RspReply::Text(RSP_VCONT_SUPPORTED.to_string()),
            RspCommand::VCont(actions) => self.handle_vcont(&actions),
            RspCommand::MustReplyEmpty => RspReply::Empty,
            RspCommand::InsertBreakpoint { kind, addr, len } => {
                match self.insert_breakpoint(kind, addr, len) {
                    Ok(()) => RspReply::Ok,
                    Err(TtdError::HwDebug(
                        HwDebugError::BreakpointSlotsExhausted { .. }
                        | HwDebugError::WatchpointSlotsExhausted { .. },
                    )) => RspReply::Error(GDB_ERR_ENOSPC),
                    Err(TtdError::Arena(_)) => RspReply::Error(GDB_ERR_EFAULT),
                    Err(_) => RspReply::Error(GDB_ERR_EINVAL),
                }
            }
            RspCommand::RemoveBreakpoint { kind, addr, len } => {
                let _ = self.remove_breakpoint(kind, addr, len);
                RspReply::Ok
            }
            RspCommand::Detach => RspReply::Ok,
            RspCommand::Kill => RspReply::None,
            RspCommand::Interrupt => {
                self.last_stop = StopReply::Interrupt;
                RspReply::Stop(self.last_stop)
            }
            RspCommand::Unknown(_) => RspReply::Empty,
        }
    }

    /// Parse raw RSP packet bytes (without `$` / `#xx`) and dispatch to [`Self::handle_rsp_command`].
    pub fn handle_rsp_packet_bytes(&mut self, payload: &[u8]) -> RspReply {
        match parse_command(payload) {
            Ok(cmd) => self.handle_rsp_command(cmd),
            Err(_) => RspReply::Error(GDB_ERR_EINVAL),
        }
    }

    fn handle_vcont(&mut self, actions: &[VContAction]) -> RspReply {
        // Select the first action targeting thread 1 / All / Any / None (single-vCPU EL1 model).
        let chosen = actions
            .iter()
            .find(|a| match a.thread {
                None
                | Some(crate::rsp::ThreadId::All)
                | Some(crate::rsp::ThreadId::Any)
                | Some(crate::rsp::ThreadId::Specific(1)) => true,
                Some(crate::rsp::ThreadId::Specific(_)) => false,
            })
            .or_else(|| actions.first());

        let Some(action) = chosen else {
            return RspReply::Error(GDB_ERR_EINVAL);
        };

        let res = match action.kind {
            VContKind::Continue | VContKind::ContinueWithSignal(_) => self.continue_forward(),
            VContKind::Step | VContKind::StepWithSignal(_) => self.step_forward(),
            VContKind::RangeStep { start, end } => self.range_step_forward(start, end),
            VContKind::Stop => {
                self.last_stop = StopReply::Trap;
                Ok(self.last_stop)
            }
        };

        match res {
            Ok(stop) => RspReply::Stop(stop),
            Err(_) => RspReply::Stop(StopReply::Terminated(GDB_SIG_SEGV)),
        }
    }

    fn handle_monitor_command(&mut self, text: &str) -> RspReply {
        let trimmed = text.trim();
        let output = if trimmed == "checkpoint" {
            match self.capture_checkpoint(CheckpointReason::Manual) {
                Ok(id) => format!(
                    "captured checkpoint #{} at tick={}\n",
                    id.0, self.current_tick
                ),
                Err(err) => format!("checkpoint error: {err}\n"),
            }
        } else if trimmed == "timeline" {
            let mut s = format!(
                "tick={} max_tick={} checkpoints={}\n",
                self.current_tick,
                self.max_observed_tick,
                self.timeline.len()
            );
            for rec in self.timeline.records() {
                s.push_str(&format!(
                    "  cp#{} tick={} pc=0x{:x} dirty_pages={} reason={:?}\n",
                    rec.id.0,
                    rec.tick,
                    rec.regs.pc,
                    rec.dirty_since_prev.count_dirty(),
                    rec.reason
                ));
            }
            s
        } else if trimmed == "stats" {
            match self.last_rewind_metrics {
                Some(m) => format!(
                    "last_rewind: {}->{} via cp#{} elapsed_us={:.1} pruned={} scanned={} replayed={} within_25ms={}\n",
                    m.from_tick,
                    m.target_tick,
                    m.checkpoint_id,
                    m.total_elapsed_ns as f64 / 1_000.0,
                    m.intervals_pruned,
                    m.intervals_scanned,
                    m.replayed_steps,
                    m.within_25ms_budget
                ),
                None => "no rewinds executed yet\n".to_string(),
            }
        } else if let Some(tick_str) = trimmed.strip_prefix("rewind ") {
            match tick_str.trim().parse::<u64>() {
                Ok(tick) => match self.rewind_exact_to_tick(tick) {
                    Ok(m) => format!(
                        "rewound to tick={} in {:.1}us (cp#{}, replayed={} steps)\n",
                        m.target_tick,
                        m.total_elapsed_ns as f64 / 1_000.0,
                        m.checkpoint_id,
                        m.replayed_steps
                    ),
                    Err(err) => format!("rewind error: {err}\n"),
                },
                Err(_) => "usage: monitor rewind <decimal_tick>\n".to_string(),
            }
        } else {
            "m2-kvm-ttd monitor commands: checkpoint | timeline | stats | rewind <tick>\n"
                .to_string()
        };
        RspReply::Text(encode_hex(output.as_bytes()))
    }

    fn set_pc(&mut self, new_pc: u64) -> Result<(), TtdError> {
        let mut regs = self.target.read_regs()?;
        regs.pc = new_pc;
        self.target.write_regs(&regs)?;
        self.invalidate_future_timeline_on_mutation();
        Ok(())
    }

    fn next_checkpoint_quantum(&self, remaining: u64) -> u64 {
        let interval = self.config.checkpoint_interval_steps;
        if interval == 0 {
            return remaining;
        }
        let rem_to_boundary = interval - (self.current_tick % interval);
        remaining.min(rem_to_boundary.max(1))
    }

    fn maybe_capture_periodic_checkpoint(&mut self) -> Result<(), TtdError> {
        let interval = self.config.checkpoint_interval_steps;
        if interval > 0 && self.current_tick > 0 && self.current_tick.is_multiple_of(interval) {
            self.maybe_capture_forward_checkpoint(CheckpointReason::PeriodicInterval)?;
        }
        Ok(())
    }

    fn maybe_capture_forward_checkpoint(&mut self, reason: CheckpointReason) -> Result<(), TtdError> {
        if self.current_tick <= self.timeline.latest().tick {
            return Ok(());
        }
        let _ = self.target.sync_dirty_log()?;
        let regs = self.target.read_regs()?;
        if regs.is_amx_quiescent() {
            let _ = self
                .timeline
                .capture(self.target.arena_mut(), self.current_tick, regs, reason)?;
        }
        Ok(())
    }

    fn rewind_to_checkpoint_index(&mut self, idx: usize) -> Result<RewindStats, TtdError> {
        let (regs, cow_stats, restored_pages) =
            self.timeline.rewind_to_index(self.target.arena_mut(), idx)?;
        self.target.write_regs(&regs)?;
        self.target.sync_after_rewind(&restored_pages)?;
        Ok(cow_stats)
    }

    fn replay_exact_steps_untrapped(&mut self, steps_needed: u64) -> Result<u64, TtdError> {
        let empty_plan = DebugRegPlan::default();
        let mut done = 0u64;
        while done < steps_needed {
            let left = steps_needed - done;
            let mode = if left == 1 {
                RunMode::SingleStep
            } else {
                RunMode::Continue
            };
            let outcome = self.target.run_steps(mode, left, &empty_plan)?;
            done = done.saturating_add(outcome.steps_retired);
            if outcome.steps_retired == 0
                || matches!(outcome.stop, TargetStop::Exited(_) | TargetStop::Fault(_))
            {
                break;
            }
        }
        Ok(done)
    }

    /// Truncates future timeline checkpoints whenever the debugger mutates registers or RAM
    /// while positioned earlier than `max_observed_tick`.
    fn invalidate_future_timeline_on_mutation(&mut self) {
        self.pending_trap_step_over = false;
        if self.current_tick < self.max_observed_tick {
            self.max_observed_tick = self.current_tick;
            self.timeline.truncate_after_tick(self.current_tick);
        }
    }
}

fn accumulate_cow_stats(acc: &mut RewindStats, add: RewindStats) {
    acc.dirty_pages_restored += add.dirty_pages_restored;
    acc.restored_from_delta += add.restored_from_delta;
    acc.restored_from_base += add.restored_from_base;
    acc.zero_scrubbed_pages += add.zero_scrubbed_pages;
    acc.bytes_copied += add.bytes_copied;
    acc.elapsed_ns = acc.elapsed_ns.saturating_add(add.elapsed_ns);
}

/// Stateful wire-level GDB RSP server session wrapping [`TtdEngine`].
///
/// Handles `+`/`-` ACK/NAK framing, `QStartNoAckMode`, `0x03` Ctrl-C interrupts,
/// NAK retransmission, and streaming byte-by-byte TCP/UNIX I/O.
pub struct GdbRspSession<T: TtdTarget> {
    engine: TtdEngine<T>,
    framer: RspFramer,
    no_ack_mode: bool,
    last_reply_wire: Vec<u8>,
    finished: bool,
}

impl<T: TtdTarget> GdbRspSession<T> {
    /// Wrap a [`TtdEngine`] in a fresh GDB RSP wire session (ACK mode enabled by default).
    #[must_use]
    pub fn new(engine: TtdEngine<T>) -> Self {
        Self {
            engine,
            framer: RspFramer::new(),
            no_ack_mode: false,
            last_reply_wire: Vec::new(),
            finished: false,
        }
    }

    /// Borrow the underlying [`TtdEngine`].
    #[inline]
    #[must_use]
    pub const fn engine(&self) -> &TtdEngine<T> {
        &self.engine
    }

    /// Mutably borrow the underlying [`TtdEngine`].
    #[inline]
    pub const fn engine_mut(&mut self) -> &mut TtdEngine<T> {
        &mut self.engine
    }

    /// Whether `QStartNoAckMode` has been negotiated on this session.
    #[inline]
    #[must_use]
    pub const fn is_no_ack_mode(&self) -> bool {
        self.no_ack_mode
    }

    /// Whether the client has detached (`D`) or killed (`k`) the session.
    #[inline]
    #[must_use]
    pub const fn is_finished(&self) -> bool {
        self.finished
    }

    /// Feed arbitrary incoming RSP wire bytes and return the exact outgoing wire response bytes.
    pub fn feed_bytes(&mut self, input: &[u8]) -> Vec<u8> {
        self.framer.push(input);
        let mut out = Vec::new();

        while let Some(event) = self.framer.next_event() {
            match event {
                RspFrameEvent::Ack => {}
                RspFrameEvent::Nak => {
                    if !self.last_reply_wire.is_empty() {
                        out.extend_from_slice(&self.last_reply_wire);
                    }
                }
                RspFrameEvent::BadChecksum { .. } => {
                    if !self.no_ack_mode {
                        out.push(b'-');
                    }
                }
                RspFrameEvent::Interrupt => {
                    let reply = self.engine.handle_rsp_command(RspCommand::Interrupt);
                    let wire = reply.to_wire_bytes();
                    self.last_reply_wire.clone_from(&wire);
                    out.extend_from_slice(&wire);
                }
                RspFrameEvent::Packet(payload) => {
                    if !self.no_ack_mode {
                        out.push(b'+');
                    }
                    let cmd_res = parse_command(&payload);
                    let is_start_no_ack = matches!(cmd_res, Ok(RspCommand::StartNoAckMode));
                    let is_detach_or_kill =
                        matches!(cmd_res, Ok(RspCommand::Detach | RspCommand::Kill));

                    let reply = match cmd_res {
                        Ok(cmd) => self.engine.handle_rsp_command(cmd),
                        Err(_) => RspReply::Error(GDB_ERR_EINVAL),
                    };
                    let wire = reply.to_wire_bytes();
                    if !wire.is_empty() {
                        self.last_reply_wire.clone_from(&wire);
                        out.extend_from_slice(&wire);
                    }
                    if is_start_no_ack {
                        self.no_ack_mode = true;
                    }
                    if is_detach_or_kill {
                        self.finished = true;
                        break;
                    }
                }
            }
        }
        out
    }

    /// Run the synchronous GDB RSP server loop over any `Read`/`Write` transport (e.g., `TcpStream`).
    pub fn serve_stream<R: Read, W: Write>(
        &mut self,
        reader: &mut R,
        writer: &mut W,
    ) -> io::Result<()> {
        let mut buf = [0u8; 4096];
        while !self.finished {
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            let reply = self.feed_bytes(&buf[..n]);
            if !reply.is_empty() {
                writer.write_all(&reply)?;
                writer.flush()?;
            }
        }
        Ok(())
    }
}
