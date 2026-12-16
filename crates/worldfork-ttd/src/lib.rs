//! Cooperative EL1 GDB Remote Serial Protocol (RSP) Time-Travel Debugger (`m2-kvm-ttd`).
//!
//! Combines `kvm-m2` (`KVM_SET_GUEST_DEBUG`, ARMv8-A `DBGBCR`/`DBGWCR` hardware watchpoints,
//! 36-bit IPA Apple M2 KVM ABI) with `cow-fork` (`16 KiB` Stage-2 CoW [`cow_fork::SnapshotTree`]
//! and `1 KiB` [`cow_fork::DirtyBitmap`]) to deliver `<= 25 ms` reverse-step (`bs`),
//! reverse-continue (`bc`), and hardware reverse-watchpoint debugging for cooperative EL1 guests:
//!
//! - [`regs`]: AArch64 EL1 architectural registers, GDB `g`/`G`/`p`/`P` hex codec, and `target.xml`.
//! - [`hw_debug`]: Verified Apple M2 (`BRPs = 6`, `WRPs = 4`) ARMv8-A `DBGBCR`/`DBGWCR` encoder,
//!   `KvmGuestDebug` builder, and `ESR_EL2` (`kvm_debug_exit_arch`) exit decoder.
//! - [`rsp`]: Streaming GDB RSP packet framer, checksum verifier, RLE/binary escape codec,
//!   `vCont` / `bs` / `bc` / `Z0`..`Z4` / `z0`..`z4` / `qSupported` / `qRcmd` parser & formatter.
//! - [`checkpoint`]: Incremental CoW checkpoint timeline over `cow-fork` with `O(1)` `1 KiB`
//!   dirty-bitmap page pruning for write watchpoints and mandatory Apple AMX quiescence barrier.
//! - [`engine`]: [`TtdEngine`] rewind state machine + wire-level [`GdbRspSession`] server.
//! - [`sim_target`]: Deterministic AArch64 EL1 cooperative target executing real AArch64 machine code.
//! - [`kvm_target`]: Live bare-metal Apple Silicon M2 `/dev/kvm` EL1 TTD target.

pub mod checkpoint;
pub mod engine;
pub mod hw_debug;
pub mod kvm_target;
pub mod regs;
pub mod rsp;
pub mod sim_target;

pub use checkpoint::{
    CheckpointError, CheckpointId, CheckpointReason, CheckpointRecord, CheckpointTimeline,
    DEFAULT_REWIND_BUDGET_NS, TtdRewindMetrics, bitmaps_intersect,
    build_write_watchpoint_page_mask,
};
pub use engine::{
    GdbRspSession, RunMode, TargetStepOutcome, TargetStop, TtdConfig, TtdEngine, TtdError,
    TtdTarget,
};
pub use hw_debug::{
    AARCH64_BRK0_BYTES, AARCH64_BRK0_INSN, BreakpointKind, DebugRegPlan, DecodedDebugExit,
    EncodedHwBreakpoint, EncodedHwWatchpoint, HwDebugCaps, HwDebugError, M2_HW_BRP_COUNT,
    M2_HW_WRP_COUNT, WatchKind, WatchpointSpec, decode_kvm_debug_exit, encode_hw_breakpoint,
    encode_hw_watchpoint,
};
pub use kvm_target::{KvmEl1Target, KvmTargetInitError};
pub use regs::{
    AARCH64_TARGET_XML, Arm64Regs, GDB_CORE_REG_COUNT, GDB_G_PACKET_BYTES, GDB_G_PACKET_HEX_LEN,
    GDB_REG_CPSR, GDB_REG_PC, GDB_REG_SP, PSTATE_EL1H_DAIF, RegError,
};
pub use rsp::{
    RSP_INTERRUPT_BYTE, RSP_MAX_PACKET_SIZE, RSP_SUPPORTED_FEATURES, RSP_VCONT_SUPPORTED,
    RspCommand, RspError, RspFrameEvent, RspFramer, RspReply, StopReply, ThreadId, VContAction,
    VContKind, decode_hex, decode_rsp_rle, encode_hex, escape_rsp_binary, format_qxfer_chunk,
    frame_packet, frame_packet_bytes, parse_command, rsp_checksum, unescape_rsp_binary,
};
pub use sim_target::{SimEl1Target, TTD_COOP_HVC_FUNC_ID, encode_insns_le};

#[cfg(test)]
mod tests {
    use super::*;
    use cow_fork::{IPA_COW_RAM_BASE, PAGE_SIZE};
    use kvm_m2::{AMX_CLR_INSN, SYS_IMP_APL_AMX_STATE_T};
    use sim_target::{
        AARCH64_NOP_INSN, insn_add_imm12, insn_add_imm12_lsl12, insn_adr, insn_brk, insn_hvc,
        insn_ldr_uoff64, insn_movk, insn_movz, insn_mrs, insn_str_uoff64, insn_tbz_bit0,
    };

    /// Multi-phase bare-metal AArch64 EL1 workload exercising:
    /// - Phase 1 (ticks 0..7): writes 0x1111 to Page 1 [0] (`0x4000_4000`), then cooperative `HVC #0`
    /// - Phase 2 (ticks 7..14): writes 0x2222 to Page 2 [0] (`0x4000_8000`) [Page 1 untouched!], then `HVC #0`
    /// - Phase 3 (ticks 14..20): reads Page 1 [0], updates Page 1 [0] to `0x1111 + 0x55 = 0x1166`, then `HVC #0`
    /// - Phase 4 (ticks 20..25): writes 0x4444 to Page 3 [0] (`0x4000_C000`) [Page 1 untouched!], then `BRK #0`
    fn multi_phase_ttd_program() -> Vec<u32> {
        vec![
            // 0x00: adr x10, .+0x4000              (Page 1 = 0x4000_4000)
            insn_adr(10, PAGE_SIZE as i32),
            // 0x04: add x11, x10, #4, lsl #12      (Page 2 = 0x4000_8000)
            insn_add_imm12_lsl12(11, 10, (PAGE_SIZE >> 12) as u32),
            // 0x08: add x12, x11, #4, lsl #12      (Page 3 = 0x4000_C000)
            insn_add_imm12_lsl12(12, 11, (PAGE_SIZE >> 12) as u32),
            // 0x0c: movz x5, #0x1111
            insn_movz(5, 0x1111, 0),
            // 0x10: str x5, [x10]                  (tick 4: WRITE #1 to Page 1 [0] = 0x1111)
            insn_str_uoff64(5, 10, 0),
            // 0x14..0x18: x0 = TTD_COOP_HVC_FUNC_ID (0xC300_0001)
            insn_movz(0, (TTD_COOP_HVC_FUNC_ID & 0xffff) as u16, 0),
            insn_movk(0, ((TTD_COOP_HVC_FUNC_ID >> 16) & 0xffff) as u16, 1),
            // 0x1c: mrs x1, SYS_IMP_APL_AMX_STATE_T
            insn_mrs(1, SYS_IMP_APL_AMX_STATE_T),
            // 0x20: tbz w1, #0, +2 (skip AMX_CLR)
            insn_tbz_bit0(1, 2),
            // 0x24: AMX_CLR
            AMX_CLR_INSN,
            // 0x28: hvc #0                         (Checkpoint #1: Page 1 dirty!)
            insn_hvc(0),
            // Phase 2: dirty Page 2 ONLY (Page 1 stays clean in this interval!)
            // 0x2c: movz x6, #0x2222
            insn_movz(6, 0x2222, 0),
            // 0x30: str x6, [x11]                  (WRITE to Page 2 [0] = 0x2222)
            insn_str_uoff64(6, 11, 0),
            // 0x34..0x38: x0 = TTD_COOP_HVC_FUNC_ID
            insn_movz(0, (TTD_COOP_HVC_FUNC_ID & 0xffff) as u16, 0),
            insn_movk(0, ((TTD_COOP_HVC_FUNC_ID >> 16) & 0xffff) as u16, 1),
            // 0x3c: hvc #0                         (Checkpoint #2: Page 2 dirty, Page 1 CLEAN!)
            insn_hvc(0),
            // Phase 3: READ Page 1 [0], modify, and WRITE #2 to Page 1 [0]
            // 0x40: ldr x7, [x10]                  (READ Page 1 [0] -> x7 = 0x1111)
            insn_ldr_uoff64(7, 10, 0),
            // 0x44: add x7, x7, #0x55              (x7 = 0x1166)
            insn_add_imm12(7, 7, 0x55),
            // 0x48: str x7, [x10]                  (WRITE #2 to Page 1 [0] = 0x1166)
            insn_str_uoff64(7, 10, 0),
            // 0x4c..0x50: x0 = TTD_COOP_HVC_FUNC_ID
            insn_movz(0, (TTD_COOP_HVC_FUNC_ID & 0xffff) as u16, 0),
            insn_movk(0, ((TTD_COOP_HVC_FUNC_ID >> 16) & 0xffff) as u16, 1),
            // 0x54: hvc #0                         (Checkpoint #3: Page 1 dirty!)
            insn_hvc(0),
            // Phase 4: dirty Page 3 ONLY (Page 1 stays clean in this tail interval!)
            // 0x58: movz x8, #0x4444
            insn_movz(8, 0x4444, 0),
            // 0x5c: str x8, [x12]                  (WRITE to Page 3 [0] = 0x4444)
            insn_str_uoff64(8, 12, 0),
            // 0x60: nop
            AARCH64_NOP_INSN,
            // 0x64: brk #0                         (final stop!)
            insn_brk(0),
        ]
    }

    fn read_u64(arena: &cow_fork::GuestMemoryArena, gpa: u64) -> u64 {
        let bytes = arena.resolve_guest_read(gpa, 8).expect("read u64");
        let mut arr = [0u8; 8];
        arr.copy_from_slice(bytes);
        u64::from_le_bytes(arr)
    }

    #[test]
    fn reverse_watchpoint_dirty_bitmap_pruning_and_reverse_step_state_machine() {
        let program = multi_phase_ttd_program();
        let target = SimEl1Target::from_program(16, &program).expect("sim target");
        let config = TtdConfig {
            checkpoint_interval_steps: 0, // rely strictly on cooperative HVC checkpoints
            max_continue_steps: 500,
            stop_on_cooperative_yield: false,
            rewind_budget_ns: DEFAULT_REWIND_BUDGET_NS,
        };
        let mut engine = TtdEngine::new(target, config).expect("engine");

        let page1_ipa = IPA_COW_RAM_BASE + PAGE_SIZE as u64;
        let page2_ipa = IPA_COW_RAM_BASE + 2 * PAGE_SIZE as u64;
        let page3_ipa = IPA_COW_RAM_BASE + 3 * PAGE_SIZE as u64;

        // Run forward until final `brk #0` at 0x64.
        let stop = engine.continue_forward().expect("run to brk");
        assert_eq!(stop, StopReply::SwBreak);
        assert_eq!(engine.target_mut().read_regs().expect("regs").pc, IPA_COW_RAM_BASE + 0x64);
        assert_eq!(read_u64(engine.target().arena(), page1_ipa), 0x1166);
        assert_eq!(read_u64(engine.target().arena(), page2_ipa), 0x2222);
        assert_eq!(read_u64(engine.target().arena(), page3_ipa), 0x4444);
        // Should have captured 4 checkpoints: initial + 3 cooperative HVCs.
        assert_eq!(engine.timeline().len(), 4);

        // Set write watchpoint (`Z2`) on Page 1 [0] (`0x4000_4000`, len 8).
        engine
            .insert_breakpoint(BreakpointKind::WriteWatch, page1_ipa, 8)
            .expect("insert Z2");

        // 1st `bc`: must prune Phase 4 (Page 3 only) via DirtyBitmap and land EXACTLY on WRITE #2 (0x48)!
        let rev1 = engine.reverse_continue().expect("bc #1");
        assert_eq!(
            rev1,
            StopReply::Watchpoint {
                kind: WatchKind::Write,
                addr: page1_ipa,
            }
        );
        let regs1 = engine.target_mut().read_regs().expect("regs1");
        assert_eq!(regs1.pc, IPA_COW_RAM_BASE + 0x48);
        assert_eq!(regs1.x[7], 0x1166);
        // Pre-write memory at WRITE #2 must still hold 0x1111, and Page 3 must be scrubbed back to 0!
        assert_eq!(read_u64(engine.target().arena(), page1_ipa), 0x1111);
        assert_eq!(read_u64(engine.target().arena(), page3_ipa), 0);
        let m1 = engine.last_rewind_metrics().expect("m1");
        assert!(m1.within_25ms_budget);
        assert!(
            m1.intervals_pruned >= 1,
            "Phase 4 interval should be O(1) pruned via DirtyBitmap: {m1:?}"
        );

        // 2nd `bc`: must prune Phase 2 (Page 2 only) via DirtyBitmap and land EXACTLY on WRITE #1 (0x10)!
        let rev2 = engine.reverse_continue().expect("bc #2");
        assert_eq!(
            rev2,
            StopReply::Watchpoint {
                kind: WatchKind::Write,
                addr: page1_ipa,
            }
        );
        let regs2 = engine.target_mut().read_regs().expect("regs2");
        assert_eq!(regs2.pc, IPA_COW_RAM_BASE + 0x10);
        assert_eq!(regs2.x[5], 0x1111);
        assert_eq!(read_u64(engine.target().arena(), page1_ipa), 0);
        assert_eq!(read_u64(engine.target().arena(), page2_ipa), 0);
        let m2 = engine.last_rewind_metrics().expect("m2");
        assert!(m2.within_25ms_budget);
        assert!(
            m2.intervals_pruned >= 1,
            "Phase 2 interval should be O(1) pruned via DirtyBitmap: {m2:?}"
        );

        // `bs` reverse-step one instruction back from 0x10 -> 0x0c (`movz x5, #0x1111`).
        let bs = engine.reverse_step().expect("bs");
        assert_eq!(bs, StopReply::Trap);
        assert_eq!(engine.target_mut().read_regs().expect("regs bs").pc, IPA_COW_RAM_BASE + 0x0c);
        assert_eq!(engine.target_mut().read_regs().expect("regs bs").x[5], 0);

        // 3rd `bc`: no earlier write to Page 1 -> hits beginning of replay log at tick 0!
        let rev3 = engine.reverse_continue().expect("bc #3");
        assert_eq!(rev3, StopReply::ReplayLogBegin);
        assert_eq!(engine.current_tick(), 0);
        assert_eq!(engine.target_mut().read_regs().expect("regs0").pc, IPA_COW_RAM_BASE);

        // Another `bs` at tick 0 cleanly stays at `ReplayLogBegin`.
        assert_eq!(engine.reverse_step().expect("bs at 0"), StopReply::ReplayLogBegin);
    }

    #[test]
    fn reverse_read_watchpoint_and_hw_breakpoint_and_forward_step_over() {
        let program = multi_phase_ttd_program();
        let target = SimEl1Target::from_program(16, &program).expect("sim target");
        let mut engine = TtdEngine::new(target, TtdConfig::default()).expect("engine");
        let page1_ipa = IPA_COW_RAM_BASE + PAGE_SIZE as u64;

        // Run to final `brk #0`.
        assert_eq!(engine.continue_forward().expect("run"), StopReply::SwBreak);

        // Set read watchpoint (`Z3`) on Page 1 [0]: `bc` must land on `ldr x7, [x10]` at 0x40!
        engine
            .insert_breakpoint(BreakpointKind::ReadWatch, page1_ipa, 8)
            .expect("Z3");
        let stop = engine.reverse_continue().expect("bc read watch");
        assert_eq!(
            stop,
            StopReply::Watchpoint {
                kind: WatchKind::Read,
                addr: page1_ipa,
            }
        );
        assert_eq!(engine.target_mut().read_regs().expect("r").pc, IPA_COW_RAM_BASE + 0x40);
        assert_eq!(engine.target_mut().read_regs().expect("r").x[7], 0);

        // Forward `c` from a before-execution watchpoint must step over `0x40` cleanly (x7=0x1111)
        // and continue until `brk #0` at `0x64` without re-trapping infinitely on `0x40`!
        let fwd = engine.continue_forward().expect("continue past read wp");
        assert_eq!(fwd, StopReply::SwBreak);
        assert_eq!(engine.target_mut().read_regs().expect("r").pc, IPA_COW_RAM_BASE + 0x64);
        assert_eq!(engine.target_mut().read_regs().expect("r").x[7], 0x1166);

        // Remove read watchpoint, insert HW breakpoint (`Z1`) at 0x2c, reverse-continue to 0x2c!
        assert!(engine.remove_breakpoint(BreakpointKind::ReadWatch, page1_ipa, 8));
        engine
            .insert_breakpoint(BreakpointKind::Hardware, IPA_COW_RAM_BASE + 0x2c, 4)
            .expect("Z1");
        assert_eq!(engine.reverse_continue().expect("bc hwbreak"), StopReply::HwBreak);
        assert_eq!(engine.target_mut().read_regs().expect("r").pc, IPA_COW_RAM_BASE + 0x2c);
    }

    #[test]
    fn full_gdb_rsp_wire_session_vcont_noack_watchpoint_and_reverse_replay() {
        let program = multi_phase_ttd_program();
        let target = SimEl1Target::from_program(16, &program).expect("sim target");
        let engine = TtdEngine::new(target, TtdConfig::default()).expect("engine");
        let mut session = GdbRspSession::new(engine);

        // 1. Handshake: qSupported + QStartNoAckMode + vCont? + qXfer target.xml.
        let resp1 = session.feed_bytes(frame_packet("qSupported:swbreak+;hwbreak+").as_bytes());
        assert!(resp1.starts_with(b"+$"));
        let resp1_s = String::from_utf8(resp1).expect("utf8");
        assert!(resp1_s.contains("ReverseStep+"));
        assert!(resp1_s.contains("ReverseContinue+"));
        assert!(resp1_s.contains("vContSupported+"));

        let noack = session.feed_bytes(frame_packet("QStartNoAckMode").as_bytes());
        assert_eq!(String::from_utf8(noack).expect("utf8"), format!("+{}", frame_packet("OK")));
        assert!(session.is_no_ack_mode());

        // Subsequent replies omit leading `+`.
        let vcont_q = session.feed_bytes(frame_packet("vCont?").as_bytes());
        assert_eq!(
            String::from_utf8(vcont_q).expect("utf8"),
            frame_packet(RSP_VCONT_SUPPORTED)
        );

        let xml_resp = session
            .feed_bytes(frame_packet("qXfer:features:read:target.xml:0,1000").as_bytes());
        let xml_s = String::from_utf8(xml_resp).expect("utf8");
        assert!(xml_s.contains("<architecture>aarch64</architecture>"));

        // 2. Range-step `vCont;r40000000,4000000c:1` -> stops at PC = 0x4000_000c!
        let rstep = session.feed_bytes(frame_packet("vCont;r40000000,4000000c:1").as_bytes());
        assert_eq!(
            String::from_utf8(rstep).expect("utf8"),
            frame_packet("T05thread:01;")
        );
        let pc_resp = session.feed_bytes(frame_packet("p20").as_bytes()); // reg 32 = 0x20 = PC
        let expected_pc_hex = encode_hex(&(IPA_COW_RAM_BASE + 0x0c).to_le_bytes());
        assert_eq!(
            String::from_utf8(pc_resp).expect("utf8"),
            frame_packet(&expected_pc_hex)
        );

        // 3. Continue via `vCont;c` to `brk #0` at 0x64.
        let cont = session.feed_bytes(frame_packet("vCont;c").as_bytes());
        assert_eq!(
            String::from_utf8(cont).expect("utf8"),
            frame_packet("T05swbreak:;thread:01;")
        );

        // 4. Insert write watchpoint `Z2,40004000,8` and run `bc` over the wire!
        assert_eq!(
            String::from_utf8(session.feed_bytes(frame_packet("Z2,40004000,8").as_bytes()))
                .expect("utf8"),
            frame_packet("OK")
        );
        let bc_wire = session.feed_bytes(frame_packet("bc").as_bytes());
        assert_eq!(
            String::from_utf8(bc_wire).expect("utf8"),
            frame_packet("T05watch:40004000;thread:01;")
        );

        // 5. Read guest memory `m40004000,8` -> must equal pre-write value `0x1111`!
        let mem_wire = session.feed_bytes(frame_packet("m40004000,8").as_bytes());
        assert_eq!(
            String::from_utf8(mem_wire).expect("utf8"),
            frame_packet(&encode_hex(&0x1111u64.to_le_bytes()))
        );

        // 6. Reverse-step `bs` + `g` full register dump check.
        let bs_wire = session.feed_bytes(frame_packet("bs").as_bytes());
        assert_eq!(
            String::from_utf8(bs_wire).expect("utf8"),
            frame_packet("T05thread:01;")
        );
        let g_wire = session.feed_bytes(frame_packet("g").as_bytes());
        // `$` + 536 hex chars + `#xx` = 540 bytes.
        assert_eq!(g_wire.len(), GDB_G_PACKET_HEX_LEN + 4);

        // 7. Monitor stats & clean detach `D`.
        let stats_cmd = format!("qRcmd,{}", encode_hex(b"stats"));
        let stats_wire = session.feed_bytes(frame_packet(&stats_cmd).as_bytes());
        let stats_s = String::from_utf8(stats_wire).expect("utf8");
        assert!(stats_s.starts_with('$'));

        let detach_wire = session.feed_bytes(frame_packet("D").as_bytes());
        assert_eq!(
            String::from_utf8(detach_wire).expect("utf8"),
            frame_packet("OK")
        );
        assert!(session.is_finished());
    }

    #[test]
    fn live_kvm_m2_hardware_watchpoint_reverse_continue_and_sub_25ms_rewind() {
        let program = multi_phase_ttd_program();
        let target = match KvmEl1Target::from_program(16, &program) {
            Ok(t) => t,
            Err(KvmTargetInitError::KvmUnavailable(err)) => {
                eprintln!("[worldfork-ttd] skipping live /dev/kvm test ({err})");
                return;
            }
            Err(err) => panic!("KvmEl1Target::from_program failed on live /dev/kvm: {err}"),
        };

        let caps = target.hw_debug_caps();
        assert!(caps.brps >= 2 && caps.wrps >= 2, "unexpected M2 debug caps: {caps:?}");

        let config = TtdConfig {
            checkpoint_interval_steps: 0,
            max_continue_steps: 500,
            stop_on_cooperative_yield: false,
            rewind_budget_ns: DEFAULT_REWIND_BUDGET_NS,
        };
        let mut engine = TtdEngine::new(target, config).expect("live KVM TTD engine");

        let page1_ipa = IPA_COW_RAM_BASE + PAGE_SIZE as u64;
        let page2_ipa = IPA_COW_RAM_BASE + 2 * PAGE_SIZE as u64;
        let page3_ipa = IPA_COW_RAM_BASE + 3 * PAGE_SIZE as u64;

        // 1. Execute bare-metal AArch64 EL1 workload on real Apple M2 silicon until `brk #0`!
        let stop = engine.continue_forward().expect("live KVM continue");
        assert_eq!(stop, StopReply::SwBreak);
        assert_eq!(
            engine.target_mut().read_regs().expect("regs").pc,
            IPA_COW_RAM_BASE + 0x64
        );
        assert_eq!(read_u64(engine.target().arena(), page1_ipa), 0x1166);
        assert_eq!(read_u64(engine.target().arena(), page2_ipa), 0x2222);
        assert_eq!(read_u64(engine.target().arena(), page3_ipa), 0x4444);

        // 2. Arm real ARMv8-A hardware write watchpoint (`DBGWCR`/`DBGWVR`) on Page 1 [0] (`Z2`).
        engine
            .insert_breakpoint(BreakpointKind::WriteWatch, page1_ipa, 8)
            .expect("insert Z2 on live KVM");

        // 3. Reverse-continue (`bc`) -> hardware watchpoint rewind directly to WRITE #2 (0x48)!
        let rev1 = engine.reverse_continue().expect("live KVM bc #1");
        assert_eq!(
            rev1,
            StopReply::Watchpoint {
                kind: WatchKind::Write,
                addr: page1_ipa,
            }
        );
        assert_eq!(
            engine.target_mut().read_regs().expect("regs").pc,
            IPA_COW_RAM_BASE + 0x48
        );
        assert_eq!(read_u64(engine.target().arena(), page1_ipa), 0x1111);
        assert_eq!(read_u64(engine.target().arena(), page3_ipa), 0);
        let m1 = engine.last_rewind_metrics().expect("live m1");
        assert!(
            m1.within_25ms_budget,
            "live KVM reverse-watchpoint #1 exceeded 25 ms budget: {:.2} ms",
            m1.total_elapsed_ns as f64 / 1_000_000.0
        );

        // 4. Reverse-continue (`bc`) again -> hardware watchpoint rewind directly to WRITE #1 (0x10)!
        let rev2 = engine.reverse_continue().expect("live KVM bc #2");
        assert_eq!(
            rev2,
            StopReply::Watchpoint {
                kind: WatchKind::Write,
                addr: page1_ipa,
            }
        );
        assert_eq!(
            engine.target_mut().read_regs().expect("regs").pc,
            IPA_COW_RAM_BASE + 0x10
        );
        assert_eq!(read_u64(engine.target().arena(), page1_ipa), 0);
        assert_eq!(read_u64(engine.target().arena(), page2_ipa), 0);
        let m2 = engine.last_rewind_metrics().expect("live m2");
        assert!(
            m2.within_25ms_budget,
            "live KVM reverse-watchpoint #2 exceeded 25 ms budget: {:.2} ms",
            m2.total_elapsed_ns as f64 / 1_000_000.0
        );

        // 5. Reverse-step (`bs`) back 1 instruction on live silicon -> 0x0c (`movz x5, #0x1111`)!
        assert_eq!(engine.reverse_step().expect("live KVM bs"), StopReply::Trap);
        assert_eq!(
            engine.target_mut().read_regs().expect("regs").pc,
            IPA_COW_RAM_BASE + 0x0c
        );
        let m3 = engine.last_rewind_metrics().expect("live m3");
        assert!(m3.within_25ms_budget);

        eprintln!(
            "[worldfork-ttd live /dev/kvm] caps={caps:?} checkpoints={} bc1={:.1}us (pruned={}) bc2={:.1}us (pruned={}) bs={:.1}us [budget <=25000us]",
            engine.timeline().len(),
            m1.total_elapsed_ns as f64 / 1_000.0,
            m1.intervals_pruned,
            m2.total_elapsed_ns as f64 / 1_000.0,
            m2.intervals_pruned,
            m3.total_elapsed_ns as f64 / 1_000.0,
        );
    }

    #[test]
    fn access_watchpoint_sw_breakpoint_clean_ram_and_nak_interrupt_handling() {
        let program = multi_phase_ttd_program();
        let target = SimEl1Target::from_program(16, &program).expect("sim target");
        let engine = TtdEngine::new(
            target,
            TtdConfig {
                checkpoint_interval_steps: 4,
                ..TtdConfig::default()
            },
        )
        .expect("engine");
        let mut session = GdbRspSession::new(engine);
        let page1_ipa = IPA_COW_RAM_BASE + PAGE_SIZE as u64;

        // Verify ACK mode: bad checksum emits `-`, NAK `-` retransmits last reply, Ctrl-C emits T02.
        assert_eq!(session.feed_bytes(b"$g#00"), b"-");
        let attached = session.feed_bytes(frame_packet("qAttached").as_bytes());
        assert_eq!(attached, format!("+{}", frame_packet("1")).into_bytes());
        let retransmit = session.feed_bytes(b"-");
        assert_eq!(retransmit, frame_packet("1").into_bytes());
        let intr = session.feed_bytes(&[RSP_INTERRUPT_BYTE]);
        assert_eq!(intr, frame_packet("T02thread:01;").into_bytes());

        // Standard queries: qC, qfThreadInfo, qsThreadInfo, qOffsets, H, vMustReplyEmpty, unknown.
        assert_eq!(
            session.feed_bytes(frame_packet("QStartNoAckMode").as_bytes()),
            format!("+{}", frame_packet("OK")).into_bytes()
        );
        assert_eq!(
            session.feed_bytes(frame_packet("qC").as_bytes()),
            frame_packet("QC1").into_bytes()
        );
        assert_eq!(
            session.feed_bytes(frame_packet("qfThreadInfo").as_bytes()),
            frame_packet("m1").into_bytes()
        );
        assert_eq!(
            session.feed_bytes(frame_packet("qsThreadInfo").as_bytes()),
            frame_packet("l").into_bytes()
        );
        assert_eq!(
            session.feed_bytes(frame_packet("qOffsets").as_bytes()),
            frame_packet("Text=0;Data=0;Bss=0").into_bytes()
        );
        assert_eq!(
            session.feed_bytes(frame_packet("Hg0").as_bytes()),
            frame_packet("OK").into_bytes()
        );
        assert_eq!(
            session.feed_bytes(frame_packet("vMustReplyEmpty").as_bytes()),
            frame_packet("").into_bytes()
        );
        assert_eq!(
            session.feed_bytes(frame_packet("qUnsupportedFeature").as_bytes()),
            frame_packet("").into_bytes()
        );

        // Run to final `brk #0` with periodic checkpoints active.
        assert_eq!(
            session.feed_bytes(frame_packet("c").as_bytes()),
            frame_packet("T05swbreak:;thread:01;").into_bytes()
        );
        assert!(session.engine().timeline().len() >= 5);

        // Arm Access watchpoint (`Z4`, read OR write) on Page 1 [0]:
        // Reverse order of accesses must hit: WRITE #2 (0x48) -> READ (0x40) -> WRITE #1 (0x10)!
        assert_eq!(
            session.feed_bytes(frame_packet("Z4,40004000,8").as_bytes()),
            frame_packet("OK").into_bytes()
        );
        assert_eq!(
            session.feed_bytes(frame_packet("bc").as_bytes()),
            frame_packet("T05awatch:40004000;thread:01;").into_bytes()
        );
        assert_eq!(
            session.engine_mut().target_mut().read_regs().expect("r").pc,
            IPA_COW_RAM_BASE + 0x48
        );
        assert_eq!(
            session.feed_bytes(frame_packet("bc").as_bytes()),
            frame_packet("T05awatch:40004000;thread:01;").into_bytes()
        );
        assert_eq!(
            session.engine_mut().target_mut().read_regs().expect("r").pc,
            IPA_COW_RAM_BASE + 0x40
        );
        assert_eq!(
            session.feed_bytes(frame_packet("bc").as_bytes()),
            frame_packet("T05awatch:40004000;thread:01;").into_bytes()
        );
        assert_eq!(
            session.engine_mut().target_mut().read_regs().expect("r").pc,
            IPA_COW_RAM_BASE + 0x10
        );

        // Watchpoint slot exhaustion on M2 (WRPs = 4): insert 3 more (total 4 OK), 5th -> E1c (ENOSPC).
        assert_eq!(
            session.feed_bytes(frame_packet("Z2,40004008,8").as_bytes()),
            frame_packet("OK").into_bytes()
        );
        assert_eq!(
            session.feed_bytes(frame_packet("Z2,40004010,8").as_bytes()),
            frame_packet("OK").into_bytes()
        );
        assert_eq!(
            session.feed_bytes(frame_packet("Z2,40004018,8").as_bytes()),
            frame_packet("OK").into_bytes()
        );
        assert_eq!(
            session.feed_bytes(frame_packet("Z2,40004020,8").as_bytes()),
            frame_packet("E1c").into_bytes()
        );

        // Debugger memory write (`X` binary with escaped bytes) while rewound truncates future timeline cleanly.
        let mut x_pkt = b"X40004000,8:".to_vec();
        x_pkt.extend_from_slice(&escape_rsp_binary(&0x2423_7d2a_1122_3344u64.to_le_bytes()));
        assert_eq!(
            session.feed_bytes(&frame_packet_bytes(&x_pkt)),
            frame_packet("OK").into_bytes()
        );
        assert_eq!(read_u64(session.engine().target().arena(), page1_ipa), 0x2423_7d2a_1122_3344);
        assert_eq!(session.engine().max_observed_tick(), session.engine().current_tick());
    }

    #[test]
    fn large_cow_dirty_footprint_rewind_stays_under_25ms_budget() {
        // 128 dirty 16 KiB pages = 2 MiB active CoW delta across 8 checkpoints.
        const PAGES: usize = 256; // 4 MiB arena
        let mut arena = cow_fork::GuestMemoryArena::new(PAGES * PAGE_SIZE).expect("arena");
        let regs0 = Arm64Regs::new_el1h(IPA_COW_RAM_BASE, IPA_COW_RAM_BASE + 2 * PAGE_SIZE as u64);
        let mut tl = CheckpointTimeline::new(&mut arena, regs0).expect("tl");

        let page_buf = [0xA5u8; PAGE_SIZE];
        for cp in 0..8usize {
            for p in 0..16usize {
                arena
                    .cow_ram_mut()
                    .write_page(cp * 16 + p, &page_buf)
                    .expect("dirty page");
            }
            let mut r = regs0;
            r.pc = IPA_COW_RAM_BASE + ((cp + 1) as u64) * 4;
            tl.capture(
                &mut arena,
                ((cp + 1) as u64) * 100,
                r,
                CheckpointReason::PeriodicInterval,
            )
            .expect("capture");
        }

        // Rewind all 128 dirty 16 KiB pages (2 MiB) back to root CheckpointId(0).
        let (_, stats, _) = tl
            .rewind_to_id(&mut arena, CheckpointId(0))
            .expect("rewind 2 MiB");
        assert_eq!(stats.dirty_pages_restored, 128);
        assert!(
            stats.elapsed_ns < DEFAULT_REWIND_BUDGET_NS,
            "2 MiB (128 x 16 KiB) CoW rewind exceeded 25ms budget: {:.2}ms",
            stats.elapsed_ns as f64 / 1_000_000.0
        );
    }

    #[test]
    fn live_kvm_m2_dynamic_sw_bp_hw_bp_read_watch_and_gdb_stream_server() {
        let program = multi_phase_ttd_program();
        let target = match KvmEl1Target::from_program(16, &program) {
            Ok(t) => t,
            Err(KvmTargetInitError::KvmUnavailable(err)) => {
                eprintln!("[worldfork-ttd] skipping live /dev/kvm stream test ({err})");
                return;
            }
            Err(err) => panic!("KvmEl1Target failed: {err}"),
        };

        let engine = TtdEngine::new(
            target,
            TtdConfig {
                checkpoint_interval_steps: 0,
                ..TtdConfig::default()
            },
        )
        .expect("engine");
        let mut session = GdbRspSession::new(engine);

        // Drive the live Apple M2 /dev/kvm engine via `GdbRspSession::serve_stream`:
        // 1. QStartNoAckMode
        // 2. Insert dynamic SW breakpoint `Z0` at 0x4000_0040 (`ldr x7, [x10]`)
        // 3. `vCont;c` -> must stop at `0x4000_0040` (`T05swbreak:;thread:01;`)
        // 4. `m40000040,4` -> MUST return original `ldr x7, [x10]` opcode, NOT patched `BRK #0`!
        // 5. Remove `z0`, `vCont;c` to final `brk #0` at `0x64`
        // 6. Insert Read watchpoint `Z3,40004000,8` and run `bc` -> must land on `ldr` at `0x40`!
        // 7. `D` detach cleanly!
        let mut wire_in = Vec::new();
        for pkt in [
            "QStartNoAckMode",
            "Z0,40000040,4",
            "vCont;c",
            "m40000040,4",
            "z0,40000040,4",
            "vCont;c",
            "Z3,40004000,8",
            "bc",
            "p20",
            "D",
        ] {
            wire_in.extend_from_slice(frame_packet(pkt).as_bytes());
        }

        let mut reader = std::io::Cursor::new(wire_in);
        let mut wire_out = Vec::new();
        session
            .serve_stream(&mut reader, &mut wire_out)
            .expect("serve_stream on live /dev/kvm");
        assert!(session.is_finished());

        let out_str = String::from_utf8(wire_out).expect("utf8 wire out");
        let orig_ldr_hex = encode_hex(&insn_ldr_uoff64(7, 10, 0).to_le_bytes());
        let expected_pc40_hex = encode_hex(&(IPA_COW_RAM_BASE + 0x40).to_le_bytes());
        assert!(
            out_str.contains(&frame_packet(&orig_ldr_hex)),
            "m read must unmask original LDR instruction, not BRK #0: {out_str}"
        );
        assert!(
            out_str.contains(&frame_packet("T05rwatch:40004000;thread:01;")),
            "live KVM Z3 reverse-continue must emit T05rwatch:40004000: {out_str}"
        );
        assert!(
            out_str.contains(&frame_packet(&expected_pc40_hex)),
            "live KVM Z3 reverse-continue must stop at PC=0x40000040: {out_str}"
        );
        // Code Page 0 must NEVER have been dirtied by transient Z0 BRK patching!
        assert!(
            !session.engine().target().arena().cow_ram().dirty_bitmap().is_set(0),
            "Page 0 code page must stay clean after Z0 patch/restore"
        );
    }

    #[test]
    fn reverse_continue_without_traps_and_full_step_by_step_reverse_walk() {
        let program = multi_phase_ttd_program();
        let target = SimEl1Target::from_program(16, &program).expect("sim target");
        let mut engine = TtdEngine::new(
            target,
            TtdConfig {
                checkpoint_interval_steps: 0,
                ..TtdConfig::default()
            },
        )
        .expect("engine");

        // Record exact forward PC history at every single instruction tick until `brk #0`.
        let mut forward_pcs = vec![engine.target_mut().read_regs().expect("r0").pc];
        loop {
            let stop = engine.step_forward().expect("step");
            if stop == StopReply::SwBreak {
                break;
            }
            forward_pcs.push(engine.target_mut().read_regs().expect("r").pc);
        }
        let end_tick = engine.current_tick();
        assert!(end_tick >= 15);
        assert_eq!(forward_pcs.len() as u64, end_tick + 1);

        // Walk backward one instruction at a time via `bs` across ALL checkpoint boundaries
        // and verify exact PC identity at every single tick from end_tick down to 0!
        for expected_tick in (0..end_tick).rev() {
            assert_eq!(engine.reverse_step().expect("bs"), StopReply::Trap);
            assert_eq!(engine.current_tick(), expected_tick);
            assert_eq!(
                engine.target_mut().read_regs().expect("regs").pc,
                forward_pcs[expected_tick as usize]
            );
        }
        assert_eq!(engine.reverse_step().expect("bs at 0"), StopReply::ReplayLogBegin);

        // Run forward again to BRK #0, then reverse_continue with ZERO breakpoints/watchpoints:
        // must jump straight back to tick 0 (`ReplayLogBegin`) with 0 replayed steps.
        assert_eq!(engine.continue_forward().expect("fwd"), StopReply::SwBreak);
        assert_eq!(engine.current_tick(), end_tick);
        assert_eq!(engine.reverse_continue().expect("bc no traps"), StopReply::ReplayLogBegin);
        assert_eq!(engine.current_tick(), 0);
        let m = engine.last_rewind_metrics().expect("metrics");
        assert_eq!(m.replayed_steps, 0);
        assert!(m.within_25ms_budget);
    }
}
