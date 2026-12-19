# AMX-WorldFork: Sub-100 µs Zero-`userfaultfd` 4-Way KVM CoW Speculative Execution, Deterministic ARM64 Hardware-Watchpoint Rewind, and $10^7$-Cycle Apple AMX Isolation on Stock Linux

> **System Version:** `amx-worldfork v0.2.0` (Rust Edition 2024 · 7 Workspace Crates · `33,340` Rust LOC + `417` C ABI-Parity LOC · **0 External Crate Dependencies**)  
> **Target Silicon & Kernel:** Apple MacBook Air M2 (`J415` / `T8112`, 4× Blizzard E-cores + 4× Avalanche P-cores, `7.32 GiB` unified RAM) running unmodified `linux-aurora 7.3.0-11-1-ARCH` (`CONFIG_ARM64_16K_PAGES=y`, `CONFIG_KVM=y`, `# CONFIG_USERFAULTFD is not set`)  
> **Empirical Grounding:** Campaign A ([`docs/BENCHMARK_V02.md`](BENCHMARK_V02.md), commit `efae7a0`), Campaign B ([`docs/M2_LIVE_BENCHMARKS.md`](M2_LIVE_BENCHMARKS.md), commit `4f8f9b5`), and post-audit soundness hardening (commit `be7218a`)  
> **Artifact Evaluation Harness:** [`scripts/eval_artifact.sh`](../scripts/eval_artifact.sh)

---

## Abstract

Speculative multi-world execution and deterministic reverse debugging are foundational primitives for autonomous coding agents, hardware-isolated sandboxes, and root-cause fault localization. Yet mainstream micro-VM hypervisors assume x86-64 `userfaultfd` lazy paging, generous server DRAM, and homogeneous ISA state export via `KVM_GET_ONE_REG`. On edge Apple Silicon hardware running stock Linux (`Apple M2 J415/T8112`, `7.32 GiB` unified CPU/GPU RAM, `linux-aurora 7.3.0-11-1-ARCH`), four hardware and kernel invariants break conventional designs: (1) `# CONFIG_USERFAULTFD is not set`, (2) mandatory 36-bit IPA (`KVM_CREATE_VM(36)`) with native `16 KiB` Stage-2 pages, (3) an architectural `5 KiB` Apple Matrix Coprocessor (`AMX`: `8×X + 8×Y + 64×Z` 512-bit registers) enabled for EL1 guests via `KVM_REG_ARM_VENDOR_HYP_BMAP_2` bit `29` without `KVM_GET_ONE_REG` export, and (4) strict unified memory contention with the Apple AGX GPU.

We present **AMX-WorldFork**, a zero-dependency Rust systems stack (`33,340` Rust LOC + `417` C ABI-parity LOC; `731 KiB` stripped ARM64 PIE binary measured at `4f8f9b5`) delivering hardware-isolated 4-way speculative KVM execution, deterministic ARM64 GDB time-travel debugging (TTD), Touch-ID-backed cryptographic snapshot attestation, and verifiable AMX isolation on an unmodified `linux-aurora 7.3` kernel. AMX-WorldFork replaces `userfaultfd` with `KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2 (= 3)`, an L1D-resident `1 KiB` (`128 × u64`, 64-byte aligned) dirty bitmap covering `128 MiB` of `16 KiB` CoW pages, an `Arc`-shared `KVM_MEM_READONLY` weight/code slab (`0 B` duplication across VMs), and a minimal Lowest-Common-Ancestor (LCA) incremental `SnapshotTree` pairing `explicit_bzero` with `MADV_DONTNEED` for zero-residue reclamation. For time-travel debugging, AMX-WorldFork combines cooperative `HVC #0` checkpoints (`SMCCC` filter `0xC300_0001`) with live ARMv8-A `DBGBCR`/`DBGWCR` hardware watchpoints (`ID_AA64DFR0_EL1`: `6 BRPs`, `4 WRPs`), using $O(1)$ 128-word bitwise dirty-bitmap intersection to prune untouched checkpoint intervals during reverse-continue (`bc`). To prevent unexported `5 KiB` AMX register drift across snapshots, guests enforce a hardware-verified quiescent barrier (`AMX_CLR` + `SYS_IMP_APL_AMX_STATE_T & 1 == 0`) prior to every checkpoint, backed by a 4-phase bare-metal EL1 canary-leak torture harness engineered for up to $10^7$ live 512-bit AMX register checks across $125{,}000$ cross-VM switches.

On bare-metal Apple M2 silicon, AMX-WorldFork achieves:
- **`1.75–1.79 µs`** p50 single-VM EL1 CoW rewind (`32 KiB`, `55.9×–57.1×` faster than the `< 100 µs` budget);
- **`58.63–72.67 µs`** p50 (Avalanche P-cores) and **`98.25–168.33 µs`** p50 (Blizzard E-cores) 4-way parallel KVM CoW rewind across `4 × 128 MiB` VMs (`4.0 MiB` dirty, up to **`66.63 GiB/s`** zero-baseline / **`53.76 GiB/s`** genuine populated `memcpy`, `23.8×–68.2×` under the `< 4 ms` budget) with **`0 B`** `KVM_MEM_READONLY` duplication and **`0 B`** Apple AGX GPU VRAM impact;
- **`54.83–94.92 µs`** p50 live `/dev/kvm` hardware write-watchpoint `bc` (`263×–456×` under the `≤ 25 ms` budget) and **`10.33–18.25 µs`** p50 reverse-step (`bs`);
- **`421.4 MiB/s`** pure-Rust `16 KiB` keyed BLAKE3 Merkle MAC sealing with **`0.04 µs`** $O(\log N)$ inclusion proof generation and pure-Rust NIST P-256 ECDSA DER verification over `sep-trustd` (`DOMAIN_F11_VMSNAP = 2`) attestations.

Finally, we document a forensic read-only soundness audit that surfaced 6 P0 and 4 P1 crate-boundary defects prior to v0.2 hardening, detail the verified remediation of all 10 findings in commit `be7218a`, and provide a one-command Artifact Evaluation harness ([`scripts/eval_artifact.sh`](../scripts/eval_artifact.sh)) for independent verification.

### Core Contributions Mapped to Repository Artifacts

| ID | Contribution | Primary Crate & Symbols | Verified Bare-Metal Evidence |
|---|---|---|---|
| **C1** | Zero-`userfaultfd` `16 KiB` Stage-2 CoW engine & `1 KiB` L1D bitmap | [`cow-fork`](../crates/cow-fork/src/lib.rs): `DirtyBitmap`, `GuestMemoryArena`, `ReadOnlyWeightSlab`, `SnapshotTree` | `115 ns` bitmap scan; `3.21 µs` (`38.05 GiB/s`) single CoW rewind; `229/229` C ABI parity checks (`0` diffs) |
| **C2** | Pre-warmed 4-way KVM CoW speculative hive with HW RO fault recovery | [`el1-guest`](../crates/el1-guest/src/pool.rs): `CowForkPool`, `KvmCell`, `HIVE_EL1_PAYLOAD`, `VcpuSnapshot` | `58.63–72.67 µs` (P) / `98.25–168.33 µs` (E) 4-way `4 MiB` rewind (`53.76 GiB/s` `memcpy`); `34.33 µs` RO-fault recovery |
| **C3** | Deterministic ARM64 EL1 GDB TTD with $O(1)$ bitmap-pruned HW watchpoints | [`worldfork-ttd`](../crates/worldfork-ttd/src/lib.rs): `TtdEngine`, `CheckpointTimeline`, `KvmEl1Target`, `DebugRegPlan`, `RspFramer` | `54.83–94.92 µs` live KVM `Z2` `bc` (`9/17` intervals pruned); `10.33–18.25 µs` `bs`; `272.04 µs` `8 MiB` `memcpy` rewind |
| **C4** | Quiescent AMX snapshot barrier & $10^7$-cycle bare-metal EL1 canary torture | [`kvm-m2`](../crates/kvm-m2/src/lib.rs), [`amx_torture.rs`](../crates/worldforkd/src/amx_torture.rs): `is_amx_quiescent`, `build_amx_canary_el1_payload`, `run_amx_canary_torture` | Stage-1 16K WB identity MMU discovery; 4-phase $10^7$ reg-check protocol (`125k` KVM switches, `610.35 MiB`, 1-bit self-test) |
| **C5** | Pure-Rust `16 KiB` BLAKE3 Merkle MAC, P-256 SEP bridge & `0 B` AGX proof | [`worldfork-sep`](../crates/worldfork-sep/src/lib.rs), [`gpu_audit.rs`](../crates/worldforkd/src/gpu_audit.rs): `SnapshotMerkleMac`, `SepTrustdClient`, `verify_p256_ecdsa_der`, `ProcessGpuAudit` | `421.4 MiB/s` Merkle MAC; `0.04 µs` prove / `41.67 µs` verify; strictly `0` DRM fds/VMAs (`0 B` AGX VRAM at `576 MiB` mapped) |

---

## 1. Hardware Platform, Kernel Constraints & Zero-Dependency TCB

### 1.1 Live Apple Silicon M2 + Stock `linux-aurora 7.3` Invariants

Every architectural decision in AMX-WorldFork is anchored directly to verified bare-metal constraints probed via [`crates/kvm-probe/src/main.rs`](../crates/kvm-probe/src/main.rs) and `worldfork probe --json` on an unmodified Arch/Omarchy Linux host:

| Invariant | Verified Live M2 Value | Architectural Consequence | Source Anchor |
|---|---|---|---|
| **SoC & Heterogeneity** | Apple M2 (`J415`/`T8112`): 4× Blizzard E-cores (`0..3` @ `2.42 GHz`) + 4× Avalanche P-cores (`4..7` @ `3.50 GHz`) | 4-way hive maps 1:1 to either cluster (`PoolAffinity::BlizzardECores` default for deterministic background jitter; `AvalanchePCores` for burst) | [`el1-guest/src/pool.rs`](../crates/el1-guest/src/pool.rs) |
| **Unified Memory** | `7.32 GiB` shared CPU + Apple AGX GPU RAM (`gpu_mem_limit_pct = 50%`) | CoW arenas stay CPU-anonymous (`0` DRM/dmabuf fds), lazily faulted, and aggressively reclaimed via `MADV_DONTNEED` | [`worldforkd/src/gpu_audit.rs`](../crates/worldforkd/src/gpu_audit.rs) |
| **Host/Stage-2 Page Size** | `CONFIG_ARM64_16K_PAGES=y` (`PAGE_SIZE = 16,384 B`, `PAGE_SHIFT = 14`) | `4×` denser dirty bitmaps than `4 KiB` hosts: `128 MiB` (`8,192` pages) fits in exactly `1 KiB` (`16 × 64 B` cache lines) | [`cow-fork/src/lib.rs`](../crates/cow-fork/src/lib.rs) |
| **No `userfaultfd`** | `# CONFIG_USERFAULTFD is not set` in stock `linux-aurora 7.3.0-11-1-ARCH` | Prohibits Firecracker-style UFFD lazy CoW; mandates Stage-2 `KVM_MEM_LOG_DIRTY_PAGES` + `KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2 (= 3)` | [`kvm-m2/src/lib.rs`](../crates/kvm-m2/src/lib.rs) |
| **Mandatory 36-bit IPA** | `KVM_CAP_ARM_VM_IPA_SIZE = 36` (`64 GiB` max); `KVM_CREATE_VM(0)` fails with `EINVAL (22)` | Every VM creation enforces `kvm_vm_type_m2(36) == Some(36)` (`KVM_CREATE_VM(36)`) | [`kvm-m2/src/lib.rs`](../crates/kvm-m2/src/lib.rs) |
| **Aurora AMX ABI** | `VENDOR_HYP_BMAP_2` (`0x6030_0000_0016_0003`) = `0x0000_0000_e000_0000`; bit `29` = `AURORA_APPLE_AMX`; no `ONE_REG` export for `5 KiB` X/Y/Z | Guests get native hardware AMX via bit `29`, while snapshots cross a quiescent `AMX_CLR` (`SYS_IMP_APL_AMX_STATE_T & 1 == 0`) barrier | [`kvm-m2/src/lib.rs`](../crates/kvm-m2/src/lib.rs) |
| **ARMv8-A HW Debug** | `ID_AA64DFR0_EL1`: `DebugVer = 9`, `BRPs = 6`, `WRPs = 4` | Up to 6 hardware breakpoints (`Z1`) + 4 hardware watchpoints (`Z2/Z3/Z4`) via `KVM_SET_GUEST_DEBUG` (`KVM_GUESTDBG_USE_HW`) | [`worldfork-ttd/src/hw_debug.rs`](../crates/worldfork-ttd/src/hw_debug.rs) |
| **KVM ABI Parity** | `KVM_GET_API_VERSION = 12`, `KVM_GET_VCPU_MMAP_SIZE = 32,768 B`, `size_of::<KvmRun>() = 2,352 B` | Compile-time `_Static_assert` + live `/lib/modules/$(uname -r)/build` C header parity test (`229 checks passed, 0 diffs`) | [`kvm-m2/tests/kvm_layout.c`](../crates/kvm-m2/tests/kvm_layout.c) |
| **SEP Hardware Custody** | `/run/sep-trustd/sock` (`AF_UNIX` `SOCK_SEQPACKET`, `"SEP1"` v1, ABI `4`, `lockout_locked = 0`) | Never opens `/dev/sep-*` directly; delegates Touch-ID `SEP_KEY_UNSEAL` & `SEP_KEY_SIGN` (`DOMAIN_F11_VMSNAP = 2`) to `sep-trustd` | [`worldfork-sep/src/trustd.rs`](../crates/worldfork-sep/src/trustd.rs) |

### 1.2 Zero-Dependency Workspace Decomposition (`33,757` Total LOC)

The entire workspace ([`Cargo.toml`](../Cargo.toml), [`Cargo.lock`](../Cargo.lock)) has **zero external third-party crate dependencies**, minimizing supply-chain TCB. All cryptographic primitives (BLAKE3 v1.0, RFC 6234 SHA-256, NIST P-256 ECDSA DER verification), KVM UAPI structs, GDB RSP framing, and Linux OS primitives are self-contained and audited in-tree.

| Crate | Path | LOC (`be7218a`) | Safety / `no_std` Posture | Core Role & Key Symbols |
|---|---|---:|---|---|
| `kvm-m2` | [`crates/kvm-m2`](../crates/kvm-m2/src/lib.rs) | `1,516` (+`417` C) | `#![no_std]`, `#![forbid(unsafe_code)]` | Exact ARM64 Linux 7.3 KVM ioctls, `#[repr(C)]` UAPI structs (`KvmRun`, `KvmGuestDebug`), Aurora AMX opcodes & sysregs (`amx_ldx`..`amx_stz`, `AMX_SET_INSN`, `AMX_CLR_INSN`) |
| `cow-fork` | [`crates/cow-fork`](../crates/cow-fork/src/lib.rs) | `3,297` | POSIX `mmap`/`madvise`/`explicit_bzero` FFI | `1 KiB` `DirtyBitmap`, `16 KiB` `AlignedMmap`, `ReadOnlyWeightSlab`, `CowRamSlot`, `GuestMemoryArena`, bounded LCA `SnapshotTree` (`set_limits`, `compact_reachable`), `WarmShellPool` |
| `kvm-probe` | [`crates/kvm-probe`](../crates/kvm-probe/src/main.rs) | `338` | `ioctl` FFI | Live `/dev/kvm` capability probe (`IPA=36`, `EINVAL` on `VM(0)`, `MANUAL_DIRTY_LOG_PROTECT2=3`, `READONLY_MEM`, Aurora AMX bit `29`) |
| `el1-guest` | [`crates/el1-guest`](../crates/el1-guest/src/lib.rs) | `5,056` | `ioctl`/`mmap`/`sched_setaffinity` FFI | `100 B` `EL1_MICRO_GUEST_PAYLOAD`, `El1MicroVm`, `120 B` `HIVE_EL1_PAYLOAD`, `16 B` `HIVE_RO_VIOLATION_PAYLOAD`, `KvmCell`, caller-serialized 4-way `CowForkPool` |
| `worldfork-ttd` | [`crates/worldfork-ttd`](../crates/worldfork-ttd/src/lib.rs) | `7,847` | `ioctl`/`mmap`/`dc cvau`/`ic ivau` FFI in `kvm_target.rs` | `Arm64Regs`, `DBGBCR`/`DBGWCR` `hw_debug`, `CheckpointTimeline` (`TimelineBranch`), `TtdEngine`, bounded `RspFramer`, `GdbRspSession`, `KvmEl1Target`, `SimEl1Target` |
| `worldfork-sep` | [`crates/worldfork-sep`](../crates/worldfork-sep/src/lib.rs) | `5,142` | `#![forbid(unsafe_code)]` in `sha256.rs`; pure-safe `p256.rs`; `write_volatile` + socket FFI | Pure-Rust BLAKE3 v1.0, RFC 6234 SHA-256, NIST P-256 ECDSA DER verifier, `16 KiB` keyed Merkle MAC (`SnapshotMerkleMac`, `PageInclusionProof`), `WirePod`-sealed `SepTrustdClient`, `SnapshotAttestationBridge` |
| `worldforkd` | [`crates/worldforkd`](../crates/worldforkd/src/lib.rs) | `10,144` | `#![forbid(unsafe_code)]` in `ctl_server`, `gdb_server`, `gpu_audit`; isolated OS FFI in `sys.rs`, `amx_torture.rs`, `main.rs`, `worldfork.rs` | Unified daemon (`worldforkd`: `probe`, `serve`, `gdb`, `fork-demo`, `amx-torture`), user CLI (`worldfork`: `probe`, `bench`, `what-if`, `ttd-demo`), `ProcessGpuAudit`, $10^7$ AMX torture |

*(Measurement provenance note: Campaign A benchmarks were recorded at commit `efae7a0` and Campaign B benchmarks at commit `4f8f9b5` [`26,999` workspace LOC, `731 KiB` stripped ARM64 PIE]. Commit `be7218a` subsequently added `+6,758` net LOC implementing all 10 forensic audit remediations — including pure-Rust NIST P-256 ECDSA + SHA-256 verification, `SnapshotTree` compaction, `sys.rs` CSPRNG/socket hardening, and extensive regression tests — without modifying the Stage-2 CoW rewind or hardware watchpoint hot paths.)*

---

## 2. System Architecture & 36-Bit Guest IPA Geometry

![AMX-WorldFork v0.2 Architecture](worldfork_arch.svg)

```mermaid
flowchart TB
    subgraph Userspace["Host Userspace (Zero-Dep Rust 2024, 0 DRM/AGX FDs)"]
        CLI["worldfork / worldforkd CLI & Control Plane"]
        Pool["CowForkPool (4x Persistent Worker Threads: qcell-0..3)"]
        Tree["SnapshotTree (Arc<RwLock> + PROT_READ Golden Base + Delta Nodes)"]
        RO["Arc<ReadOnlyWeightSlab> (PROT_READ, 16 KiB aligned, 0 B Duplication)"]
        TTD["TtdEngine + GdbRspSession (Z0..Z4, bs/bc, CheckpointTimeline)"]
        SEP["worldfork-sep (16 KiB BLAKE3 Merkle MAC + P-256 + SepTrustdClient)"]
    end

    subgraph Kernel["Stock linux-aurora 7.3 Kernel (ARM64 16 KiB Pages, No userfaultfd)"]
        KVM["/dev/kvm (KVM_CREATE_VM(36), MANUAL_DIRTY_LOG_PROTECT2=3, SMCCC_FILTER)"]
        AMX["Aurora KVM AMX Switcher (bit 29: apple_amx_vcpu_put / load)"]
        DBG["KVM_SET_GUEST_DEBUG (DBGBCR[0..5] / DBGWCR[0..3] + PSTATE.SS)"]
        TRUSTD["sep-trustd.service (/run/sep-trustd/sock, Touch-ID SEP_KEY_UNSEAL/SIGN)"]
    end

    subgraph Guests["4 Isolated 36-Bit IPA EL1 Micro-VMs (Blizzard 0..3 or Avalanche 4..7)"]
        C0["KvmCell 0: Slot 0 CoW RAM (<=128 MiB) + 1 KiB DirtyBitmap"]
        C1["KvmCell 1: Slot 0 CoW RAM (<=128 MiB) + 1 KiB DirtyBitmap"]
        C2["KvmCell 2: Slot 0 CoW RAM (<=128 MiB) + 1 KiB DirtyBitmap"]
        C3["KvmCell 3: Slot 0 CoW RAM (<=128 MiB) + 1 KiB DirtyBitmap"]
    end

    CLI --> Pool
    CLI --> TTD
    Pool --> Tree
    Pool --> C0 & C1 & C2 & C3
    RO -. "Identical HVA (Slot 1 KVM_MEM_READONLY)" .-> C0 & C1 & C2 & C3
    C0 & C1 & C2 & C3 --> KVM
    KVM --> AMX
    TTD --> DBG --> KVM
    CLI --> SEP --> TRUSTD
```

### Canonical 36-Bit Guest Physical Address (IPA) Map

Defined in [`crates/cow-fork/src/lib.rs`](../crates/cow-fork/src/lib.rs) and [`crates/el1-guest/src/pool.rs`](../crates/el1-guest/src/pool.rs):

| IPA Range | Size Cap | KVM Slot & Flags | Backing & Purpose |
|---|---|---|---|
| `0x0000_0000..0x00FF_FFFF` | `16 MiB` | Unmapped MMIO | `IPA_MMIO_BASE`: vGICv3 / virtio-mmio window; `EL1_EXIT_MMIO_IPA = 0x00F0_0000` (`ISV=1` doorbell fallback) |
| `0x4000_0000..0x47FF_FFFF` | `<= 128 MiB` | Slot `0` (`KVM_MEM_LOG_DIRTY_PAGES`) | `IPA_COW_RAM_BASE`: Private per-VM `16 KiB` anonymous CoW RAM (`<= 8,192` pages, 1:1 with `1 KiB` `DirtyBitmap`) |
| `0x8000_0000..0xBFFF_FFFF` | `<= 1 GiB` | Slot `1` (`KVM_MEM_READONLY`) | `IPA_RO_WEIGHTS_BASE`: `Arc<ReadOnlyWeightSlab>`: Page 0 (`0x8000_0000`) = `HIVE_EL1_PAYLOAD` (`+0x000`, `120 B`) & `HIVE_RO_VIOLATION_PAYLOAD` (`+0x100`, `16 B`); Page 1+ (`0x8000_4000`) = shared read-only weights |

---

## 3. 4-Way Zero-`userfaultfd` KVM CoW Speculative Execution

### 3.1 `1 KiB` L1D-Resident Dirty Bitmap & Stage-2 Dirty-Log CoW

Because stock `linux-aurora 7.3` compiles with `# CONFIG_USERFAULTFD is not set`, user-space fault-driven CoW is unavailable. AMX-WorldFork instead builds on ARM64 Stage-2 hardware write-protection natively managed by KVM:

1. **Manual Write-Protect Decoupling:** Each `KvmCell` enables `KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2` with flags `KVM_DIRTY_LOG_MANUAL_PROTECT_ENABLE | KVM_DIRTY_LOG_INITIALLY_SET (= 3)` ([`crates/kvm-m2/src/lib.rs`](../crates/kvm-m2/src/lib.rs), [`crates/el1-guest/src/pool.rs`](../crates/el1-guest/src/pool.rs)). Legacy `KVM_GET_DIRTY_LOG` unconditionally re-write-protects the entire memslot on every query, forcing Stage-2 TLB invalidations across clean pages. `PROTECT2` decouples dirty-log harvesting (`KVM_GET_DIRTY_LOG`) from targeted Stage-2 re-arming (`KVM_CLEAR_DIRTY_LOG`), touching only pages actually dirtied by the guest.
2. **Exact L1D Bitmap Geometry (`DirtyBitmap`):** [`crates/cow-fork/src/bitmap.rs`](../crates/cow-fork/src/bitmap.rs) defines `#[repr(C, align(64))] struct DirtyBitmap { words: [u64; 128] }` (`1,024 B`, 16 cache lines). On a `16 KiB`-page ARM64 host, `128 × 64 = 8,192` bits cover exactly `128 MiB` of Slot 0 RAM. The struct pointer passes straight into `struct kvm_dirty_log::dirty_bitmap` and `struct kvm_clear_dirty_log::dirty_bitmap` with zero translation or allocation.
3. **Branchless Bit Scanning & Run Coalescing:** `DirtyPageIter::next` extracts dirty indices in ascending order using `word.trailing_zeros()` (`RBIT`+`CLZ` on AArch64) and clears the least-significant set bit via `w &= w.wrapping_sub(1)`, achieving **`115.23 ns`** p50 mark+scan+clear across `128 MiB` (`114.58 ns` on Avalanche P-cores). `DirtyRunIter` coalesces contiguous dirty pages into `[start_page, start_page + page_count)` spans so zero-baseline scrubs issue a single batched `explicit_bzero` + `madvise(MADV_DONTNEED)` syscall per contiguous run.

### 3.2 Minimal-LCA Incremental `SnapshotTree` & Zero-Residue Scrubbing

[`crates/cow-fork/src/snapshot.rs`](../crates/cow-fork/src/snapshot.rs) organizes multi-generation worlds as a tree of incremental `SnapshotNode` deltas rooted at a demand-zero, `PROT_READ`-sealed `AlignedMmap` golden base (`SnapshotId(0)`). Untouched golden pages remain unallocated at `0 B` RSS (`base_populated: DirtyBitmap`). Each child node packs only pages dirtied since its parent into `(dirty_since_parent: DirtyBitmap, cumulative_dirty: DirtyBitmap, page_indices: Vec<u16>, page_bytes: Vec<u8>)`, with configurable memory/node limits (`set_limits`) and reachability compaction (`compact_reachable`) to bound long-running delta RAM on `7.32 GiB` hosts.

To rewind a live `GuestMemoryArena` from `(current, D_live)` to any target snapshot `target`:
1. Compute `anc = LCA(current, target)` in $O(\text{depth})$ time.
2. Form the **exact minimal restoration bitmap** via 128-word bitwise OR:
   $$R = \left( D_{\text{live}} \;\cup\; \bigcup_{u \in (c \to \text{anc}]} \Delta(u) \;\cup\; \bigcup_{v \in (t \to \text{anc}]} \Delta(v) \right) \cap [0, P_{\text{slot}})$$
   On the common hot path (`current == target`), zero tree walks occur and $R = D_{\text{live}}$.
3. Iterate `page_idx in R.iter_dirty()` in ascending order via a 3-way dispatch:
   - **Delta Hit (`target.cumulative_dirty.is_set(p)`):** Flush pending zero-run; walk `target -> root` ancestor chain via binary search on `page_indices` (`page_slice`) and copy `16 KiB` via `page_mut_untracked`.
   - **Golden Base Hit (`base_populated.is_set(p)`):** Flush pending zero-run; copy `16 KiB` from `PROT_READ` `base_pages`.
   - **Zero-Baseline Scratch Page:** Coalesce consecutive pages into `zero_run = Some((start, count))`, then invoke `AlignedMmap::scrub_and_release_pages` ([`crates/cow-fork/src/arena.rs`](../crates/cow-fork/src/arena.rs)), which executes `explicit_bzero` (preventing dead-store elimination so `0 B` plaintext survives in host frames or ZRAM swap) strictly before `madvise(MADV_DONTNEED)`.
4. **Zero-Copy Winner Promotion (`promote_cell`):** Commits a winning speculative branch's dirty pages + `VcpuSnapshot` as `S1` under `S0`. A subsequent `fork_4way(S1)` has `current == S1` and $D_{\text{live}} = \emptyset$ on the winning cell, restoring **`0` pages** on the winner and copying only the minimal delta into the remaining 3 cells (`137.75 µs` p50 for `3 MiB` delta in Campaign A).

### 3.3 Hardware `KVM_MEM_READONLY` Isolation & ARM64 `vcpu->mmio_needed` Drain Protocol

All 4 KVM cells bind the exact same `Arc<ReadOnlyWeightSlab>` (`mprotect(PROT_READ)` + `KVM_MEM_READONLY` Slot 1), verified at runtime by `CowForkPool::audit()` asserting identical userspace HVA across all 4 cells (`readonly_duplicated_bytes == 0 B`) and pairwise distinct private Slot 0 CoW HVAs.

When a rogue guest executes `STR X0, [X3]` targeting `IPA_RO_WEIGHTS_BASE` (`HIVE_RO_VIOLATION_PAYLOAD`), ARM64 Stage-2 translation aborts with `KVM_EXIT_MMIO` (`is_write = 1`), classified as `CellExit::ReadOnlyWriteFault`. Critically, ARM64 KVM leaves kernel-internal `vcpu->mmio_needed = 1` pending after every `KVM_EXIT_MMIO`. Naively calling `KVM_SET_ONE_REG(PC)` and re-entering `KVM_RUN` causes KVM's `kvm_handle_mmio_return()` to advance the newly restored `PC` by `+4`, silently skipping the first instruction after rewind.

`KvmCell::restore_vcpu` (and, as of `be7218a`, `KvmEl1Target::drain_pending_mmio_exit`) solves this cleanly on stock kernels without kernel patches: when `self.pending_mmio_complete` is set, it sets `kvm_run.immediate_exit = 1`, invokes a zero-guest-entry `KVM_RUN` (draining `kvm_handle_mmio_return()` and returning `-EINTR` before guest entry), clears `immediate_exit = 0`, and only then writes all 36 architectural registers via `KVM_SET_ONE_REG`. Live recovery completes in **`34.33 µs`** p50 ([`BENCHMARK_V02.md`](BENCHMARK_V02.md)).

### 3.4 Pre-Warmed 4-Lane Worker Pool & Fused Dispatch

`CowForkPool` pre-allocates 4 isolated KVM VMs (`13.56 ms` cold for `4×128 MiB + 64 MiB RO`, `421.2 µs` for `4×1 MiB`) and binds each `KvmCell` to a dedicated persistent worker thread (`qcell-0..3`) pinned via `sched_setaffinity(2)` to `BlizzardECores (0..3)` or `AvalanchePCores (4..7)`. Each `WorkerLane` enforces caller serialization via `caller_mu: Mutex<()>` (`LaneCallerGuard`) and unwind safety via `WorkerExitGuard` (`Drop` sets `shutdown = true` and wakes blocked coordinators with `PoolError::WorkerDisconnected`). Fused `fork_and_run_4way` collapses selective rewind + `BranchPatch` application + `KVM_RUN` + `KVM_GET_DIRTY_LOG` into a single coordinator-to-worker round-trip, achieving **`179.50 µs`** p50 wall latency for `4 × 64p (4 MiB)` on Avalanche P-cores (`284.62 µs` on E-cores; `106.58 µs` at `1 MiB`/cell arena in Campaign B).

---

## 4. Deterministic ARM64 Hardware-Watchpoint Time-Travel Debugging (`worldfork-ttd`)

### 4.1 Cooperative Checkpointing & Dual-Target Equivalence

[`crates/worldfork-ttd`](../crates/worldfork-ttd/src/lib.rs) abstracts execution behind `trait TtdTarget`, implemented identically by:
- **`KvmEl1Target`** ([`crates/worldfork-ttd/src/kvm_target.rs`](../crates/worldfork-ttd/src/kvm_target.rs)): Live bare-metal ARM64 `/dev/kvm` EL1 execution with `KVM_SET_GUEST_DEBUG` and hardware `DBGBCR`/`DBGWCR` comparators.
- **`SimEl1Target`** ([`crates/worldfork-ttd/src/sim_target.rs`](../crates/worldfork-ttd/src/sim_target.rs)): Deterministic in-process AArch64 machine-code interpreter executing the exact same EL1 opcodes (`ADR`, `ADD`, `SUB`, `MOVZ/K`, `LDR/STR`, `B/CBZ/CBNZ/TBZ`, `MRS AMX_STATE_T`, `AMX_SET/CLR`, `HVC`, `BRK`) for tick-for-tick differential verification.

Every cooperative guest `HVC #0` (`TTD_COOP_HVC_FUNC_ID = 0xC300_0001` via `KVM_ARM_VM_SMCCC_FILTER`) or periodic instruction boundary triggers `CheckpointTimeline::capture` ([`crates/worldfork-ttd/src/checkpoint.rs`](../crates/worldfork-ttd/src/checkpoint.rs)), which:
1. Enforces `regs.is_amx_quiescent()` (rejecting active AMX with `CheckpointError::AmxNotQuiescent`);
2. Syncs `target.sync_dirty_log()` and snapshots `dirty_since_prev: DirtyBitmap` (`1 KiB`) covering `(prev.tick, tick]`;
3. Appends an incremental CoW delta node to `SnapshotTree` alongside the 38-field `Arm64Regs` snapshot (`X0..30`, `SP_EL0`, `SP_EL1`, `PC`, `PSTATE`, `ELR_EL1`, `SPSR_EL1`, `AMX_STATE_T`, `CNTVCT_EL0`).

Whenever the debugger mutates live guest state (`G`/`P`/`M`/`X`/`c addr`), `TtdEngine` syncs dirty logs, truncates obsolete future checkpoints (`tick >= current_tick`), and captures a `CheckpointReason::TimelineBranch` checkpoint so subsequent reverse steps preserve debugger edits.

### 4.2 ARMv8-A Hardware Breakpoint/Watchpoint Encoding & Cache Hygiene

[`crates/worldfork-ttd/src/hw_debug.rs`](../crates/worldfork-ttd/src/hw_debug.rs) probes live hardware limits from `ID_AA64DFR0_EL1` (`KVM_REG_ARM64_ID_AA64DFR0_EL1 = 0x6030_0000_0013_c028`), observing `DebugVer = 9`, `BRPs = 6`, `WRPs = 4` on Apple M2 (`ENOSPC` / GDB `E1c` on a 5th concurrent watchpoint):

- **Exact 8-Byte `BAS` Path (`MASK = 0`):** When `[addr, addr + len)` fits within a single 8-byte-aligned doubleword, `encode_hw_watchpoint` programs exact byte-granularity Byte Address Select bits (`DBGWCR[12:5]`) with zero false positives.
- **Power-of-Two `MASK` Path (`3..=31`, up to `2 GiB`):** For multi-doubleword or straddling watchpoints, it computes the minimal `k = max(3, 64 - (addr ^ (addr + len - 1)).leading_zeros())`, sets `BAS = 0xff` and `DBGWCR[28:24] = k`, and transparently single-steps past widened-window false positives in `TtdEngine::continue_forward`.
- **ARM64 `PSTATE.SS` Transition Hygiene:** `KvmEl1Target::run_steps` unconditionally resets `KVM_SET_GUEST_DEBUG(0)` on exit so each invocation executes a clean `0 -> 1` `KVM_GUESTDBG_SINGLESTEP` transition, avoiding stale Active-pending single-step traps across rewinds or `HVC #0` exits.
- **Transient `Z0` Software Breakpoints with `dc cvau` + `ic ivau`:** `patch_sw_breakpoints` / `restore_sw_breakpoints` write `BRK #0` (`0xD420_0000`) via `page_mut_untracked` (strictly inside writable Slot 0 bounds, leaving Code Page 0 clean in `DirtyBitmap`) and issue explicit ARMv8-A per-address I/D-cache maintenance (`dc cvau` + `dsb ish` + `ic ivau` + `dsb ish` + `isb`) so guest instruction fetch observes patched opcodes deterministically on Apple M2's split caches.

### 4.3 $O(1)$ Dirty-Bitmap Interval Pruning for Reverse-Continue (`bc`)

Given current tick $T_{\text{cur}}$ and checkpoints $0 = t_0 < t_1 < \dots < t_k \le T_{\text{cur}}$, `TtdEngine::reverse_continue` ([`crates/worldfork-ttd/src/engine.rs`](../crates/worldfork-ttd/src/engine.rs)) locates the **latest** breakpoint or watchpoint hit strictly before $T_{\text{cur}}$ by scanning intervals $[t_i, \min(t_{i+1}, T_{\text{cur}}))$ backwards from $i = \text{top\_idx}$ down to $0$:

1. **Zero-Trap Fast Path:** If `plan.has_any_traps() == false`, rewinds directly to `cp[0]` (`tick = 0`, `0` replayed steps, `T05replaylog:begin;`).
2. **Soundness Condition for Pruning (`build_write_watchpoint_page_mask`):** Pruning activates **iff** all armed traps are write watchpoints (`WatchKind::Write` / `Z2`) strictly contained within Slot 0 CoW RAM (`sw_breakpoints.is_empty() && hw_breakpoints.is_empty()`). Read (`Z3`), access (`Z4`), execution (`Z0`/`Z1`), or out-of-slot watchpoints set `bypass_pruning = true` so no read-only interval is ever skipped.
3. **$O(1)$ L1D Bitwise Intersection:** For each interval $i$ with `dirty_since_prev` bitmap $B_i$, compute:
   $$\text{intersect}(B_i, M_{\text{wp}}) = \bigvee_{w=0}^{127} (B_i[w] \land M_{\text{wp}}[w])$$
   Whenever the OR-reduction is `0`, no guest store touched any `16 KiB` page intersecting the watchpoint during $(t_i, t_{i+1}]$, so interval $i$ is skipped with zero VM rewinds and zero replayed instructions.
4. **Two-Pass Exact Pre-Fault Positioning & Dirty-Log Sync:** On every rewind inside `rewind_to_checkpoint_index`, `TtdEngine` unconditionally calls `self.target.sync_dirty_log()` prior to `timeline.rewind_to_index` so Stage-2 writes made during a missed interval replay are always scrubbed. On the first non-pruned interval yielding `last_hit = Some((hit_tick, stop_reply))`, the engine rewinds to `cp[i]` and deterministically replays `hit_tick - t_i` untrapped instructions, landing strictly **before** the corrupting store (`0x1111cafe` visible before `0xdeadbad0` in `worldfork ttd-demo`).

---

## 5. $10^7$-Cycle Apple AMX State Integrity & Quiescent Snapshot Barrier

### 5.1 The Unexported `5 KiB` Apple AMX Coprocessor Gap

On Apple M2 (`T8112`), each core embeds an undocumented matrix coprocessor (`AMX`) containing **80 architectural 512-bit (`64 B`) registers**: `X0..X7` (`512 B`), `Y0..Y7` (`512 B`), and `Z0..Z63` (`4,096 B`) = **`5,120 B` (`5 KiB`)** ([`crates/kvm-m2/src/lib.rs`](../crates/kvm-m2/src/lib.rs)). Under stock `linux-aurora 7.3`, setting bit `29` (`KVM_REG_ARM_VENDOR_HYP_BIT_AURORA_APPLE_AMX`) in `KVM_REG_ARM_VENDOR_HYP_BMAP_2` (`0x6030_0000_0016_0003`) before the first `KVM_RUN` grants the EL1 guest direct hardware AMX execution while the kernel context-switches the `5 KiB` register file inside `apple_amx_vcpu_put` / `apple_amx_vcpu_load`. However, stock `linux-aurora 7.3` exposes **no `KVM_GET_ONE_REG` / `KVM_SET_ONE_REG` interface** for `X`/`Y`/`Z`.

### 5.2 Architectural Quiescent Barrier Invariant

To prevent unexported `5 KiB` AMX state from silently breaking snapshot determinism across CoW forks and TTD rewinds, AMX-WorldFork enforces a **Guest-Cooperative Quiescent Snapshot Barrier**:
1. Before issuing cooperative `HVC #0` (`0xC300_0001`), the EL1 guest executes `MRS X1, S3_4_C15_C1_3` (`SYS_IMP_APL_AMX_STATE_T = 0x001c_f160`).
2. If bit `0` (`AMX_STATE_T_APPLE_ACTIVE`) is `1`, the guest executes `AMX_CLR` (`0x0020_1221`) — architecturally zeroing and disabling AMX — and re-reads `SYS_IMP_APL_AMX_STATE_T`.
3. The guest passes `X1 = AMX_STATE_T` in the `HVC` ABI (and folds `X1 & 1` into bit `0` of the exit tag). Both `El1MicroVm` / `KvmCell` and `CheckpointTimeline::capture` reject non-quiescent snapshots (`is_amx_quiescent(amx_state_t) == false`).

### 5.3 Stage-1 16K WB MMU Discovery & 4-Phase $10^7$ Canary-Leak Torture Protocol

To empirically verify that `linux-aurora 7.3`'s `apple_amx_vcpu_put`/`load` neither leaks active AMX state across isolated KVM VMs nor corrupts registers across cluster migrations, [`crates/worldforkd/src/amx_torture.rs`](../crates/worldforkd/src/amx_torture.rs) implements a self-assembling bare-metal EL1 torture kernel (`build_amx_canary_el1_payload`) running across `2..=4` isolated 36-bit IPA VMs (`5 × 16 KiB = 80 KiB` per VM).

**Critical Hardware Engineering Finding (Stage-1 Normal WB MMU Prerequisite):** Bare-metal EL1 resets with `SCTLR_EL1.M = 0`, where ARMv8-A treats all data accesses as `Device-nGnRnE`. On Apple M2 silicon, `AMX` memory instructions (`LDX`/`LDY`/`LDZ`/`STX`/`STY`/`STZ`, opcodes `0x0020_1000 | (op<<5) | gpr`) require **Normal Write-Back Cacheable** memory attributes. Therefore, the EL1 preamble:
1. Installs an EL1 synchronous exception vector at `VBAR_EL1 = 0x4000_0800` (sync handler at `+0x200 = 0x4000_0A00` logging `ESR_EL1`, `ELR_EL1`, `FAR_EL1` to Page 3 mailbox `+80/+88/+96`);
2. Enables a minimal 1-page Stage-1 `16 KiB`-granule identity MMU (`MAIR_EL1 = 0xFF`, `TCR_EL1 = 0x0000_0001_0080_B51C` [`T0SZ=28`, `TG0=16K`, `IPS=36-bit`, `SH0=Inner Shareable`, `IRGN0/ORGN0=WB-WA`, `EPD1=1`], `TTBR0_EL1 = 0x4001_0000` [Page 4], L2 index `32` mapping `[0x4000_0000..0x4200_0000)` as a `32 MiB` Normal WB block), then sets `SCTLR_EL1 |= M | C | I (0x1005)`;
3. Enables FP/SIMD and EL1 AMX via `CPACR_EL1 = 0x0030_0000` (`FPEN = 0b11`) and `SYS_IMP_APL_AMX_CTL_EL1 = 1 << 63` (`AMX_CTL_APPLE_EN`) + `ISB`.

Each VM maintains a unique `splitmix64`-seeded `5,120 B` (`640 × u64`) AMX canary in Page 1 (`0x4000_4000`), a `5,120 B` dump buffer in Page 2 (`0x4000_8000`), 4 callee-saved GPR canaries (`X19..X22`), and a zero-`ONE_REG`-overhead mailbox in Page 3 (`0x4000_C000`). The protocol executes four mandatory verification phases:

| Phase | Target Isolation Property | Live Silicon Stress Pattern | Assertion & Pass Criterion |
|---|---|---|---|
| **Phase 1** | **Fresh-VM Zero-Leak Boundary** | Pinned to CPU `4` (Avalanche P-core). `VM 0` loads `5,120 B` canary and yields via `HVC #0` **while AMX remains ACTIVE** (`bit 0 == 1`). Fresh `VM 1..3` immediately run `CMD_SET_AND_VERIFY_ZERO` (`AMX_SET` + `STX/STY/STZ`) on the **exact same core**. | `mismatches == 0` AND host-verified `captured_amx_dump().all(\|b\| b == 0)` across all `5,120 B` for every sibling VM. |
| **Phase 2** | **1-Bit Fault-Injection Detector Proof** | Host flips 1 bit in `VM 0` Page 1 at byte `2049` (`mask = 0x04`, inside register `Z16`), runs `CMD_VERIFY_ONLY_ACTIVE`, flips back, and re-verifies. | Strictly `r_bad.mismatches == 1`, followed by `r_ok.mismatches == 0` — proves the EL1 verifier cannot silently mask single-bit leaks. |
| **Phase 3** | **Active-to-Active $10^7$ High-Frequency Switch & SMP Migration Torture** | Budget (`FULL_TORTURE_ITERATIONS = 10,000,000` 512-bit reg checks = `125,000` cross-VM switches = **`640,000,000 B` / `610.35 MiB`** verified + `500,000` GPR checks) split **45%** same-core P-core (CPU `4`), **35%** same-core E-core (CPU `0`), **20%** 8-core SMP migration (`CPUs 0..=7`, 16 migration epochs). Each switch dumps `5 KiB`, verifies all `640 u64` words + `X19..X22`, then `xorshift64`-rotates all `640` words and reloads fresh entropy before yielding active. | `cross_vm_leaks == 0`, `mismatches == 0`, `amx_state_t & 1 == 1` on every single switch; `VBAR_EL1` `trap_esr == 0`. |
| **Phase 4** | **Quiescent `AMX_CLR` + Sibling Contention Zero-Residue Proof** | Pinned to CPU `4`. For each `vm_idx`: execute `CMD_CLR_QUIESCENT` (`AMX_CLR`, verify `bit 0 == 0`), immediately run sibling `(vm_idx + 1) % N` with active AMX canary on the same core, then run `vm_idx` `CMD_SET_AND_VERIFY_ZERO`. | `is_amx_quiescent == true` after `AMX_CLR`, and strictly `5,120 B` of `0x00` on re-activation despite intervening active sibling. |

*(Audit transparency note: Default workspace `cargo test` exercises `DEFAULT_FAST_ITERATIONS = 240,000` [`3,000` live cross-VM switches] on bare-metal M2 silicon so full CI completes rapidly; standalone full-scale $10^7$-iteration runs are invoked via `worldforkd amx-torture --torture --vms 4` as documented in Section 10.)*

---

## 6. Cryptographic Snapshot Attestation (`worldfork-sep`) & `0 B` AGX GPU Proof

### 6.1 Domain-Separated `16 KiB` BLAKE3 Merkle MAC & Pure-Rust NIST P-256 Verification

[`crates/worldfork-sep`](../crates/worldfork-sep/src/lib.rs) seals only the active dirty `16 KiB` pages recorded in `DirtyBitmap` using three zero-dependency cryptographic modules (`blake3.rs`, `sha256.rs`, `p256.rs`):

- **Volatile-Zeroized Key Hierarchy (`MacKey`):** Derives a 256-bit root key via `blake3::derive_key("AMX-WorldFork F11 v0.2 Snapshot Merkle MAC Root Key", unsealed_secret)` and expands three domain-separated subkeys (`leaf_key`, `node_key`, `root_key`). `MacKey`, `Blake3Hasher`, `UnsealedSecret`, and `4 KiB` SEQPACKET frame buffers all implement volatile-zeroizing `Drop` guards to prevent residual key material on stack or heap.
- **Relocation-Proof Leaves (`mac_page_leaf`):**
  $$L_i = \text{BLAKE3}_{\text{keyed}}(k_{\text{leaf}},\; \text{"AMX-WF-F11-16K-LEAF-v1\textbackslash0"} \parallel \text{slot\_id} \parallel \text{page\_idx}_i \parallel \text{page\_ipa}_i \parallel 16384 \parallel \text{bytes}_i)$$
- **Second-Preimage-Safe Merkle Reduction (`reduce_merkle_levels`):** Distinct domain tags separate internal pairs (`AMX-WF-F11-16K-NODE-v1\0`), promoted odd nodes (`AMX-WF-F11-16K-ODD-v1\0`), and empty snapshots (`AMX-WF-F11-16K-EMPTY-v1\0`), binding `(level, pair_idx)` at every level. Retaining intermediate levels in `SnapshotMerkleTree` yields **`0.04 µs`** $O(\log N)$ `PageInclusionProof` generation at depth 8 (`256` pages).
- **Metadata, RO Weight Binding & Touch-ID P-256 Attestation:** `commit_mac` binds `(snapshot_id, parent_id, generation, slot_id, guest_phys_base, ram_pages, dirty_page_count, dirty_bitmap_hash, readonly_weights_hash, merkle_root, nonce_128b)`. `build_proof_tree` and `verify_arena` validate `readonly_weights_hash` against `compute_readonly_weights_hash(arena)` and check `total_dirty_bytes == dirty_page_count * 16384`. `SnapshotAttestationBridge` submits `attestation_digest` (`H`, `32 B`) to `/run/sep-trustd/sock` (`OP_SIGN_OUTCOME`, `DOMAIN_F11_VMSNAP = 2`) over a `Mutex<OwnedFd>`-serialized `SOCK_SEQPACKET` channel whose wire headers are sealed behind `unsafe trait WirePod`. On verification, `verify_attested_snapshot` checks `domain_sep == DOMAIN_F11_VMSNAP`, compares the pinned 65-byte uncompressed SEC1 public key in constant time (`ct_eq_pubkey`), computes the canonical 33-byte domain-separated digest `SHA-256([domain_sep] || H)`, and verifies the ASN.1 DER signature using [`crates/worldfork-sep/src/p256.rs`](../crates/worldfork-sep/src/p256.rs) (`verify_p256_ecdsa_der`) before running constant-time `verify_arena`.

### 6.2 Two-Tier `0 B` Apple AGX GPU VRAM Audit

[`crates/worldforkd/src/gpu_audit.rs`](../crates/worldforkd/src/gpu_audit.rs) (`#![forbid(unsafe_code)]`) proves unified memory non-interference across `before` / `peak` / `after` lifecycle phases:
1. **Per-Process Proof (`ProcessGpuAudit::is_zero_agx_gpu_impact`):** Inspects `/proc/self/fd` (verifying `0` `/dev/dri/*`, `dmabuf`, `sync_file`, `agx` descriptors while tracking live `/dev/kvm`, `kvm-vm`, `kvm-vcpu` fds), `/proc/self/fdinfo/*` (`0` `drm-*` lines), and `/proc/self/maps` (`0` DRM/AGX/Asahi VMAs).
2. **Host-Wide Kernel Telemetry (`HostAgxSysfsSnapshot::capture`):** Reads `/sys/class/drm/card0/device/gpu_memory` (`user_committed`, `user_resident`, `kernel_resident`, `refused`, `limit`) before and after 4-way KVM stress, verifying `kernel_resident_delta == 0 B` and `user_committed_delta <= 0 B`.

---

## 7. Empirical Evaluation on Live Apple Silicon M2 Hardware

All measurements below were captured on bare-metal Apple MacBook Air M2 (`J415`, `linux-aurora 7.3.0-11-1-ARCH`, `PAGE_SIZE = 16,384 B`, `# CONFIG_USERFAULTFD is not set`, `ane_t6021` unloaded) across two timestamped campaigns:
- **Campaign A ([`docs/BENCHMARK_V02.md`](BENCHMARK_V02.md)):** Commit `efae7a0` (`2026-12-15T20:39:48Z`, `rustc 1.97.0`), full-scale **`4 × 128 MiB` CoW VMs + `64 MiB` RO slab (`576 MiB` guest physical RAM)**.
- **Campaign B ([`docs/M2_LIVE_BENCHMARKS.md`](M2_LIVE_BENCHMARKS.md)):** Commit `4f8f9b5` (`2026-12-16T13:43:57Z`, `731 KiB` stripped `worldfork` CLI built with `rustc 1.100.1`), live CLI benchmarks (`probe`, `bench`, `what-if`, `ttd-demo`).

### 7.1 Table 1 — Executive Latency & Memory Scorecard

| Workload (Live Bare-Metal M2 `/dev/kvm`) | Campaign | Budget | p50 | p95 | max / p99 | Headroom |
|---|---:|---:|---:|---:|---:|---:|
| Single-VM EL1 CoW Rewind (`32 KiB`, HVC #0, N=200) | A / B | `< 100 µs` | **`1.75–1.79 µs`** | `1.92–2.96 µs` | `2.63–5.50 µs` | **55.9–57.1×** |
| Single-VM EL1 `KVM_RUN` (`HVC #0`, `AMX_quiescent=true`) | A / B | — | **`7.00–7.88 µs`** | `7.75–11.79 µs` | `10.75–18.67 µs` | Bare-metal |
| 4-Way KVM CoW Rewind — Zero-Base (`4×128 MiB`, `4 MiB`, E-cores) | A | `< 4.0 ms` | **`98.25 µs`** | `103.04 µs` | `104.62 µs` | **40.7×** |
| 4-Way KVM CoW Rewind — Zero-Base (`4×128 MiB`, `4 MiB`, P-cores) | A | `< 4.0 ms` | **`70.04 µs`** | `72.92 µs` | `75.33 µs` | **57.1×** |
| 4-Way KVM CoW Rewind — Populated `memcpy` (`4.0 MiB`, E-cores) | A | `< 4.0 ms` | **`168.33 µs`** | `180.83 µs` | `190.54 µs` | **23.8×** |
| 4-Way KVM CoW Rewind — Populated `memcpy` (`4.0 MiB`, P-cores) | A | `< 4.0 ms` | **`72.67 µs`** | `78.08 µs` | `80.79 µs` | **55.0×** |
| 4-Way KVM CoW Rewind — CLI Burst (`4×64p = 4.0 MiB`, P-cores) | B | `< 4.0 ms` | **`58.63 µs`** | `63.13 µs` | `64.88 µs` (p99) | **68.2×** |
| 4-Way Extreme Dirty Rewind (`4×128 MiB`, `64 MiB` total, E-cores) | A | `< 4.0 ms` | **`1,319.21 µs`** | `1,520.50 µs` | `2,464.05 µs` | **3.0×** |
| Live KVM TTD `Z2` HW Write-Watchpoint `bc` (4 CPs, pruned=1) | A / B | `≤ 25 ms` | **`54.83–56.00 µs`** | `59.75 µs` | `85.33 µs` | **446–456×** |
| Live KVM TTD Deep 16-Phase `Z2` `bc` (17 CPs, `1 MiB`, pruned=9) | A | `≤ 25 ms` | **`94.92 µs`** | `117.75 µs` | `124.00 µs` | **263.4×** |
| Live KVM TTD Reverse-Step `bs` (live silicon) | A / B | `≤ 25 ms` | **`10.33–18.25 µs`** | `18.33–18.71 µs` | `21.42–23.79 µs` | **1,370–2,420×** |
| TTD `CheckpointTimeline` `8.0 MiB` Populated `memcpy` Rewind | A | `≤ 25 ms` | **`272.04 µs`** | `298.88 µs` | `317.83 µs` | **91.9×** |
| Shared `KVM_MEM_READONLY` Weight Duplication (`64 MiB` × 4 VMs) | A / B | `0 B` | **`0 B`** | `0 B` | `0 B` | **Exact** |
| Apple AGX GPU VRAM Impact (per-process + host `card0` sysfs) | A / B | `0 B` | **`0 B`** (`0` fds) | `0 B` | `0 B` | **Exact** |

### 7.2 4-Way CoW Dirty-Page Scaling & Cluster Affinity Analysis (Campaign A)

```mermaid
xychart-beta
    title "4-Way KVM CoW Rewind p50 Latency (us) vs Total Dirty Volume (Blizzard E-Cores)"
    x-axis ["64 KiB (4p)", "256 KiB (16p)", "1 MiB (64p)", "4 MiB (256p)", "16 MiB (1024p)", "64 MiB (4096p)"]
    y-axis "Latency (microseconds)" 0 --> 1400
    bar [26.75, 28.04, 40.33, 98.25, 341.79, 1319.21]
    line [26.75, 28.04, 40.33, 98.25, 341.79, 1319.21]
```

| Dirty Pages/Cell (Total) | `rewind_4way` p50 (E) | `rewind_4way` p95 (E) | Eff. BW | `run_4way` p50 (E) | Fused `fork_and_run_4way` p50 | Notes |
|---:|---:|---:|---:|---:|---:|---|
| 1p (`64 KiB`) | `26.75 µs` | `27.79 µs` | `2.28 GiB/s` | `28.29 µs` | `46.71 µs` | Fixed floor: ~`26 µs` worker sync + 36 `ONE_REG` + `CLEAR_DIRTY_LOG` |
| 4p (`256 KiB`) | `28.04 µs` | `29.12 µs` | `8.71 GiB/s` | `35.92 µs` | `55.12 µs` | Only `+1.29 µs` over 1p/cell (`142.7×` under `4 ms`) |
| 16p (`1 MiB`) | `40.33 µs` | `44.54 µs` | `24.21 GiB/s` | `69.04 µs` | `97.75 µs` | Coalesced `MADV_DONTNEED` amortizes syscall overhead |
| **64p (`4 MiB`)** | **`98.25 µs`** | **`103.04 µs`** | **`39.76 GiB/s`** | **`194.50 µs`** | **`289.50 µs`** | P-cores drop rewind to **`70.04 µs`**, fused to **`179.50 µs`** (`1.59×`) |
| 256p (`16 MiB`) | `341.79 µs` | `352.75 µs` | `45.71 GiB/s` | `712.42 µs` | `1,042.75 µs` | Saturates Blizzard L2/fabric scrub bandwidth |
| 1,024p (`64 MiB`) | `1,319.21 µs` | `1,520.50 µs` | `47.38 GiB/s` | `2,770.84 µs` | `4,050.55 µs` | Rewind remains **`3.0×`** under `4 ms` at `64 MiB` dirty |

**Microarchitectural Findings:**
1. **Zero-Base vs. Genuine Populated `memcpy` Bandwidth:** Separating zero-page reclamation (`explicit_bzero` + `MADV_DONTNEED`) from genuine non-zero golden-base `memcpy` (`4,194,304 B` verified copied) reveals **`53.76 GiB/s`** 4-way `memcpy` restore bandwidth on Avalanche P-cores (`72.67 µs` p50, **`2.32×`** faster than Blizzard E-cores' `168.33 µs` / `23.21 GiB/s`), while zero-baseline CLI burst reaches **`66.63 GiB/s`** (`58.63 µs` p50).
2. **Cluster Pinning vs. Linux CFS (`64p/cell = 4 MiB`):** Pinning `qcell-0..3` to Blizzard E-cores (`0..=3`) maintains tight tail jitter (`< 12%` p95/min: `94.38 µs` min / `106.00 µs` p95) while leaving all 4 Avalanche P-cores free for interactive foreground work. Leaving workers `Unpinned` under Linux CFS degrades fused 4-way wall latency by **`+115.2 µs`** (`294.71 µs` vs `179.50 µs` P-core pinned) due to cross-cluster vCPU migration.
3. **Speculative Rogue Containment (`worldfork what-if --branches 4`, Campaign B):** All 4 isolated KVM branches diverge in **`135.751 µs`**. Rogue Branch D poisons Guard Pages `0..4` and attempts an 8-byte store to `0x80004000`, immediately triggering `HW Stage-2 RO-TRAP` (`val = 0xdeadbeefbad0c0de`). The shared RO slab BLAKE3-256 digest (`81bc8e7a84e8f256bbe67b34b401f28c3d1081ea77ce068098d2f9a4c008f270`) remains bit-identical; winning Branch B promotes to `S1` in **`48.041 µs`**; full 4-way rewind back to Genesis `S0` (including recovering hardware-trapped Branch D via `immediate_exit = 1`) completes in **`42.250 µs`** (`all_branches_match_genesis_blake3 = true`, `remaining_dirty_pages = 0`, `agx_vram_bytes = 0 B`).

### 7.3 Live KVM TTD, Cryptographic Attestation & Unified RAM Lifecycle

| Subsystem Benchmark | Metric | Measured Result | Significance |
|---|---|---|---|
| **TTD C1 (`4` CPs, live KVM)** | `Z2` `bc #1` / `bc #2` / `Z3` / `Z4` / 10-pkt RSP wire session | `56.00` / `79.29` / `70.50` / `81.71` / `222.29 µs` | Full wire GDB session completes in `< 0.23 ms` (`112.5×` under `25 ms`) |
| **TTD C2 (`17` CPs, `1 MiB`, live KVM)** | Forward 16× HVC / `Z2` `bc #1` (`pruned=9`) / `bs` | `1,129.50` (`70.59 µs`/CP) / **`94.92 µs`** / **`16.71 µs`** | $O(1)$ bitmap pruning eliminates 53% of intervals before replay |
| **TTD `worldfork ttd-demo` (Campaign B)** | `bc #1` (KVM vs `--sim`) / `bs #1` / `bs #2` / root rewind | **`54.834 µs`** vs `5.042 µs` / `13.126 µs` / `10.333 µs` / `7.000 µs` | Exact tick-for-tick equivalence (`0x1111cafe` pre-write verified) |
| **TTD `CheckpointTimeline` (`8.0 MiB` = 512p)** | Zero-base rewind / Populated `memcpy` rewind | **`86.12 µs`** (`90.71 GiB/s`) / **`272.04 µs`** (`28.72 GiB/s`) | `91.9×` under `25 ms` budget even at `8 MiB` genuine `memcpy` |
| **`worldfork-sep` Merkle MAC (`16 KiB`..`4 MiB`)** | `build_proof_tree` / `prove_page` / `verify_page_proof` | `41.46 µs`..`9.49 ms` (`421.4 MiB/s`) / **`0.04 µs`** / **`38.83–41.67 µs`** | Single-page inclusion verification stays constant `< 42 µs` at depth 8 |
| **Unified RAM & AGX GPU Lifecycle (Campaign A)** | Peak `576 MiB` mapped → Post-Rewind → Drop | `VmRSS`: `179.0` → **`115.1`** → **`7.1 MiB`**; `0` DRM fds/VMAs; `card0` `kernel_resident` delta = **`0 B`** | Lazy `16 KiB` paging + `MADV_DONTNEED` cuts RSS by `>80%` with `0 B` GPU contention |

---

## 8. Forensic Soundness Audit, Verified Remediation (`be7218a`) & v0.3 Roadmap

To uphold publication-grade soundness standards where formal invariants match actual implementation behavior across every crate boundary, we subjected the pre-hardening `v0.2` tree (`4f8f9b5`) to an adversarial read-only soundness audit (`rd-02-amx-worldfork`). While the core `cow-fork` bitmap/arena layout and `kvm-m2` UAPI definitions (`229/229` C ABI parity checks) were structurally sound, the audit surfaced **6 P0 and 4 P1 crate-boundary defects**. All 10 findings were remediated and covered by unit/integration regression tests in commit **`be7218a`**.

### 8.1 Forensic Audit Findings & Verified Remediation Ledger (`be7218a`)

| Sev | ID / Category | Original Defect & Risk | Verified Remediation in `be7218a` | Status |
|---|---|---|---|:---:|
| **P0** | **F1** Rewind Determinism | Multi-interval `KvmEl1Target` `reverse_continue` rewound after a missed interval without `sync_dirty_log()`, risking stale Stage-2 bytes in RAM. | `TtdEngine::rewind_to_checkpoint_index` and `reverse_continue` now unconditionally invoke `target.sync_dirty_log()` prior to CoW restoration ([`worldfork-ttd/src/engine.rs`](../crates/worldfork-ttd/src/engine.rs)). | **FIXED** |
| **P0** | **F2** Rust Soundness UB | Safe generic `wire_struct_bytes<T>(&T) -> &[u8]` accepted arbitrary padded or interior-mutable `T`. | Sealed behind `pub unsafe trait WirePod: Copy + sealed::Sealed` implemented strictly for zero-padding `#[repr(C)]` wire types ([`worldfork-sep/src/trustd.rs`](../crates/worldfork-sep/src/trustd.rs)). | **FIXED** |
| **P0** | **F3** Concurrency Deadlock | `CowForkPool` exposed `&self` methods hitting unsynchronized single-slot `WorkerLane`; worker panics hung `wait_reply()`. | Added per-lane `caller_mu: Mutex<()>` (`LaneCallerGuard`) serializing `submit()` + `wait_reply()` plus unwind-safe `WorkerExitGuard` notifying blocked callers ([`el1-guest/src/pool.rs`](../crates/el1-guest/src/pool.rs)). | **FIXED** |
| **P0** | **F4** Secret Hygiene & IPC Race | `SepTrustdClient` lacked socket serialization across `&self` calls; stack frame buffers & `blake3::Hasher` lacked volatile zeroization. | Serialized `SOCK_SEQPACKET` RPCs under `Mutex<OwnedFd>` with timeout socket tainting; added volatile-zeroizing `Drop` on `ZeroizeFrameBuf`, `UnsealedSecret`, `MacKey`, and `blake3::Hasher` ([`worldfork-sep/src/trustd.rs`](../crates/worldfork-sep/src/trustd.rs), [`blake3.rs`](../crates/worldfork-sep/src/blake3.rs)). | **FIXED** |
| **P0** | **F5** GDB RSP OOM DoS | Unbounded `RspFramer::buf` and uncapped `m` (`ReadMemory`) allowed `~1 GiB` heap allocations on a `7.32 GiB` host. | Bounded `RSP_MAX_FRAME_BUFFER_SIZE`, resync on intervening `$` with single drain, and capped `RSP_MAX_READ_MEMORY_LEN` + `monitor timeline` output to `<= RSP_MAX_PACKET_SIZE` ([`worldfork-ttd/src/rsp.rs`](../crates/worldfork-ttd/src/rsp.rs), [`engine.rs`](../crates/worldfork-ttd/src/engine.rs)). | **FIXED** |
| **P0** | **F6** Daemon Availability DoS | Per-client I/O errors aborted accept loops; unbounded `read_line`; glibc `signal()` (`SA_RESTART`) froze `SIGINT`/`SIGTERM` shutdown. | Isolated per-client errors, capped control lines (`MAX_CTL_LINE_BYTES = 8192`), added finite socket timeouts, and switched signal setup to `sigaction` with `sa_flags = 0` (no `SA_RESTART`) ([`worldforkd/src/ctl_server.rs`](../crates/worldforkd/src/ctl_server.rs), [`gdb_server.rs`](../crates/worldforkd/src/gdb_server.rs), [`main.rs`](../crates/worldforkd/src/main.rs)). | **FIXED** |
| **P1** | **F7** KVM TTD Determinism | `KvmEl1Target` lacked `immediate_exit=1` MMIO drain and ARM64 I/D-cache maintenance around `Z0` `BRK #0` patches. | Ported `pending_mmio_complete` + `immediate_exit=1` drain, restricted `Z0` to writable Slot 0 bounds, and added `dc cvau` + `dsb ish` + `ic ivau` + `dsb ish` + `isb` cache sync ([`worldfork-ttd/src/kvm_target.rs`](../crates/worldfork-ttd/src/kvm_target.rs)). | **FIXED** |
| **P1** | **F8** TTD Timeline Branching | Debugger mutations (`G`/`P`/`M`/`X`) left stale pre-mutation checkpoints at `current_tick`. | Mutations now sync dirty logs, truncate `tick >= current_tick`, and capture `CheckpointReason::TimelineBranch` ([`worldfork-ttd/src/checkpoint.rs`](../crates/worldfork-ttd/src/checkpoint.rs), [`engine.rs`](../crates/worldfork-ttd/src/engine.rs)). | **FIXED** |
| **P1** | **F9** Daemon Crypto & Sockets | Weak `SystemTime+pid` key fallback, non-canonical `weights_hash`, `/tmp` socket bind TOCTOU, and split-brain dual listeners. | Isolated OS `getrandom(2)` CSPRNG, `umask(0o177)` race-free `0600` sockets in `0700` `$XDG_RUNTIME_DIR`, loopback TCP policy, canonical `compute_readonly_weights_hash`, and shared `Arc<Mutex<WorldForkController>>` ([`worldforkd/src/sys.rs`](../crates/worldforkd/src/sys.rs), [`ctl_server.rs`](../crates/worldforkd/src/ctl_server.rs)). | **FIXED** |
| **P1** | **F10** Attestation Verification | `verify_attested_snapshot` only checked DER length bounds (`1..=72`); `build_proof_tree` skipped `readonly_weights_hash`. | Implemented zero-dependency RFC 6234 SHA-256 (`sha256.rs`) + pure-Rust NIST P-256 ECDSA DER verification (`p256.rs`), constant-time pinned pubkey check (`ct_eq_pubkey`), domain-separated `SHA-256([domain_sep] || H)` verification, `readonly_weights_hash` validation in `build_proof_tree`, and `total_dirty_bytes` equality check ([`worldfork-sep/src/lib.rs`](../crates/worldfork-sep/src/lib.rs), [`sep_mac.rs`](../crates/worldfork-sep/src/sep_mac.rs)). | **FIXED** |

### 8.2 Remaining High-Leverage `v0.3` Architectural Roadmap

1. **Unified Audited `VcpuRunMap` in `kvm-m2`:** Consolidate the per-crate `VcpuRunMap`/`ioctl` wrappers (`el1-guest`, `worldfork-ttd`, `worldforkd::amx_torture`) into a single shared RAII abstraction enforcing `vcpu_mmap_size >= size_of::<KvmRun>()` everywhere.
2. **PMU-Accelerated Coarse TTD Forward Replay & Wide `FAR_EL2` Matching:** Replace instruction-by-instruction `KVM_GUESTDBG_SINGLESTEP` in `RunMode::Continue` with ARMv8-A `KVM_ARM_VCPU_PMU_V3` retired-instruction counters for multi-million-instruction coarse intervals, and widen `WatchpointSpec::matches_fault` for unaligned multi-byte stores where `FAR_EL2 < wp.addr`.
3. **In-Worker Zero-Copy `SEAL` & Non-Blocking `poll(2)` Event Loop:** Execute `ctl_server`'s `SEAL` hashing inside the `KvmCell` worker thread to avoid copying dirty pages over lane IPC, and replace blocking accept threads with a single bounded `poll(2)` multiplex loop.
4. **Standalone Timestamped $10^7$ AMX Torture Log:** Archive a full `worldforkd amx-torture --torture --vms 4` bare-metal transcript alongside thermal/frequency telemetry for archival camera-ready replication.

---

## 9. Related Work Positioning

| System | CoW / Snapshot Mechanism | Zero-`userfaultfd`? | Typical Latency (4-Way / Rewind) | Hardware-Assisted Reverse Watchpoints | Coprocessor / GPU Unified-RAM Isolation |
|---|---|---|---|---|---|
| **Firecracker / Cloud Hypervisor** | `userfaultfd` + snapshot file / overlay | No (requires `CONFIG_USERFAULTFD`) | `~5–20 ms` single-VM restore | No | Server DRAM model; no Apple AMX / AGX audit |
| **QEMU `icount` + Reverse Debug** | Software TCG translation + periodic VMState | Yes (TCG) | `10s–100s ms` (`10×–50×` slowdown) | Software emulation | No hardware KVM / AMX execution |
| **Mozilla `rr` / WinDbg TTD** | Userspace syscall recording + PMU replay (EL0) | Yes (EL0 process) | `10s ms–seconds` checkpoint replay | Userspace `ptrace` / trace index | No EL1 hypervisor isolation; no Stage-2 `KVM_MEM_READONLY` |
| **Apple Virtualization.framework** | macOS Hypervisor.framework | N/A (macOS only) | `10s ms` VM lifecycle | No deterministic GDB TTD | Closed-source host; no Linux `16 KiB` KVM CoW |
| **AMX-WorldFork (This Paper)** | Stock Linux KVM `MANUAL_DIRTY_LOG_PROTECT2` + `1 KiB` L1D `DirtyBitmap` + `Arc` `KVM_MEM_READONLY` | **Yes** (`linux-aurora 7.3`) | **`58.6–98.3 µs`** 4-way `4 MiB` KVM rewind; **`54.8–94.9 µs`** `Z2` `bc` | **Yes**: ARMv8-A `DBGBCR`/`DBGWCR` + $O(1)$ bitmap pruning | **Yes**: Quiescent `AMX_CLR` barrier, $10^7$ AMX torture, **`0 B` AGX VRAM proof** |

---

## 10. Reproducible Artifact Evaluation (AE) Suite

### 10.1 Automated Verification Harness

Run the bundled Artifact Evaluation harness directly from the repository root:

```bash
# Default scorecard: zero-dependency check + SVG XML check + C ABI parity + workspace tests + M2 probe
./scripts/eval_artifact.sh

# Offline / local-only check (skips remote oracle-build)
./scripts/eval_artifact.sh --offline

# Full live M2 Artifact Evaluation (adds bench, what-if 4-way/8-way, and ttd-demo KVM vs --sim checks)
./scripts/eval_artifact.sh --live
```

### 10.2 Complete Manual Live M2 Evaluation Runbook

```bash
# Step 0: Verify C-header ABI parity against live ARM64 Linux 7.3 KVM headers (expect: 229 checks passed, 0 diffs)
gcc -Wall -Wextra -Werror \
    -I/lib/modules/$(uname -r)/build/arch/arm64/include/uapi \
    crates/kvm-m2/tests/kvm_layout.c -o /tmp/kvm_layout && /tmp/kvm_layout

# Step 1: Zero-dependency workspace verification (offload heavy builds on 7.32 GiB M2 via oracle-build)
oracle-build clippy amx-worldfork
oracle-build test amx-worldfork

# Step 2: Live hardware & /dev/kvm capability baseline (Claims C1, C4, C5)
worldfork probe --json | tee /tmp/ae_probe.json

# Step 3: Reproducible CoW & 4-way KVM micro-benchmark sweep (Claims C1, C2, C5)
worldfork bench --forks 4 --iters 1000 --dirty-pages 8  --affinity e --json | tee /tmp/ae_bench_8p_e.json
worldfork bench --forks 4 --iters 1000 --dirty-pages 8  --affinity p --json | tee /tmp/ae_bench_8p_p.json
worldfork bench --forks 4 --iters 200  --dirty-pages 64 --affinity p --json | tee /tmp/ae_bench_64p_p.json

# Step 4: Speculative 4-way KVM + 8-way CoW rogue isolation & BLAKE3 genesis rewind (Claim C2)
worldfork what-if --branches 4 --affinity e --json | tee /tmp/ae_whatif_4way_kvm.json
worldfork what-if --branches 8 --json              | tee /tmp/ae_whatif_8way_cow.json

# Step 5: Live ARMv8-A HW watchpoint TTD vs SimEl1Target differential proof (Claim C3)
worldfork ttd-demo --json       | tee /tmp/ae_ttd_kvm.json
worldfork ttd-demo --sim --json | tee /tmp/ae_ttd_sim.json

# Step 6: Full 10^7 live KVM-AMX canary-leak torture + 1-bit fault injection + 0 B AGX audit (Claims C4, C5)
worldforkd amx-torture --torture --vms 4 | tee /tmp/ae_amx_torture_1e7.log
```

### 10.3 Claim-to-Experiment Acceptance Matrix

| Claim | Verification Command | Primary Invariants | Acceptance Threshold |
|---|---|---|---|
| **C1 (`16 KiB` CoW + `1 KiB` Bitmap + ABI Parity)** | `kvm_layout` + `worldfork probe --json` + `worldfork bench` | `0` ABI diffs; `page_size_bytes == 16384`; `bitmap_p50_ns`; `cow_single_rewind_p50_us` | `229/229` ABI checks; bitmap `< 500 ns`; single rewind `< 10 µs` (`~3.21 µs` measured) |
| **C2 (4-Way KVM CoW `< 4 ms` & Rogue RO Trap)** | `worldfork bench --dirty-pages 64 --affinity p` + `worldfork what-if --branches 4` | `ro_duplicated_bytes == 0`, `ro_slab_intact == true`, `all_branches_match_genesis_blake3 == true`, Branch D `ro_fault_trapped == true` | 4-way `4 MiB` rewind `< 4,000 µs` (`58.63–168.33 µs` measured); `0 B` RO dup; `0` cross-branch contamination |
| **C3 (ARM64 HW-Watchpoint TTD `≤ 25 ms`)** | `worldfork ttd-demo --json` vs `--sim` + `worldfork-ttd` tests | `bc #1` `pc == 0x40000050`, pre-write `0x1111cafe`, `page3_scrubbed == true`, `pruned >= 1`; `KvmEl1Target` matches `SimEl1Target` tick-for-tick | `bc` `< 25,000 µs` (`54.83–94.92 µs` measured); `bs` `< 1,000 µs` (`10.33–18.25 µs` measured) |
| **C4 ($10^7$ AMX State Integrity & Quiescence)** | `worldforkd amx-torture --torture --vms 4` | `aurora_amx_all=true`, `fresh_vm_zero_leak=true`, `quiescent_clr_zero=true`, `self_test_1bit=true`, `cross_vm_leaks=0` | Strictly `0` leaks across `>= 10^7` 512-bit reg checks (`610.35 MiB`), exact `1` mismatch in 1-bit negative self-test |
| **C5 (`16 KiB` Merkle MAC, P-256 SEP & `0 B` AGX GPU)** | `worldfork-sep` tests + `agx_gpu_audit` across all runs | `drm_agx_fds == 0`, `drm_fdinfo_lines == 0`, `drm_agx_vmas == 0`, `host_agx_sysfs.kernel_resident_delta == 0 B` | Strictly `0 B` per-process AGX VRAM & `0` leaked KVM fds; pure-Rust P-256 + Merkle MAC proofs pass |
