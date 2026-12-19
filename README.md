# AMX-WorldFork

**Zero-`userfaultfd` 4-Way KVM CoW Speculative Execution, Deterministic ARM64 Hardware-Watchpoint Time-Travel Debugging, and SEP-Attested Snapshots on Apple Silicon M2 Linux.**

`v0.2.0` · **Rust Edition 2024** · **7 Workspace Crates (`33,340` Rust LOC + `417` C ABI-Parity LOC)** · **0 External Crate Dependencies** · **0 B Apple AGX GPU VRAM Impact** · `MIT OR Apache-2.0`

AMX-WorldFork runs 4 hardware-isolated 36-bit IPA EL1 micro-VMs in parallel on an unmodified **`linux-aurora 7.3`** ARM64 kernel (`CONFIG_ARM64_16K_PAGES=y`, `# CONFIG_USERFAULTFD is not set`), rewinding dirty `16 KiB` pages in tens of microseconds via `KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2 (= 3)` and an L1D-resident `1 KiB` dirty bitmap while sharing model weights at **`0 B` duplication** over `KVM_MEM_READONLY`.

![AMX-WorldFork v0.2 Architecture](docs/worldfork_arch.svg)

---

## Live Bare-Metal Apple Silicon M2 `/dev/kvm` Benchmarks

Measured on bare-metal **Apple MacBook Air M2 (`J415` / `T8112`)** (4× Blizzard E-cores `0..3` + 4× Avalanche P-cores `4..7`, `7.32 GiB` unified RAM) running stock **`linux-aurora 7.3.0-11-1-ARCH`** (`PAGE_SIZE = 16,384 B`, `# CONFIG_USERFAULTFD is not set`, `ane_t6021` unloaded). Full raw tables live in [docs/BENCHMARK_V02.md](docs/BENCHMARK_V02.md) (Campaign A, `4×128 MiB` VMs + `64 MiB` RO slab) and [docs/M2_LIVE_BENCHMARKS.md](docs/M2_LIVE_BENCHMARKS.md) (Campaign B, `731 KiB` stripped `worldfork` CLI).

| Bare-Metal M2 `/dev/kvm` Workload | Budget | Measured p50 | p95 | Headroom / Throughput |
|---|---:|---:|---:|---:|
| **Single-VM EL1 CoW Rewind** (`32 KiB`, HVC #0, N=200) | `< 100 µs` | **`1.75–1.79 µs`** | `1.92–2.96 µs` | **55.9×–57.1×** faster |
| **`1 KiB` `DirtyBitmap` Scan** (`128 MiB` slot, 8p spread) | — | **`114.6–115.2 ns`** | `117.2 ns` | L1D-resident `RBIT`+`CLZ` |
| **4-Way KVM CoW Rewind — Zero-Base** (`4×128 MiB`, `4 MiB` dirty, E-cores) | `< 4.0 ms` | **`98.25 µs`** | `103.04 µs` | **40.7×** (`39.76 GiB/s`) |
| **4-Way KVM CoW Rewind — Zero-Base** (`4×128 MiB`, `4 MiB` dirty, P-cores) | `< 4.0 ms` | **`70.04 µs`** | `72.92 µs` | **57.1×** (`66.63 GiB/s` CLI burst at `58.63 µs`) |
| **4-Way KVM CoW Rewind — Populated `memcpy`** (`4.0 MiB` genuine copy, P-cores) | `< 4.0 ms` | **`72.67 µs`** | `78.08 µs` | **55.0×** (**`53.76 GiB/s`** `memcpy`) |
| **4-Way KVM CoW Rewind — Populated `memcpy`** (`4.0 MiB` genuine copy, E-cores) | `< 4.0 ms` | **`168.33 µs`** | `180.83 µs` | **23.8×** (`23.21 GiB/s` `memcpy`) |
| **4-Way Extreme Dirty Rewind** (`4×128 MiB`, `64 MiB` total dirty, E-cores) | `< 4.0 ms` | **`1,319.21 µs`** | `1,520.50 µs` | **3.0×** (`47.38 GiB/s`) |
| **HW `KVM_MEM_READONLY` Fault Recovery** (`immediate_exit=1` MMIO drain) | `< 4.0 ms` | **`34.33 µs`** | `38.00 µs` | Clean Stage-2 RO trap recovery |
| **Live KVM TTD `Z2` HW Write-Watchpoint `bc`** (`4` CPs, `DBGWCR`) | `≤ 25 ms` | **`54.83–56.00 µs`** | `59.75 µs` | **446×–456×** faster |
| **Live KVM TTD Deep 16-Phase `Z2` `bc`** (`17` CPs, `1 MiB`, `9` pruned) | `≤ 25 ms` | **`94.92 µs`** | `117.75 µs` | **263.4×** (`O(1)` bitmap prune) |
| **Live KVM TTD Reverse-Step `bs`** (single AArch64 insn back) | `≤ 25 ms` | **`10.33–18.25 µs`** | `18.33–18.71 µs` | **1,370×–2,420×** faster |
| **`16 KiB` Keyed BLAKE3 Merkle MAC** (`4 MiB` = 256 dirty pages, depth 8) | — | **`9.49 ms`** | — | **`421.4 MiB/s`** (`0.04 µs` prove / `41.7 µs` verify) |
| **`KVM_MEM_READONLY` Weight Duplication** (`64 MiB` × 4 KVM VMs) | `0 B` | **`0 B`** | **`0 B`** | Exact (identical HVA) |
| **Apple AGX GPU VRAM Impact** (`/proc/self` + host `card0` sysfs) | `0 B` | **`0 B`** | **`0 B`** | Strictly `0` DRM fds/VMAs |

---

## Why AMX-WorldFork?

Stock Linux on Apple Silicon M2 imposes four constraints that break standard x86 micro-VM designs:

1. **No `userfaultfd` (`# CONFIG_USERFAULTFD is not set`):** AMX-WorldFork uses Stage-2 `KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2 (= 3)` to decouple dirty-log reads from selective write-protect re-arming, backed by a 64-byte-aligned `1 KiB` (`128 × u64`) L1D bitmap that maps `8,192 × 16 KiB = 128 MiB` directly into KVM ioctls.
2. **Mandatory 36-bit IPA & `16 KiB` Pages:** Every VM enforces `KVM_CREATE_VM(36)` (since `KVM_CREATE_VM(0)` returns `EINVAL` on M2), verified against live `/lib/modules/$(uname -r)/build` UAPI headers (`229 checks passed, 0 diffs` in `kvm_layout.c`).
3. **Unexported `5 KiB` Apple AMX Register File:** Guests enable native hardware AMX via `VENDOR_HYP_BMAP_2` bit `29`, while checkpoints enforce a cooperative `AMX_CLR` (`SYS_IMP_APL_AMX_STATE_T & 1 == 0`) quiescent barrier — paired with a 4-phase bare-metal EL1 canary-leak torture harness (`worldforkd amx-torture --torture`) engineered for $10^7$ live 512-bit register checks.
4. **`7.32 GiB` Unified CPU/GPU Memory:** All 4 VMs share a single `Arc<ReadOnlyWeightSlab>` (`0 B` duplication), lazily fault private `16 KiB` pages, scrub scratch pages with `explicit_bzero` + `MADV_DONTNEED` (`0 B` plaintext left in ZRAM), and hold strictly **`0 B`** of Apple AGX GPU VRAM.

---

## Quick Start

### 1. Build & Test

On an `8 GiB` Apple M2 laptop, offload heavy workspace release/test builds to the ARM64 build server (`oracle-build`) whenever reachable, or serialize local builds with `CARGO_BUILD_JOBS=2`:

```bash
# Recommended on 8 GiB M2 Air (offloads heavy Cargo builds to ARM64 build server)
oracle-build clippy amx-worldfork
oracle-build test amx-worldfork
oracle-build amx-worldfork --install

# Local serialized alternative (respects 7.32 GiB RAM budget)
CARGO_BUILD_JOBS=2 cargo test --workspace --all-targets
CARGO_BUILD_JOBS=2 cargo build --release --bin worldfork --bin worldforkd
```

### 2. Live M2 Hardware Probe & Benchmarks

```bash
# Probe native 16 KiB page geometry, /dev/kvm IPA=36, Aurora AMX bit 29, HW BRPs/WRPs, sep-trustd & 0 B AGX
worldfork probe
worldfork probe --json

# Run live CoW bitmap, WarmShellPool, single-VM EL1 & 4-way KVM micro-benchmarks
worldfork bench --forks 4 --iters 1000 --dirty-pages 8  --affinity e
worldfork bench --forks 4 --iters 200  --dirty-pages 64 --affinity p

# Speculative 4-way hardware KVM branching with Rogue Branch D Stage-2 RO-trap & <50 us Genesis rewind
worldfork what-if --branches 4 --affinity e
worldfork what-if --branches 8

# Live ARMv8-A hardware write-watchpoint Time-Travel Debugging (DBGWCR) vs deterministic simulator
worldfork ttd-demo
worldfork ttd-demo --sim
```

### 3. Unified Daemon, GDB RSP Server & $10^7$ AMX Torture

```bash
# Start unified 4-way KVM CoW control server (0600 AF_UNIX in 0700 $XDG_RUNTIME_DIR) + GDB RSP server
worldforkd serve

# Dedicated GDB Remote Serial Protocol (RSP) TTD server (loopback 127.0.0.1:1234 by default)
worldforkd gdb --tcp 127.0.0.1:1234

# One-shot live 4-way KVM CoW fork, promote, LCA rewind & 0 B AGX audit
worldforkd fork-demo --ram-pages 128 --dirty-pages 64 --rounds 30 --affinity p

# Live bare-metal KVM-AMX canary-leak torture (default fast mode or full 10^7 512-bit reg checks)
worldforkd amx-torture --vms 4
worldforkd amx-torture --torture --vms 4
```

### 4. Reproducible Artifact Evaluation Scorecard

```bash
# Checks zero external crate deps, SVG XML validity, C KVM ABI parity, workspace tests & live M2 probe
./scripts/eval_artifact.sh

# Local/offline mode (skips remote oracle-build) or extended live benchmark checks
./scripts/eval_artifact.sh --offline
./scripts/eval_artifact.sh --live
```

---

## Workspace Crate Map

All 7 crates in [`Cargo.toml`](Cargo.toml) have **0 external third-party dependencies** (`Cargo.lock` contains only workspace members):

| Crate | Path | Rust LOC | Safety / `no_std` | Responsibilities & Key Types |
|---|---|---:|---|---|
| **`kvm-m2`** | [`crates/kvm-m2`](crates/kvm-m2/src/lib.rs) | `1,516` (+`417` C) | `#![no_std]`, `#![forbid(unsafe_code)]` | ARM64 Linux 7.3 KVM ioctls, `#[repr(C)]` UAPI structs (`KvmRun`, `KvmGuestDebug`), Aurora AMX opcodes & sysregs, live C header parity test ([`kvm_layout.c`](crates/kvm-m2/tests/kvm_layout.c)) |
| **`cow-fork`** | [`crates/cow-fork`](crates/cow-fork/src/lib.rs) | `3,297` | POSIX mmap/madvise FFI | `1 KiB` `DirtyBitmap`, `16 KiB` `AlignedMmap`, `ReadOnlyWeightSlab`, `GuestMemoryArena`, bounded LCA `SnapshotTree` (`set_limits`, `compact_reachable`), `WarmShellPool` |
| **`kvm-probe`** | [`crates/kvm-probe`](crates/kvm-probe/src/main.rs) | `338` | `ioctl` FFI | Minimal standalone `/dev/kvm` capability & Aurora AMX bit `29` hardware probe |
| **`el1-guest`** | [`crates/el1-guest`](crates/el1-guest/src/lib.rs) | `5,056` | `ioctl`/`mmap`/affinity FFI | Bare-metal EL1 payloads (`HIVE_EL1_PAYLOAD`, `HIVE_RO_VIOLATION_PAYLOAD`), `El1MicroVm`, `KvmCell` (`immediate_exit=1` MMIO drain), caller-serialized 4-way `CowForkPool` |
| **`worldfork-ttd`** | [`crates/worldfork-ttd`](crates/worldfork-ttd/src/lib.rs) | `7,847` | `dc cvau`/`ic ivau` + KVM FFI | ARMv8-A `DBGBCR`/`DBGWCR` hardware debug planner, `CheckpointTimeline` (`TimelineBranch`), $O(1)$ bitmap-pruned `TtdEngine`, bounded `RspFramer`, `KvmEl1Target` & `SimEl1Target` |
| **`worldfork-sep`** | [`crates/worldfork-sep`](crates/worldfork-sep/src/lib.rs) | `5,142` | Pure-safe SHA-256 & P-256; `WirePod` FFI | Pure-Rust BLAKE3 v1.0, RFC 6234 SHA-256, NIST P-256 ECDSA DER verifier, `16 KiB` keyed `SnapshotMerkleMac`, volatile-zeroized `MacKey`/`Hasher`, `SepTrustdClient` (`DOMAIN_F11_VMSNAP = 2`) |
| **`worldforkd`** | [`crates/worldforkd`](crates/worldforkd/src/lib.rs) | `10,144` | `#![forbid(unsafe_code)]` in servers & GPU audit | `worldforkd` daemon (`serve`, `gdb`, `fork-demo`, `amx-torture`), `worldfork` CLI (`probe`, `bench`, `what-if`, `ttd-demo`), OS CSPRNG/socket helpers (`sys.rs`), `ProcessGpuAudit` |

---

## Security, Soundness & Cryptographic Guarantees

- **Zero-Residue Memory Reclamation:** Scratch CoW pages are scrubbed with `explicit_bzero` before `madvise(MADV_DONTNEED)`, preventing plaintext residue in host frames or ZRAM swap.
- **Pure-Rust Cryptographic Attestation:** Dirty `16 KiB` pages and `KVM_MEM_READONLY` weight slabs are bound into a domain-separated keyed BLAKE3 Merkle MAC (`421.4 MiB/s`), signed via Touch-ID `sep-trustd` (`OP_SIGN_OUTCOME`, `DOMAIN_F11_VMSNAP = 2`) over `SHA-256([0x02] || H)`, and verified with an in-tree pure-Rust NIST P-256 ECDSA DER verifier against a pinned 65-byte SEC1 public key (`ct_eq_pubkey`).
- **Hardened Crate Boundaries (`be7218a`):** All 10 findings (6 P0 + 4 P1) from our forensic soundness audit are remediated and regression-tested: unconditional KVM dirty-log sync on multi-interval TTD rewinds, `WirePod`-sealed FFI framing, `CowForkPool` per-lane caller serialization and unwind guards, `SepTrustdClient` `Mutex<OwnedFd>` + volatile zeroization of all key/frame buffers, bounded GDB RSP framing & `ReadMemory` caps, `dc cvau`/`ic ivau` I/D-cache maintenance for transient `Z0` patches, `immediate_exit=1` MMIO drain in `KvmEl1Target`, `TimelineBranch` mutation checkpoints, `sigaction` (`sa_flags = 0`) clean signal handling, OS `getrandom(2)` CSPRNG, and race-free `0600` `AF_UNIX` socket binding in `0700` `$XDG_RUNTIME_DIR`.

---

## Documentation

- [docs/WHITEPAPER.md](docs/WHITEPAPER.md) — Publication-grade systems whitepaper (architecture, formal invariants, empirical evaluation, forensic audit ledger, related work, and AE acceptance matrix)
- [docs/worldfork_arch.svg](docs/worldfork_arch.svg) — Vector architecture diagram
- [docs/BENCHMARK_V02.md](docs/BENCHMARK_V02.md) — Campaign A raw bare-metal M2 `/dev/kvm` benchmark tables (`4×128 MiB` VMs + `64 MiB` RO)
- [docs/M2_LIVE_BENCHMARKS.md](docs/M2_LIVE_BENCHMARKS.md) — Campaign B live `worldfork` CLI benchmark report (`probe`, `bench`, `what-if`, `ttd-demo`)
- [scripts/eval_artifact.sh](scripts/eval_artifact.sh) — Automated Artifact Evaluation scorecard script

## License

Dual-licensed under `MIT OR Apache-2.0` (see [`Cargo.toml`](Cargo.toml)).
