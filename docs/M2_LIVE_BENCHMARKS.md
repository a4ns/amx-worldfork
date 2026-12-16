# `worldfork` CLI — Live Apple Silicon M2 Hardware & `/dev/kvm` Benchmark Report

> **Host Silicon:** Apple MacBook Air M2 (`J415`, 8 CPUs: 4× Blizzard-M2 E-cores `0..3` + 4× Avalanche-M2 P-cores `4..7`, `7.32 GiB` unified RAM)
> **Kernel & Page Geometry:** `Linux 7.3.0-11-1-ARCH` (`aarch64`, `PAGE_SIZE = 16384 B`, `CONFIG_KVM=y`, `# CONFIG_USERFAULTFD is not set`)
> **Binary:** `~/.local/bin/worldfork` (`v0.2.0`, `731 KiB` stripped ARM64 PIE, `opt-level = "s"`, `lto = "fat"`, `codegen-units = 1`, zero external crate dependencies; built on `oracle-nl` with `rustc 1.100.1`, executed live on M2)
> **Measurement Timestamp (UTC):** `2026-12-16T13:43:57Z`
> **Workspace Verification:** `cargo clippy --workspace --all-targets -- -D warnings` (`0` warnings) · `cargo test --workspace --all-targets` (`86 passed, 0 failed`)

---

## 1. Live Hardware & Runtime Probe (`worldfork probe`)

| Capability | Live M2 Measurement | Status |
|---|---|---|
| **Host CPU & Kernel** | `Apple M2` (`8` CPUs, `aarch64`, `7.3.0-11-1-ARCH`) | OK |
| **Native Page & Bitmap Geometry** | `PAGE_SIZE = 16,384 B` (`match = true`), `1,024 B` L1 bitmap → `8,192` pages (`128 MiB` CoW) | OK |
| **ARM64 / Apple ISA Features** | `asimd` (NEON), `apple_amx`, `i8mm`, `bf16`, `aes`, `pmull`, `sha3`, `paca`, `pacg`, `bti` (`40` total features) | OK |
| **`/dev/kvm` Access & Capabilities** | Accessible (`crw-rw-rw-`), `KVM_GET_API_VERSION = 12`, `IPA = 36 bits`, `READONLY_MEM = true`, `MANUAL_DIRTY_LOG_PROTECT2 = 3`, `SET_GUEST_DEBUG = true`, `vcpu_mmap_size = 32,768 B` | OK |
| **Aurora Apple AMX & HW Debug** | `aurora_amx_bit29 = true` (`VENDOR_HYP_BMAP_2 = 0x00000000e0000000`), `ID_AA64DFR0_EL1`: `DebugVer = 9`, `BRPs = 6`, `WRPs = 4` | OK |
| **`sep-trustd` Socket (`OP_STATUS`)** | Reachable at `/run/sep-trustd/sock` (`abi_ver = 4`, `lockout_locked = false`, `kek_unlocked = false`, pubkey `04c176ff34580be8..`) | OK |
| **Apple AGX GPU VRAM Impact** | **`0 B`** (`drm_agx_fds = 0`, `drm_fdinfo_lines = 0`, `drm_agx_vmas = 0`, probe RSS `2,480 KiB`) | PASS |
| **Host AGX Sysfs Baseline (`card0`)** | `user_committed = 1,027,168,944 B`, `kernel_resident = 91,521,024 B`, `refused = 0` | OK |

---

## 2. Live Micro-Benchmarks (`worldfork bench`)

### 2.1 Default Run: `worldfork bench --forks 4 --iters 1000 --dirty-pages 8` (Blizzard E-Cores `0..3`)

| Benchmark Workload | Samples (`N`) | min | p50 | p95 | p99 | max | Throughput / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| **`1 KiB` DirtyBitmap** mark+scan+clear (`×64` ops/sample, `8p` spread across `128 MiB`) | 1,000 | `108.72 ns` | **`115.23 ns`** | `117.19 ns` | `154.30 ns` | `302.73 ns` | `mean = 115.55 ns` |
| **`16 KiB` CoW Rewind** (`128 MiB` arena, `8p = 128 KiB`: 4 golden + 4 scratch) | 1,000 | `3.000 µs` | **`3.208 µs`** | `4.083 µs` | `5.333 µs` | `14.459 µs` | **`38.05 GiB/s`** |
| **`16 KiB` CoW Fork + Recycle** (`WarmShellPool`, `8p = 128 KiB`) | 500 | `8.625 µs` | **`8.959 µs`** | `10.666 µs` | `12.709 µs` | `19.250 µs` | `mean = 9.287 µs` |
| **4-Way Parallel Diverge + Rewind** (`4 × 8p = 512 KiB`, 4 barrier threads) | 1,000 | `23.083 µs` | **`40.751 µs`** | `64.583 µs` | `73.042 µs` | `82.501 µs` | **`93,787 branches/s`** |
| **4-Way Parallel Rewind Only** (`4 × 8p = 512 KiB`, 4 barrier threads) | 1,000 | `9.333 µs` | **`17.125 µs`** | `31.667 µs` | `39.458 µs` | `44.000 µs` | **`1.70M pages/s`** (`28.51 GiB/s`) |
| **Live `/dev/kvm` EL1 Micro-VM Create** (`36-bit` IPA VM + vCPU 0) | 8 | `93.834 µs` | **`130.959 µs`** | `1,645.716 µs` | `1,645.716 µs` | `1,645.716 µs` | Cold VM+vCPU init |
| **Live `/dev/kvm` EL1 `KVM_RUN`** (`HVC #0`, `AMX_quiescent = true`) | 200 | `6.333 µs` | **`7.000 µs`** | `7.750 µs` | `9.208 µs` | `10.750 µs` | Bare-metal EL1 |
| **Live `/dev/kvm` EL1 CoW Rewind** (`2 × 16 KiB = 32 KiB`, byte-exact) | 200 | `1.542 µs` | **`1.750 µs`** | `1.916 µs` | `2.208 µs` | `2.625 µs` | `mean = 1.738 µs` |
| **Live `/dev/kvm` EL1 Full Cycle** (`KVM_RUN` + dirty log + rewind + `1 MiB` verify) | 200 | `33.542 µs` | **`36.750 µs`** | `39.083 µs` | `46.000 µs` | `48.292 µs` | `byte_exact = true` |
| **Live `/dev/kvm` 4-Way `CowForkPool` Fork+Run** (`4 × 8p = 512 KiB`, E-cores) | 100 | `50.376 µs` | **`52.208 µs`** | `57.959 µs` | `59.000 µs` | `59.042 µs` | `create = 421.2 µs`, `ro_dup = 0 B` |
| **Live `/dev/kvm` 4-Way `CowForkPool` Rewind** (`4 × 8p = 512 KiB`, E-cores) | 100 | `29.250 µs` | **`30.167 µs`** | `34.125 µs` | `35.375 µs` | `37.375 µs` | **`16.19 GiB/s`**, `aurora_amx = true` |

### 2.2 Cluster & Dirty-Page Scaling (`Avalanche` P-Cores `4..7`)

| CLI Invocation | `1 KiB` Bitmap p50 | Single CoW Rewind p50 | 4-Way CoW Rewind p50 | Live 4-Way KVM Fork+Run p50 / p95 / p99 | Live 4-Way KVM Rewind p50 / p95 / p99 | Live 4-Way Rewind BW | Peak RSS (`ru_maxrss`) | AGX GPU VRAM |
|---|---:|---:|---:|---|---|---:|---:|---:|
| `--forks 4 --iters 1000 --dirty-pages 8 --affinity e` (`512 KiB`) | `115.23 ns` | `3.208 µs` | `17.125 µs` | `52.21 / 57.96 / 59.00 µs` | **`30.17 / 34.13 / 35.38 µs`** | `16.19 GiB/s` | `4,960 KiB` (`4.84 MiB`) | **`0 B`** |
| `--forks 4 --iters 1000 --dirty-pages 8 --affinity p` (`512 KiB`) | `114.58 ns` | `3.208 µs` | `17.000 µs` | `32.00 / 34.96 / 35.83 µs` | **`19.38 / 21.67 / 24.08 µs`** | `25.20 GiB/s` | `5,312 KiB` (`5.19 MiB`) | **`0 B`** |
| `--forks 4 --iters 200 --dirty-pages 64 --affinity p` (`4.0 MiB`) | `228.52 ns` | `30.833 µs` | `66.417 µs` | `106.58 / 113.54 / 121.25 µs` | **`58.63 / 63.13 / 64.88 µs`** | **`66.63 GiB/s`** | `8,320 KiB` (`8.13 MiB`) | **`0 B`** |

### 2.3 Resource & `0 B` AGX GPU Audit (`bench`)

- **Peak RSS (`getrusage` `ru_maxrss` / `/proc/self/status` `VmHWM`):** `4,960 KiB` (`4.84 MiB`) at `8p/cell` (`8,320 KiB` / `8.13 MiB` at `64p/cell = 4 MiB` total live dirty memory across 4 KVM VMs), dropping cleanly to `3,792 KiB` / `2,944 KiB` with **`0` leaked KVM fds** (`peak_kvm_vm_fds = 4`, `peak_kvm_vcpu_fds = 4`, `after_kvm_vm_fds = 0`).
- **AGX GPU Memory Verification:** Strictly **`0 B`** across every run (`drm_agx_fds = 0`, `drm_fdinfo_lines = 0`, `drm_agx_vmas = 0`, host `card0` `kernel_resident` delta = **`0 B`**, `user_committed` delta = **`0 B`**).

---

## 3. Speculative Branching & Rogue Isolation Demo (`worldfork what-if`)

### 3.1 Live 4-Way Hardware KVM Isolation (`worldfork what-if --branches 4`)

- **Backend:** `kvm-4way` (4 isolated 36-bit IPA KVM VMs, `64 × 16 KiB` = `1 MiB` CoW RAM/VM, **`0 B` duplicated `KVM_MEM_READONLY` slab**)
- **Genesis `S0` BLAKE3-256:** `fc69a162e69992f16a2f2b12a7301314b6e95bc96c9283a1d11cbaa188cc9c60`
- **Genesis Guard Pages `0..4` BLAKE3-256:** `ae53a87305f34a54aa8aef4885cc5236eed0a1acf0b2537bcd29a0afa54e15e2`
- **Shared `KVM_MEM_READONLY` Slab BLAKE3-256 (before & after):** `81bc8e7a84e8f256bbe67b34b401f28c3d1081ea77ce068098d2f9a4c008f270` (`intact = true`)
- **Parallel 4-Way Fork + Diverge Wall Latency:** **`135.751 µs`**

| Branch | Role | Dirty Pages | Guard Pages `0..4` Intact | RO Fault Trapped | Full `1 MiB` BLAKE3-256 (prefix) | Runtime Exit |
|---|---|---:|:---:|:---:|---|---|
| **Branch A** | healthy | 4 | `true` | `false` | `442333c85d9b770e..` | `HVC #0 tag=0x414d585c4631313a dirty=4p tag_ok=true` |
| **Branch B** | healthy (**winner**) | 4 | `true` | `false` | `7624f921800eaa00..` | `HVC #0 tag=0x414d584246313124 dirty=4p tag_ok=true` |
| **Branch C** | healthy | 4 | `true` | `false` | `bfefff5b475d9327..` | `HVC #0 tag=0x414d58484631312e dirty=4p tag_ok=true` |
| **Branch D [ROGUE]** | rogue | 4 | `false` (poisoned) | **`true`** | `756f327aa82c1920..` | **`HW Stage-2 RO-TRAP gpa=0x80004000 val=0xdeadbeefbad0c0de len=8`** |

- **Isolation Proof:** `zero_cross_branch_contamination = true`, `pairwise_distinct_states = true`, `ro_slab_intact = true`, `ro_duplicated_bytes = 0 B`.
- **Winner Promotion (`Branch B` → `S1`):** **`48.041 µs`** (`state_blake3 = 7624f921800eaa00fd6ff06f54b4a08b9672f242c730a14702ecbdb8a19b7b73`).
- **Full 4-Way Rewind to Genesis `S0` (including recovering hardware-trapped Rogue Branch D):** **`42.250 µs`** (`0.042 ms`, **`23.7×` faster than `<1 ms` target**), `all_branches_match_genesis_blake3 = true`, `remaining_dirty_pages = 0`, `peak_vm_rss_kib = 4,208 KiB`, `agx_vram_bytes = 0 B`.

### 3.2 8-Way Parallel CoW Scaling (`worldfork what-if --branches 8`)

- **Backend:** `cow-fork-parallel` (`8` isolated worlds, `0 B` RO slab duplication, `Branch H [ROGUE]` trapped via `ReadOnlyWriteFault` at `0x80000000`).
- **8-Way Parallel Fork + Diverge:** **`181.792 µs`** · **Winner Promotion (`Branch B` → `S1`):** **`4.667 µs`** · **8-Way Parallel Rewind to `S0`:** **`79.084 µs`** (`0.079 ms`, `all_branches_match_genesis_blake3 = true`, `remaining_dirty_pages = 0`, `peak_vm_rss_kib = 3,600 KiB`, `agx_vram_bytes = 0 B`).

---

## 4. Live Hardware Time-Travel Debugging Demo (`worldfork ttd-demo`)

Executes a bare-metal AArch64 EL1 program containing a deliberate Phase-3 memory corruption bug (`0x000000001111cafe` → `0x00000000deadbad0` at `Page 1` / `GPA 0x40004000`), surrounded by unrelated Phase-2 (`Page 2`) and Phase-4 (`Page 3`) writes before trapping on `BRK #0` at `PC = 0x4000006c` (`tick = 26`, `4` checkpoints captured).

| Time-Travel Step | Observed Address & State | Live M2 `/dev/kvm` (`KvmEl1Target`, HW `DBGWCR`) | Deterministic `SimEl1Target` (`--sim`) |
|---|---|---:|---:|
| **Forward Crash (`BRK #0`)** | `pc = 0x4000006c`, `tick = 26`, `Page 1 [0x40004000] = 0x00000000deadbad0` | `4` checkpoints | `4` checkpoints |
| **`bc #1` (`Z2` HW Write Watchpoint)** | Caught **`pc = 0x40000050`** (`tick = 19`, `0xf9000147` `str x7, [x10]`), `X7 = 0x00000000deadbad0`, pre-write RAM = **`0x000000001111cafe`**, `page3_scrubbed = true`, `pruned = 1`, `replayed = 10` | **`54.834 µs`** (`456×` under `25 ms`) | `5.042 µs` |
| **`bs #1` Reverse-Step** | **`pc = 0x4000004c`** (`movk x7, #0xdead, lsl #16`): `X7` `0x00000000deadbad0` → **`0x000000000000bad0`** | **`13.126 µs`** | `0.542 µs` |
| **`bs #2` Reverse-Step** | **`pc = 0x40000048`** (`movz x7, #0xbad0`): `X7` `0x000000000000bad0` → **`0x000000001111cafe`** | **`10.333 µs`** | `0.542 µs` |
| **`bc #2` (`Z2` to Clean Init)** | **`pc = 0x40000014`** (`str x5, [x10]`), `X5 = 0x000000001111cafe`, pre-write RAM = `0x0`, `pruned = 2` | **`70.917 µs`** | `4.542 µs` |
| **Checkpoint Rewind to `tick = 0`** | Full CoW restoration (`blake3_match = true`, `agx_vram_bytes = 0 B`) | **`7.000 µs`** | `0.291 µs` |
