# `amx-worldfork` v0.2 — Live Bare-Metal Apple Silicon M2 `/dev/kvm` Benchmark Report

> **Target Hardware:** Apple MacBook Air M2 (`J415`, 4× Blizzard-M2 E-cores `0..3` @ `2.42 GHz` + 4× Avalanche-M2 P-cores `4..7` @ `3.50 GHz`, `7.32 GiB` unified RAM)
> **Host Kernel:** Stock `linux-aurora 7.3.0-11-1-ARCH` (`aarch64`, `CONFIG_ARM64_16K_PAGES=y`, `CONFIG_KVM=y`, `# CONFIG_USERFAULTFD is not set`)
> **Tested Commit:** `efae7a0ab915f10c16b51d6d6a60c78a8d29c469` (`v0.2.0`, 6 zero-dependency Rust crates, Edition 2024)
> **Toolchain & Profile:** `rustc 1.97.0 (2d8144b78 2026-07-07)`, workspace release profile (`opt-level = "s"`, `lto = "fat"`, `codegen-units = 1`, `strip = "symbols"`)
> **Measurement Date (UTC):** `2026-12-15T20:39:48Z`

---

## 1. Executive Scorecard

All latency budgets are verified on **live bare-metal ARM64 `/dev/kvm`** (zero mocks, zero skipped KVM tests) while holding **0 B AGX GPU VRAM impact** and **0 B `KVM_MEM_READONLY` weight duplication** across all 4 parallel KVM cells.

| Benchmark Workload | Target Budget | Measured p50 | Measured p95 | Measured max | Headroom vs Budget | Status |
|---|---:|---:|---:|---:|---:|:---:|
| **Single-VM EL1 CoW Rewind** (`el1-guest`, 2× `16 KiB` dirty = `32 KiB`, HVC #0) | `< 100.0 us` | **`1.79 us`** (`0.002 ms`) | `2.96 us` | `5.50 us` | **55.9× faster** | PASS |
| **4-Way KVM CoW Rewind — Zero-Baseline** (`4× 128 MiB` VMs, 64p/cell = `4 MiB`, Blizzard E-cores) | `< 4.000 ms` | **`98.25 us`** (`0.098 ms`) | `103.04 us` | `104.62 us` | **40.7× faster** | PASS |
| **4-Way KVM CoW Rewind — Zero-Baseline** (`4× 128 MiB` VMs, 64p/cell = `4 MiB`, Avalanche P-cores) | `< 4.000 ms` | **`70.04 us`** (`0.070 ms`) | `72.92 us` | `75.33 us` | **57.1× faster** | PASS |
| **4-Way KVM CoW Rewind — Populated `memcpy`** (`4× 128 MiB` VMs, `4.0 MiB` genuine `memcpy`, E-cores) | `< 4.000 ms` | **`168.33 us`** (`0.168 ms`) | `180.83 us` | `190.54 us` | **23.8× faster** | PASS |
| **4-Way KVM CoW Rewind — Populated `memcpy`** (`4× 128 MiB` VMs, `4.0 MiB` genuine `memcpy`, P-cores) | `< 4.000 ms` | **`72.67 us`** (`0.073 ms`) | `78.08 us` | `80.79 us` | **55.0× faster** | PASS |
| **4-Way Fused Fork + Live EL1 Run** (`4× 128 MiB` VMs, 64p/cell = `4 MiB`, Avalanche P-cores) | `< 4.000 ms` | **`179.50 us`** (`0.180 ms`) | `185.54 us` | `204.88 us` | **22.3× faster** | PASS |
| **4-Way Extreme Dirty Rewind** (`4× 128 MiB` VMs, 1,024p/cell = `64 MiB` total, Blizzard E-cores) | `< 4.000 ms` | **`1,319.21 us`** (`1.319 ms`) | `1,520.50 us` | `2,464.05 us` | **3.0× faster** | PASS |
| **Live KVM TTD HW Write-Watchpoint `bc`** (`KvmEl1Target`, 4 checkpoints, `Z2`, pruned=1) | `<= 25.000 ms` | **`56.00 us`** (`0.056 ms`) | `59.75 us` | `85.33 us` | **446.4× faster** | PASS |
| **Live KVM TTD Deep 16-Phase `bc`** (`17` CPs, 64p = `1 MiB`, `Z2`, pruned=9 intervals) | `<= 25.000 ms` | **`94.92 us`** (`0.095 ms`) | `117.75 us` | `124.00 us` | **263.4× faster** | PASS |
| **Live KVM TTD Reverse-Step `bs`** (`KvmEl1Target`, single instruction back on live silicon) | `<= 25.000 ms` | **`16.71 us`** (`0.017 ms`) | `18.33 us` | `23.79 us` | **1,496× faster** | PASS |
| **TTD `CheckpointTimeline` `8.0 MiB` Populated `memcpy` Rewind** (`512 × 16 KiB` pages) | `<= 25.000 ms` | **`272.04 us`** (`0.272 ms`) | `298.88 us` | `317.83 us` | **91.9× faster** | PASS |
| **Shared `KVM_MEM_READONLY` Weight Duplication** (`64 MiB` slab across 4 KVM VMs) | `0 B` | **`0 B`** | `0 B` | `0 B` | Exact | PASS |
| **AGX GPU VRAM Allocation Impact** (per-process `/proc/self` + kernel `aurora` sysfs) | `0 B` | **`0 B`** (`0` DRM fds) | `0 B` | `0 B` | Exact | PASS |

---

## 2. Live Host & `/dev/kvm` Capability Baseline

Verified immediately before benchmarking via `kvm-probe` and `lscpu`:

```text
host_page_size=16384 (expected 16384)
KVM_GET_API_VERSION=12 (expected 12)
KVM_CAP_ARM_VM_IPA_SIZE=36 KVM_CAP_USER_MEMORY=1 KVM_CAP_READONLY_MEM=1 KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2=3 KVM_CAP_ONE_REG=1 KVM_GET_VCPU_MMAP_SIZE=32768 (KvmRun=2352)
KVM_CREATE_VM(0)=ERR(errno=22) [expected EINVAL=22 on M2]
KVM_CREATE_VM(36)=OK
KVM_ENABLE_CAP(MANUAL_DIRTY_LOG_PROTECT2=3)=OK
KVM_SET_USER_MEMORY_REGION(slot=1, flags=KVM_MEM_READONLY, gpa=0x80000000, size=16384)=OK
KVM_SET_USER_MEMORY_REGION(slot=0, flags=KVM_MEM_LOG_DIRTY_PAGES, gpa=0x40000000, size=65536)=OK
KVM_GET_DIRTY_LOG(slot=0)=OK (dirty_bits=4)
KVM_VCPU_INIT(target=5)=OK VENDOR_HYP_BMAP_2=0x00000000e0000000 AURORA_AMX_BIT29=true
ID_AA64DFR0_EL1 (KvmEl1Target): HwDebugCaps { debug_ver: 9, brps: 6, wrps: 4 }
ane_t6021 kernel module: NOT LOADED (lsmod | rg -i ane empty)
```

---

## 3. Suite A — Single-VM Bare-Metal EL1 Micro-Guest & Dirty-Bitmap Rewind (`el1-guest`)

- **Setup:** Live `El1MicroVm` (`1 MiB` = `64 × 16 KiB` pages, `KVM_CREATE_VM(36)`, `KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2 = 3`, `require_amx_feature = true`). Executes the 100-byte bare-metal AArch64 EL1 payload dirtying exact pages `{1, 2}` (`32 KiB`, restoring populated Page 1 from `PROT_READ` golden base + zero-scrubbing Page 2 via `explicit_bzero` + `MADV_DONTNEED`), verifying `SYS_IMP_APL_AMX_STATE_T & 1 == 0` (`AMX_CLR` guard) and byte-for-byte post-rewind golden equality every cycle.
- **Iterations:** `10` warm-up + `N = 200` measured cycles per exit transport.

| Exit Transport | Metric | N | min (us) | p50 (us) | p95 (us) | p99 (us) | max (us) | mean (us) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`HVC #0` Hypercall** (`SMCCC_FILTER`) | `KVM_RUN` EL1 execution | 200 | 7.21 | **7.88** | 11.79 | 14.92 | 18.67 | 8.38 |
| **`HVC #0` Hypercall** (`SMCCC_FILTER`) | Selective 2-page CoW rewind (`32 KiB`) | 200 | 1.62 | **1.79** | 2.96 | 5.12 | 5.50 | 1.96 |
| **`HVC #0` Hypercall** (`SMCCC_FILTER`) | Full cycle (`KVM_RUN` + dirty sync + rewind + `1 MiB` verify) | 200 | 34.50 | **37.75** | 45.04 | 58.38 | 278.54 | 39.55 |
| **`MMIO` Doorbell Fallback** | `KVM_RUN` EL1 execution | 200 | 7.33 | **7.46** | 10.46 | 12.54 | 22.75 | 7.81 |
| **`MMIO` Doorbell Fallback** | Selective 2-page CoW rewind (`32 KiB`) | 200 | 1.62 | **1.71** | 1.92 | 3.08 | 7.21 | 1.78 |
| **`MMIO` Doorbell Fallback** | Full cycle (`KVM_RUN` + dirty sync + rewind + `1 MiB` verify) | 200 | 34.50 | **34.71** | 41.54 | 50.54 | 60.46 | 35.61 |

---

## 4. Suite B — Live 4-Way Parallel KVM CoW Fork Pool (`el1-guest::pool`)

- **Setup:** `CowForkPool` with **4 isolated 36-bit IPA KVM VMs**, each allocated **`128 MiB`** (`8,192 × 16 KiB` pages) of private `KVM_MEM_LOG_DIRTY_PAGES` Slot 0 CoW RAM (`512 MiB` aggregate virtual CoW guest RAM) and bound to the **exact same `64 MiB` (`67,108,864 B`) `KVM_MEM_READONLY` Slot 1 slab** containing `HIVE_EL1_PAYLOAD` + shared model weights.
- **Cold Pool Creation (`CowForkPool::new`, 4 VMs + 4 vCPUs + `64 MiB` RO + `512 MiB` virtual CoW + 4 pinned workers):** **`13.56 ms`**.
- **Pool Memory Audit (`pool.audit()`):** `shared_readonly_zero_copy = true`, `distinct_cow_arenas = true`, **`readonly_duplicated_bytes = 0 B`**, `manual_dirty_protect = true`, `smccc_filter_active = true`, `aurora_amx_enabled = true`, identical RO HVA across all 4 cells (`0xfffef74cc000`).

### 4.1 Dirty-Page Scaling Sweep (Blizzard E-Cores `0..=3`, Zero-Baseline Scratch Scrub)

Every measured cycle executes all 4 KVM cells in parallel from shared `KVM_MEM_READONLY` (`HIVE_EL1_PAYLOAD`), verifies exact `dirty_pages.len() == dirty_per_cell` via live `KVM_GET_DIRTY_LOG` + `amx_quiescent == Some(true)`, and rewinds all 4 cells selectively (`explicit_bzero` + `MADV_DONTNEED` + `KVM_CLEAR_DIRTY_LOG` + full 36-reg `VcpuSnapshot` restore).

| Dirty Pages / Cell | Total 4-Way Dirty | N | `rewind_4way` p50 (us) | `rewind_4way` p95 (us) | `rewind_4way` max (us) | Effective Rewind BW | `run_4way` p50 (us) | Fused `fork_and_run_4way` p50 (us) | vs `< 4.0 ms` Budget |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4p (`64 KiB`) | 50 | **26.75** (`0.027 ms`) | 27.79 | 30.96 | 2.28 GiB/s | 28.29 | 46.71 | **149.5×** |
| 4 | 16p (`256 KiB`) | 50 | **28.04** (`0.028 ms`) | 29.12 | 29.29 | 8.71 GiB/s | 35.92 | 55.12 | **142.7×** |
| 16 | 64p (`1 MiB`) | 50 | **40.33** (`0.040 ms`) | 44.54 | 46.71 | 24.21 GiB/s | 69.04 | 97.75 | **99.2×** |
| **64** | **256p (`4 MiB`)** | **50** | **98.25** (`0.098 ms`) | **103.04** | **104.62** | **39.76 GiB/s** | **194.50** | **289.50** | **40.7×** |
| 256 | 1,024p (`16 MiB`) | 30 | **341.79** (`0.342 ms`) | 352.75 | 354.38 | 45.71 GiB/s | 712.42 | 1,042.75 | **11.7×** |
| 1,024 | 4,096p (`64 MiB`) | 15 | **1,319.21** (`1.319 ms`) | 1,520.50 | 2,464.05 | 47.38 GiB/s | 2,770.84 | 4,050.55 | **3.0×** |

### 4.2 Populated Non-Zero Golden Base 4-Way `memcpy` Rewind (`4.0 MiB` Genuine `memcpy`)

To distinguish populated golden-page restoration from zero-baseline `MADV_DONTNEED` scrubbing, `initial_cow_writes` pre-seeds `64` non-zero `16 KiB` pages (`1.0 MiB`/cell = **`4,194,304 B` / `4.0 MiB` total** across 4× `128 MiB` KVM VMs). Every rewind verifies `restored_from_base == 256` and `bytes_copied == 4,194,304 B` alongside `KVM_CLEAR_DIRTY_LOG` + full vCPU register restore (`N = 50`):

| Cluster Affinity | Operation (`256p = 4.0 MiB` `memcpy`) | min (us) | p50 (us) | p95 (us) | max (us) | Effective `memcpy` BW | vs `< 4.0 ms` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`BlizzardECores` (`0..=3`)** | `rewind_4way` (genuine `4 MiB` `memcpy`) | 156.83 | **168.33** (`0.168 ms`) | 180.83 | 190.54 | **23.21 GiB/s** | **23.8×** |
| **`BlizzardECores` (`0..=3`)** | Fused `fork_and_run_4way` (`4 MiB` `memcpy` + 4× EL1 run) | 284.50 | **303.50** (`0.304 ms`) | 312.92 | 319.67 | — | **13.2×** |
| **`AvalanchePCores` (`4..=7`)** | `rewind_4way` (genuine `4 MiB` `memcpy`) | 69.54 | **72.67** (`0.073 ms`) | 78.08 | 80.79 | **53.76 GiB/s** | **55.0×** |
| **`AvalanchePCores` (`4..=7`)** | Fused `fork_and_run_4way` (`4 MiB` `memcpy` + 4× EL1 run) | 143.75 | **171.88** (`0.172 ms`) | 733.09 | 871.21 | — | **23.3×** |

### 4.3 Cluster Affinity, Multi-Generation Winner Promotion & Hardware RO Fault Recovery

| Scenario (`4× 128 MiB` VMs) | N | min (us) | p50 (us) | p95 (us) | max (us) | Notes |
|---|---:|---:|---:|---:|---:|---|
| **Affinity (`64p/cell = 4 MiB`): `BlizzardECores` (`0..=3`)** — `rewind_4way` | 50 | 94.38 | **99.46** | 106.00 | 111.92 | Tightest E-core jitter (`<12%` p95/min) |
| **Affinity (`64p/cell = 4 MiB`): `BlizzardECores` (`0..=3`)** — `run_4way` | 50 | 189.58 | **193.54** | 215.58 | 225.00 | 4× parallel E-core EL1 execution |
| **Affinity (`64p/cell = 4 MiB`): `BlizzardECores` (`0..=3`)** — `fused_4way` | 50 | 277.71 | **284.62** | 299.67 | 310.54 | Default energy-efficient Hive mode |
| **Affinity (`64p/cell = 4 MiB`): `AvalanchePCores` (`4..=7`)** — `rewind_4way` | 50 | 67.79 | **70.04** | 72.92 | 75.33 | **1.42×** faster rewind than E-cores |
| **Affinity (`64p/cell = 4 MiB`): `AvalanchePCores` (`4..=7`)** — `run_4way` | 50 | 112.88 | **115.33** | 124.00 | 143.75 | **1.68×** faster EL1 run than E-cores |
| **Affinity (`64p/cell = 4 MiB`): `AvalanchePCores` (`4..=7`)** — `fused_4way` | 50 | 176.04 | **179.50** | 185.54 | 204.88 | **1.59×** faster fused vs E-cores |
| **Affinity (`64p/cell = 4 MiB`): `Unpinned` (Linux CFS)** — `rewind_4way` | 50 | 73.00 | **77.00** | 88.33 | 102.71 | Higher migration jitter |
| **Affinity (`64p/cell = 4 MiB`): `Unpinned` (Linux CFS)** — `fused_4way` | 50 | 252.58 | **294.71** | 308.17 | 326.00 | `115.2 us` slower than P-core pinned |
| **Winner Promotion `promote_cell(0)`** (`64p = 1.0 MiB` delta capture) | 30 | 147.08 | **156.75** | 216.12 | 217.21 | Commits winner into `SnapshotTree` (`S1`) |
| **Multi-Gen `fork_4way(S1)`** (`0` pages winner + `3 MiB` delta to cells 1..3) | 30 | 130.83 | **137.75** | 181.21 | 218.17 | Verified cell 0 `dirty_pages_restored == 0` |
| **Deep LCA Rewind `rewind_all_to(S0)`** (from `S2 -> S0`) | 30 | 121.38 | **126.75** | 154.79 | 160.88 | Minimal LCA bitmap diff across generations |
| **HW `KVM_MEM_READONLY` Write-Trap** (`ro_trap_run_4way`) | 40 | 66.04 | **69.50** | 81.79 | 93.67 | Cell 0 trapped `ReadOnlyWriteFault`, RO intact |
| **HW RO Fault Recovery** (`ro_recover_rewind_4way` + `immediate_exit=1`) | 40 | 32.88 | **34.33** | 38.00 | 38.79 | Clean `vcpu->mmio_needed` drain + rewind |

---

## 5. Suite C — Live Bare-Metal EL1 GDB TTD Checkpoints & Hardware Watchpoints (`worldfork-ttd`)

Executed on real Apple M2 silicon via `KvmEl1Target` (`KVM_SET_GUEST_DEBUG` with live ARMv8-A `DBGBCR`/`DBGWCR` comparators, probed `DebugVer = 9, BRPs = 6, WRPs = 4`, cooperative `HVC #0` checkpoints with `AMX_CLR` quiescence barrier).

### 5.1 Live KVM TTD Multi-Phase & Deep 16-Phase Hardware Watchpoint Benchmarks

| Benchmark Workload (Live `/dev/kvm` `KvmEl1Target`) | N | min (us) | p50 (us) | p95 (us) | max (us) | Pruned / Replayed | vs `<= 25 ms` |
|---|---:|---:|---:|---:|---:|---|---:|
| **C1 (4 CPs):** Forward 3× `HVC #0` checkpoints -> `BRK #0` | 40 | 136.25 | **137.62** | 143.08 | 145.38 | 3 cooperative CPs | — |
| **C1 (4 CPs):** `Z2` HW Write-Watchpoint `bc #1` (-> `0x4000_0048`) | 40 | 53.75 | **56.00** | 59.75 | 85.33 | `pruned=1` interval | **446.4×** |
| **C1 (4 CPs):** `Z2` HW Write-Watchpoint `bc #2` (-> `0x4000_0010`) | 40 | 74.50 | **79.29** | 83.38 | 123.79 | `pruned=2` intervals | **315.3×** |
| **C1 (4 CPs):** `Z3` HW Read-Watchpoint `bc` (-> `0x4000_0040`) | 40 | 67.54 | **70.50** | 72.29 | 75.83 | Exact `LDR` trap | **354.6×** |
| **C1 (4 CPs):** `Z4` HW Access-Watchpoint `bc` | 40 | 76.54 | **81.71** | 86.62 | 95.21 | Read/Write trap | **306.0×** |
| **C1 (4 CPs):** `bs` Reverse-Step (single AArch64 insn back) | 40 | 17.46 | **18.25** | 18.71 | 21.42 | 1-step rewind | **1,370×** |
| **C1 (4 CPs):** Full 10-packet GDB RSP wire session (`serve_stream`) | 40 | 209.88 | **222.29** | 229.38 | 231.50 | `Z0`+`m`+`Z3`+`bc`+`p20` | **112.5×** |
| **C2 (17 CPs, 64p = `1 MiB`):** Forward 16× `HVC #0` -> `BRK #0` | 25 | 1,078.67 | **1,129.50** | 1,222.84 | 1,244.71 | `70.59 us`/CP avg | — |
| **C2 (17 CPs, 64p = `1 MiB`):** `Z2` HW Write-Watchpoint `bc #1` | 25 | 93.54 | **94.92** | 117.75 | 124.00 | **`pruned=9`**, `replayed=16` | **263.4×** |
| **C2 (17 CPs, 64p = `1 MiB`):** `Z2` HW Write-Watchpoint `bc #2` | 25 | 101.96 | **102.67** | 117.04 | 119.75 | **`pruned=7`**, `replayed=20` | **243.5×** |
| **C2 (17 CPs, 64p = `1 MiB`):** `bs` Reverse-Step at deep history | 25 | 16.54 | **16.71** | 18.33 | 23.79 | 1-step rewind | **1,496×** |

### 5.2 Large-Delta `CheckpointTimeline` CoW Capture & Rewind (`2.0 MiB` & `8.0 MiB`)

Directly compares zero-baseline `explicit_bzero` + `MADV_DONTNEED` release against genuine populated-base `memcpy` restoration across `8` checkpoints:

| Delta Footprint | Rewind Path | N | Capture 8 CPs p50 (us) | Rewind to Root p50 (us) | Rewind p95 (us) | Rewind max (us) | Effective BW | vs `<= 25 ms` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **128p (`2.0 MiB`)** | Zero-baseline (`zero_scrubbed=128p`, `0 B` copy) | 40 | 161.79 | **22.54** (`0.023 ms`) | 33.25 | 37.75 | 86.64 GiB/s | **1,109×** |
| **128p (`2.0 MiB`)** | Populated base (`bytes_copied=2,097,152 B`) | 40 | 103.92 | **47.21** (`0.047 ms`) | 48.25 | 56.38 | **41.37 GiB/s** | **529.5×** |
| **512p (`8.0 MiB`)** | Zero-baseline (`zero_scrubbed=512p`, `0 B` copy) | 25 | 934.67 | **86.12** (`0.086 ms`) | 93.13 | 104.50 | 90.71 GiB/s | **290.3×** |
| **512p (`8.0 MiB`)** | Populated base (`bytes_copied=8,388,608 B`) | 25 | 725.75 | **272.04** (`0.272 ms`) | 298.88 | 317.83 | **28.72 GiB/s** | **91.9×** |

---

## 6. Suite D — `16 KiB` Page-Granularity BLAKE3 Merkle MAC (`worldfork-sep`)

Pure-Rust zero-dependency keyed BLAKE3 Merkle MAC sealing, constant-time arena verification (including `KVM_MEM_READONLY` weight slab hash), and `O(log N)` single-page inclusion proofs over live `GuestMemoryArena` + `DirtyBitmap` (keyed from `SEP_KEY_UNSEAL`-compatible secret material; strictly `SEP_KEY_UNSEAL` / `SEP_KEY_SIGN` framing):

| Dirty Pages | Dirty Volume | Proof Depth | N | `build_proof_tree` p50 | Throughput | `verify_arena` p50 | `prove_page` p50 | `verify_page_proof` p50 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `16 KiB` | 0 | 50 | **41.46 us** | 376.9 MiB/s | 187.88 us | 0.00 us | **38.83 us** |
| 16 | `256 KiB` | 4 | 50 | **597.67 us** (`0.598 ms`) | 418.3 MiB/s | 745.34 us | 0.00 us | **40.33 us** |
| 64 | `1,024 KiB` (`1 MiB`) | 6 | 50 | **2,379.34 us** (`2.379 ms`) | 420.3 MiB/s | 2,527.46 us | 0.04 us | **41.04 us** |
| 256 | `4,096 KiB` (`4 MiB`) | 8 | 30 | **9,492.69 us** (`9.493 ms`) | **421.4 MiB/s** | 9,637.40 us | 0.04 us | **41.67 us** |

*(Note: `verify_arena` includes `~146 us` constant overhead to hash the attached `64 KiB` `KVM_MEM_READONLY` weight slab.)*

---

## 7. Suite E — `0 B` AGX GPU VRAM Impact & Host Memory Audit

### 7.1 Mathematical Per-Process Proof (`/proc/self/{fd,fdinfo,maps,status}`)

Audited live inside the benchmark process at peak load while simultaneously holding **4× `128 MiB` KVM VMs + `64 MiB` shared `KVM_MEM_READONLY` slab (`576 MiB` total mapped guest physical RAM)**:

| Process Lifecycle Phase | Open FDs | `/dev/kvm` / `kvm-vm` / `kvm-vcpu` | DRM / AGX FDs | `drm-*` fdinfo Lines | DRM / AGX VMAs | `VmSize` | `VmRSS` | `VmHWM` | Threads |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Before benchmarks | 7 | `0 / 0 / 0` | **`0`** | **`0`** | **`0`** | 4.8 MiB | 2.2 MiB | 2.2 MiB | 1 |
| **Live 4-Way `512 MiB` Pool + `64 MiB` RO** | 16 | **`1 / 4 / 4`** | **`0`** | **`0`** | **`0`** | 899.4 MiB | **179.0 MiB** | 194.5 MiB | 5 |
| Post-Rewind (pool still live, `MADV_DONTNEED`) | 16 | `1 / 4 / 4` | **`0`** | **`0`** | **`0`** | 835.4 MiB | **115.1 MiB** | 194.5 MiB | 5 |
| After `CowForkPool` drop | 7 | `0 / 0 / 0` | **`0`** | **`0`** | **`0`** | 87.3 MiB | **7.1 MiB** | 194.5 MiB | 1 |

- **Zero DRM/AGX file descriptors, zero `drm-*` fdinfo accounting records, and zero `/dev/dri` / `dmabuf` VMAs** prove mathematically that `amx-worldfork` allocates **`0 B` of Apple AGX GPU VRAM** (all guest RAM lives strictly in CPU-managed anonymous `16 KiB` pages mapped into Stage-2 KVM slots).
- Lazy `16 KiB` CoW allocation + `MADV_DONTNEED` reclamation + zero-copy `KVM_MEM_READONLY` weight sharing keep live process RSS at **`115.1 MiB`** (down from `179.0 MiB` after `64 MiB` dirtying) despite backing `576 MiB` of guest physical memory across 4 isolated KVM VMs, and drops cleanly to **`7.1 MiB`** with `0` leaked KVM fds on `Drop`.

### 7.2 Host-Wide Kernel `aurora` AGX GPU Sysfs Telemetry (`/sys/class/drm/card0/device/`)

| Metric (`card0` Apple AGX GPU) | Before Run | During 4-Way KVM Stress | After Run | Delta (Before -> After) |
|---|---:|---:|---:|---:|
| `gpu_memory.user_committed` | `620,659,016 B` | `620,658,848 B` | `620,658,680 B` | **`-336 B` (`<= 0 B`)** |
| `gpu_memory.user_resident` | `620,657,496 B` | `620,657,328 B` | `620,657,160 B` | **`-336 B` (`<= 0 B`)** |
| `gpu_memory.kernel_resident` | `35,913,728 B` | `35,913,728 B` | `35,913,728 B` | **`0 B`** |
| `gpu_memory.refused` | `0` | `0` | `0` | **`0`** |
| `gpu_mem_limit_pct` | `50%` | `50%` | `50%` | **Unchanged** |
| `agx_stats.jobs` (desktop Wayland host) | `139,234` | `139,238` | `139,240` | `+6` (host compositor) |

---

## 8. Key Architectural Takeaways

1. **Zero-`userfaultfd` Stage-2 CoW crushes `< 4 ms` by 24×–57×:** On stock `linux-aurora 7.3` (`# CONFIG_USERFAULTFD is not set`), combining `KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2 = 3`, `16 KiB` native Apple Silicon pages, and a `1 KiB` L1-resident `DirtyBitmap` yields **`70.0 us`–`98.3 us`** 4-way selective rewind (and **`72.7 us`–`168.3 us`** for genuine `4.0 MiB` populated `memcpy`) across `512 MiB` of virtual guest RAM. Even rewinding **`64 MiB` (`4,096` dirty pages)** across 4 VMs completes in **`1.32 ms`**, still `3.0×` under budget.
2. **E-Core Pinning vs P-Core Burst Tradeoff:** Pinning `qcell-0..3` to M2's 4 Blizzard E-cores (`0..=3`, the default in `CowForkPoolConfig::for_hive`) delivers deterministic sub-`105 us` p95 rewind (`181 us` p95 for `4 MiB` `memcpy`) isolated from foreground P-core workload spikes; switching to `PoolAffinity::AvalanchePCores` (`4..=7`) cuts fused 4-way fork+run latency by **1.59×** (`284.6 us` -> `179.5 us`) and reaches **`53.76 GiB/s`** 4-way `memcpy` restore bandwidth.
3. **`O(1)` `1 KiB` `DirtyBitmap` Pruning Keeps Live HW Watchpoint `bc` Under `0.11 ms`:** Across 17 live KVM checkpoints (`64` dirty pages = `1 MiB`), `TtdEngine::reverse_continue` pruned `9` untouched intervals in `O(1)` via 128-word bitwise AND and replayed only `16` instructions under real ARMv8-A `DBGWCR`/`DBGWVR` hardware watchpoints in **`94.92 us`** (`263×` under the `<= 25 ms` budget), with `16.71 us` `bs` reverse-step.
4. **Zero GPU Contention:** `amx-worldfork` keeps AGX GPU VRAM impact at strictly **`0 B`**, preserving the full unified memory budget for desktop rendering and GPU/ANE workloads.
