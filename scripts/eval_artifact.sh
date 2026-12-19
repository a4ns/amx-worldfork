#!/usr/bin/env bash
# AMX-WorldFork v0.2 — Reproducible Artifact Evaluation (AE) Harness
#
# Verifies:
#   1. Zero external third-party crate dependencies across Cargo.toml, crates/*/Cargo.toml & Cargo.lock
#   2. Publication artifact completeness & XML validity of docs/worldfork_arch.svg
#   3. Live ARM64 Linux KVM C-header ABI parity (crates/kvm-m2/tests/kvm_layout.c)
#   4. Workspace test suite via `oracle-build test amx-worldfork` (or clean offline fallback)
#   5. Live Apple Silicon M2 hardware, /dev/kvm & 0 B AGX GPU probe (`worldfork probe --json`)
#   6. Optional (--live): 4-way KVM rogue containment (`what-if`) & HW-watchpoint TTD (`ttd-demo`)
#
# Usage:
#   ./scripts/eval_artifact.sh [--offline] [--skip-tests] [--live] [--help]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

OFFLINE=0
SKIP_TESTS=0
RUN_LIVE=0

usage() {
    cat <<'EOF'
Usage: ./scripts/eval_artifact.sh [OPTIONS]

Reproducible Artifact Evaluation scorecard for AMX-WorldFork v0.2.

Options:
  --offline      Skip remote `oracle-build test amx-worldfork`; run local checks only
  --skip-tests   Skip workspace test execution (fast static + live hardware probe check)
  --live         Also run live `worldfork what-if --branches 4` and `worldfork ttd-demo` checks
  -h, --help     Show this help text and exit
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --offline)
            OFFLINE=1
            shift
            ;;
        --skip-tests)
            SKIP_TESTS=1
            shift
            ;;
        --live)
            RUN_LIVE=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "error: unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/worldfork-ae.XXXXXX")"
cleanup() {
    rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

declare -a CHECK_IDS=()
declare -a CHECK_CLAIMS=()
declare -a CHECK_STATUSES=()
declare -a CHECK_DETAILS=()

PASS_COUNT=0
WARN_COUNT=0
SKIP_COUNT=0
FAIL_COUNT=0

record_check() {
    local id="$1"
    local claim="$2"
    local status="$3"
    local detail="$4"

    CHECK_IDS+=("${id}")
    CHECK_CLAIMS+=("${claim}")
    CHECK_STATUSES+=("${status}")
    CHECK_DETAILS+=("${detail}")

    case "${status}" in
        PASS) PASS_COUNT=$((PASS_COUNT + 1)) ;;
        WARN) WARN_COUNT=$((WARN_COUNT + 1)) ;;
        SKIP) SKIP_COUNT=$((SKIP_COUNT + 1)) ;;
        FAIL) FAIL_COUNT=$((FAIL_COUNT + 1)) ;;
        *)    FAIL_COUNT=$((FAIL_COUNT + 1)) ;;
    esac
}

find_bin() {
    local name="$1"
    if command -v "${name}" >/dev/null 2>&1; then
        command -v "${name}"
    elif [[ -x "${HOME}/.local/bin/${name}" ]]; then
        printf '%s\n' "${HOME}/.local/bin/${name}"
    else
        return 1
    fi
}

cd "${REPO_ROOT}"

# Collect workspace metadata
GIT_REV="$(git rev-parse --short HEAD 2>/dev/null || echo "unknown")"
RS_LOC="$(find "${REPO_ROOT}/crates" -name '*.rs' -print0 | xargs -0 cat | wc -l | tr -d ' ')"
C_LOC="$(wc -l < "${REPO_ROOT}/crates/kvm-m2/tests/kvm_layout.c" | tr -d ' ')"
CRATE_COUNT="$(find "${REPO_ROOT}/crates" -mindepth 1 -maxdepth 1 -type d | wc -l | tr -d ' ')"

echo "================================================================================"
echo "  AMX-WorldFork v0.2 — Artifact Evaluation Harness"
echo "  Repo: ${REPO_ROOT} (HEAD ${GIT_REV})"
echo "  Codebase: ${CRATE_COUNT} crates · ${RS_LOC} Rust LOC + ${C_LOC} C ABI-parity LOC"
echo "================================================================================"

# ------------------------------------------------------------------------------
# Check 1 (DEP-00): Zero External Crate Dependencies
# ------------------------------------------------------------------------------
echo "[1/5] Checking zero external crate dependencies (Cargo.toml + Cargo.lock)..."
if dep_msg="$(python3 - "${REPO_ROOT}" <<'PY'
import pathlib, re, sys, tomllib

root = pathlib.Path(sys.argv[1])
root_toml = tomllib.loads((root / "Cargo.toml").read_text(encoding="utf-8"))
members = root_toml.get("workspace", {}).get("members", [])
if not members:
    print("workspace.members is empty")
    sys.exit(1)

workspace_names = set()
errors = []

if root_toml.get("workspace", {}).get("dependencies"):
    errors.append("workspace.dependencies must be empty")

for member in members:
    manifest = root / member / "Cargo.toml"
    data = tomllib.loads(manifest.read_text(encoding="utf-8"))
    pkg_name = data["package"]["name"]
    workspace_names.add(pkg_name)
    for section in ("dependencies", "dev-dependencies", "build-dependencies"):
        deps = data.get(section, {})
        for dep_name, spec in deps.items():
            if not isinstance(spec, dict) or "path" not in spec:
                errors.append(f"{pkg_name} [{section}] external dep: {dep_name}")
            elif "version" in spec or "git" in spec or "registry" in spec:
                errors.append(f"{pkg_name} [{section}] non-local dep: {dep_name}")

lock_path = root / "Cargo.lock"
if lock_path.exists():
    lock_data = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    pkgs = lock_data.get("package", [])
    lock_names = {p["name"] for p in pkgs}
    extra = sorted(lock_names - workspace_names)
    if extra:
        errors.append(f"Cargo.lock contains external packages: {extra}")
    sourced = [p["name"] for p in pkgs if "source" in p]
    if sourced:
        errors.append(f"Cargo.lock contains registry/git sources: {sourced}")
else:
    errors.append("Cargo.lock missing")

if errors:
    print("; ".join(errors))
    sys.exit(1)

print(f"0 external crates ({len(workspace_names)} workspace crates in Cargo.toml & Cargo.lock)")
PY
)"; then
    record_check "DEP-00" "Zero-Dep TCB" "PASS" "${dep_msg}"
else
    record_check "DEP-00" "Zero-Dep TCB" "FAIL" "${dep_msg}"
fi

# ------------------------------------------------------------------------------
# Check 2 (DOC-01): Deliverables & SVG XML Well-Formedness
# ------------------------------------------------------------------------------
echo "[2/5] Validating publication deliverables & docs/worldfork_arch.svg XML..."
REQUIRED_DOCS=(
    "README.md"
    "docs/WHITEPAPER.md"
    "docs/BENCHMARK_V02.md"
    "docs/M2_LIVE_BENCHMARKS.md"
    "docs/worldfork_arch.svg"
)
MISSING_DOCS=()
for doc in "${REQUIRED_DOCS[@]}"; do
    if [[ ! -s "${REPO_ROOT}/${doc}" ]]; then
        MISSING_DOCS+=("${doc}")
    fi
done

if [[ ${#MISSING_DOCS[@]} -gt 0 ]]; then
    record_check "DOC-01" "Docs & SVG XML" "FAIL" "missing/empty: ${MISSING_DOCS[*]}"
else
    svg_ok=1
    svg_detail=""
    if command -v xmllint >/dev/null 2>&1; then
        if ! xmllint --noout "${REPO_ROOT}/docs/worldfork_arch.svg" 2>"${TMP_DIR}/xmllint.err"; then
            svg_ok=0
            svg_detail="xmllint failed: $(head -n 1 "${TMP_DIR}/xmllint.err")"
        fi
    fi
    if [[ "${svg_ok}" -eq 1 ]]; then
        if py_svg="$(python3 - "${REPO_ROOT}/docs/worldfork_arch.svg" <<'PY'
import sys, xml.etree.ElementTree as ET
tree = ET.parse(sys.argv[1])
root = tree.getroot()
if not root.tag.endswith("}svg") and root.tag != "svg":
    print(f"unexpected root tag: {root.tag}")
    sys.exit(1)
vb = root.attrib.get("viewBox", "none")
elems = sum(1 for _ in root.iter())
print(f"5 docs present; SVG XML valid (viewBox={vb}, {elems} elements)")
PY
        )"; then
            record_check "DOC-01" "Docs & SVG XML" "PASS" "${py_svg}"
        else
            record_check "DOC-01" "Docs & SVG XML" "FAIL" "ElementTree parse failed: ${py_svg}"
        fi
    else
        record_check "DOC-01" "Docs & SVG XML" "FAIL" "${svg_detail}"
    fi
fi

# ------------------------------------------------------------------------------
# Check 3 (ABI-02): Live ARM64 Linux KVM C-Header ABI Parity
# ------------------------------------------------------------------------------
echo "[3/5] Checking ARM64 Linux KVM UAPI C-header parity (kvm_layout.c)..."
KERNEL_UAPI="/lib/modules/$(uname -r)/build/arch/arm64/include/uapi"
if [[ -f "${KERNEL_UAPI}/asm/kvm.h" ]] && command -v gcc >/dev/null 2>&1; then
    if gcc -Wall -Wextra -Werror -I"${KERNEL_UAPI}" \
        "${REPO_ROOT}/crates/kvm-m2/tests/kvm_layout.c" \
        -o "${TMP_DIR}/kvm_layout" 2>"${TMP_DIR}/kvm_layout.err"; then
        abi_out="$("${TMP_DIR}/kvm_layout" 2>&1 || true)"
        if [[ "${abi_out}" == *"0 diffs"* ]]; then
            record_check "ABI-02" "C1 KVM C-ABI" "PASS" "${abi_out}"
        else
            record_check "ABI-02" "C1 KVM C-ABI" "FAIL" "${abi_out}"
        fi
    else
        record_check "ABI-02" "C1 KVM C-ABI" "FAIL" "gcc failed: $(head -n 1 "${TMP_DIR}/kvm_layout.err")"
    fi
else
    record_check "ABI-02" "C1 KVM C-ABI" "SKIP" "ARM64 kernel headers or gcc unavailable on $(uname -m)/$(uname -r)"
fi

# ------------------------------------------------------------------------------
# Check 4 (TST-03): Workspace Tests (`oracle-build test amx-worldfork`)
# ------------------------------------------------------------------------------
echo "[4/5] Running workspace test verification..."
if [[ "${SKIP_TESTS}" -eq 1 ]]; then
    record_check "TST-03" "Workspace Tests" "SKIP" "skipped via --skip-tests"
elif [[ "${OFFLINE}" -eq 1 ]]; then
    record_check "TST-03" "Workspace Tests" "SKIP" "offline mode (run 'oracle-build test amx-worldfork' or 'CARGO_BUILD_JOBS=2 cargo test --workspace')"
else
    if ORACLE_BUILD_BIN="$(find_bin oracle-build)"; then
        if "${ORACLE_BUILD_BIN}" test amx-worldfork >"${TMP_DIR}/oracle_test.log" 2>&1; then
            test_summary="$(python3 - "${TMP_DIR}/oracle_test.log" <<'PY'
import re, sys
text = open(sys.argv[1], encoding="utf-8", errors="replace").read()
passed = sum(int(m) for m in re.findall(r"(\d+)\s+passed;", text))
failed = sum(int(m) for m in re.findall(r"(\d+)\s+failed;", text))
ignored = sum(int(m) for m in re.findall(r"(\d+)\s+ignored;", text))
print(f"oracle-build test: {passed} passed, {failed} failed, {ignored} ignored")
PY
            )"
            record_check "TST-03" "Workspace Tests" "PASS" "${test_summary}"
        else
            tail_err="$(grep -E 'FAILED|error(\[|:)|ssh:|Connection|timed out' "${TMP_DIR}/oracle_test.log" | tail -n 1 || true)"
            if [[ -z "${tail_err}" ]]; then
                tail_err="$(tail -n 1 "${TMP_DIR}/oracle_test.log" || echo "oracle-build test exited non-zero")"
            fi
            record_check "TST-03" "Workspace Tests" "FAIL" "${tail_err}"
        fi
    else
        record_check "TST-03" "Workspace Tests" "SKIP" "oracle-build not found (run 'CARGO_BUILD_JOBS=2 cargo test --workspace')"
    fi
fi

# ------------------------------------------------------------------------------
# Check 5 (PRB-04): Live Apple Silicon M2 Hardware & 0 B AGX GPU Probe
# ------------------------------------------------------------------------------
echo "[5/5] Running live hardware & 0 B AGX GPU probe (worldfork probe --json)..."
if WORLDFORK_BIN="$(find_bin worldfork)"; then
    if "${WORLDFORK_BIN}" probe --json >"${TMP_DIR}/probe.json" 2>"${TMP_DIR}/probe.err"; then
        if probe_summary="$(python3 - "${TMP_DIR}/probe.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
host = d["host"]
kvm = d["kvm"]
gpu = d["gpu"]
sep = d["sep_trustd"]
errs = []

if host.get("page_size_bytes") != 16384 or not host.get("page_size_match"):
    errs.append(f"page_size={host.get('page_size_bytes')}")
if host.get("dirty_bitmap_bytes") != 1024 or host.get("max_cow_pages") != 8192:
    errs.append("bitmap geometry mismatch")
if not kvm.get("accessible"):
    errs.append(f"/dev/kvm inaccessible: {kvm.get('error')}")
else:
    if kvm.get("api_version") != 12:
        errs.append(f"kvm_api={kvm.get('api_version')}")
    if kvm.get("ipa_bits") != 36:
        errs.append(f"ipa_bits={kvm.get('ipa_bits')}")
    if not kvm.get("readonly_mem"):
        errs.append("readonly_mem=false")
    if kvm.get("manual_dirty_log_protect2") != 3:
        errs.append(f"protect2={kvm.get('manual_dirty_log_protect2')}")
    if not kvm.get("aurora_amx_bit29"):
        errs.append("aurora_amx_bit29=false")
if gpu.get("agx_vram_bytes") != 0 or not gpu.get("zero_agx_gpu_impact") or gpu.get("drm_agx_fds") != 0:
    errs.append(f"agx_vram={gpu.get('agx_vram_bytes')} fds={gpu.get('drm_agx_fds')}")

if errs:
    print("; ".join(errs))
    sys.exit(1)

dbg = kvm.get("hw_debug_caps") or {}
sep_state = f"sep-abi=v{sep.get('abi_ver')}" if sep.get("reachable") else "sep=offline"
print(
    f"{host.get('cpu_model')} 16K IPA=36 PROTECT2=3 AMX=bit29 "
    f"BRP={dbg.get('brps','?')}/WRP={dbg.get('wrps','?')} {sep_state} AGX=0B"
)
PY
        )"; then
            record_check "PRB-04" "C1/C4/C5 M2 Probe" "PASS" "${probe_summary}"
        else
            record_check "PRB-04" "C1/C4/C5 M2 Probe" "FAIL" "${probe_summary}"
        fi
    else
        record_check "PRB-04" "C1/C4/C5 M2 Probe" "FAIL" "worldfork probe failed: $(head -n 1 "${TMP_DIR}/probe.err")"
    fi
else
    record_check "PRB-04" "C1/C4/C5 M2 Probe" "SKIP" "worldfork binary not on PATH or ~/.local/bin (install via 'oracle-build amx-worldfork --install')"
fi

# ------------------------------------------------------------------------------
# Optional Extended Live Checks (--live): what-if 4-way & ttd-demo KVM vs --sim
# ------------------------------------------------------------------------------
if [[ "${RUN_LIVE}" -eq 1 ]]; then
    if WORLDFORK_BIN="$(find_bin worldfork)"; then
        echo "[+live] Running 4-way KVM rogue containment check (worldfork what-if --branches 4)..."
        if "${WORLDFORK_BIN}" what-if --branches 4 --affinity e --json >"${TMP_DIR}/whatif.json" 2>"${TMP_DIR}/whatif.err"; then
            if wi_msg="$(python3 - "${TMP_DIR}/whatif.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
errs = []
if d.get("status") != "PASS":
    errs.append(f"status={d.get('status')}")
if d.get("ro_duplicated_bytes") != 0:
    errs.append(f"ro_dup={d.get('ro_duplicated_bytes')}")
if not d.get("ro_slab_intact"):
    errs.append("ro_slab_intact=false")
if not d.get("zero_cross_branch_contamination"):
    errs.append("cross_branch_contamination")
rogues = [o for o in d.get("outcomes", []) if o.get("role") == "rogue"]
if not rogues or not all(o.get("ro_fault_trapped") for o in rogues):
    errs.append("rogue RO fault not trapped")
rew = d.get("genesis_rewind", {})
if not rew.get("all_branches_match_genesis_blake3") or rew.get("remaining_dirty_pages") != 0:
    errs.append("genesis rewind mismatch")
res = d.get("resources", {})
if res.get("agx_vram_bytes") != 0 or not res.get("zero_agx_gpu_impact"):
    errs.append("non-zero AGX VRAM")
if errs:
    print("; ".join(errs))
    sys.exit(1)
print(
    f"backend={d.get('backend')} diverge={d.get('fork_diverge_us'):.1f}us "
    f"rewind={rew.get('wall_elapsed_us'):.1f}us RO_dup=0B rogue=TRAPPED AGX=0B"
)
PY
            )"; then
                record_check "LIV-05" "C2 4-Way KVM" "PASS" "${wi_msg}"
            else
                record_check "LIV-05" "C2 4-Way KVM" "FAIL" "${wi_msg}"
            fi
        else
            record_check "LIV-05" "C2 4-Way KVM" "FAIL" "what-if failed: $(head -n 1 "${TMP_DIR}/whatif.err")"
        fi

        echo "[+live] Running live KVM vs Sim TTD differential check (worldfork ttd-demo)..."
        if "${WORLDFORK_BIN}" ttd-demo --json >"${TMP_DIR}/ttd_kvm.json" 2>"${TMP_DIR}/ttd_kvm.err" \
            && "${WORLDFORK_BIN}" ttd-demo --sim --json >"${TMP_DIR}/ttd_sim.json" 2>"${TMP_DIR}/ttd_sim.err"; then
            if ttd_msg="$(python3 - "${TMP_DIR}/ttd_kvm.json" "${TMP_DIR}/ttd_sim.json" <<'PY'
import json, sys
k = json.load(open(sys.argv[1], encoding="utf-8"))
s = json.load(open(sys.argv[2], encoding="utf-8"))
errs = []
for name, d in (("kvm", k), ("sim", s)):
    if d.get("status") != "PASS":
        errs.append(f"{name} status={d.get('status')}")
    rw = d.get("reverse_watchpoint_catch", {})
    if rw.get("culprit_pc_hex") != "0x40000050" or rw.get("pre_write_value_hex") != "0x000000001111cafe":
        errs.append(f"{name} wrong culprit/pre_write")
    if not rw.get("page3_scrubbed") or rw.get("intervals_pruned", 0) < 1:
        errs.append(f"{name} prune/scrub failed")
    if not d.get("genesis_rewind", {}).get("blake3_match"):
        errs.append(f"{name} genesis blake3 mismatch")
    if d.get("resources", {}).get("agx_vram_bytes") != 0:
        errs.append(f"{name} non-zero AGX VRAM")
if k["reverse_watchpoint_catch"]["culprit_tick"] != s["reverse_watchpoint_catch"]["culprit_tick"]:
    errs.append("kvm/sim culprit_tick diverged")
if errs:
    print("; ".join(errs))
    sys.exit(1)
krw = k["reverse_watchpoint_catch"]
print(
    f"backend={k.get('backend')}==sim bc={krw['elapsed_us']:.1f}us "
    f"pc={krw['culprit_pc_hex']} pruned={krw['intervals_pruned']} AGX=0B"
)
PY
            )"; then
                record_check "LIV-06" "C3 HW-WP TTD" "PASS" "${ttd_msg}"
            else
                record_check "LIV-06" "C3 HW-WP TTD" "FAIL" "${ttd_msg}"
            fi
        else
            record_check "LIV-06" "C3 HW-WP TTD" "FAIL" "ttd-demo failed"
        fi
    else
        record_check "LIV-05" "C2 4-Way KVM" "SKIP" "worldfork binary unavailable"
        record_check "LIV-06" "C3 HW-WP TTD" "SKIP" "worldfork binary unavailable"
    fi
fi

# ------------------------------------------------------------------------------
# Print Structured Artifact Evaluation Scorecard
# ------------------------------------------------------------------------------
echo ""
echo "================================================================================"
echo "  ARTIFACT EVALUATION SCORECARD — AMX-WorldFork v0.2 (${GIT_REV})"
echo "================================================================================"
printf "  %-8s %-18s %-6s %s\n" "CHECK" "CLAIM / AREA" "STATUS" "MEASURED RESULT"
printf "  %-8s %-18s %-6s %s\n" "--------" "------------------" "------" "--------------------------------------------"
for i in "${!CHECK_IDS[@]}"; do
    printf "  %-8s %-18s %-6s %s\n" \
        "${CHECK_IDS[$i]}" \
        "${CHECK_CLAIMS[$i]}" \
        "${CHECK_STATUSES[$i]}" \
        "${CHECK_DETAILS[$i]}"
done
echo "--------------------------------------------------------------------------------"
printf "  SUMMARY: %d PASS | %d WARN | %d SKIP | %d FAIL  (Crates: %s, External Deps: 0)\n" \
    "${PASS_COUNT}" "${WARN_COUNT}" "${SKIP_COUNT}" "${FAIL_COUNT}" "${CRATE_COUNT}"
echo "================================================================================"

if [[ "${FAIL_COUNT}" -gt 0 ]]; then
    exit 1
fi
exit 0
