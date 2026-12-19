//! `worldforkd` — Live F11 `amx-worldfork` Daemon, 4-Way KVM CoW Fork/Rewind Server,
//! Live GDB RSP TCP/UNIX TTD Server, and `10^7` KVM-AMX Canary-Leak Torture Harness.
//!
//! Hard invariants:
//! - Zero external crate dependencies (pure Rust `std` + workspace crates, `--offline` clean)
//! - Zero LLM weights
//! - Strictly `SEP_KEY_UNSEAL` / `SEP_KEY_SIGN` compatible BLAKE3 Merkle MAC sealing only
//! - Strictly `0 B` Apple AGX GPU VRAM impact (verified live via `/proc/self` + `aurora` sysfs)

pub mod amx_torture;
pub mod ctl_server;
pub mod gdb_server;
pub mod gpu_audit;
pub(crate) mod sys;
