//! Zero-`userfaultfd` `16 KiB` Stage-2 CoW Snapshot & `1 KiB` Dirty-Bitmap Engine.
//!
//! Designed for Apple Silicon M2 (`J415`) running stock `linux-aurora 7.3`
//! (`CONFIG_ARM64_16K_PAGES=y`, `CONFIG_KVM=y`, `# CONFIG_USERFAULTFD is not set`):
//!
//! - [`bitmap::DirtyBitmap`]: Exact `1 KiB` (`[u64; 128]`, `8,192` bits = `128 MiB`
//!   guest RAM at `16 KiB`/page, `16` × 64-byte cache lines) dirty-page bitmap with
//!   branchless `trailing_zeros()` scanning and contiguous run coalescing.
//! - [`arena::GuestMemoryArena`]: `16 KiB`-aligned anonymous `mmap` guest RAM slot
//!   manager separating shared hardware-`PROT_READ` / `KVM_MEM_READONLY` weight slabs
//!   (`0 B` duplicated RAM) from writable `KVM_MEM_LOG_DIRTY_PAGES` CoW RAM.
//! - [`snapshot::SnapshotTree`]: `<4 ms` incremental dirty-page rewind & pooled 4-way
//!   fork snapshot tree copying ONLY dirty `16 KiB` pages recorded in the `1 KiB`
//!   bitmap, with explicit `explicit_bzero` + `MADV_DONTNEED` zero-residue scrubbing.

pub mod arena;
pub mod bitmap;
pub mod snapshot;

/// Log2 of the Apple Silicon M2 `16 KiB` host & Stage-2 guest page size.
pub const PAGE_SHIFT: usize = 14;

/// Native `16 KiB` (`16,384` B) host and KVM Stage-2 page size on M2 Linux 7.3.
pub const PAGE_SIZE: usize = 1 << PAGE_SHIFT;

/// Number of `u64` words in the `1 KiB` L1-resident dirty bitmap (`128 × 8 B = 1,024 B`).
pub const BITMAP_WORDS: usize = 128;

/// Byte size of the `1 KiB` dirty bitmap (`16` × 64-byte cache lines).
pub const BITMAP_BYTES: usize = BITMAP_WORDS * core::mem::size_of::<u64>();

/// Maximum CoW guest pages tracked by one `1 KiB` dirty bitmap (`128 × 64 = 8,192`).
pub const MAX_COW_PAGES: usize = BITMAP_WORDS * 64;

/// Maximum mutable CoW guest RAM size covered by one `1 KiB` dirty bitmap (`128 MiB`).
pub const MAX_COW_RAM_BYTES: usize = MAX_COW_PAGES * PAGE_SIZE;

/// Maximum size of a single `KVM_MEM_READONLY` shared weight/code slab (`1 GiB`).
pub const MAX_RO_WEIGHT_BYTES: usize = 1024 * 1024 * 1024;

/// Number of parallel worlds in a 4-way `q-cell` speculative hive fork.
pub const MAX_FORK_WAYS: usize = 4;

/// Canonical 36-bit M2 guest IPA base for vGICv3 + `virtio-mmio` (`16 MiB`).
pub const IPA_MMIO_BASE: u64 = 0x0000_0000;

/// Canonical 36-bit M2 guest IPA base for Slot 0 mutable CoW RAM (`<= 128 MiB`).
pub const IPA_COW_RAM_BASE: u64 = 0x4000_0000;

/// Canonical 36-bit M2 guest IPA base for Slot 1 shared `KVM_MEM_READONLY` weights (`<= 1 GiB`).
pub const IPA_RO_WEIGHTS_BASE: u64 = 0x8000_0000;

/// Default KVM memory slot ID for mutable CoW guest RAM (`KVM_MEM_LOG_DIRTY_PAGES`).
pub const SLOT_COW_RAM: u32 = 0;

/// Default KVM memory slot ID for shared read-only model weights (`KVM_MEM_READONLY`).
pub const SLOT_RO_WEIGHTS: u32 = 1;

/// Linux `<linux/kvm.h>` `KVM_MEM_LOG_DIRTY_PAGES` (`1 << 0`).
pub const KVM_MEM_LOG_DIRTY_PAGES: u32 = 1 << 0;

/// Linux `<linux/kvm.h>` `KVM_MEM_READONLY` (`1 << 1`).
pub const KVM_MEM_READONLY: u32 = 1 << 1;

/// Linux `<linux/kvm.h>` `KVM_DIRTY_LOG_MANUAL_PROTECT_ENABLE` (`1 << 0`).
pub const KVM_DIRTY_LOG_MANUAL_PROTECT_ENABLE: u64 = 1 << 0;

/// Linux `<linux/kvm.h>` `KVM_DIRTY_LOG_INITIALLY_SET` (`1 << 1`).
pub const KVM_DIRTY_LOG_INITIALLY_SET: u64 = 1 << 1;

/// Combined `KVM_CAP_MANUAL_DIRTY_LOG_PROTECT2` enablement flags (`= 3`).
pub const KVM_DIRTY_LOG_MANUAL_PROTECT_FLAGS: u64 =
    KVM_DIRTY_LOG_MANUAL_PROTECT_ENABLE | KVM_DIRTY_LOG_INITIALLY_SET;

const _: () = {
    assert!(PAGE_SIZE == 16_384);
    assert!(BITMAP_WORDS == 128);
    assert!(BITMAP_BYTES == 1_024);
    assert!(MAX_COW_PAGES == 8_192);
    assert!(MAX_COW_RAM_BYTES == 128 * 1024 * 1024);
    assert!(core::mem::size_of::<bitmap::DirtyBitmap>() == BITMAP_BYTES);
    assert!(core::mem::align_of::<bitmap::DirtyBitmap>() == 64);
    assert!(core::mem::size_of::<arena::KvmSlotDescriptor>() == 32);
};

pub use arena::{
    ArenaError, CowRamSlot, GuestMemoryArena, KvmSlotDescriptor, MappedReadOnlySlot,
    ReadOnlyWeightSlab, host_page_size,
};
pub use bitmap::{DirtyBitmap, DirtyPageIter, DirtyRun, DirtyRunIter};
pub use snapshot::{
    DEFAULT_MAX_SNAPSHOT_NODES, DEFAULT_MAX_TOTAL_DELTA_BYTES, Fork4Result, ForkBatch, RewindStats,
    SnapshotError, SnapshotId, SnapshotMeta, SnapshotTree, WarmShellPool, WorldShell,
};
