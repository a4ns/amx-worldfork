//! `16 KiB`-aligned guest RAM slot manager separating `KVM_MEM_READONLY` shared
//! weight slabs from writable `KVM_MEM_LOG_DIRTY_PAGES` CoW guest RAM.
//!
//! Stock `linux-aurora 7.3` on Apple M2 has `# CONFIG_USERFAULTFD is not set` and native
//! `16 KiB` host/Stage-2 pages (`CONFIG_ARM64_16K_PAGES=y`). This module allocates
//! `16 KiB`-aligned anonymous `mmap` regions directly via POSIX syscalls (zero external
//! crates), enforces hardware `PROT_READ` + `KVM_MEM_READONLY` separation for shared
//! model weights (`0 B` duplication across forked worlds), and scrubs dirty CoW pages
//! with `explicit_bzero` before `madvise(MADV_DONTNEED)` on teardown/rewind.

use core::ffi::{c_int, c_long, c_void};
use core::fmt;
use core::ptr::{self, NonNull};
use std::sync::Arc;

use crate::bitmap::DirtyBitmap;
use crate::{
    IPA_COW_RAM_BASE, IPA_RO_WEIGHTS_BASE, KVM_MEM_LOG_DIRTY_PAGES, KVM_MEM_READONLY,
    MAX_COW_RAM_BYTES, MAX_RO_WEIGHT_BYTES, PAGE_SHIFT, PAGE_SIZE, SLOT_COW_RAM, SLOT_RO_WEIGHTS,
};

const PROT_READ: c_int = 0x1;
const PROT_WRITE: c_int = 0x2;
const MAP_PRIVATE: c_int = 0x02;
const MAP_ANONYMOUS: c_int = 0x20;
const MADV_DONTNEED: c_int = 4;
const SC_PAGESIZE: c_int = 30;

unsafe extern "C" {
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> c_int;
    fn mprotect(addr: *mut c_void, length: usize, prot: c_int) -> c_int;
    fn madvise(addr: *mut c_void, length: usize, advice: c_int) -> c_int;
    fn explicit_bzero(s: *mut c_void, n: usize);
    fn sysconf(name: c_int) -> c_long;
}

#[inline]
fn map_failed() -> *mut c_void {
    usize::MAX as *mut c_void
}

#[inline]
fn last_errno() -> i32 {
    std::io::Error::last_os_error()
        .raw_os_error()
        .unwrap_or(-1)
}

/// Queries the live OS page size via `sysconf(_SC_PAGESIZE)` (`16,384` on M2 Linux 7.3).
#[must_use]
pub fn host_page_size() -> usize {
    // SAFETY: `sysconf(_SC_PAGESIZE)` is thread-safe and has no pointer preconditions.
    let val = unsafe { sysconf(SC_PAGESIZE) };
    if val > 0 { val as usize } else { PAGE_SIZE }
}

/// Errors produced by guest RAM allocation, slot validation, and read/write isolation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArenaError {
    ZeroSize,
    UnalignedSize { size: usize },
    UnalignedGuestAddr { addr: u64 },
    AddressOverflow { addr: u64, size: u64 },
    CowCapacityExceeded { requested: usize, max: usize },
    ReadOnlyCapacityExceeded { requested: usize, max: usize },
    DuplicateSlot { slot: u32 },
    SlotOverlap { slot_a: u32, slot_b: u32 },
    OutOfBounds { offset: usize, len: usize, capacity: usize },
    PageOutOfBounds { page_idx: usize, page_count: usize },
    UnmappedGuestAddr { guest_phys_addr: u64, len: usize },
    ReadOnlyWriteFault { guest_phys_addr: u64 },
    MmapFailed { errno: i32 },
    MprotectFailed { errno: i32 },
    MadviseFailed { errno: i32 },
}

impl fmt::Display for ArenaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::ZeroSize => write!(f, "guest memory region size must be non-zero"),
            Self::UnalignedSize { size } => {
                write!(f, "region size {size} is not a multiple of {PAGE_SIZE}-byte page size")
            }
            Self::UnalignedGuestAddr { addr } => {
                write!(f, "guest physical address 0x{addr:x} is not 16 KiB-aligned")
            }
            Self::AddressOverflow { addr, size } => {
                write!(f, "guest physical range 0x{addr:x} + 0x{size:x} overflows u64")
            }
            Self::CowCapacityExceeded { requested, max } => {
                write!(f, "CoW RAM size {requested} exceeds 1 KiB bitmap limit ({max} bytes)")
            }
            Self::ReadOnlyCapacityExceeded { requested, max } => {
                write!(f, "read-only weight slab size {requested} exceeds limit ({max} bytes)")
            }
            Self::DuplicateSlot { slot } => write!(f, "duplicate KVM memory slot id {slot}"),
            Self::SlotOverlap { slot_a, slot_b } => {
                write!(f, "guest IPA overlap between KVM slots {slot_a} and {slot_b}")
            }
            Self::OutOfBounds { offset, len, capacity } => {
                write!(f, "access [{offset}..+{len}] exceeds slot capacity {capacity}")
            }
            Self::PageOutOfBounds { page_idx, page_count } => {
                write!(f, "page index {page_idx} out of bounds for {page_count}-page slot")
            }
            Self::UnmappedGuestAddr { guest_phys_addr, len } => {
                write!(f, "guest IPA range [0x{guest_phys_addr:x}..+{len}] is unmapped")
            }
            Self::ReadOnlyWriteFault { guest_phys_addr } => {
                write!(f, "write rejected at KVM_MEM_READONLY IPA 0x{guest_phys_addr:x}")
            }
            Self::MmapFailed { errno } => write!(f, "anonymous mmap failed (errno={errno})"),
            Self::MprotectFailed { errno } => write!(f, "mprotect(PROT_READ) failed (errno={errno})"),
            Self::MadviseFailed { errno } => {
                write!(f, "madvise(MADV_DONTNEED) failed (errno={errno})")
            }
        }
    }
}

impl std::error::Error for ArenaError {}

/// ABI-compatible descriptor mirroring Linux `struct kvm_userspace_memory_region`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvmSlotDescriptor {
    pub slot: u32,
    pub flags: u32,
    pub guest_phys_addr: u64,
    pub memory_size: u64,
    pub userspace_addr: u64,
}

impl KvmSlotDescriptor {
    /// Returns `true` if this slot enforces `KVM_MEM_READONLY`.
    #[inline]
    #[must_use]
    pub const fn is_readonly(&self) -> bool {
        (self.flags & KVM_MEM_READONLY) != 0
    }

    /// Returns `true` if this slot enables `KVM_MEM_LOG_DIRTY_PAGES`.
    #[inline]
    #[must_use]
    pub const fn logs_dirty_pages(&self) -> bool {
        (self.flags & KVM_MEM_LOG_DIRTY_PAGES) != 0
    }

    /// Exclusive guest physical end address, if representable in `u64`.
    #[inline]
    #[must_use]
    pub const fn guest_end(&self) -> Option<u64> {
        self.guest_phys_addr.checked_add(self.memory_size)
    }

    /// Returns `true` if two slot descriptors overlap in guest physical address space.
    #[inline]
    #[must_use]
    pub const fn overlaps(&self, other: &Self) -> bool {
        let (Some(self_end), Some(other_end)) = (self.guest_end(), other.guest_end()) else {
            return true;
        };
        self.guest_phys_addr < other_end && other.guest_phys_addr < self_end
    }
}

/// Owned `16 KiB`-aligned anonymous `mmap` allocation.
///
/// On Apple M2 (`16 KiB` host pages), a single `mmap` call is already `16 KiB`-aligned.
/// On `4 KiB` hosts (e.g., `oracle-nl` CI), falls back to over-mapping + trimming so
/// `16 KiB` alignment invariants hold universally.
pub(crate) struct AlignedMmap {
    ptr: NonNull<u8>,
    len: usize,
}

// SAFETY: `AlignedMmap` uniquely owns its anonymous mapping; `&self` / `&mut self`
// enforce standard Rust aliasing rules across threads.
unsafe impl Send for AlignedMmap {}
// SAFETY: Shared references only allow immutable reads unless externally synchronized.
unsafe impl Sync for AlignedMmap {}

impl AlignedMmap {
    pub(crate) fn new_zeroed(len: usize) -> Result<Self, ArenaError> {
        if len == 0 {
            return Err(ArenaError::ZeroSize);
        }
        if !len.is_multiple_of(PAGE_SIZE) {
            return Err(ArenaError::UnalignedSize { size: len });
        }

        // SAFETY: Anonymous private mapping with fd=-1, offset=0, non-zero length.
        let raw = unsafe {
            mmap(
                ptr::null_mut(),
                len,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if raw == map_failed() {
            return Err(ArenaError::MmapFailed { errno: last_errno() });
        }

        let raw_addr = raw as usize;
        if raw_addr.is_multiple_of(PAGE_SIZE) {
            let ptr = NonNull::new(raw.cast::<u8>())
                .ok_or(ArenaError::MmapFailed { errno: -1 })?;
            return Ok(Self { ptr, len });
        }

        // Fallback for non-16 KiB kernels (e.g., 4 KiB pages): unmap, over-allocate by
        // one 16 KiB page, align up, and trim leading/trailing host-page-aligned margins.
        // SAFETY: `raw` was just returned by `mmap` with length `len`.
        unsafe {
            let _ = munmap(raw, len);
        }

        let over_len = len
            .checked_add(PAGE_SIZE)
            .ok_or(ArenaError::MmapFailed { errno: 12 })?;
        // SAFETY: Valid anonymous private mmap request.
        let over = unsafe {
            mmap(
                ptr::null_mut(),
                over_len,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if over == map_failed() {
            return Err(ArenaError::MmapFailed { errno: last_errno() });
        }

        let over_addr = over as usize;
        let aligned_addr = over_addr.next_multiple_of(PAGE_SIZE);
        let prefix = aligned_addr - over_addr;
        let suffix = PAGE_SIZE - prefix;

        // SAFETY: `prefix` and `suffix` are multiples of the host page size and lie
        // strictly outside the retained `[over + prefix, over + prefix + len)` region.
        unsafe {
            let base_u8 = over.cast::<u8>();
            let aligned_u8 = base_u8.add(prefix);
            if prefix > 0 {
                let _ = munmap(over, prefix);
            }
            if suffix > 0 {
                let tail_u8 = aligned_u8.add(len);
                let _ = munmap(tail_u8.cast(), suffix);
            }
            let ptr = NonNull::new(aligned_u8)
                .ok_or(ArenaError::MmapFailed { errno: -1 })?;
            Ok(Self { ptr, len })
        }
    }

    pub(crate) fn protect_readonly(&mut self) -> Result<(), ArenaError> {
        // SAFETY: `self.ptr` is page-aligned and owns `self.len` mapped bytes.
        let rc = unsafe { mprotect(self.ptr.as_ptr().cast(), self.len, PROT_READ) };
        if rc != 0 {
            return Err(ArenaError::MprotectFailed { errno: last_errno() });
        }
        Ok(())
    }

    /// Explicitly zeroes `[start_page, start_page + page_count)` via `explicit_bzero`
    /// (preventing dead-store elimination) BEFORE releasing backing frames via
    /// `madvise(MADV_DONTNEED)`, leaving `0 B` plaintext residue in host/ZRAM pages.
    pub(crate) fn scrub_and_release_pages(
        &mut self,
        start_page: usize,
        page_count: usize,
    ) -> Result<(), ArenaError> {
        let total_pages = self.page_count();
        let end_page = start_page
            .checked_add(page_count)
            .ok_or(ArenaError::PageOutOfBounds {
                page_idx: start_page,
                page_count: total_pages,
            })?;
        if end_page > total_pages {
            return Err(ArenaError::PageOutOfBounds {
                page_idx: start_page,
                page_count: total_pages,
            });
        }
        if page_count == 0 {
            return Ok(());
        }

        let offset = start_page << PAGE_SHIFT;
        let byte_len = page_count << PAGE_SHIFT;

        // SAFETY: `[offset, offset + byte_len)` is within `[0, self.len)` and both
        // pointer and length are `16 KiB`-aligned (multiple of host page size).
        unsafe {
            let region = self.ptr.as_ptr().add(offset);
            explicit_bzero(region.cast(), byte_len);
            let rc = madvise(region.cast(), byte_len, MADV_DONTNEED);
            if rc != 0 {
                return Err(ArenaError::MadviseFailed { errno: last_errno() });
            }
        }
        Ok(())
    }

    #[inline]
    pub(crate) const fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub(crate) const fn byte_len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(crate) const fn page_count(&self) -> usize {
        self.len >> PAGE_SHIFT
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[u8] {
        // SAFETY: `self.ptr` owns `self.len` readable bytes for `&self`'s lifetime.
        unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[inline]
    pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `self.ptr` uniquely owns `self.len` bytes; callers never invoke this
        // after `protect_readonly()`.
        unsafe { core::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for AlignedMmap {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` with length `self.len` was allocated by `AlignedMmap::new_zeroed`.
        unsafe {
            let _ = munmap(self.ptr.as_ptr().cast(), self.len);
        }
    }
}

/// Shared hardware-`PROT_READ` / `KVM_MEM_READONLY` weight or read-only code slab.
///
/// Wrapped in [`Arc`] inside [`GuestMemoryArena`] so `N` forked VMs map the exact same
/// host virtual address and physical frames at **`0 B` duplicated RAM**.
pub struct ReadOnlyWeightSlab {
    mapping: AlignedMmap,
    payload_len: usize,
}

impl fmt::Debug for ReadOnlyWeightSlab {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReadOnlyWeightSlab")
            .field("host_addr", &format_args!("0x{:x}", self.host_addr()))
            .field("payload_len", &self.payload_len)
            .field("mapped_len", &self.mapped_len())
            .finish()
    }
}

impl ReadOnlyWeightSlab {
    /// Copies `weights` into a `16 KiB`-aligned anonymous mapping and seals it `PROT_READ`.
    pub fn from_bytes(weights: &[u8]) -> Result<Self, ArenaError> {
        if weights.is_empty() {
            return Err(ArenaError::ZeroSize);
        }
        if weights.len() > MAX_RO_WEIGHT_BYTES {
            return Err(ArenaError::ReadOnlyCapacityExceeded {
                requested: weights.len(),
                max: MAX_RO_WEIGHT_BYTES,
            });
        }
        let mapped_len = weights.len().next_multiple_of(PAGE_SIZE);
        let mut mapping = AlignedMmap::new_zeroed(mapped_len)?;
        mapping.as_mut_slice()[..weights.len()].copy_from_slice(weights);
        mapping.protect_readonly()?;
        Ok(Self {
            mapping,
            payload_len: weights.len(),
        })
    }

    /// Creates a `16 KiB`-aligned zero-initialized `PROT_READ` slab (for tests/placeholders).
    pub fn from_aligned_zeros(size_bytes: usize) -> Result<Self, ArenaError> {
        if size_bytes == 0 {
            return Err(ArenaError::ZeroSize);
        }
        if !size_bytes.is_multiple_of(PAGE_SIZE) {
            return Err(ArenaError::UnalignedSize { size: size_bytes });
        }
        if size_bytes > MAX_RO_WEIGHT_BYTES {
            return Err(ArenaError::ReadOnlyCapacityExceeded {
                requested: size_bytes,
                max: MAX_RO_WEIGHT_BYTES,
            });
        }
        let mut mapping = AlignedMmap::new_zeroed(size_bytes)?;
        mapping.protect_readonly()?;
        Ok(Self {
            mapping,
            payload_len: size_bytes,
        })
    }

    /// Logical weight payload bytes (excluding `16 KiB` tail padding).
    #[inline]
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.mapping.as_slice()[..self.payload_len]
    }

    /// Full `16 KiB`-aligned mapped region bytes (including zeroed tail padding).
    #[inline]
    #[must_use]
    pub fn as_mapped_bytes(&self) -> &[u8] {
        self.mapping.as_slice()
    }

    /// Host virtual address (`16 KiB`-aligned) for `kvm_userspace_memory_region::userspace_addr`.
    #[inline]
    #[must_use]
    pub fn host_addr(&self) -> u64 {
        self.mapping.as_ptr() as u64
    }

    /// Logical payload byte length.
    #[inline]
    #[must_use]
    pub const fn payload_len(&self) -> usize {
        self.payload_len
    }

    /// Full `16 KiB`-aligned mapped byte length.
    #[inline]
    #[must_use]
    pub const fn mapped_len(&self) -> usize {
        self.mapping.byte_len()
    }

    /// Number of `16 KiB` pages in this slab.
    #[inline]
    #[must_use]
    pub const fn page_count(&self) -> usize {
        self.mapping.page_count()
    }

    /// Builds a `KVM_MEM_READONLY` slot descriptor for `KVM_SET_USER_MEMORY_REGION`.
    pub fn kvm_slot_descriptor(
        &self,
        slot: u32,
        guest_phys_addr: u64,
    ) -> Result<KvmSlotDescriptor, ArenaError> {
        if !guest_phys_addr.is_multiple_of(PAGE_SIZE as u64) {
            return Err(ArenaError::UnalignedGuestAddr {
                addr: guest_phys_addr,
            });
        }
        let memory_size = self.mapped_len() as u64;
        if guest_phys_addr.checked_add(memory_size).is_none() {
            return Err(ArenaError::AddressOverflow {
                addr: guest_phys_addr,
                size: memory_size,
            });
        }
        Ok(KvmSlotDescriptor {
            slot,
            flags: KVM_MEM_READONLY,
            guest_phys_addr,
            memory_size,
            userspace_addr: self.host_addr(),
        })
    }
}

/// Writable `16 KiB`-aligned guest CoW RAM slot (`<= 128 MiB`) paired with its
/// `1 KiB` (`128 × u64`) [`DirtyBitmap`] for `KVM_MEM_LOG_DIRTY_PAGES`.
pub struct CowRamSlot {
    mapping: AlignedMmap,
    slot_id: u32,
    guest_phys_addr: u64,
    dirty: DirtyBitmap,
}

impl fmt::Debug for CowRamSlot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CowRamSlot")
            .field("slot_id", &self.slot_id)
            .field("guest_phys_addr", &format_args!("0x{:x}", self.guest_phys_addr))
            .field("host_addr", &format_args!("0x{:x}", self.host_addr()))
            .field("len", &self.len())
            .field("dirty_pages", &self.dirty.count_dirty())
            .finish()
    }
}

impl CowRamSlot {
    /// Allocates a mutable CoW RAM slot at the canonical M2 Slot 0 IPA (`0x4000_0000`).
    pub fn new(size_bytes: usize) -> Result<Self, ArenaError> {
        Self::with_layout(SLOT_COW_RAM, IPA_COW_RAM_BASE, size_bytes)
    }

    /// Allocates a mutable CoW RAM slot with explicit KVM slot ID and `16 KiB`-aligned IPA.
    pub fn with_layout(
        slot_id: u32,
        guest_phys_addr: u64,
        size_bytes: usize,
    ) -> Result<Self, ArenaError> {
        if size_bytes == 0 {
            return Err(ArenaError::ZeroSize);
        }
        if !size_bytes.is_multiple_of(PAGE_SIZE) {
            return Err(ArenaError::UnalignedSize { size: size_bytes });
        }
        if size_bytes > MAX_COW_RAM_BYTES {
            return Err(ArenaError::CowCapacityExceeded {
                requested: size_bytes,
                max: MAX_COW_RAM_BYTES,
            });
        }
        if !guest_phys_addr.is_multiple_of(PAGE_SIZE as u64) {
            return Err(ArenaError::UnalignedGuestAddr {
                addr: guest_phys_addr,
            });
        }
        if guest_phys_addr.checked_add(size_bytes as u64).is_none() {
            return Err(ArenaError::AddressOverflow {
                addr: guest_phys_addr,
                size: size_bytes as u64,
            });
        }

        let mapping = AlignedMmap::new_zeroed(size_bytes)?;
        Ok(Self {
            mapping,
            slot_id,
            guest_phys_addr,
            dirty: DirtyBitmap::new(),
        })
    }

    /// Returns the `KVM_MEM_LOG_DIRTY_PAGES` descriptor for `KVM_SET_USER_MEMORY_REGION`.
    #[inline]
    #[must_use]
    pub fn kvm_slot_descriptor(&self) -> KvmSlotDescriptor {
        KvmSlotDescriptor {
            slot: self.slot_id,
            flags: KVM_MEM_LOG_DIRTY_PAGES,
            guest_phys_addr: self.guest_phys_addr,
            memory_size: self.mapping.byte_len() as u64,
            userspace_addr: self.host_addr(),
        }
    }

    #[inline]
    #[must_use]
    pub const fn slot_id(&self) -> u32 {
        self.slot_id
    }

    #[inline]
    #[must_use]
    pub const fn guest_phys_addr(&self) -> u64 {
        self.guest_phys_addr
    }

    #[inline]
    #[must_use]
    pub fn host_addr(&self) -> u64 {
        self.mapping.as_ptr() as u64
    }

    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.mapping.byte_len()
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.mapping.byte_len() == 0
    }

    #[inline]
    #[must_use]
    pub const fn page_count(&self) -> usize {
        self.mapping.page_count()
    }

    #[inline]
    #[must_use]
    pub const fn dirty_bitmap(&self) -> &DirtyBitmap {
        &self.dirty
    }

    #[inline]
    pub const fn dirty_bitmap_mut(&mut self) -> &mut DirtyBitmap {
        &mut self.dirty
    }

    #[inline]
    pub fn clear_dirty_bitmap(&mut self) {
        self.dirty.clear_all();
    }

    /// Merges a hardware `KVM_GET_DIRTY_LOG` bitmap into this slot's dirty bitmap,
    /// masking out any bit indices beyond `self.page_count()`.
    #[inline]
    pub fn ingest_kvm_dirty_bitmap(&mut self, kvm_bitmap: &DirtyBitmap) {
        let mut masked = *kvm_bitmap;
        masked.mask_to_pages(self.page_count());
        self.dirty.union_with(&masked);
    }

    /// Immutable view of the full writable CoW guest RAM backing store.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        self.mapping.as_slice()
    }

    /// Reads an exact `16 KiB` guest page by index.
    pub fn read_page(&self, page_idx: usize) -> Result<&[u8; PAGE_SIZE], ArenaError> {
        if page_idx >= self.page_count() {
            return Err(ArenaError::PageOutOfBounds {
                page_idx,
                page_count: self.page_count(),
            });
        }
        let offset = page_idx << PAGE_SHIFT;
        let slice = &self.mapping.as_slice()[offset..(offset + PAGE_SIZE)];
        slice
            .try_into()
            .map_err(|_| ArenaError::PageOutOfBounds {
                page_idx,
                page_count: self.page_count(),
            })
    }

    /// Reads an arbitrary byte slice within the CoW RAM slot.
    pub fn read_bytes(&self, offset: usize, len: usize) -> Result<&[u8], ArenaError> {
        let end = offset.checked_add(len).ok_or(ArenaError::OutOfBounds {
            offset,
            len,
            capacity: self.len(),
        })?;
        if end > self.len() {
            return Err(ArenaError::OutOfBounds {
                offset,
                len,
                capacity: self.len(),
            });
        }
        Ok(&self.mapping.as_slice()[offset..end])
    }

    /// Writes an exact `16 KiB` guest page and marks its bit in the `1 KiB` dirty bitmap.
    pub fn write_page(&mut self, page_idx: usize, data: &[u8; PAGE_SIZE]) -> Result<(), ArenaError> {
        if page_idx >= self.page_count() {
            return Err(ArenaError::PageOutOfBounds {
                page_idx,
                page_count: self.page_count(),
            });
        }
        let offset = page_idx << PAGE_SHIFT;
        self.mapping.as_mut_slice()[offset..(offset + PAGE_SIZE)].copy_from_slice(data);
        self.dirty.set(page_idx);
        Ok(())
    }

    /// Writes `data` at `offset` and marks every touched `16 KiB` page in the dirty bitmap.
    pub fn write_bytes(&mut self, offset: usize, data: &[u8]) -> Result<(), ArenaError> {
        let end = offset
            .checked_add(data.len())
            .ok_or(ArenaError::OutOfBounds {
                offset,
                len: data.len(),
                capacity: self.len(),
            })?;
        if end > self.len() {
            return Err(ArenaError::OutOfBounds {
                offset,
                len: data.len(),
                capacity: self.len(),
            });
        }
        if !data.is_empty() {
            self.mapping.as_mut_slice()[offset..end].copy_from_slice(data);
            self.dirty.mark_byte_range(offset, data.len());
        }
        Ok(())
    }

    /// Mutable direct page access without setting a dirty bit (intended for snapshot
    /// restoration or KVM dirty-log sync that manages the dirty bitmap explicitly).
    pub fn page_mut_untracked(&mut self, page_idx: usize) -> Result<&mut [u8; PAGE_SIZE], ArenaError> {
        let page_count = self.page_count();
        if page_idx >= page_count {
            return Err(ArenaError::PageOutOfBounds {
                page_idx,
                page_count,
            });
        }
        let offset = page_idx << PAGE_SHIFT;
        let slice = &mut self.mapping.as_mut_slice()[offset..(offset + PAGE_SIZE)];
        slice
            .try_into()
            .map_err(|_| ArenaError::PageOutOfBounds {
                page_idx,
                page_count,
            })
    }

    /// Zero-scrubs (`explicit_bzero`) and releases (`MADV_DONTNEED`) a contiguous page run.
    pub(crate) fn scrub_and_release_pages(
        &mut self,
        start_page: usize,
        page_count: usize,
    ) -> Result<(), ArenaError> {
        self.mapping.scrub_and_release_pages(start_page, page_count)
    }

    /// Explicitly zero-fills (`explicit_bzero`) and `madvise(MADV_DONTNEED)`s ONLY dirty
    /// pages recorded in the `1 KiB` bitmap, leaving `0 B` residue and returning the
    /// number of shredded pages.
    pub fn shred_dirty_pages(&mut self) -> Result<usize, ArenaError> {
        let mut masked = self.dirty;
        masked.mask_to_pages(self.page_count());

        let mut shredded = 0usize;
        for run in masked.iter_runs() {
            self.mapping
                .scrub_and_release_pages(run.start_page, run.page_count)?;
            shredded += run.page_count;
        }
        self.dirty.clear_all();
        Ok(shredded)
    }

    /// Explicitly zero-fills and `MADV_DONTNEED`s the entire CoW slot.
    pub fn shred_all(&mut self) -> Result<(), ArenaError> {
        let pages = self.page_count();
        self.mapping.scrub_and_release_pages(0, pages)?;
        self.dirty.clear_all();
        Ok(())
    }
}

/// A shared [`ReadOnlyWeightSlab`] bound to a specific KVM slot ID and guest IPA.
#[derive(Clone, Debug)]
pub struct MappedReadOnlySlot {
    descriptor: KvmSlotDescriptor,
    slab: Arc<ReadOnlyWeightSlab>,
}

impl MappedReadOnlySlot {
    #[inline]
    #[must_use]
    pub const fn descriptor(&self) -> KvmSlotDescriptor {
        self.descriptor
    }

    #[inline]
    #[must_use]
    pub fn slab(&self) -> &Arc<ReadOnlyWeightSlab> {
        &self.slab
    }
}

/// Complete per-VM guest RAM slot manager cleanly separating:
/// - Slot 0 (`KVM_MEM_LOG_DIRTY_PAGES`): private writable `16 KiB` CoW RAM (`<= 128 MiB`)
/// - Slot 1+ (`KVM_MEM_READONLY`): `Arc`-shared read-only weight/code slabs (`0 B` dup RAM)
#[derive(Debug)]
pub struct GuestMemoryArena {
    cow_ram: CowRamSlot,
    readonly_slabs: Vec<MappedReadOnlySlot>,
}

impl GuestMemoryArena {
    /// Creates an arena with a canonical Slot 0 writable CoW RAM region at `0x4000_0000`.
    pub fn new(cow_ram_bytes: usize) -> Result<Self, ArenaError> {
        Ok(Self {
            cow_ram: CowRamSlot::new(cow_ram_bytes)?,
            readonly_slabs: Vec::new(),
        })
    }

    /// Creates an arena wrapping a custom-positioned [`CowRamSlot`].
    #[must_use]
    pub const fn with_cow_slot(cow_ram: CowRamSlot) -> Self {
        Self {
            cow_ram,
            readonly_slabs: Vec::new(),
        }
    }

    /// Attaches a shared `KVM_MEM_READONLY` weight/code slab after verifying unique slot ID
    /// and non-overlapping guest physical addresses against all existing slots.
    pub fn attach_readonly_slab(
        &mut self,
        slot_id: u32,
        guest_phys_addr: u64,
        slab: Arc<ReadOnlyWeightSlab>,
    ) -> Result<KvmSlotDescriptor, ArenaError> {
        let desc = slab.kvm_slot_descriptor(slot_id, guest_phys_addr)?;
        let cow_desc = self.cow_ram.kvm_slot_descriptor();

        if slot_id == cow_desc.slot {
            return Err(ArenaError::DuplicateSlot { slot: slot_id });
        }
        if desc.overlaps(&cow_desc) {
            return Err(ArenaError::SlotOverlap {
                slot_a: cow_desc.slot,
                slot_b: slot_id,
            });
        }
        for existing in &self.readonly_slabs {
            if existing.descriptor.slot == slot_id {
                return Err(ArenaError::DuplicateSlot { slot: slot_id });
            }
            if desc.overlaps(&existing.descriptor) {
                return Err(ArenaError::SlotOverlap {
                    slot_a: existing.descriptor.slot,
                    slot_b: slot_id,
                });
            }
        }

        self.readonly_slabs.push(MappedReadOnlySlot {
            descriptor: desc,
            slab,
        });
        Ok(desc)
    }

    /// Attaches a shared weight slab at the canonical M2 Slot 1 IPA (`0x8000_0000`).
    pub fn attach_default_weights(
        &mut self,
        slab: Arc<ReadOnlyWeightSlab>,
    ) -> Result<KvmSlotDescriptor, ArenaError> {
        self.attach_readonly_slab(SLOT_RO_WEIGHTS, IPA_RO_WEIGHTS_BASE, slab)
    }

    #[inline]
    #[must_use]
    pub const fn cow_ram(&self) -> &CowRamSlot {
        &self.cow_ram
    }

    #[inline]
    pub const fn cow_ram_mut(&mut self) -> &mut CowRamSlot {
        &mut self.cow_ram
    }

    #[inline]
    #[must_use]
    pub fn readonly_slots(&self) -> &[MappedReadOnlySlot] {
        &self.readonly_slabs
    }

    /// Returns all KVM memory slot descriptors (`KVM_MEM_LOG_DIRTY_PAGES` writable slot first,
    /// followed by all `KVM_MEM_READONLY` weight slabs) ready for `KVM_SET_USER_MEMORY_REGION`.
    #[must_use]
    pub fn kvm_slot_descriptors(&self) -> Vec<KvmSlotDescriptor> {
        let mut out = Vec::with_capacity(1 + self.readonly_slabs.len());
        out.push(self.cow_ram.kvm_slot_descriptor());
        for ro in &self.readonly_slabs {
            out.push(ro.descriptor);
        }
        out
    }

    /// Reads bytes from guest physical address space (either writable CoW RAM or RO slab).
    pub fn resolve_guest_read(
        &self,
        guest_phys_addr: u64,
        len: usize,
    ) -> Result<&[u8], ArenaError> {
        let req_end = guest_phys_addr
            .checked_add(len as u64)
            .ok_or(ArenaError::UnmappedGuestAddr {
                guest_phys_addr,
                len,
            })?;

        let cow_desc = self.cow_ram.kvm_slot_descriptor();
        if let Some(cow_end) = cow_desc.guest_end()
            && guest_phys_addr >= cow_desc.guest_phys_addr
            && req_end <= cow_end
        {
            let offset = (guest_phys_addr - cow_desc.guest_phys_addr) as usize;
            return self.cow_ram.read_bytes(offset, len);
        }

        for ro in &self.readonly_slabs {
            if let Some(ro_end) = ro.descriptor.guest_end()
                && guest_phys_addr >= ro.descriptor.guest_phys_addr
                && req_end <= ro_end
            {
                let offset = (guest_phys_addr - ro.descriptor.guest_phys_addr) as usize;
                return Ok(&ro.slab.as_mapped_bytes()[offset..(offset + len)]);
            }
        }

        Err(ArenaError::UnmappedGuestAddr {
            guest_phys_addr,
            len,
        })
    }

    /// Writes bytes to guest physical address space: succeeds ONLY inside the mutable CoW
    /// RAM slot (updating the `1 KiB` dirty bitmap) and rejects any write targeting a
    /// `KVM_MEM_READONLY` weight slab with [`ArenaError::ReadOnlyWriteFault`].
    pub fn resolve_guest_write(
        &mut self,
        guest_phys_addr: u64,
        data: &[u8],
    ) -> Result<(), ArenaError> {
        let req_end = guest_phys_addr
            .checked_add(data.len() as u64)
            .ok_or(ArenaError::UnmappedGuestAddr {
                guest_phys_addr,
                len: data.len(),
            })?;

        let cow_desc = self.cow_ram.kvm_slot_descriptor();
        if let Some(cow_end) = cow_desc.guest_end()
            && guest_phys_addr >= cow_desc.guest_phys_addr
            && req_end <= cow_end
        {
            let offset = (guest_phys_addr - cow_desc.guest_phys_addr) as usize;
            return self.cow_ram.write_bytes(offset, data);
        }

        for ro in &self.readonly_slabs {
            if let Some(ro_end) = ro.descriptor.guest_end() {
                let overlaps = if data.is_empty() {
                    guest_phys_addr >= ro.descriptor.guest_phys_addr && guest_phys_addr < ro_end
                } else {
                    guest_phys_addr < ro_end && ro.descriptor.guest_phys_addr < req_end
                };
                if overlaps {
                    return Err(ArenaError::ReadOnlyWriteFault { guest_phys_addr });
                }
            }
        }

        Err(ArenaError::UnmappedGuestAddr {
            guest_phys_addr,
            len: data.len(),
        })
    }

    /// Spawns a fresh pre-warmed VM memory shell with a zeroed `16 KiB`-aligned private CoW
    /// RAM slot and **`0 B`-duplicated** `Arc::clone` references to every `KVM_MEM_READONLY`
    /// weight slab.
    pub fn clone_shell_sharing_weights(&self) -> Result<Self, ArenaError> {
        let cow_ram = CowRamSlot::with_layout(
            self.cow_ram.slot_id(),
            self.cow_ram.guest_phys_addr(),
            self.cow_ram.len(),
        )?;
        Ok(Self {
            cow_ram,
            readonly_slabs: self.readonly_slabs.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocations_are_strictly_16kib_aligned_and_flagged() {
        let weights = Arc::new(
            ReadOnlyWeightSlab::from_bytes(&[0x5Au8; PAGE_SIZE + 137]).expect("RO slab"),
        );
        assert_eq!(weights.payload_len(), PAGE_SIZE + 137);
        assert_eq!(weights.mapped_len(), 2 * PAGE_SIZE);
        assert!((weights.host_addr() as usize).is_multiple_of(PAGE_SIZE));
        // Tail padding must remain zeroed.
        assert!(weights.as_mapped_bytes()[(PAGE_SIZE + 137)..].iter().all(|&b| b == 0));

        let mut arena = GuestMemoryArena::new(4 * PAGE_SIZE).expect("CoW arena");
        assert!((arena.cow_ram().host_addr() as usize).is_multiple_of(PAGE_SIZE));

        let ro_desc = arena
            .attach_default_weights(Arc::clone(&weights))
            .expect("attach weights");
        let descs = arena.kvm_slot_descriptors();
        assert_eq!(descs.len(), 2);

        // Slot 0: writable CoW RAM with KVM_MEM_LOG_DIRTY_PAGES only.
        assert_eq!(descs[0].slot, SLOT_COW_RAM);
        assert_eq!(descs[0].guest_phys_addr, IPA_COW_RAM_BASE);
        assert!(descs[0].logs_dirty_pages());
        assert!(!descs[0].is_readonly());

        // Slot 1: shared RO weights with KVM_MEM_READONLY only.
        assert_eq!(descs[1], ro_desc);
        assert_eq!(descs[1].slot, SLOT_RO_WEIGHTS);
        assert_eq!(descs[1].guest_phys_addr, IPA_RO_WEIGHTS_BASE);
        assert!(descs[1].is_readonly());
        assert!(!descs[1].logs_dirty_pages());
    }

    #[test]
    fn readonly_weight_slab_shared_zero_copy_and_write_isolated() {
        let mut payload = vec![0u8; 3 * PAGE_SIZE];
        for (i, byte) in payload.iter_mut().enumerate() {
            *byte = (i.wrapping_mul(31) & 0xFF) as u8;
        }
        let weights = Arc::new(ReadOnlyWeightSlab::from_bytes(&payload).expect("weights"));

        let mut parent = GuestMemoryArena::new(8 * PAGE_SIZE).expect("parent");
        parent
            .attach_default_weights(Arc::clone(&weights))
            .expect("attach");

        // Writing to KVM_MEM_READONLY IPA must fault cleanly.
        let err = parent
            .resolve_guest_write(IPA_RO_WEIGHTS_BASE + 64, &[0xFF; 16])
            .expect_err("write to RO weight slab must be rejected");
        assert_eq!(
            err,
            ArenaError::ReadOnlyWriteFault {
                guest_phys_addr: IPA_RO_WEIGHTS_BASE + 64
            }
        );

        // Reading RO weights works identically across parent and 4 cloned shells at same HVA.
        let parent_weight_ptr = parent.readonly_slots()[0].descriptor().userspace_addr;
        for _ in 0..4 {
            let shell = parent.clone_shell_sharing_weights().expect("clone shell");
            assert_eq!(
                shell.readonly_slots()[0].descriptor().userspace_addr,
                parent_weight_ptr
            );
            assert_ne!(shell.cow_ram().host_addr(), parent.cow_ram().host_addr());
            assert_eq!(
                shell
                    .resolve_guest_read(IPA_RO_WEIGHTS_BASE, payload.len())
                    .expect("read RO"),
                payload.as_slice()
            );
        }
    }

    #[test]
    fn slot_validation_rejects_overlap_duplicate_and_oversize() {
        assert_eq!(
            GuestMemoryArena::new(0).unwrap_err(),
            ArenaError::ZeroSize
        );
        assert_eq!(
            GuestMemoryArena::new(PAGE_SIZE + 1).unwrap_err(),
            ArenaError::UnalignedSize { size: PAGE_SIZE + 1 }
        );
        assert_eq!(
            GuestMemoryArena::new(MAX_COW_RAM_BYTES + PAGE_SIZE).unwrap_err(),
            ArenaError::CowCapacityExceeded {
                requested: MAX_COW_RAM_BYTES + PAGE_SIZE,
                max: MAX_COW_RAM_BYTES
            }
        );

        let mut arena = GuestMemoryArena::new(8 * PAGE_SIZE).expect("arena");
        let slab = Arc::new(ReadOnlyWeightSlab::from_aligned_zeros(2 * PAGE_SIZE).expect("slab"));

        // Duplicate slot 0 rejected.
        assert_eq!(
            arena
                .attach_readonly_slab(SLOT_COW_RAM, IPA_RO_WEIGHTS_BASE, Arc::clone(&slab))
                .unwrap_err(),
            ArenaError::DuplicateSlot { slot: SLOT_COW_RAM }
        );

        // Overlapping writable CoW IPA rejected.
        assert_eq!(
            arena
                .attach_readonly_slab(SLOT_RO_WEIGHTS, IPA_COW_RAM_BASE + PAGE_SIZE as u64, Arc::clone(&slab))
                .unwrap_err(),
            ArenaError::SlotOverlap {
                slot_a: SLOT_COW_RAM,
                slot_b: SLOT_RO_WEIGHTS
            }
        );

        // Unaligned IPA rejected.
        assert_eq!(
            arena
                .attach_readonly_slab(SLOT_RO_WEIGHTS, IPA_RO_WEIGHTS_BASE + 4096, slab)
                .unwrap_err(),
            ArenaError::UnalignedGuestAddr {
                addr: IPA_RO_WEIGHTS_BASE + 4096
            }
        );
    }

    #[test]
    fn shred_dirty_pages_zeroes_only_dirty_pages_leaving_clean_intact() {
        let mut arena = GuestMemoryArena::new(8 * PAGE_SIZE).expect("arena");
        // Populate page 1 (will stay clean after clearing bitmap).
        arena
            .cow_ram_mut()
            .write_bytes(PAGE_SIZE, &[0xCC; PAGE_SIZE])
            .expect("write page 1");
        arena.cow_ram_mut().clear_dirty_bitmap();

        // Dirty pages 3 and 4 with secret canary bytes.
        arena
            .cow_ram_mut()
            .write_bytes(3 * PAGE_SIZE, &[0xDE; 2 * PAGE_SIZE])
            .expect("write pages 3..5");
        assert_eq!(
            arena.cow_ram().dirty_bitmap().iter_dirty().collect::<Vec<_>>(),
            [3, 4]
        );

        let shredded = arena.cow_ram_mut().shred_dirty_pages().expect("shred");
        assert_eq!(shredded, 2);
        assert!(arena.cow_ram().dirty_bitmap().is_empty());

        // Dirty pages are strictly 0 B canary residue; untouched page 1 is intact.
        assert!(arena.cow_ram().read_page(3).expect("p3").iter().all(|&b| b == 0));
        assert!(arena.cow_ram().read_page(4).expect("p4").iter().all(|&b| b == 0));
        assert!(arena.cow_ram().read_page(1).expect("p1").iter().all(|&b| b == 0xCC));
    }
}
