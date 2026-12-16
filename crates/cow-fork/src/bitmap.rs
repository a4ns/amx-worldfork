//! `1 KiB` (`128 × u64`) L1-resident dirty-page bitmap for `128 MiB` of `16 KiB` guest pages.
//!
//! Layout matches Linux KVM's `KVM_GET_DIRTY_LOG` `unsigned long[]` buffer directly on
//! 64-bit little-endian ARM64 (`aarch64`): bit `p` corresponds to word `p >> 6`,
//! bit offset `p & 63`, representing guest `16 KiB` page `p` (`[p * 16384, (p + 1) * 16384)`).

use core::iter::FusedIterator;

use crate::{BITMAP_BYTES, BITMAP_WORDS, MAX_COW_PAGES, MAX_COW_RAM_BYTES, PAGE_SHIFT};

/// Exact `1 KiB` (`128 × u64`, `8,192` bits = `128 MiB` @ `16 KiB`/page) dirty-page bitmap.
///
/// Aligned to `64` bytes (`16` × 64-byte cache lines) so it stays hot in L1D and can be
/// handed directly to `KVM_GET_DIRTY_LOG` as `*mut u64`.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirtyBitmap {
    words: [u64; BITMAP_WORDS],
}

impl Default for DirtyBitmap {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl DirtyBitmap {
    /// Creates an all-clean (zeroed) `1 KiB` dirty bitmap.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            words: [0u64; BITMAP_WORDS],
        }
    }

    /// Creates an all-dirty bitmap with all `8,192` page bits set.
    #[inline]
    #[must_use]
    pub const fn full() -> Self {
        Self {
            words: [u64::MAX; BITMAP_WORDS],
        }
    }

    /// Wraps raw `[u64; 128]` words (e.g. captured from `KVM_GET_DIRTY_LOG`).
    #[inline]
    #[must_use]
    pub const fn from_words(words: [u64; BITMAP_WORDS]) -> Self {
        Self { words }
    }

    /// Decodes a `1,024`-byte little-endian raw bitmap buffer into `DirtyBitmap`.
    #[must_use]
    pub fn from_le_bytes(bytes: &[u8; BITMAP_BYTES]) -> Self {
        let mut words = [0u64; BITMAP_WORDS];
        let (chunks, _) = bytes.as_chunks::<8>();
        for (word, chunk) in words.iter_mut().zip(chunks) {
            *word = u64::from_le_bytes(*chunk);
        }
        Self { words }
    }

    /// Serializes this bitmap into a `1,024`-byte little-endian array.
    #[must_use]
    pub fn to_le_bytes(&self) -> [u8; BITMAP_BYTES] {
        let mut out = [0u8; BITMAP_BYTES];
        let (chunks, _) = out.as_chunks_mut::<8>();
        for (&word, chunk) in self.words.iter().zip(chunks) {
            *chunk = word.to_le_bytes();
        }
        out
    }

    /// Marks `page_idx` as dirty.
    ///
    /// # Panics
    /// Panics if `page_idx >= MAX_COW_PAGES` (`8,192`).
    #[inline]
    pub fn set(&mut self, page_idx: usize) {
        assert!(
            page_idx < MAX_COW_PAGES,
            "page_idx {page_idx} out of bounds for 1 KiB bitmap ({MAX_COW_PAGES} pages)"
        );
        self.words[page_idx >> 6] |= 1u64 << (page_idx & 63);
    }

    /// Marks `page_idx` as dirty if `< MAX_COW_PAGES`, returning `true` on success.
    #[inline]
    pub fn try_set(&mut self, page_idx: usize) -> bool {
        if page_idx >= MAX_COW_PAGES {
            return false;
        }
        self.words[page_idx >> 6] |= 1u64 << (page_idx & 63);
        true
    }

    /// Clears the dirty bit for `page_idx` (no-op if out of bounds).
    #[inline]
    pub fn clear(&mut self, page_idx: usize) {
        if page_idx < MAX_COW_PAGES {
            self.words[page_idx >> 6] &= !(1u64 << (page_idx & 63));
        }
    }

    /// Returns `true` if `page_idx` is in bounds and marked dirty.
    #[inline]
    #[must_use]
    pub fn is_set(&self, page_idx: usize) -> bool {
        if page_idx >= MAX_COW_PAGES {
            return false;
        }
        ((self.words[page_idx >> 6] >> (page_idx & 63)) & 1) != 0
    }

    /// Marks a contiguous range of `page_count` pages starting at `start_page` using
    /// word-level fills (clamped at `MAX_COW_PAGES`).
    #[inline]
    pub fn mark_range(&mut self, start_page: usize, page_count: usize) {
        if page_count == 0 || start_page >= MAX_COW_PAGES {
            return;
        }
        let end_page = start_page.saturating_add(page_count).min(MAX_COW_PAGES);
        let first_word = start_page >> 6;
        let last_word = (end_page - 1) >> 6;
        let start_bit = start_page & 63;
        let end_bit = end_page & 63;

        let first_mask = !0u64 << start_bit;
        let last_mask = if end_bit == 0 {
            u64::MAX
        } else {
            (1u64 << end_bit) - 1
        };

        if first_word == last_word {
            self.words[first_word] |= first_mask & last_mask;
        } else {
            self.words[first_word] |= first_mask;
            for word in &mut self.words[(first_word + 1)..last_word] {
                *word = u64::MAX;
            }
            self.words[last_word] |= last_mask;
        }
    }

    /// Marks every `16 KiB` page touched by `[byte_offset, byte_offset + byte_len)`.
    #[inline]
    pub fn mark_byte_range(&mut self, byte_offset: usize, byte_len: usize) {
        if byte_len == 0 || byte_offset >= MAX_COW_RAM_BYTES {
            return;
        }
        let start_page = byte_offset >> PAGE_SHIFT;
        let end_byte = byte_offset.saturating_add(byte_len).min(MAX_COW_RAM_BYTES);
        let end_page = (end_byte - 1) >> PAGE_SHIFT;
        self.mark_range(start_page, end_page - start_page + 1);
    }

    /// Clears all dirty bits at indices `>= page_count`.
    #[inline]
    pub fn mask_to_pages(&mut self, page_count: usize) {
        if page_count >= MAX_COW_PAGES {
            return;
        }
        let full_words = page_count >> 6;
        let rem_bits = page_count & 63;
        if rem_bits != 0 {
            self.words[full_words] &= (1u64 << rem_bits) - 1;
            for word in &mut self.words[(full_words + 1)..] {
                *word = 0;
            }
        } else {
            for word in &mut self.words[full_words..] {
                *word = 0;
            }
        }
    }

    /// Clears all `8,192` bits.
    #[inline]
    pub fn clear_all(&mut self) {
        self.words.fill(0);
    }

    /// In-place bitwise OR (`self |= other`).
    #[inline]
    pub fn union_with(&mut self, other: &Self) {
        for (dst, &src) in self.words.iter_mut().zip(other.words.iter()) {
            *dst |= src;
        }
    }

    /// In-place bitwise AND (`self &= other`).
    #[inline]
    pub fn intersect_with(&mut self, other: &Self) {
        for (dst, &src) in self.words.iter_mut().zip(other.words.iter()) {
            *dst &= src;
        }
    }

    /// In-place set difference (`self &= !other`).
    #[inline]
    pub fn difference_with(&mut self, other: &Self) {
        for (dst, &src) in self.words.iter_mut().zip(other.words.iter()) {
            *dst &= !src;
        }
    }

    /// Returns the total number of dirty pages set (`0..=8192`).
    #[inline]
    #[must_use]
    pub fn count_dirty(&self) -> usize {
        let mut total = 0usize;
        for &word in &self.words {
            total += word.count_ones() as usize;
        }
        total
    }

    /// Returns `true` if no pages are marked dirty.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        let mut acc = 0u64;
        for &word in &self.words {
            acc |= word;
        }
        acc == 0
    }

    /// Returns `true` if at least one page is marked dirty.
    #[inline]
    #[must_use]
    pub fn any(&self) -> bool {
        !self.is_empty()
    }

    /// Returns the lowest dirty page index, or `None` if empty.
    #[inline]
    #[must_use]
    pub fn first_dirty(&self) -> Option<usize> {
        for (word_idx, &word) in self.words.iter().enumerate() {
            if word != 0 {
                return Some((word_idx << 6) | (word.trailing_zeros() as usize));
            }
        }
        None
    }

    /// Shared view of the underlying `[u64; 128]` words.
    #[inline]
    #[must_use]
    pub const fn words(&self) -> &[u64; BITMAP_WORDS] {
        &self.words
    }

    /// Mutable view of the underlying `[u64; 128]` words.
    #[inline]
    pub const fn words_mut(&mut self) -> &mut [u64; BITMAP_WORDS] {
        &mut self.words
    }

    /// Raw const pointer to the `1 KiB` word buffer.
    #[inline]
    #[must_use]
    pub const fn as_u64_ptr(&self) -> *const u64 {
        self.words.as_ptr()
    }

    /// Raw mutable pointer suitable for `kvm_dirty_log::dirty_bitmap`.
    #[inline]
    pub const fn as_mut_u64_ptr(&mut self) -> *mut u64 {
        self.words.as_mut_ptr()
    }

    /// Visits every dirty page index in ascending order using branchless
    /// `trailing_zeros()` + `w &= w.wrapping_sub(1)` bit extraction.
    #[inline]
    pub fn for_each_dirty(&self, mut f: impl FnMut(usize)) {
        for (word_idx, &word) in self.words.iter().enumerate() {
            let base = word_idx << 6;
            let mut w = word;
            while w != 0 {
                let bit = w.trailing_zeros() as usize;
                f(base | bit);
                w &= w.wrapping_sub(1);
            }
        }
    }

    /// Returns a branchless `trailing_zeros()` iterator over dirty page indices in ascending order.
    #[inline]
    #[must_use]
    pub fn iter_dirty(&self) -> DirtyPageIter<'_> {
        DirtyPageIter {
            words: &self.words,
            word_idx: 0,
            current: self.words[0],
        }
    }

    /// Returns an iterator coalescing adjacent dirty pages into contiguous [`DirtyRun`] spans
    /// for batched `memcpy` or `madvise(MADV_DONTNEED)` syscalls.
    #[inline]
    #[must_use]
    pub fn iter_runs(&self) -> DirtyRunIter<'_> {
        DirtyRunIter::new(self)
    }
}

impl<'a> IntoIterator for &'a DirtyBitmap {
    type Item = usize;
    type IntoIter = DirtyPageIter<'a>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter_dirty()
    }
}

/// Ascending dirty-page index iterator using branchless `trailing_zeros()` and
/// lowest-set-bit clearing (`w &= w.wrapping_sub(1)`).
#[derive(Clone, Debug)]
pub struct DirtyPageIter<'a> {
    words: &'a [u64; BITMAP_WORDS],
    word_idx: usize,
    current: u64,
}

impl Iterator for DirtyPageIter<'_> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        while self.current == 0 {
            let next_idx = self.word_idx + 1;
            if next_idx >= BITMAP_WORDS {
                self.word_idx = BITMAP_WORDS;
                return None;
            }
            self.word_idx = next_idx;
            self.current = self.words[next_idx];
        }
        let bit = self.current.trailing_zeros() as usize;
        // Branchless clear of lowest set bit (AArch64 SUB + AND).
        self.current &= self.current.wrapping_sub(1);
        Some((self.word_idx << 6) | bit)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (0, Some(MAX_COW_PAGES))
    }
}

impl FusedIterator for DirtyPageIter<'_> {}

/// A contiguous run of dirty `16 KiB` pages `[start_page, start_page + page_count)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirtyRun {
    pub start_page: usize,
    pub page_count: usize,
}

impl DirtyRun {
    /// Byte offset of the start of this run inside the CoW RAM slot.
    #[inline]
    #[must_use]
    pub const fn byte_offset(self) -> usize {
        self.start_page << PAGE_SHIFT
    }

    /// Byte length of this run (`page_count * 16 KiB`).
    #[inline]
    #[must_use]
    pub const fn byte_len(self) -> usize {
        self.page_count << PAGE_SHIFT
    }
}

/// Iterator that coalesces consecutive dirty page indices into contiguous [`DirtyRun`] spans.
#[derive(Clone, Debug)]
pub struct DirtyRunIter<'a> {
    inner: DirtyPageIter<'a>,
    pending: Option<usize>,
}

impl<'a> DirtyRunIter<'a> {
    #[inline]
    fn new(bitmap: &'a DirtyBitmap) -> Self {
        let mut inner = bitmap.iter_dirty();
        let pending = inner.next();
        Self { inner, pending }
    }
}

impl Iterator for DirtyRunIter<'_> {
    type Item = DirtyRun;

    #[inline]
    fn next(&mut self) -> Option<DirtyRun> {
        let start = self.pending.take()?;
        let mut count = 1usize;
        for next_page in self.inner.by_ref() {
            if next_page == start + count {
                count += 1;
            } else {
                self.pending = Some(next_page);
                break;
            }
        }
        Some(DirtyRun {
            start_page: start,
            page_count: count,
        })
    }
}

impl FusedIterator for DirtyRunIter<'_> {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::PAGE_SIZE;

    #[test]
    fn layout_is_exact_1kib_128_words() {
        assert_eq!(core::mem::size_of::<DirtyBitmap>(), 1_024);
        assert_eq!(core::mem::align_of::<DirtyBitmap>(), 64);
        assert_eq!(DirtyBitmap::new().words().len(), 128);
        assert_eq!(MAX_COW_PAGES, 8_192);
        assert_eq!(MAX_COW_PAGES * PAGE_SIZE, 128 * 1024 * 1024);
    }

    #[test]
    fn empty_and_full_invariants() {
        let empty = DirtyBitmap::new();
        assert!(empty.is_empty());
        assert!(!empty.any());
        assert_eq!(empty.count_dirty(), 0);
        assert_eq!(empty.first_dirty(), None);
        assert_eq!(empty.iter_dirty().count(), 0);
        assert_eq!(empty.iter_runs().count(), 0);

        let full = DirtyBitmap::full();
        assert!(!full.is_empty());
        assert!(full.any());
        assert_eq!(full.count_dirty(), MAX_COW_PAGES);
        assert_eq!(full.first_dirty(), Some(0));
        assert_eq!(full.iter_dirty().count(), MAX_COW_PAGES);
        assert_eq!(full.iter_dirty().last(), Some(MAX_COW_PAGES - 1));
        assert_eq!(
            full.iter_runs().collect::<Vec<_>>(),
            [DirtyRun {
                start_page: 0,
                page_count: MAX_COW_PAGES
            }]
        );
    }

    #[test]
    fn boundary_bits_and_oob_handling() {
        let mut bm = DirtyBitmap::new();
        let boundaries = [0usize, 1, 62, 63, 64, 65, 127, 128, 4095, 4096, 8190, 8191];
        for &p in &boundaries {
            assert!(!bm.is_set(p));
            assert!(bm.try_set(p));
            assert!(bm.is_set(p));
        }
        assert!(!bm.try_set(MAX_COW_PAGES));
        assert!(!bm.try_set(usize::MAX));
        assert!(!bm.is_set(MAX_COW_PAGES));
        bm.clear(MAX_COW_PAGES);

        assert_eq!(bm.count_dirty(), boundaries.len());
        let collected: Vec<usize> = bm.iter_dirty().collect();
        assert_eq!(collected, boundaries);

        let mut via_callback = Vec::new();
        bm.for_each_dirty(|p| via_callback.push(p));
        assert_eq!(via_callback, boundaries);

        for &p in &boundaries {
            bm.clear(p);
            assert!(!bm.is_set(p));
        }
        assert!(bm.is_empty());
    }

    #[test]
    fn bit_exact_iterator_matches_reference_across_prng_patterns() {
        // Deterministic xorshift64 across all 128 words to verify every bit position.
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut words = [0u64; BITMAP_WORDS];
        for slot in &mut words {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            // Mix dense, sparse, and zero words.
            *slot = if (state & 3) == 0 { 0 } else { state };
        }
        let bm = DirtyBitmap::from_words(words);

        let mut expected = Vec::new();
        for page in 0..MAX_COW_PAGES {
            if bm.is_set(page) {
                expected.push(page);
            }
        }

        let iter_pages: Vec<usize> = bm.iter_dirty().collect();
        assert_eq!(iter_pages, expected);
        assert_eq!(bm.count_dirty(), expected.len());

        let mut cb_pages = Vec::new();
        bm.for_each_dirty(|p| cb_pages.push(p));
        assert_eq!(cb_pages, expected);

        // Verify FusedIterator returns None repeatedly after exhaustion.
        let mut it = bm.iter_dirty();
        for _ in 0..expected.len() {
            assert!(it.next().is_some());
        }
        assert_eq!(it.next(), None);
        assert_eq!(it.next(), None);

        // Verify byte round-trip preserves every bit identically.
        let raw = bm.to_le_bytes();
        assert_eq!(DirtyBitmap::from_le_bytes(&raw), bm);
    }

    #[test]
    fn dirty_runs_coalesce_across_word_boundaries() {
        let mut bm = DirtyBitmap::new();
        bm.mark_range(62, 4); // 62, 63, 64, 65 (crosses word 0 -> 1)
        bm.set(100);
        bm.mark_range(127, 66); // 127..193 (crosses word 1 -> 2 -> 3)
        bm.set(8191);

        let runs: Vec<DirtyRun> = bm.iter_runs().collect();
        assert_eq!(
            runs,
            [
                DirtyRun {
                    start_page: 62,
                    page_count: 4
                },
                DirtyRun {
                    start_page: 100,
                    page_count: 1
                },
                DirtyRun {
                    start_page: 127,
                    page_count: 66
                },
                DirtyRun {
                    start_page: 8191,
                    page_count: 1
                },
            ]
        );
        assert_eq!(runs[0].byte_offset(), 62 * PAGE_SIZE);
        assert_eq!(runs[0].byte_len(), 4 * PAGE_SIZE);
    }

    #[test]
    fn mark_range_mark_byte_range_mask_and_set_ops() {
        let mut a = DirtyBitmap::new();
        a.mark_byte_range(0, 0);
        assert!(a.is_empty());

        // Span across page 0 -> page 1 boundary (16383..16385).
        a.mark_byte_range(PAGE_SIZE - 1, 2);
        assert_eq!(a.iter_dirty().collect::<Vec<_>>(), [0, 1]);

        // Exact single page 2.
        a.mark_byte_range(2 * PAGE_SIZE, PAGE_SIZE);
        assert_eq!(a.iter_dirty().collect::<Vec<_>>(), [0, 1, 2]);

        // Range within one word and across multiple words.
        let mut b = DirtyBitmap::new();
        b.mark_range(1, 200);
        assert_eq!(b.count_dirty(), 200);
        assert!(!b.is_set(0));
        assert!(b.is_set(1));
        assert!(b.is_set(200));
        assert!(!b.is_set(201));

        // Set operations.
        let mut u = a;
        u.union_with(&b);
        assert_eq!(u.count_dirty(), 201); // 0..=200

        let mut inter = a;
        inter.intersect_with(&b);
        assert_eq!(inter.iter_dirty().collect::<Vec<_>>(), [1, 2]);

        let mut diff = u;
        diff.difference_with(&b);
        assert_eq!(diff.iter_dirty().collect::<Vec<_>>(), [0]);

        // mask_to_pages on exact word boundary and non-boundary.
        let mut m = DirtyBitmap::full();
        m.mask_to_pages(65);
        assert_eq!(m.count_dirty(), 65);
        assert!(m.is_set(64));
        assert!(!m.is_set(65));

        m.mask_to_pages(64);
        assert_eq!(m.count_dirty(), 64);
        assert!(m.is_set(63));
        assert!(!m.is_set(64));

        m.mask_to_pages(0);
        assert!(m.is_empty());
    }

    #[test]
    fn overflow_clamping_alternating_runs_and_mask_edge_cases() {
        // Overflowing mark_range and mark_byte_range must clamp safely at MAX_COW_PAGES without panic.
        let mut bm = DirtyBitmap::new();
        bm.mark_range(MAX_COW_PAGES - 3, usize::MAX);
        assert_eq!(
            bm.iter_dirty().collect::<Vec<_>>(),
            [MAX_COW_PAGES - 3, MAX_COW_PAGES - 2, MAX_COW_PAGES - 1]
        );
        bm.mark_range(MAX_COW_PAGES, 10);
        assert_eq!(bm.count_dirty(), 3);

        bm.clear_all();
        bm.mark_byte_range(crate::MAX_COW_RAM_BYTES - 10, usize::MAX);
        assert_eq!(bm.iter_dirty().collect::<Vec<_>>(), [MAX_COW_PAGES - 1]);
        bm.mark_byte_range(crate::MAX_COW_RAM_BYTES, 128);
        assert_eq!(bm.count_dirty(), 1);

        // Alternating every-other page produces exactly MAX_COW_PAGES / 2 single-page runs.
        let mut alt = DirtyBitmap::new();
        for p in (0..MAX_COW_PAGES).step_by(2) {
            alt.set(p);
        }
        assert_eq!(alt.count_dirty(), MAX_COW_PAGES / 2);
        let mut run_iter = alt.iter_runs();
        let runs: Vec<DirtyRun> = run_iter.by_ref().collect();
        assert_eq!(runs.len(), MAX_COW_PAGES / 2);
        assert!(runs.iter().all(|r| r.page_count == 1));
        assert_eq!(runs.first().expect("first").start_page, 0);
        assert_eq!(runs.last().expect("last").start_page, MAX_COW_PAGES - 2);
        // FusedIterator must keep returning None.
        assert_eq!(run_iter.next(), None);
        assert_eq!(run_iter.next(), None);

        // mask_to_pages edge values: >= MAX_COW_PAGES is a no-op; 1 keeps only bit 0.
        let mut m = DirtyBitmap::full();
        m.mask_to_pages(MAX_COW_PAGES);
        assert_eq!(m.count_dirty(), MAX_COW_PAGES);
        m.mask_to_pages(usize::MAX);
        assert_eq!(m.count_dirty(), MAX_COW_PAGES);
        m.mask_to_pages(1);
        assert_eq!(m.iter_dirty().collect::<Vec<_>>(), [0]);
    }
}
