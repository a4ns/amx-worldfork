//! Pure-Rust, zero-dependency, specification-exact BLAKE3 cryptographic hash,
//! keyed MAC, and KDF engine (`OUT_LEN = 32`, `KEY_LEN = 32`, `CHUNK_LEN = 1024`).
//!
//! Implements the official BLAKE3 v1.0 specification in safe Rust with:
//! - Standard unkeyed hashing ([`hash`], [`Hasher::new`])
//! - Native 256-bit keyed MAC mode ([`keyed_hash`], [`Hasher::new_keyed`])
//! - Domain-separated key derivation ([`derive_key`], [`Hasher::new_derive_key`])
//! - Extendable-output streaming ([`Hasher::finalize_xof`])
//! - Constant-time 32-byte digest comparison ([`ct_eq_32`])

/// Standard BLAKE3 digest length in bytes (`256` bits).
pub const OUT_LEN: usize = 32;

/// Standard BLAKE3 keyed-MAC key length in bytes (`256` bits).
pub const KEY_LEN: usize = 32;

/// BLAKE3 compression block length in bytes.
pub const BLOCK_LEN: usize = 64;

/// BLAKE3 internal tree chunk length in bytes.
pub const CHUNK_LEN: usize = 1024;

const CHUNK_START: u32 = 1 << 0;
const CHUNK_END: u32 = 1 << 1;
const PARENT: u32 = 1 << 2;
const ROOT: u32 = 1 << 3;
const KEYED_HASH: u32 = 1 << 4;
const DERIVE_KEY_CONTEXT: u32 = 1 << 5;
const DERIVE_KEY_MATERIAL: u32 = 1 << 6;

const IV: [u32; 8] = [
    0x6A09_E667,
    0xBB67_AE85,
    0x3C6E_F372,
    0xA54F_F53A,
    0x510E_527F,
    0x9B05_688C,
    0x1F83_D9AB,
    0x5BE0_CD19,
];

const MSG_PERMUTATION: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];

#[inline]
fn g(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(mx);
    state[d] = (state[d] ^ state[a]).rotate_right(16);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(12);
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(my);
    state[d] = (state[d] ^ state[a]).rotate_right(8);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(7);
}

#[inline]
fn round(state: &mut [u32; 16], m: &[u32; 16]) {
    // Column mix.
    g(state, 0, 4, 8, 12, m[0], m[1]);
    g(state, 1, 5, 9, 13, m[2], m[3]);
    g(state, 2, 6, 10, 14, m[4], m[5]);
    g(state, 3, 7, 11, 15, m[6], m[7]);
    // Diagonal mix.
    g(state, 0, 5, 10, 15, m[8], m[9]);
    g(state, 1, 6, 11, 12, m[10], m[11]);
    g(state, 2, 7, 8, 13, m[12], m[13]);
    g(state, 3, 4, 9, 14, m[14], m[15]);
}

#[inline]
fn permute(m: &mut [u32; 16]) {
    let mut permuted = [0u32; 16];
    for (slot, &src_idx) in permuted.iter_mut().zip(MSG_PERMUTATION.iter()) {
        *slot = m[src_idx];
    }
    *m = permuted;
}

fn compress(
    chaining_value: &[u32; 8],
    block_words: &[u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
) -> [u32; 16] {
    let mut state = [
        chaining_value[0],
        chaining_value[1],
        chaining_value[2],
        chaining_value[3],
        chaining_value[4],
        chaining_value[5],
        chaining_value[6],
        chaining_value[7],
        IV[0],
        IV[1],
        IV[2],
        IV[3],
        counter as u32,
        (counter >> 32) as u32,
        block_len,
        flags,
    ];
    let mut block = *block_words;

    round(&mut state, &block); // round 1
    permute(&mut block);
    round(&mut state, &block); // round 2
    permute(&mut block);
    round(&mut state, &block); // round 3
    permute(&mut block);
    round(&mut state, &block); // round 4
    permute(&mut block);
    round(&mut state, &block); // round 5
    permute(&mut block);
    round(&mut state, &block); // round 6
    permute(&mut block);
    round(&mut state, &block); // round 7

    for i in 0..8 {
        state[i] ^= state[i + 8];
        state[i + 8] ^= chaining_value[i];
    }
    state
}

#[inline]
fn first_8_words(compression_output: [u32; 16]) -> [u32; 8] {
    [
        compression_output[0],
        compression_output[1],
        compression_output[2],
        compression_output[3],
        compression_output[4],
        compression_output[5],
        compression_output[6],
        compression_output[7],
    ]
}

#[inline]
fn words_from_le_bytes<const N: usize>(bytes: &[u8]) -> [u32; N] {
    debug_assert_eq!(bytes.len(), N * 4);
    let mut words = [0u32; N];
    let (chunks, _) = bytes.as_chunks::<4>();
    for (word, chunk) in words.iter_mut().zip(chunks) {
        *word = u32::from_le_bytes(*chunk);
    }
    words
}

#[inline]
fn zeroize_u8_slice(buf: &mut [u8]) {
    for slot in buf {
        // SAFETY: `slot` is a valid, aligned, uniquely borrowed `&mut u8`.
        unsafe { core::ptr::write_volatile(slot, 0) };
    }
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
}

#[inline]
fn zeroize_u32_slice(buf: &mut [u32]) {
    for slot in buf {
        // SAFETY: `slot` is a valid, aligned, uniquely borrowed `&mut u32`.
        unsafe { core::ptr::write_volatile(slot, 0) };
    }
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
}

struct Output {
    input_chaining_value: [u32; 8],
    block_words: [u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
}

impl Drop for Output {
    fn drop(&mut self) {
        zeroize_u32_slice(&mut self.input_chaining_value);
        zeroize_u32_slice(&mut self.block_words);
        // SAFETY: Unique mutable references to plain integer fields.
        unsafe {
            core::ptr::write_volatile(&mut self.counter, 0);
            core::ptr::write_volatile(&mut self.block_len, 0);
            core::ptr::write_volatile(&mut self.flags, 0);
        }
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
}

impl Output {
    fn chaining_value(&self) -> [u32; 8] {
        first_8_words(compress(
            &self.input_chaining_value,
            &self.block_words,
            self.counter,
            self.block_len,
            self.flags,
        ))
    }

    fn root_output_bytes(&self, out_slice: &mut [u8]) {
        for (output_block_counter, out_block) in (0_u64..).zip(out_slice.chunks_mut(2 * OUT_LEN)) {
            let words = compress(
                &self.input_chaining_value,
                &self.block_words,
                output_block_counter,
                self.block_len,
                self.flags | ROOT,
            );
            for (word, out_word) in words.iter().zip(out_block.chunks_mut(4)) {
                let le = word.to_le_bytes();
                out_word.copy_from_slice(&le[..out_word.len()]);
            }
        }
    }
}

#[derive(Clone)]
struct ChunkState {
    chaining_value: [u32; 8],
    chunk_counter: u64,
    block: [u8; BLOCK_LEN],
    block_len: u8,
    blocks_compressed: u8,
    flags: u32,
}

impl ChunkState {
    fn new(key_words: [u32; 8], chunk_counter: u64, flags: u32) -> Self {
        Self {
            chaining_value: key_words,
            chunk_counter,
            block: [0u8; BLOCK_LEN],
            block_len: 0,
            blocks_compressed: 0,
            flags,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        BLOCK_LEN * usize::from(self.blocks_compressed) + usize::from(self.block_len)
    }

    #[inline]
    fn start_flag(&self) -> u32 {
        if self.blocks_compressed == 0 {
            CHUNK_START
        } else {
            0
        }
    }

    fn update(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            if usize::from(self.block_len) == BLOCK_LEN {
                let block_words = words_from_le_bytes::<16>(&self.block);
                self.chaining_value = first_8_words(compress(
                    &self.chaining_value,
                    &block_words,
                    self.chunk_counter,
                    BLOCK_LEN as u32,
                    self.flags | self.start_flag(),
                ));
                self.blocks_compressed += 1;
                self.block = [0u8; BLOCK_LEN];
                self.block_len = 0;
            }

            let want = BLOCK_LEN - usize::from(self.block_len);
            let take = want.min(input.len());
            let start = usize::from(self.block_len);
            self.block[start..(start + take)].copy_from_slice(&input[..take]);
            self.block_len += take as u8;
            input = &input[take..];
        }
    }

    fn output(&self) -> Output {
        let block_words = words_from_le_bytes::<16>(&self.block);
        Output {
            input_chaining_value: self.chaining_value,
            block_words,
            counter: self.chunk_counter,
            block_len: u32::from(self.block_len),
            flags: self.flags | self.start_flag() | CHUNK_END,
        }
    }

    fn zeroize(&mut self) {
        zeroize_u32_slice(&mut self.chaining_value);
        zeroize_u8_slice(&mut self.block);
        // SAFETY: Unique mutable references to plain integer fields.
        unsafe {
            core::ptr::write_volatile(&mut self.chunk_counter, 0);
            core::ptr::write_volatile(&mut self.block_len, 0);
            core::ptr::write_volatile(&mut self.blocks_compressed, 0);
            core::ptr::write_volatile(&mut self.flags, 0);
        }
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
}

impl Drop for ChunkState {
    fn drop(&mut self) {
        self.zeroize();
    }
}

fn parent_output(
    left_child_cv: [u32; 8],
    right_child_cv: [u32; 8],
    key_words: [u32; 8],
    flags: u32,
) -> Output {
    let mut block_words = [0u32; 16];
    block_words[..8].copy_from_slice(&left_child_cv);
    block_words[8..].copy_from_slice(&right_child_cv);
    Output {
        input_chaining_value: key_words,
        block_words,
        counter: 0,
        block_len: BLOCK_LEN as u32,
        flags: PARENT | flags,
    }
}

fn parent_cv(
    left_child_cv: [u32; 8],
    right_child_cv: [u32; 8],
    key_words: [u32; 8],
    flags: u32,
) -> [u32; 8] {
    parent_output(left_child_cv, right_child_cv, key_words, flags).chaining_value()
}

/// Incremental streaming BLAKE3 hasher supporting unkeyed, keyed-MAC, and KDF modes.
#[derive(Clone)]
pub struct Hasher {
    chunk_state: ChunkState,
    key_words: [u32; 8],
    cv_stack: [[u32; 8]; 54],
    cv_stack_len: u8,
    flags: u32,
}

impl Hasher {
    fn zeroize(&mut self) {
        self.chunk_state.zeroize();
        zeroize_u32_slice(&mut self.key_words);
        for cv in &mut self.cv_stack {
            zeroize_u32_slice(cv);
        }
        // SAFETY: Unique mutable references to plain integer fields.
        unsafe {
            core::ptr::write_volatile(&mut self.cv_stack_len, 0);
            core::ptr::write_volatile(&mut self.flags, 0);
        }
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
}

impl Drop for Hasher {
    fn drop(&mut self) {
        self.zeroize();
    }
}

impl Default for Hasher {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Hasher {
    fn new_internal(key_words: [u32; 8], flags: u32) -> Self {
        Self {
            chunk_state: ChunkState::new(key_words, 0, flags),
            key_words,
            cv_stack: [[0u32; 8]; 54],
            cv_stack_len: 0,
            flags,
        }
    }

    /// Creates a new unkeyed BLAKE3 hasher.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::new_internal(IV, 0)
    }

    /// Creates a new keyed BLAKE3 MAC hasher using a 32-byte secret key.
    #[inline]
    #[must_use]
    pub fn new_keyed(key: &[u8; KEY_LEN]) -> Self {
        let key_words = words_from_le_bytes::<8>(key);
        Self::new_internal(key_words, KEYED_HASH)
    }

    /// Creates a new domain-separated BLAKE3 KDF hasher for `context`.
    #[must_use]
    pub fn new_derive_key(context: &str) -> Self {
        let mut context_hasher = Self::new_internal(IV, DERIVE_KEY_CONTEXT);
        context_hasher.update(context.as_bytes());
        let context_key = context_hasher.finalize();
        let context_key_words = words_from_le_bytes::<8>(&context_key);
        Self::new_internal(context_key_words, DERIVE_KEY_MATERIAL)
    }

    fn push_stack(&mut self, cv: [u32; 8]) {
        self.cv_stack[usize::from(self.cv_stack_len)] = cv;
        self.cv_stack_len += 1;
    }

    fn pop_stack(&mut self) -> [u32; 8] {
        self.cv_stack_len -= 1;
        self.cv_stack[usize::from(self.cv_stack_len)]
    }

    fn add_chunk_chaining_value(&mut self, mut new_cv: [u32; 8], mut total_chunks: u64) {
        while (total_chunks & 1) == 0 {
            let left_cv = self.pop_stack();
            new_cv = parent_cv(left_cv, new_cv, self.key_words, self.flags);
            total_chunks >>= 1;
        }
        self.push_stack(new_cv);
    }

    /// Absorbs `input` bytes into the BLAKE3 tree state.
    pub fn update(&mut self, mut input: &[u8]) -> &mut Self {
        while !input.is_empty() {
            if self.chunk_state.len() == CHUNK_LEN {
                let chunk_cv = self.chunk_state.output().chaining_value();
                let total_chunks = self.chunk_state.chunk_counter + 1;
                self.add_chunk_chaining_value(chunk_cv, total_chunks);
                self.chunk_state = ChunkState::new(self.key_words, total_chunks, self.flags);
            }

            let want = CHUNK_LEN - self.chunk_state.len();
            let take = want.min(input.len());
            self.chunk_state.update(&input[..take]);
            input = &input[take..];
        }
        self
    }

    /// Finalizes and returns the standard 32-byte BLAKE3 digest without consuming `self`.
    #[must_use]
    pub fn finalize(&self) -> [u8; OUT_LEN] {
        let mut out = [0u8; OUT_LEN];
        self.finalize_xof(&mut out);
        out
    }

    /// Finalizes and fills `out_slice` with extendable BLAKE3 output bytes.
    pub fn finalize_xof(&self, out_slice: &mut [u8]) {
        let mut output = self.chunk_state.output();
        let mut parent_nodes_remaining = usize::from(self.cv_stack_len);
        while parent_nodes_remaining > 0 {
            parent_nodes_remaining -= 1;
            output = parent_output(
                self.cv_stack[parent_nodes_remaining],
                output.chaining_value(),
                self.key_words,
                self.flags,
            );
        }
        output.root_output_bytes(out_slice);
    }
}

/// Computes the standard 32-byte unkeyed BLAKE3 digest of `input`.
#[must_use]
pub fn hash(input: &[u8]) -> [u8; OUT_LEN] {
    let mut h = Hasher::new();
    h.update(input);
    h.finalize()
}

/// Computes a 32-byte keyed BLAKE3 MAC over `input` under `key`.
#[must_use]
pub fn keyed_hash(key: &[u8; KEY_LEN], input: &[u8]) -> [u8; OUT_LEN] {
    let mut h = Hasher::new_keyed(key);
    h.update(input);
    h.finalize()
}

/// Derives a 32-byte domain-separated subkey from `context` and `key_material`.
#[must_use]
pub fn derive_key(context: &str, key_material: &[u8]) -> [u8; OUT_LEN] {
    let mut h = Hasher::new_derive_key(context);
    h.update(key_material);
    h.finalize()
}

/// Constant-time equality comparison for 32-byte MACs and digests.
#[inline]
#[must_use]
pub fn ct_eq_32(a: &[u8; OUT_LEN], b: &[u8; OUT_LEN]) -> bool {
    let mut diff: u8 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    // Barrier prevents branch/short-circuit optimization on secret tag bytes.
    core::hint::black_box(diff) == 0
}

/// Lowercase hexadecimal encoding helper for digests and human-readable summaries.
#[must_use]
pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_input(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i % 251) as u8).collect()
    }

    #[test]
    fn official_blake3_vectors_unkeyed_keyed_and_kdf() {
        // Official BLAKE3 test_vectors.json (unkeyed: 0, 1, "abc", 64, 1024, 1025).
        assert_eq!(
            hex_encode(&hash(b"")),
            "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
        );
        assert_eq!(
            hex_encode(&hash(&test_input(1))),
            "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213"
        );
        assert_eq!(
            hex_encode(&hash(b"abc")),
            "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
        );
        assert_eq!(
            hex_encode(&hash(&test_input(64))),
            "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98"
        );
        assert_eq!(
            hex_encode(&hash(&test_input(1024))),
            "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7"
        );
        assert_eq!(
            hex_encode(&hash(&test_input(1025))),
            "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444"
        );

        // Official BLAKE3 test_vectors.json keyed_hash & derive_key (input_len = 0).
        let key = *b"whats the Elvish word for friend";
        let ctx = "BLAKE3 2019-12-27 16:29:52 test vectors context";
        assert_eq!(
            hex_encode(&keyed_hash(&key, b"")),
            "92b2b75604ed3c761f9d6f62392c8a9227ad0ea3f09573e783f1498a4ed60d26"
        );
        assert_eq!(
            hex_encode(&derive_key(ctx, b"")),
            "2cc39783c223154fea8dfb7c1b1660f2ac2dcbd1c1de8277b0b0dd39b7e50d7d"
        );
    }

    #[test]
    fn streaming_matches_oneshot_across_16kib_page_and_chunk_boundaries() {
        let page = test_input(16 * 1024);
        let expected_unkeyed = hash(&page);
        let key = *b"whats the Elvish word for friend";
        let expected_keyed = keyed_hash(&key, &page);
        let ctx = "BLAKE3 2019-12-27 16:29:52 test vectors context";
        let expected_kdf = derive_key(ctx, &page);

        for step in [1usize, 7, 63, 64, 65, 511, 1023, 1024, 1025, 4096] {
            let mut hu = Hasher::new();
            let mut hk = Hasher::new_keyed(&key);
            let mut hd = Hasher::new_derive_key(ctx);
            for chunk in page.chunks(step) {
                hu.update(chunk);
                hk.update(chunk);
                hd.update(chunk);
            }
            assert_eq!(hu.finalize(), expected_unkeyed, "unkeyed step={step}");
            assert_eq!(hk.finalize(), expected_keyed, "keyed step={step}");
            assert_eq!(hd.finalize(), expected_kdf, "kdf step={step}");
        }

        // Verify distinct modes are strictly domain-separated on identical input.
        assert_ne!(expected_unkeyed, expected_keyed);
        assert_ne!(expected_unkeyed, expected_kdf);
        assert_ne!(expected_keyed, expected_kdf);
    }

    #[test]
    fn keyed_mac_and_kdf_sensitivity_and_xof() {
        let key_a = *b"whats the Elvish word for friend";
        let mut key_b = key_a;
        key_b[31] ^= 0x01;

        let mac_a = keyed_hash(&key_a, b"f11-page-payload");
        let mac_b = keyed_hash(&key_b, b"f11-page-payload");
        assert!(!ct_eq_32(&mac_a, &mac_b));
        assert!(ct_eq_32(&mac_a, &mac_a));

        let k1 = derive_key("AMX-WorldFork F11 ctx A", &key_a);
        let k2 = derive_key("AMX-WorldFork F11 ctx B", &key_a);
        assert_ne!(k1, k2);

        // XOF first 32 bytes must match standard finalize().
        let mut h = Hasher::new_keyed(&key_a);
        h.update(&test_input(2050));
        let std32 = h.finalize();
        let mut xof96 = [0u8; 96];
        h.finalize_xof(&mut xof96);
        assert_eq!(&xof96[..32], &std32[..]);
        assert_ne!(&xof96[32..64], &std32[..]);
        assert_ne!(&xof96[64..96], &xof96[32..64]);
    }

    #[test]
    fn keyed_hasher_zeroizes_key_chunk_state_and_cv_stack_on_drop() {
        let secret_key = *b"super-secret-touchid-32b-mackey!";
        let mut h = Hasher::new_keyed(&secret_key);
        // Absorb > 2 chunks plus a partial block so key_words, chunk_state.block,
        // chunk_state.chaining_value, and cv_stack are all populated with non-zero state.
        h.update(&test_input(2 * CHUNK_LEN + 37));
        assert_ne!(h.key_words, [0u32; 8]);
        assert_ne!(h.chunk_state.chaining_value, [0u32; 8]);
        assert_ne!(h.chunk_state.block, [0u8; BLOCK_LEN]);
        assert!(h.cv_stack_len > 0);
        assert_ne!(h.cv_stack[0], [0u32; 8]);

        // Exercise the exact zeroization routine invoked by `Drop::drop`.
        h.zeroize();
        assert_eq!(h.key_words, [0u32; 8]);
        assert_eq!(h.chunk_state.chaining_value, [0u32; 8]);
        assert_eq!(h.chunk_state.block, [0u8; BLOCK_LEN]);
        assert_eq!(h.chunk_state.chunk_counter, 0);
        assert_eq!(h.chunk_state.block_len, 0);
        assert_eq!(h.chunk_state.blocks_compressed, 0);
        assert_eq!(h.chunk_state.flags, 0);
        assert!(h.cv_stack.iter().all(|cv| *cv == [0u32; 8]));
        assert_eq!(h.cv_stack_len, 0);
        assert_eq!(h.flags, 0);
    }
}
