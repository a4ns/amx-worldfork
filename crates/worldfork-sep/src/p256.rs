//! Pure-safe NIST P-256 (secp256r1) cryptographic ECDSA signature verification.
//!
//! Zero external dependencies. Used by [`crate::SnapshotAttestationBridge`] to
//! cryptographically verify Apple Silicon SEP Touch-ID P-256 ECDSA DER signatures
//! returned by `/run/sep-trustd/sock` (`OP_SIGN_OUTCOME`, `SEP_KEY_SIGN`).

use core::fmt;

/// Uncompressed SEC1 P-256 public key length (`0x04 || X[32] || Y[32]`).
pub const P256_PUBKEY_LEN: usize = 65;

/// Maximum canonical ASN.1 DER ECDSA P-256 signature length (`72 B`).
pub const P256_DER_SIG_MAX: usize = 72;

/// Little-endian 256-bit unsigned integer (`limbs[0]` is least significant).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
struct U256([u64; 4]);

// NIST P-256 field prime p = 2^256 - 2^224 + 2^192 + 2^96 - 1
const P256_P: U256 = U256([
    0xffff_ffff_ffff_ffff,
    0x0000_0000_ffff_ffff,
    0x0000_0000_0000_0000,
    0xffff_ffff_0000_0001,
]);

// Curve parameter b: y^2 = x^3 - 3x + b (mod p)
const P256_B: U256 = U256([
    0x3bce_3c3e_27d2_604b,
    0x651d_06b0_cc53_b0f6,
    0xb3eb_bd55_7698_86bc,
    0x5ac6_35d8_aa3a_93e7,
]);

// Curve order n
const P256_N: U256 = U256([
    0xf3b9_cac2_fc63_2551,
    0xbce6_faad_a717_9e84,
    0xffff_ffff_ffff_ffff,
    0xffff_ffff_0000_0000,
]);

// Generator point G = (G_x, G_y)
const P256_GX: U256 = U256([
    0xf4a1_3945_d898_c296,
    0x7703_7d81_2deb_33a0,
    0xf8bc_e6e5_63a4_40f2,
    0x6b17_d1f2_e12c_4247,
]);

const P256_GY: U256 = U256([
    0xcbb6_4068_37bf_51f5,
    0x2bce_3357_6b31_5ece,
    0x8ee7_eb4a_7c0f_9e16,
    0x4fe3_42e2_fe1a_7f9b,
]);

const U256_ZERO: U256 = U256([0, 0, 0, 0]);
const U256_ONE: U256 = U256([1, 0, 0, 0]);

const P256_P_MINUS_2: U256 = U256([
    0xffff_ffff_ffff_fffd,
    0x0000_0000_ffff_ffff,
    0x0000_0000_0000_0000,
    0xffff_ffff_0000_0001,
]);

const P256_N_MINUS_2: U256 = U256([
    0xf3b9_cac2_fc63_254f,
    0xbce6_faad_a717_9e84,
    0xffff_ffff_ffff_ffff,
    0xffff_ffff_0000_0000,
]);

/// Montgomery parameters for an odd 256-bit prime modulus `m`.
#[derive(Clone, Copy)]
struct MontMod {
    m: U256,
    /// `-m^{-1} mod 2^64`
    m_prime: u64,
    /// `R^2 mod m`, where `R = 2^256`
    r2: U256,
    /// `R mod m` (Montgomery representation of `1`)
    one_mont: U256,
}

const fn compute_m_prime(m0: u64) -> u64 {
    let mut inv = 1u64;
    let mut i = 0;
    while i < 6 {
        inv = inv.wrapping_mul(2u64.wrapping_sub(m0.wrapping_mul(inv)));
        i += 1;
    }
    inv.wrapping_neg()
}

const fn u256_ge(a: U256, b: U256) -> bool {
    let mut i = 4usize;
    while i > 0 {
        i -= 1;
        if a.0[i] > b.0[i] {
            return true;
        }
        if a.0[i] < b.0[i] {
            return false;
        }
    }
    true
}

const fn u256_is_zero(a: U256) -> bool {
    (a.0[0] | a.0[1] | a.0[2] | a.0[3]) == 0
}

const fn u256_sub_raw(a: U256, b: U256) -> (U256, bool) {
    let mut out = [0u64; 4];
    let mut borrow = false;
    let mut i = 0;
    while i < 4 {
        let (d1, b1) = a.0[i].overflowing_sub(b.0[i]);
        let (d2, b2) = d1.overflowing_sub(borrow as u64);
        out[i] = d2;
        borrow = b1 || b2;
        i += 1;
    }
    (U256(out), borrow)
}

const fn u256_add_mod(a: U256, b: U256, m: U256) -> U256 {
    let mut out = [0u64; 4];
    let mut carry = false;
    let mut i = 0;
    while i < 4 {
        let (s1, c1) = a.0[i].overflowing_add(b.0[i]);
        let (s2, c2) = s1.overflowing_add(carry as u64);
        out[i] = s2;
        carry = c1 || c2;
        i += 1;
    }
    let sum = U256(out);
    if carry || u256_ge(sum, m) {
        u256_sub_raw(sum, m).0
    } else {
        sum
    }
}

const fn u256_sub_mod(a: U256, b: U256, m: U256) -> U256 {
    let (diff, borrow) = u256_sub_raw(a, b);
    if borrow {
        let mut out = [0u64; 4];
        let mut carry = false;
        let mut i = 0;
        while i < 4 {
            let (s1, c1) = diff.0[i].overflowing_add(m.0[i]);
            let (s2, c2) = s1.overflowing_add(carry as u64);
            out[i] = s2;
            carry = c1 || c2;
            i += 1;
        }
        U256(out)
    } else {
        diff
    }
}

const fn compute_pow2_mod(bits: usize, m: U256) -> U256 {
    let mut cur = U256_ONE;
    let mut i = 0;
    while i < bits {
        cur = u256_add_mod(cur, cur, m);
        i += 1;
    }
    cur
}

const fn make_mont_mod(m: U256) -> MontMod {
    MontMod {
        m,
        m_prime: compute_m_prime(m.0[0]),
        r2: compute_pow2_mod(512, m),
        one_mont: compute_pow2_mod(256, m),
    }
}

const MONT_P: MontMod = make_mont_mod(P256_P);
const MONT_N: MontMod = make_mont_mod(P256_N);

impl MontMod {
    /// CIOS Montgomery multiplication: computes `a * b * R^{-1} mod m` for `a, b < m`.
    fn mul(&self, a: U256, b: U256) -> U256 {
        let mut t = [0u64; 5];
        for &a_limb in &a.0 {
            let ai = u128::from(a_limb);
            let mut carry: u128 = 0;
            for j in 0..4 {
                let prod = u128::from(t[j]) + ai * u128::from(b.0[j]) + carry;
                t[j] = prod as u64;
                carry = prod >> 64;
            }
            let hi = u128::from(t[4]) + carry;
            t[4] = hi as u64;
            let t5 = (hi >> 64) as u64;

            let u = u128::from(t[0].wrapping_mul(self.m_prime));
            let p0 = u128::from(t[0]) + u * u128::from(self.m.0[0]);
            debug_assert_eq!(p0 as u64, 0);
            let mut c2 = p0 >> 64;
            for j in 1..4 {
                let p = u128::from(t[j]) + u * u128::from(self.m.0[j]) + c2;
                t[j - 1] = p as u64;
                c2 = p >> 64;
            }
            let hi2 = u128::from(t[4]) + c2;
            t[3] = hi2 as u64;
            t[4] = t5 + ((hi2 >> 64) as u64);
        }
        let res = U256([t[0], t[1], t[2], t[3]]);
        if t[4] != 0 || u256_ge(res, self.m) {
            u256_sub_raw(res, self.m).0
        } else {
            res
        }
    }

    #[inline]
    fn encode_mont(&self, x: U256) -> U256 {
        self.mul(x, self.r2)
    }

    #[inline]
    fn decode_mont(&self, x: U256) -> U256 {
        self.mul(x, U256_ONE)
    }

    #[inline]
    fn add(&self, a: U256, b: U256) -> U256 {
        u256_add_mod(a, b, self.m)
    }

    #[inline]
    fn sub(&self, a: U256, b: U256) -> U256 {
        u256_sub_mod(a, b, self.m)
    }

    #[inline]
    fn double(&self, a: U256) -> U256 {
        self.add(a, a)
    }

    #[inline]
    fn sq(&self, a: U256) -> U256 {
        self.mul(a, a)
    }

    /// Computes `a^exp mod m` where `a` is already in Montgomery form.
    fn pow_mont(&self, a_mont: U256, exp: U256) -> U256 {
        let mut acc = self.one_mont;
        let mut base = a_mont;
        for limb in exp.0 {
            for bit in 0..64 {
                if ((limb >> bit) & 1) != 0 {
                    acc = self.mul(acc, base);
                }
                base = self.sq(base);
            }
        }
        acc
    }
}

impl U256 {
    fn from_be_bytes(bytes: &[u8; 32]) -> Self {
        let l3 = u64::from_be_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        let l2 = u64::from_be_bytes([
            bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
        ]);
        let l1 = u64::from_be_bytes([
            bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
        ]);
        let l0 = u64::from_be_bytes([
            bytes[24], bytes[25], bytes[26], bytes[27], bytes[28], bytes[29], bytes[30], bytes[31],
        ]);
        Self([l0, l1, l2, l3])
    }

    #[cfg(test)]
    fn to_be_bytes(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        out[0..8].copy_from_slice(&self.0[3].to_be_bytes());
        out[8..16].copy_from_slice(&self.0[2].to_be_bytes());
        out[16..24].copy_from_slice(&self.0[1].to_be_bytes());
        out[24..32].copy_from_slice(&self.0[0].to_be_bytes());
        out
    }

    #[inline]
    fn bit(&self, idx: usize) -> bool {
        ((self.0[idx >> 6] >> (idx & 63)) & 1) != 0
    }
}

#[inline]
fn copy_32(slice: &[u8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    out.copy_from_slice(slice);
    out
}

/// Jacobian projective point `(X : Y : Z)` in Montgomery coordinates over `F_p`.
/// Represents affine `(X / Z^2, Y / Z^3)`, or point at infinity when `Z == 0`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct JacPoint {
    x: U256,
    y: U256,
    z: U256,
}

impl JacPoint {
    const INFINITY: Self = Self {
        x: U256_ZERO,
        y: U256_ZERO,
        z: U256_ZERO,
    };

    fn from_affine(x: U256, y: U256) -> Self {
        Self {
            x: MONT_P.encode_mont(x),
            y: MONT_P.encode_mont(y),
            z: MONT_P.one_mont,
        }
    }

    #[inline]
    fn is_infinity(&self) -> bool {
        u256_is_zero(self.z)
    }

    /// Jacobian doubling on `y^2 = x^3 - 3x + b` (`a = -3` optimization).
    fn double(&self) -> Self {
        if self.is_infinity() || u256_is_zero(self.y) {
            return Self::INFINITY;
        }
        let f = &MONT_P;
        let delta = f.sq(self.z);
        let gamma = f.sq(self.y);
        let beta = f.mul(self.x, gamma);

        // alpha = 3 * (X - delta) * (X + delta)
        let x_minus_d = f.sub(self.x, delta);
        let x_plus_d = f.add(self.x, delta);
        let t = f.mul(x_minus_d, x_plus_d);
        let alpha = f.add(f.double(t), t);

        // X3 = alpha^2 - 8 * beta
        let beta2 = f.double(beta);
        let beta4 = f.double(beta2);
        let beta8 = f.double(beta4);
        let x3 = f.sub(f.sq(alpha), beta8);

        // Z3 = (Y + Z)^2 - gamma - delta
        let yz_sq = f.sq(f.add(self.y, self.z));
        let z3 = f.sub(f.sub(yz_sq, gamma), delta);

        // Y3 = alpha * (4 * beta - X3) - 8 * gamma^2
        let g2 = f.sq(gamma);
        let g2_8 = f.double(f.double(f.double(g2)));
        let y3 = f.sub(f.mul(alpha, f.sub(beta4, x3)), g2_8);

        Self {
            x: x3,
            y: y3,
            z: z3,
        }
    }

    /// General Jacobian point addition handling infinity, `P == Q`, and `P == -Q`.
    fn add(&self, other: &Self) -> Self {
        if self.is_infinity() {
            return *other;
        }
        if other.is_infinity() {
            return *self;
        }
        let f = &MONT_P;
        let z1z1 = f.sq(self.z);
        let z2z2 = f.sq(other.z);
        let u1 = f.mul(self.x, z2z2);
        let u2 = f.mul(other.x, z1z1);
        let s1 = f.mul(self.y, f.mul(other.z, z2z2));
        let s2 = f.mul(other.y, f.mul(self.z, z1z1));

        let h = f.sub(u2, u1);
        let r_half = f.sub(s2, s1);
        if u256_is_zero(h) {
            if u256_is_zero(r_half) {
                return self.double();
            }
            return Self::INFINITY;
        }

        let r = f.double(r_half);
        let i = f.sq(f.double(h));
        let j = f.mul(h, i);
        let v = f.mul(u1, i);

        // X3 = r^2 - J - 2 * V
        let x3 = f.sub(f.sub(f.sq(r), j), f.double(v));
        // Y3 = r * (V - X3) - 2 * S1 * J
        let y3 = f.sub(f.mul(r, f.sub(v, x3)), f.double(f.mul(s1, j)));
        // Z3 = ((Z1 + Z2)^2 - Z1Z1 - Z2Z2) * H
        let z12_sq = f.sq(f.add(self.z, other.z));
        let z3 = f.mul(f.sub(f.sub(z12_sq, z1z1), z2z2), h);

        Self {
            x: x3,
            y: y3,
            z: z3,
        }
    }

    /// Scalar multiplication `scalar * self` via binary double-and-add.
    fn scalar_mul(&self, scalar: U256) -> Self {
        let mut acc = Self::INFINITY;
        for bit_idx in (0..256).rev() {
            acc = acc.double();
            if scalar.bit(bit_idx) {
                acc = acc.add(self);
            }
        }
        acc
    }

    /// Converts Jacobian `(X : Y : Z)` back to canonical affine `(x, y)`, or `None` if infinity.
    fn to_affine(self) -> Option<(U256, U256)> {
        if self.is_infinity() {
            return None;
        }
        let f = &MONT_P;
        let z_inv = f.pow_mont(self.z, P256_P_MINUS_2);
        let z_inv2 = f.sq(z_inv);
        let z_inv3 = f.mul(z_inv2, z_inv);
        let x = f.decode_mont(f.mul(self.x, z_inv2));
        let y = f.decode_mont(f.mul(self.y, z_inv3));
        Some((x, y))
    }
}

/// Errors produced during NIST P-256 public key, DER signature, or ECDSA verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum P256Error {
    InvalidPublicKey(&'static str),
    PointNotOnCurve,
    InvalidDerSignature(&'static str),
    SignatureVerificationFailed,
}

impl fmt::Display for P256Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPublicKey(msg) => write!(f, "invalid NIST P-256 public key: {msg}"),
            Self::PointNotOnCurve => write!(f, "public key point does not lie on NIST P-256"),
            Self::InvalidDerSignature(msg) => {
                write!(f, "invalid ASN.1 DER P-256 signature: {msg}")
            }
            Self::SignatureVerificationFailed => {
                write!(f, "NIST P-256 ECDSA cryptographic signature verification failed")
            }
        }
    }
}

impl std::error::Error for P256Error {}

/// Checks that `(x, y)` lies strictly in `(0, p)^2` and satisfies `y^2 = x^3 - 3x + b (mod p)`.
fn check_on_p256_curve(x: U256, y: U256) -> Result<(), P256Error> {
    if u256_is_zero(x) || u256_is_zero(y) || u256_ge(x, P256_P) || u256_ge(y, P256_P) {
        return Err(P256Error::InvalidPublicKey("coordinate outside 1..p"));
    }
    let f = &MONT_P;
    let xm = f.encode_mont(x);
    let ym = f.encode_mont(y);
    let bm = f.encode_mont(P256_B);

    let lhs = f.sq(ym);
    let x3 = f.mul(f.sq(xm), xm);
    let three_x = f.add(f.double(xm), xm);
    let rhs = f.add(f.sub(x3, three_x), bm);
    if lhs != rhs {
        return Err(P256Error::PointNotOnCurve);
    }
    Ok(())
}

/// Validates a 65-byte SEC1 uncompressed NIST P-256 public key (`0x04 || X || Y`)
/// including exact curve-equation membership `y^2 = x^3 - 3x + b (mod p)`.
pub fn validate_p256_pubkey(pubkey: &[u8; P256_PUBKEY_LEN]) -> Result<(), P256Error> {
    if pubkey[0] != 0x04 {
        return Err(P256Error::InvalidPublicKey(
            "expected SEC1 uncompressed 0x04 prefix",
        ));
    }
    let x = U256::from_be_bytes(&copy_32(&pubkey[1..33]));
    let y = U256::from_be_bytes(&copy_32(&pubkey[33..65]));
    check_on_p256_curve(x, y)
}

/// Strictly validates canonical ASN.1 DER encoding of a NIST P-256 ECDSA signature
/// (`SEQUENCE { INTEGER r, INTEGER s }`, `8..=72` bytes, `1 <= r, s < n`) and returns `(r, s)`.
pub fn parse_p256_der_signature(der: &[u8]) -> Result<([u8; 32], [u8; 32]), P256Error> {
    if der.len() < 8 || der.len() > P256_DER_SIG_MAX {
        return Err(P256Error::InvalidDerSignature(
            "DER signature length outside 8..=72 bytes",
        ));
    }
    if der[0] != 0x30 {
        return Err(P256Error::InvalidDerSignature(
            "missing ASN.1 SEQUENCE tag 0x30",
        ));
    }
    let seq_len = usize::from(der[1]);
    if seq_len >= 0x80 || seq_len + 2 != der.len() {
        return Err(P256Error::InvalidDerSignature(
            "non-canonical or mismatched SEQUENCE length",
        ));
    }
    let (r, next) = parse_der_scalar(der, 2)?;
    let (s, end) = parse_der_scalar(der, next)?;
    if end != der.len() {
        return Err(P256Error::InvalidDerSignature(
            "trailing bytes after ECDSA (r, s)",
        ));
    }
    Ok((r, s))
}

fn parse_der_scalar(der: &[u8], offset: usize) -> Result<([u8; 32], usize), P256Error> {
    if offset + 2 > der.len() || der[offset] != 0x02 {
        return Err(P256Error::InvalidDerSignature(
            "missing ASN.1 INTEGER tag 0x02",
        ));
    }
    let len = usize::from(der[offset + 1]);
    if len == 0 || len > 33 || offset + 2 + len > der.len() {
        return Err(P256Error::InvalidDerSignature(
            "invalid ASN.1 INTEGER length",
        ));
    }
    let raw = &der[offset + 2..offset + 2 + len];
    if (raw[0] & 0x80) != 0 {
        return Err(P256Error::InvalidDerSignature("negative ASN.1 INTEGER"));
    }
    let trimmed = if raw[0] == 0x00 {
        if raw.len() == 1 || (raw[1] & 0x80) == 0 {
            return Err(P256Error::InvalidDerSignature(
                "non-minimal leading zero in ASN.1 INTEGER",
            ));
        }
        &raw[1..]
    } else {
        raw
    };
    if trimmed.is_empty() || trimmed.len() > 32 {
        return Err(P256Error::InvalidDerSignature("scalar exceeds 32 bytes"));
    }
    let mut out = [0u8; 32];
    out[32 - trimmed.len()..].copy_from_slice(trimmed);
    let val = U256::from_be_bytes(&out);
    if u256_is_zero(val) || u256_ge(val, P256_N) {
        return Err(P256Error::InvalidDerSignature("ECDSA scalar outside 1..n"));
    }
    Ok((out, offset + 2 + len))
}

/// Cryptographically verifies a DER-encoded NIST P-256 ECDSA signature over a 32-byte digest
/// `digest_h` against a 65-byte uncompressed SEC1 public key `pubkey`.
pub fn verify_p256_ecdsa_der(
    pubkey: &[u8; P256_PUBKEY_LEN],
    digest_h: &[u8; 32],
    der_sig: &[u8],
) -> Result<(), P256Error> {
    validate_p256_pubkey(pubkey)?;
    let (r_bytes, s_bytes) = parse_p256_der_signature(der_sig)?;

    let r = U256::from_be_bytes(&r_bytes);
    let s = U256::from_be_bytes(&s_bytes);
    let mut z = U256::from_be_bytes(digest_h);
    if u256_ge(z, P256_N) {
        z = u256_sub_raw(z, P256_N).0;
    }

    let qx = U256::from_be_bytes(&copy_32(&pubkey[1..33]));
    let qy = U256::from_be_bytes(&copy_32(&pubkey[33..65]));

    // w = s^{-1} mod n
    let s_mont = MONT_N.encode_mont(s);
    let w_mont = MONT_N.pow_mont(s_mont, P256_N_MINUS_2);

    // u1 = z * w mod n, u2 = r * w mod n
    let u1 = MONT_N.decode_mont(MONT_N.mul(MONT_N.encode_mont(z), w_mont));
    let u2 = MONT_N.decode_mont(MONT_N.mul(MONT_N.encode_mont(r), w_mont));

    // R = u1 * G + u2 * Q
    let g = JacPoint::from_affine(P256_GX, P256_GY);
    let q = JacPoint::from_affine(qx, qy);
    let p1 = g.scalar_mul(u1);
    let p2 = q.scalar_mul(u2);
    let r_pt = p1.add(&p2);

    let Some((rx, _ry)) = r_pt.to_affine() else {
        return Err(P256Error::SignatureVerificationFailed);
    };
    let v = if u256_ge(rx, P256_N) {
        u256_sub_raw(rx, P256_N).0
    } else {
        rx
    };
    if v != r {
        return Err(P256Error::SignatureVerificationFailed);
    }
    Ok(())
}

/// Deterministic P-256 test-only keypair & ECDSA DER signer used strictly in unit tests.
#[cfg(test)]
pub(crate) mod test_signer {
    use super::*;

    pub(crate) fn pubkey_from_scalar(priv_be: &[u8; 32]) -> [u8; P256_PUBKEY_LEN] {
        let d = U256::from_be_bytes(priv_be);
        let g = JacPoint::from_affine(P256_GX, P256_GY);
        let (qx, qy) = g.scalar_mul(d).to_affine().expect("valid test private key");
        let mut out = [0u8; P256_PUBKEY_LEN];
        out[0] = 0x04;
        out[1..33].copy_from_slice(&qx.to_be_bytes());
        out[33..65].copy_from_slice(&qy.to_be_bytes());
        out
    }

    pub(crate) fn sign_der_with_nonce(
        priv_be: &[u8; 32],
        k_be: &[u8; 32],
        digest_h: &[u8; 32],
    ) -> Vec<u8> {
        let d = U256::from_be_bytes(priv_be);
        let k = U256::from_be_bytes(k_be);
        let mut z = U256::from_be_bytes(digest_h);
        if u256_ge(z, P256_N) {
            z = u256_sub_raw(z, P256_N).0;
        }

        let g = JacPoint::from_affine(P256_GX, P256_GY);
        let (rx, _) = g.scalar_mul(k).to_affine().expect("valid nonce");
        let r = if u256_ge(rx, P256_N) {
            u256_sub_raw(rx, P256_N).0
        } else {
            rx
        };

        let k_inv_m = MONT_N.pow_mont(MONT_N.encode_mont(k), P256_N_MINUS_2);
        let rd_m = MONT_N.mul(MONT_N.encode_mont(r), MONT_N.encode_mont(d));
        let z_plus_rd_m = MONT_N.add(MONT_N.encode_mont(z), rd_m);
        let s = MONT_N.decode_mont(MONT_N.mul(k_inv_m, z_plus_rd_m));
        assert!(!u256_is_zero(r) && !u256_is_zero(s), "degenerate test nonce");

        encode_der_sig(&r.to_be_bytes(), &s.to_be_bytes())
    }

    pub(crate) fn encode_der_sig(r: &[u8; 32], s: &[u8; 32]) -> Vec<u8> {
        let enc_int = |bytes: &[u8; 32]| -> Vec<u8> {
            let mut i = 0;
            while i < 31 && bytes[i] == 0 {
                i += 1;
            }
            let slice = &bytes[i..];
            let mut v = Vec::with_capacity(slice.len() + 3);
            v.push(0x02);
            if (slice[0] & 0x80) != 0 {
                v.push((slice.len() + 1) as u8);
                v.push(0x00);
            } else {
                v.push(slice.len() as u8);
            }
            v.extend_from_slice(slice);
            v
        };
        let r_enc = enc_int(r);
        let s_enc = enc_int(s);
        let mut out = Vec::with_capacity(2 + r_enc.len() + s_enc.len());
        out.push(0x30);
        out.push((r_enc.len() + s_enc.len()) as u8);
        out.extend_from_slice(&r_enc);
        out.extend_from_slice(&s_enc);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex_decode_32(hex: &str) -> [u8; 32] {
        assert_eq!(hex.len(), 64);
        let bytes = hex.as_bytes();
        let mut out = [0u8; 32];
        for i in 0..32 {
            let hi = (bytes[i * 2] as char).to_digit(16).expect("hex") as u8;
            let lo = (bytes[i * 2 + 1] as char).to_digit(16).expect("hex") as u8;
            out[i] = (hi << 4) | lo;
        }
        out
    }

    #[test]
    fn generator_on_curve_and_order_n_is_infinity() {
        check_on_p256_curve(P256_GX, P256_GY).expect("G must lie on NIST P-256");
        let g = JacPoint::from_affine(P256_GX, P256_GY);
        let ng = g.scalar_mul(P256_N);
        assert!(ng.is_infinity(), "n * G must equal point at infinity");
        let n_minus_1 = u256_sub_raw(P256_N, U256_ONE).0;
        let (x, y) = g.scalar_mul(n_minus_1).to_affine().expect("(n-1)*G affine");
        assert_eq!(x, P256_GX);
        assert_eq!(y, u256_sub_raw(P256_P, P256_GY).0);
    }

    #[test]
    fn rfc6979_appendix_a25_p256_sha256_official_vector() {
        // RFC 6979 Section A.2.5 — ECDSA, 256 bits (NIST P-256), SHA-256, message = "sample"
        let qx = hex_decode_32("60FED4BA255A9D31C961EB74C6356D68C049B8923B61FA6CE669622E60F29FB6");
        let qy = hex_decode_32("7903FE1008B8BC99A41AE9E95628BC64F2F1B20C2D7E9F5177A3C294D4462299");
        let mut pubkey = [0u8; P256_PUBKEY_LEN];
        pubkey[0] = 0x04;
        pubkey[1..33].copy_from_slice(&qx);
        pubkey[33..65].copy_from_slice(&qy);

        let r = hex_decode_32("EFD48B2AACB6A8FD1140DD9CD45E81D69D2C877B56AAF991C34D0EA84EAF3716");
        let s = hex_decode_32("F7CB1C942D657C41D436C7A1B6E29F65F3E900DBB9AFF4064DC4AB2F843ACDA8");
        let der = test_signer::encode_der_sig(&r, &s);
        // SHA-256("sample")
        let digest =
            hex_decode_32("af2bdbe1aa9b6ec1e2ade1d694f41fc71a831d0268e9891562113d8a62add1bf");

        verify_p256_ecdsa_der(&pubkey, &digest, &der)
            .expect("RFC 6979 A.2.5 official P-256 signature must verify");

        // Flip 1 bit in digest -> MUST fail.
        let mut bad_digest = digest;
        bad_digest[31] ^= 0x01;
        assert_eq!(
            verify_p256_ecdsa_der(&pubkey, &bad_digest, &der),
            Err(P256Error::SignatureVerificationFailed)
        );

        // Corrupt public key off curve -> MUST fail.
        let mut bad_pub = pubkey;
        bad_pub[64] ^= 0x01;
        assert_eq!(
            verify_p256_ecdsa_der(&bad_pub, &digest, &der),
            Err(P256Error::PointNotOnCurve)
        );

        // All-zero pubkey and 1-byte garbage signature -> MUST fail.
        assert!(matches!(
            verify_p256_ecdsa_der(&[0u8; P256_PUBKEY_LEN], &digest, &[0x00]),
            Err(P256Error::InvalidPublicKey(_))
        ));
        assert!(matches!(
            verify_p256_ecdsa_der(&pubkey, &digest, &[0x00]),
            Err(P256Error::InvalidDerSignature(_))
        ));
    }

    #[test]
    fn test_signer_roundtrip_and_non_canonical_der_rejection() {
        let priv_key = [0x11u8; 32];
        let nonce = [0x22u8; 32];
        let pubkey = test_signer::pubkey_from_scalar(&priv_key);
        let digest = crate::blake3::hash(b"amx-worldfork-f11-p256-test-digest");
        let der = test_signer::sign_der_with_nonce(&priv_key, &nonce, &digest);

        verify_p256_ecdsa_der(&pubkey, &digest, &der).expect("valid signature");

        // Trailing garbage byte must be rejected.
        let mut trailing = der.clone();
        trailing.push(0x00);
        assert!(matches!(
            verify_p256_ecdsa_der(&pubkey, &digest, &trailing),
            Err(P256Error::InvalidDerSignature(_))
        ));

        // Non-minimal leading zero in ASN.1 INTEGER must be rejected.
        let non_minimal = [0x30u8, 0x07, 0x02, 0x02, 0x00, 0x01, 0x02, 0x01, 0x02];
        assert!(matches!(
            parse_p256_der_signature(&non_minimal),
            Err(P256Error::InvalidDerSignature(_))
        ));

        // Zero scalar must be rejected.
        let zero_r = [0x30u8, 0x06, 0x02, 0x01, 0x00, 0x02, 0x01, 0x02];
        assert!(matches!(
            parse_p256_der_signature(&zero_r),
            Err(P256Error::InvalidDerSignature(_))
        ));
    }
}
