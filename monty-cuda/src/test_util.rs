//! Helpers of the tests: a small deterministic generator.

use dashu_int::ops::BitTest;
use dashu_int::{UBig, Word};

/// splitmix64: the test data depends only on the seed.
pub(crate) struct Rng(u64);

impl Rng {
    pub(crate) fn new(seed: u64) -> Rng {
        Rng(seed)
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A random number of exactly `bits` bits (0 for `bits` = 0).
    pub(crate) fn ubig(&mut self, bits: usize) -> UBig {
        let mut x = self.below_pow2(bits);
        if bits > 0 {
            x.set_bit(bits - 1);
        }
        x
    }

    /// A random number below 2^`bits`.
    pub(crate) fn below_pow2(&mut self, bits: usize) -> UBig {
        let mut words = Vec::with_capacity(bits.div_ceil(Word::BITS as usize));
        let mut left = bits;
        while left >= Word::BITS as usize {
            words.push(Word::try_from(self.next_u64()).unwrap());
            left -= Word::BITS as usize;
        }
        if left > 0 {
            let top = self.next_u64() & ((1u64 << left) - 1);
            words.push(Word::try_from(top).unwrap());
        }
        UBig::from_words(&words)
    }

    /// A random odd number of exactly `bits` bits.
    pub(crate) fn odd_ubig(&mut self, bits: usize) -> UBig {
        let x = self.ubig(bits);
        if x.bit(0) {
            x
        } else {
            x + UBig::from(1u8)
        }
    }

    /// A random number below `n` (which must not be 0).
    pub(crate) fn below(&mut self, n: &UBig) -> UBig {
        let bits = n.bit_len();
        loop {
            let x = self.below_pow2(bits);
            if &x < n {
                return x;
            }
        }
    }
}

/// A random prime of exactly `bits` bits (bits ≥ 2), by Miller-Rabin on
/// odd candidates.
pub(crate) fn prime(rng: &mut Rng, bits: usize) -> UBig {
    loop {
        let n = rng.odd_ubig(bits);
        if dashu_ntheory::is_probable_prime(&n) {
            return n;
        }
    }
}

/// a^-1 mod n, for a and n coprime.
pub(crate) fn inverse(a: &UBig, n: &UBig) -> UBig {
    crate::host::invert_mod(a, n).expect("not coprime")
}
