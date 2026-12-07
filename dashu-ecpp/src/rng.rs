//! Pseudo-random numbers for the prover: xoshiro256**, seeded from a u64.
//!
//! A primality proof does not need unpredictable numbers.  The same input and
//! the same seed give the same certificate, which the tests rely on.

use dashu_base::BitTest as _;
use dashu_int::UBig;
use rand::{Rng as _, SeedableRng as _};
use rand::rngs::{SysRng, Xoshiro256PlusPlus};

/// A deterministic generator (xoshiro256**).
#[derive(Clone)]
pub struct Rng(Xoshiro256PlusPlus);

impl std::fmt::Debug for Rng {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Rng(..)")
    }
}

impl Rng {
    /// A generator for the given seed.
    pub fn from_seed(seed: u64) -> Self {
        Self(Xoshiro256PlusPlus::seed_from_u64(seed))
    }

    /// A generator seeded from the system.
    ///
    /// # Panics
    ///
    /// Panics if the system has no entropy source.
    pub fn from_entropy() -> Self {
        let mut system = SysRng;
        let seed = Xoshiro256PlusPlus::try_from_rng(&mut system)
            .expect("the system entropy source failed");
        Self(seed)
    }

    /// The next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        self.0.next_u64()
    }

    /// An independent generator derived from this one.
    pub fn fork(&mut self) -> Self {
        Self::from_seed(self.next_u64())
    }

    /// A uniformly distributed number below `n`, by rejection sampling.
    ///
    /// # Panics
    ///
    /// Panics if `n` is zero.
    pub fn next_below(&mut self, n: &UBig) -> UBig {
        assert!(!n.is_zero(), "next_below(0)");
        let bits = n.bit_len();
        loop {
            let bytes = bits.div_ceil(8);
            let mut buf = vec![0u8; bytes];
            self.0.fill_bytes(&mut buf);
            let excess = bytes * 8 - bits;
            if excess > 0 {
                buf[0] &= 0xff >> excess;
            }
            let x = UBig::from_be_bytes(&buf);
            if x < *n {
                return x;
            }
        }
    }
}
