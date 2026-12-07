//! Buffers of residues in Montgomery form, and their reduction levels.

use std::fmt;

use cudarc::driver::CudaSlice;

use crate::ring::MontgomeryRing;

/// How far the values of a buffer may be above a multiple of the modulus.
///
/// The kernels do not reduce their results below the modulus N; they only
/// keep them below a small multiple of it.  Every buffer carries the bound
/// its values are known to satisfy, and the operations that need tighter
/// operands reduce first by themselves.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Level {
    /// Below 2N: the results of `mul`, `sqr`, `sub`, `neg`, `reduce` and
    /// [`MontgomeryRing::from_ubig`].
    Lazy2,
    /// Below 3N: the results of `mul_small`.
    Lazy3,
    /// Below 4N: the results of `add` and `dbl`.
    Wide4,
}

/// A batch of residues in Montgomery form: each value x on the device stands
/// for x · 2^(-k) mod N, where 2^k is the smallest power of two above 16N.
///
/// A buffer borrows the ring it was made with; all buffers of one operation
/// must come from the same ring, and be of the same length.
pub struct MontgomeryBuf<'r> {
    pub(crate) ring: &'r MontgomeryRing,
    /// `padded * limbs` words: instance i occupies `[i * limbs, (i + 1) * limbs)`.
    pub(crate) data: CudaSlice<u32>,
    pub(crate) len: usize,
    pub(crate) level: Level,
}

impl MontgomeryBuf<'_> {
    /// The number of instances.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether there are no instances.  The operations never make such a
    /// buffer; this is false for every buffer the library hands out.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The reduction level of the values: every value is below
    /// `(level + 1) · N`.
    pub fn level(&self) -> Level {
        self.level
    }

    /// The ring the buffer belongs to.
    pub fn ring(&self) -> &MontgomeryRing {
        self.ring
    }

    /// The instances the buffer holds on the device, with the padding to
    /// whole blocks.
    pub(crate) fn padded(&self) -> usize {
        self.data.len() / self.ring.limbs()
    }
}

impl fmt::Debug for MontgomeryBuf<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MontgomeryBuf")
            .field("len", &self.len)
            .field("level", &self.level)
            .field("shape", &self.ring.shape())
            .finish()
    }
}
