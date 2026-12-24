//! Shapes: how many threads hold one number.
//!
//! A number of n = TPI · L limbs is spread over TPI consecutive threads, L
//! limbs each.  L is fixed when the kernels are built; TPI is a run-time
//! argument of the warp and wide kernels.  A [`Shape`] is one (TPI, L).
//!
//! The transform family ([`Family::Nmul`]) is the exception: its numbers
//! are digits, a whole block of threads holds one, and L is the bits of a
//! digit ([`Shape::nmul`]).
//!
//! Everything here is host-side arithmetic on the build's variant table;
//! nothing needs a GPU.

use std::fmt;

use dashu_int::UBig;

use crate::sys::VARIANTS;

/// The number has to stay this far below 2^(32n): the lazy products of the
/// kernels are correct for 16N <= 2^(32n).
pub const SPARE_BITS: usize = 4;

/// How far the numbers of the transform family stay below B^D, in bits:
/// the products of gpu_nmul.cuh are correct for B^D >= 2^10 N
/// (`NM_SPARE_BITS` there).
pub const NMUL_SPARE_BITS: usize = 10;

/// The digit bits a transform of length 2^`lg` takes (`b`), from lg + 4 to
/// (53 - lg) / 2 (`NM_BMIN`, `NM_BMAX` in kernels/gpu_nmul.cuh) -- except
/// at lg = 12, where the range opens down to 12: the band 43008-65500 bits
/// has no shape between lg = 11's ceiling (2048 x 21 = 43008) and
/// 4096 x 16 = 65536, and a number of 43008-49142 bits pads to a 65536-bit
/// width, 25-40% of the kernel's work wasted (measured on a 46620-bit
/// certificate: the GPU busy 77% of a ~19 h proof).  The kernels take b at
/// run time and the bounds argue in whole bits -- the margin of
/// B^D >= 2^10 N is additive and the mantissa bound (53 - lg) / 2 is far
/// away -- so the agreement suites, which run every compiled shape against
/// the host, are the arbiters of the smaller digits.
pub fn nmul_b_range(lg: u32) -> std::ops::RangeInclusive<u32> {
    let bmin = if lg >= 12 { 12 } else { lg + 4 };
    bmin..=(53 - lg) / 2
}

/// Threads per instance (1, 2, …, 32, 64 or 128) and limbs per thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Shape {
    /// Threads holding one number together.
    pub tpi: u32,
    /// 32-bit limbs of the number in each of them.
    pub l: u32,
    /// Set for the transform family, whose TPI is also a schoolbook TPI
    /// (128), or none of them (256, 512).
    family: Option<Family>,
}

/// Which kernels run a shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Family {
    /// TPI = 1: one thread per number, no communication.
    Solo,
    /// TPI = 2, 4, …, 32: the lanes of part of a warp, shuffles.
    Warp,
    /// TPI = 64 or 128: whole warps of a block, shared memory.
    Wide,
    /// The transform family on kernels/gpu_nmul.cuh: a number is 2^lg
    /// digits of `l` bits, and one block of 2^lg / 8 threads holds it.
    /// See [`Shape::nmul`].
    Nmul,
}

impl Family {
    /// The schoolbook family of kernels that runs `tpi` threads per
    /// instance: the transform family's shapes are made by [`Shape::nmul`].
    pub const fn of_tpi(tpi: u32) -> Option<Family> {
        if tpi == 1 {
            Some(Family::Solo)
        } else if tpi >= 2 && tpi <= 32 && tpi.is_power_of_two() {
            Some(Family::Warp)
        } else if tpi == 64 || tpi == 128 {
            Some(Family::Wide)
        } else {
            None
        }
    }

    /// Every TPI of the family, in increasing order.
    pub fn tpis(self) -> &'static [u32] {
        match self {
            Family::Solo => &[1],
            Family::Warp => &[2, 4, 8, 16, 32],
            Family::Wide => &[64, 128],
            Family::Nmul => &[128, 256, 512],
        }
    }

    /// The letter of the family in kernel names.
    pub fn letter(self) -> char {
        match self {
            Family::Solo => 's',
            Family::Warp => 'w',
            Family::Wide => 'W',
            Family::Nmul => 'n',
        }
    }
}

impl Shape {
    /// The shape of `tpi` threads per instance and `l` limbs per thread.
    pub const fn new(tpi: u32, l: u32) -> Shape {
        Shape {
            tpi,
            l,
            family: Family::of_tpi(tpi),
        }
    }

    /// A shape of the transform family: the numbers are 2^`lg` digits of
    /// `b` bits, and a block of 2^`lg` / 8 threads holds one, so `tpi` is
    /// 2^`lg` / 8 and `l` is `b`.  A number has floor((2^lg b - 10) / 32)
    /// limbs in the buffers of the crate.
    ///
    /// The shape has kernels when the build has the transform length
    /// ([`nmul_lgs`]) and `b` is in [`nmul_b_range`]: [`is_compiled`] says.
    /// [`suggest_nmul`] picks one for a modulus.
    ///
    /// # Panics
    ///
    /// In debug builds, when `lg` is below 3.
    pub const fn nmul(lg: u32, b: u32) -> Shape {
        debug_assert!(lg >= 3);
        Shape {
            tpi: 1 << (lg - 3),
            l: b,
            family: Some(Family::Nmul),
        }
    }

    /// The log2 of the transform length of a shape of the transform family.
    pub const fn nmul_lg(self) -> u32 {
        self.tpi.trailing_zeros() + 3
    }

    /// The digit bits of a shape of the transform family: its `l`.
    pub const fn nmul_b(self) -> u32 {
        self.l
    }

    /// Whether a ring of the transform family on this shape can compute
    /// with `n`: n has to be coprime to 2^(b·2^lg) - 1, the modulus of the
    /// products.  That number is divisible by 3, 5, 17 and 257 (among
    /// others), so a number taken at random has only even odds; a large
    /// prime or a product of large ones is coprime to it for all practical
    /// purposes.  [`Device::ring`](crate::Device::ring) refuses the others
    /// with [`Error::TransformNotCoprime`](crate::Error::TransformNotCoprime).
    pub fn nmul_coprime(self, n: &UBig) -> bool {
        !crate::nmul::shares_factor(n, self.nmul_lg(), self.nmul_b())
    }

    /// The family of kernels that runs this shape, or None if `tpi` is not
    /// one a family knows.
    pub const fn family(self) -> Option<Family> {
        self.family
    }

    /// Limbs in a number: TPI · L; for the transform family what 2^lg
    /// digits of `l` bits leave above 2^10 N.
    pub const fn limbs(self) -> usize {
        match self.family {
            Some(Family::Nmul) => (self.tpi as usize * 8 * self.l as usize - NMUL_SPARE_BITS) / 32,
            _ => (self.tpi * self.l) as usize,
        }
    }

    /// The largest modulus this shape holds, in bits.
    pub const fn max_bits(self) -> usize {
        32 * self.limbs() - SPARE_BITS
    }

    /// How many instances a block of 128 threads holds: one for the
    /// transform family, whose block is the instance.
    pub const fn instances_per_block(self) -> usize {
        match self.family {
            Some(Family::Nmul) => 1,
            _ => 128 / self.tpi as usize,
        }
    }

    /// The instance count of a batch of `count` instances, padded to whole
    /// blocks.
    pub fn pad(self, count: usize) -> usize {
        count.div_ceil(self.instances_per_block()) * self.instances_per_block()
    }
}

impl fmt::Display for Shape {
    /// The shape as in kernel names: `s8`, `w12`, `W16`, `n10`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.family {
            Some(Family::Nmul) => write!(f, "n{}", self.nmul_lg()),
            Some(fam) => write!(f, "{}{}", fam.letter(), self.l),
            None => write!(f, "{}:{}", self.tpi, self.l),
        }
    }
}

/// The limbs a modulus of `bits` bits needs at least.
pub fn min_limbs(bits: usize) -> usize {
    (bits + SPARE_BITS).div_ceil(32)
}

/// Every schoolbook shape the build has kernels for, by family then L;
/// those of the transform family are [`compiled_nmul`].
pub fn compiled() -> Vec<Shape> {
    let mut shapes: Vec<Shape> = VARIANTS
        .iter()
        .filter(|v| v.family < 3)
        .flat_map(|v| {
            match v.family {
                0 => &[1u32][..],
                1 => &[2u32, 4, 8, 16, 32],
                _ => &[64u32, 128],
            }
            .iter()
            .map(|tpi| Shape::new(*tpi, v.l))
        })
        .collect();
    shapes.sort_unstable();
    shapes
}

/// The transform lengths of the build, as their log2, increasing.
pub fn nmul_lgs() -> Vec<u32> {
    let mut lgs: Vec<u32> = VARIANTS
        .iter()
        .filter(|v| v.family == 3)
        .map(|v| v.l)
        .collect();
    lgs.sort_unstable();
    lgs.dedup();
    lgs
}

/// Every shape of the transform family the build has kernels for: one per
/// transform length and digit size, increasing.
pub fn compiled_nmul() -> Vec<Shape> {
    let mut shapes: Vec<Shape> = nmul_lgs()
        .into_iter()
        .flat_map(|lg| nmul_b_range(lg).map(move |b| Shape::nmul(lg, b)))
        .collect();
    shapes.sort_unstable();
    shapes
}

/// Whether the build has the ladder kernels for this shape: they are
/// built for at most [`ladder_max_l`] limbs per thread, where they fit in
/// registers.  A shape without them does everything but
/// [`MontgomeryRing::ladder`](crate::MontgomeryRing::ladder).
pub fn has_ladders(shape: Shape) -> bool {
    shape.family().is_some()
        && VARIANTS.iter().any(|v| {
            v.family == family_index(shape.family()) && v.l == variant_l(shape) && v.ladders
        })
}

/// The largest L the ladder kernels were built for (`const` from the build:
/// 0 when none were).
pub const fn ladder_max_l() -> u32 {
    crate::sys::LADDER_MAX_L
}

/// Whether the build has kernels for this shape: for the transform family,
/// its transform length is built and its digit bits are in
/// [`nmul_b_range`].
pub fn is_compiled(shape: Shape) -> bool {
    let digits_ok = match shape.family() {
        Some(Family::Nmul) => nmul_b_range(shape.nmul_lg()).contains(&shape.nmul_b()),
        _ => true,
    };
    shape.family().is_some()
        && digits_ok
        && VARIANTS
            .iter()
            .any(|v| v.family == family_index(shape.family()) && v.l == variant_l(shape))
}

/// Whether the power kernel of the transform family keeps the table of
/// powers as hats (the transforms of its entries) or as digits: the same
/// rule as the kernel's (`dmc_nm_pow_table` in kernels/nmul_kernels.cuh),
/// which sizes its scratch by it.  Measured on an L20: the hats are the
/// faster from LG 11 on, the digits at LG 10.
pub const fn pow_table_hats(lg: u32) -> bool {
    lg >= 11
}

/// The window of the power kernel of the shape's variant: the bits of the
/// exponent a round of [`pow`](crate::MontgomeryRing::pow) handles.  None
/// if the build has no kernels for the shape.
pub fn pow_window(shape: Shape) -> Option<u32> {
    let family = family_index(shape.family());
    VARIANTS
        .iter()
        .find(|v| v.family == family && v.l == variant_l(shape))
        .map(|v| v.pow_w)
}

/// The L of the build's variant behind a shape: its own, or for the
/// transform family the log2 of its transform length.
pub(crate) fn variant_l(shape: Shape) -> u32 {
    match shape.family() {
        Some(Family::Nmul) => shape.nmul_lg(),
        _ => shape.l,
    }
}

/// The family as the build's variant table numbers it (4 for none).
pub(crate) fn family_index(family: Option<Family>) -> u32 {
    match family {
        Some(Family::Solo) => 0,
        Some(Family::Warp) => 1,
        Some(Family::Wide) => 2,
        Some(Family::Nmul) => 3,
        None => 4,
    }
}

/// The largest modulus the schoolbook shapes hold, in bits: those that
/// [`suggest`] and its company pick from.  The transform family's is
/// [`nmul_max_bits`].
pub fn max_bits() -> usize {
    VARIANTS
        .iter()
        .filter(|v| v.family < 3)
        .map(|v| match v.family {
            0 => Shape::new(1, v.l),
            1 => Shape::new(32, v.l),
            _ => Shape::new(128, v.l),
        })
        .map(|s| s.max_bits())
        .max()
        .unwrap_or(0)
}

/// The largest modulus a shape of the transform family holds, in bits (0
/// when the build has none).
pub fn nmul_max_bits() -> usize {
    compiled_nmul()
        .iter()
        .map(|s| s.max_bits())
        .max()
        .unwrap_or(0)
}

/// The shapes that can hold a modulus of `bits` bits and that the build has
/// kernels for: the candidates the reference implementation times.
///
/// TPI runs over the powers of two up to 32 (up to 128 beyond what a warp
/// holds), with L = ceil(min_limbs / TPI).  A solo shape of odd L brings the
/// next even L too (it has a faster product), and a multi-threaded shape of
/// one limb is skipped unless a single limb is all there is.
pub fn candidates(bits: usize) -> Vec<Shape> {
    let n_min = min_limbs(bits);
    let warp_max_bits = 32 * 32 * max_l(Family::Warp) - SPARE_BITS;
    let max_tpi = if bits > warp_max_bits { 128 } else { 32 };
    let mut out = Vec::new();
    let mut tpi = 1u32;
    while tpi <= max_tpi {
        let l0 = n_min.div_ceil(tpi as usize) as u32;
        if !(tpi > 1 && l0 < 2 && n_min > 1) {
            let more = if tpi == 1 && l0 % 2 == 1 { 2 } else { 1 };
            for l in l0..l0 + more {
                let shape = Shape::new(tpi, l);
                if is_compiled(shape) {
                    out.push(shape);
                }
            }
        }
        tpi *= 2;
    }
    out
}

/// The largest L the build has for a family (0 if none).
fn max_l(family: Family) -> usize {
    let idx = match family {
        Family::Solo => 0,
        Family::Warp => 1,
        Family::Wide => 2,
        Family::Nmul => 3,
    };
    VARIANTS
        .iter()
        .filter(|v| v.family == idx)
        .map(|v| v.l as usize)
        .max()
        .unwrap_or(0)
}

/// The shape to give [`Device::ring`](crate::Device::ring) for a modulus of
/// `bits` bits that the ladders will multiply on: [`suggest`] when that
/// shape has ladders, else the shape with the fewest threads whose L has
/// them.  None if the build has none that holds the modulus.
///
/// The rule of [`suggest`] leaves 13 to 24 limbs per thread at some sizes,
/// past where the ladders are built by default; this picks a shape with
/// more threads there instead (for 16384 bits: TPI 64, L 9).  It is a
/// fallback, not a timing: the shape of fewest threads need not be the
/// fastest.
pub fn suggest_ladder(bits: usize) -> Option<Shape> {
    let default = suggest(bits)?;
    if has_ladders(default) {
        return Some(default);
    }
    let n = min_limbs(bits);
    [1, 2, 4, 8, 16, 32, 64, 128]
        .into_iter()
        .map(|tpi| Shape::new(tpi, n.div_ceil(tpi as usize) as u32))
        .find(|shape| has_ladders(*shape))
}

/// The shape [`Device::ring`](crate::Device::ring) picks for a modulus of
/// `bits` bits when the caller gives none: None if the build has no kernels
/// large enough.
///
/// A rule fitted to the throughput of the product kernel, measured on an L20
/// while it was busy (so rough): for a given size the shapes with 8 to 16
/// limbs per thread and TPI between n/16 and n/8 were within 15% of each
/// other, 20 or more limbs per thread and the wide kernels were clearly
/// slower.  The rule hits the fastest shape at every size measured:
///
/// - up to 8 limbs (252 bits): solo, L = n;
/// - otherwise the fewest threads, a power of two from 2, that leave at most
///   12 limbs per thread: 2 up to 24 limbs, 4 to 48, 8 to 96, 16 to 192, 32
///   to 384; still 32 up to 768 limbs (24572 bits), then 64 up to 1536 and
///   128 up to 3072.
///
/// Timing at run time (on the kernel that matters, the ladder) is to replace
/// this; an explicit shape always wins.
pub fn suggest(bits: usize) -> Option<Shape> {
    let n = min_limbs(bits);
    let shape = if n <= 8 {
        Shape::new(1, n as u32)
    } else if n <= 24 * 32 {
        let mut tpi = 2u32;
        while n.div_ceil(tpi as usize) > 12 {
            tpi *= 2;
        }
        let tpi = tpi.min(32);
        Shape::new(tpi, n.div_ceil(tpi as usize) as u32)
    } else if n <= 24 * 64 {
        Shape::new(64, n.div_ceil(64) as u32)
    } else {
        Shape::new(128, n.div_ceil(128) as u32)
    };
    is_compiled(shape).then_some(shape)
}

/// The shape to give [`Device::ring`](crate::Device::ring) for batches of
/// up to a few hundred instances of `bits` bits whose work is
/// [`pow`](crate::MontgomeryRing::pow); None if the build has no kernels
/// that hold the modulus.
///
/// A small batch is one wave, and takes the latency of one chain of
/// products to a group of threads: so few limbs to a thread, where
/// [`suggest`] leaves up to 12 for the throughput of single products.  A
/// rule fitted to timings of the power kernel on an L20, one instance and
/// 256; its shape was the fastest of those timed at every size from 256 to
/// 24000 bits, taking 28 to 29 % less time than [`suggest`] at 512 to
/// 4096 bits:
///
/// - up to 8 limbs (252 bits): as [`suggest`], solo;
/// - to 576 limbs (18428 bits): at most 7 limbs per thread, 4 to 7 beyond
///   8 limbs: the fewest threads, a power of two, that leave as many (up
///   to 32 threads);
/// - beyond: 128 threads, as few limbs each.  With 32 threads a warp would
///   need 19 or more, and timed 12 % slower at 18500 bits, 22 % at 20000.
///
/// Beyond 18428 bits that is for small batches: 256 instances of 20000
/// bits timed 2.4 times faster on the shape of [`suggest`].
pub fn suggest_pow(bits: usize) -> Option<Shape> {
    let n = min_limbs(bits);
    if n <= 8 {
        return suggest(bits);
    }
    let shape = if n > 18 * 32 {
        Shape::new(128, n.div_ceil(128) as u32)
    } else {
        let mut tpi = 1u32;
        while tpi < 32 && n.div_ceil(tpi as usize) > 7 {
            tpi *= 2;
        }
        Shape::new(tpi, n.div_ceil(tpi as usize) as u32)
    };
    is_compiled(shape)
        .then_some(shape)
        .or_else(|| suggest(bits))
}

/// The shape of the transform family ([`Family::Nmul`]) for a modulus of
/// `bits` bits: the shortest transform of the build whose digits hold it,
/// with the fewest bits a digit; None if the build has none that holds the
/// modulus.
///
/// This is the rule of the reference implementation (`nm_shape` in the
/// upstream file), not a timing.  [`suggest`], [`suggest_pow`] and
/// [`suggest_ladder`] keep to the schoolbook shapes until the transform
/// family is measured against them.
pub fn suggest_nmul(bits: usize) -> Option<Shape> {
    nmul_lgs().into_iter().find_map(|lg| {
        nmul_b_range(lg)
            .map(|b| Shape::nmul(lg, b))
            .find(|shape| shape.max_bits() >= bits)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_are_padded_to_whole_blocks() {
        let s = Shape::new(8, 4);
        assert_eq!(s.limbs(), 32);
        assert_eq!(s.max_bits(), 1020);
        assert_eq!(s.instances_per_block(), 16);
        let expected: Vec<usize> = (0..40).map(|c: usize| c.div_ceil(16) * 16).collect();
        assert_eq!((0..40).map(|c| s.pad(c)).collect::<Vec<_>>(), expected);
        assert_eq!(Shape::new(128, 8).pad(3), 3);
    }

    #[test]
    fn families() {
        assert_eq!(Shape::new(1, 3).family(), Some(Family::Solo));
        assert_eq!(Shape::new(32, 3).family(), Some(Family::Warp));
        assert_eq!(Shape::new(64, 3).family(), Some(Family::Wide));
        assert_eq!(Shape::new(3, 3).family(), None);
        assert_eq!(Shape::new(48, 3).family(), None);
        assert_eq!(Shape::new(256, 3).family(), None);
        assert_eq!(Shape::new(4, 12).to_string(), "w12");
        assert_eq!(Shape::new(2, 7).to_string(), "w7");
        assert_eq!(Shape::new(3, 7).to_string(), "3:7");
        assert_eq!(Shape::nmul(11, 17).family(), Some(Family::Nmul));
        assert_eq!(Shape::nmul(11, 17).to_string(), "n11");
    }

    #[test]
    fn min_limbs_needs_the_spare_bits() {
        assert_eq!(min_limbs(1), 1);
        assert_eq!(min_limbs(28), 1);
        assert_eq!(min_limbs(29), 2);
        assert_eq!(min_limbs(1020), 32);
        assert_eq!(min_limbs(1021), 33);
    }

    #[test]
    fn compiled_shapes_are_the_builds_variants() {
        let all = compiled();
        assert!(!all.is_empty());
        assert!(all.windows(2).all(|w| w[0] < w[1]));
        for s in &all {
            assert!(is_compiled(*s));
        }
        assert!(!is_compiled(Shape::new(1, 0)));
        assert!(!is_compiled(Shape::new(3, 4)));
        // the limits of the profiles
        let top_l = max_l(Family::Warp);
        assert_eq!(
            max_bits(),
            32 * (if max_l(Family::Wide) > 0 { 128 } else { 32 }) * top_l - SPARE_BITS
        );
    }

    #[test]
    fn candidates_follow_the_reference_rule() {
        // 540 bits need 17 limbs: solo with L = 17 and 18, one shape per TPI
        let expect = [
            Shape::new(1, 17),
            Shape::new(1, 18),
            Shape::new(2, 9),
            Shape::new(4, 5),
            Shape::new(8, 3),
            Shape::new(16, 2),
        ]
        .into_iter()
        .filter(|s| is_compiled(*s))
        .collect::<Vec<_>>();
        assert_eq!(candidates(540), expect);
        // 17 limbs: two threads, 9 limbs each
        assert_eq!(suggest(540), Some(Shape::new(2, 9)));

        // a single limb (28 bits): every TPI up to 32, even for the multi-threaded shapes
        let c = candidates(28);
        assert_eq!(c.first(), Some(&Shape::new(1, 1)));
        for tpi in [1, 2, 4, 8, 16, 32] {
            assert!(c.contains(&Shape::new(tpi, 1)), "{tpi}");
        }
        assert!(c.iter().all(|s| s.tpi <= 32));

        // 30 bits need two limbs: solo only (the other shapes would be left with one limb
        // per thread)
        assert_eq!(candidates(30), vec![Shape::new(1, 2)]);

        // beyond what a warp holds: TPI up to 128
        let c = candidates(32 * 32 * max_l(Family::Warp) - SPARE_BITS + 1);
        assert!(c.iter().any(|s| s.tpi == 128));
        // 12288 bits need 385 limbs.  Within what a warp holds, TPI stops at 32 (the
        // reference rule): the wide shapes are not candidates.
        assert_eq!(candidates(32 * 128 * 3), vec![Shape::new(32, 13)]);
        assert_eq!(suggest(32 * 128 * 3), Some(Shape::new(32, 13)));

        // the largest modulus, and one bit more
        assert!(candidates(max_bits())
            .iter()
            .any(|s| s.limbs() == (max_bits() + SPARE_BITS) / 32));
        assert_eq!(candidates(max_bits() + 1), Vec::<Shape>::new());
        assert_eq!(suggest(max_bits() + 1), None);
    }

    #[test]
    fn suggest_follows_the_measured_rule() {
        // the limb counts of the boundaries, as bits: 32 n - 4
        let at = |n: usize| Some(Shape::new(1, n as u32));
        assert_eq!(suggest(60), at(2));
        assert_eq!(suggest(252), at(8));
        // from 9 limbs on: two threads while L stays at most 12
        assert_eq!(suggest(284), Some(Shape::new(2, 5)));
        assert_eq!(suggest(764), Some(Shape::new(2, 12)));
        assert_eq!(suggest(796), Some(Shape::new(4, 7)));
        assert_eq!(suggest(32 * 48 - 4), Some(Shape::new(4, 12)));
        assert_eq!(suggest(32 * 48 - 3), Some(Shape::new(8, 7)));
        assert_eq!(suggest(32 * 96 - 4), Some(Shape::new(8, 12)));
        assert_eq!(suggest(32 * 192 - 4), Some(Shape::new(16, 12)));
        assert_eq!(suggest(32 * 384 - 4), Some(Shape::new(32, 12)));
        // up to 768 limbs: still 32 threads
        assert_eq!(suggest(32 * 768 - 4), Some(Shape::new(32, 24)));
        // then the wide kernels, when the build has them
        let wide = is_compiled(Shape::new(64, 13));
        assert_eq!(suggest(32 * 768 - 3), wide.then_some(Shape::new(64, 13)));
        assert_eq!(suggest(32 * 1536 - 4), wide.then_some(Shape::new(64, 24)));
        assert_eq!(suggest(32 * 1536 - 3), wide.then_some(Shape::new(128, 13)));
        assert_eq!(suggest(max_bits()), wide.then_some(Shape::new(128, 24)));
        // every suggestion is compiled and holds its modulus
        for bits in [
            1, 28, 29, 60, 61, 252, 253, 284, 1000, 24572, 24573, 49148, 49149,
        ] {
            if let Some(s) = suggest(bits) {
                assert!(is_compiled(s) && s.max_bits() >= bits, "{bits} bits: {s}");
            }
        }
    }

    #[test]
    fn nmul_shapes_follow_the_build() {
        let all = compiled_nmul();
        let lgs = nmul_lgs();
        assert!(!lgs.is_empty());
        for lg in [3, 9, 13] {
            if !lgs.contains(&lg) {
                assert!(!is_compiled(Shape::nmul(lg, lg + 4)));
            }
        }
        for &lg in &lgs {
            for b in nmul_b_range(lg) {
                let s = Shape::nmul(lg, b);
                assert!(is_compiled(s), "{s:?}");
                assert!(all.contains(&s));
                assert_eq!(s.family(), Some(Family::Nmul));
                assert_eq!(s.nmul_lg(), lg);
                assert_eq!(s.nmul_b(), b);
                assert_eq!(s.tpi, 1 << (lg - 3));
                // a number: what 2^lg digits of b bits leave above 2^10 N
                assert_eq!(
                    s.limbs(),
                    ((1usize << lg) * b as usize - NMUL_SPARE_BITS) / 32
                );
                assert_eq!(s.max_bits(), 32 * s.limbs() - SPARE_BITS);
                // so B^D is at least 2^14 N, and R = 2^(32 limbs) at least 16 N
                assert!(s.max_bits() + 14 <= (1usize << lg) * b as usize, "{s:?}");
                assert_eq!(s.instances_per_block(), 1);
                assert_eq!(s.pad(7), 7);
                assert_eq!(s.to_string(), format!("n{lg}"));
                assert_ne!(compiled().iter().find(|c| **c == s), Some(&s));
                assert!((1..=4).contains(&pow_window(s).unwrap()), "{s}");
            }
            // digit sizes outside the range have no kernels
            let bmin = if lg >= 12 { 12 } else { lg + 4 };
            assert!(!is_compiled(Shape::nmul(lg, bmin - 1)));
            assert!(!is_compiled(Shape::nmul(lg, (53 - lg) / 2 + 1)));
        }
        assert!(all.windows(2).all(|w| w[0] < w[1]));
        assert!(all.windows(2).all(|w| w[0].nmul_lg() <= w[1].nmul_lg()));
        assert_eq!(nmul_max_bits(), all.last().unwrap().max_bits());

        // the schoolbook list is not touched, nor the schoolbook suggestions
        assert!(compiled().iter().all(|s| s.family() != Some(Family::Nmul)));
        for bits in [1, 1000, 16384, 65536] {
            for s in [suggest(bits), suggest_pow(bits), suggest_ladder(bits)]
                .into_iter()
                .flatten()
            {
                assert_ne!(s.family(), Some(Family::Nmul));
            }
        }

        // the shortest transform, the fewest digit bits
        let first = lgs[0];
        let top = lgs[lgs.len() - 1];
        assert_eq!(suggest_nmul(1), Some(Shape::nmul(first, first + 4)));
        assert_eq!(
            suggest_nmul(nmul_max_bits()),
            Some(Shape::nmul(top, (53 - top) / 2))
        );
        assert_eq!(suggest_nmul(nmul_max_bits() + 1), None);
        assert_eq!(suggest_nmul(usize::MAX), None);
        for bits in [14300, 14301, 16384, 32768, 49152, 65536] {
            if let Some(s) = suggest_nmul(bits) {
                assert!(is_compiled(s) && s.max_bits() >= bits, "{bits} bits: {s:?}");
                // a shorter transform of the build does not hold it
                for &lg in &lgs {
                    if lg < s.nmul_lg() {
                        let best = Shape::nmul(lg, (53 - lg) / 2);
                        assert!(best.max_bits() < bits, "{bits} bits: {best:?}");
                    }
                }
            }
        }
        // the default build: LG 10 to 12, 14300 to 81884 bits; the lg = 12
        // digit sizes open down to 12 for the 43008-65500-bit band
        if lgs == [10, 11, 12] {
            assert_eq!(all.len(), 8 + 7 + 9);
            assert_eq!(nmul_max_bits(), 81884);
            assert_eq!(Shape::nmul(10, 14).max_bits(), 14300);
            assert_eq!(suggest_nmul(16348), Some(Shape::nmul(10, 16)));
            assert_eq!(suggest_nmul(16349), Some(Shape::nmul(10, 17)));
            assert_eq!(suggest_nmul(16384), Some(Shape::nmul(10, 17)));
            assert_eq!(suggest_nmul(32768), Some(Shape::nmul(11, 17)));
            assert_eq!(suggest_nmul(65536), Some(Shape::nmul(12, 17)));
        }
    }

    #[test]
    fn pow_windows_are_the_builds_variants() {
        for s in compiled().into_iter().chain(compiled_nmul()) {
            assert!((1..=4).contains(&pow_window(s).unwrap()), "{s}");
        }
        assert_eq!(pow_window(Shape::new(3, 4)), None);
        assert_eq!(pow_window(Shape::new(1, 0)), None);
    }

    #[test]
    fn suggest_pow_follows_the_measured_rule() {
        // what the build has of a shape
        let has = |tpi: u32, l: u32| is_compiled(Shape::new(tpi, l)).then_some(Shape::new(tpi, l));
        // up to 8 limbs: the default shape, solo
        assert_eq!(suggest_pow(252), Some(Shape::new(1, 8)));
        // at most 7 limbs to a thread: the fewest threads that leave as many
        assert_eq!(suggest_pow(256), has(2, 5));
        assert_eq!(suggest_pow(32 * 14 - 4), has(2, 7));
        assert_eq!(suggest_pow(32 * 14 - 3), has(4, 4));
        assert_eq!(suggest_pow(512), has(4, 5));
        assert_eq!(suggest_pow(768), has(4, 7));
        assert_eq!(suggest_pow(1024), has(8, 5));
        assert_eq!(suggest_pow(1536), has(8, 7));
        assert_eq!(suggest_pow(2048), has(16, 5));
        assert_eq!(suggest_pow(4096), has(32, 5));
        // 32 threads at most
        assert_eq!(suggest_pow(8192), has(32, 9));
        assert_eq!(suggest_pow(12288), has(32, 13));
        assert_eq!(suggest_pow(16384), has(32, 17));
        assert_eq!(suggest_pow(32 * 576 - 4), has(32, 18));
        // then the wide kernels, when the build has them; else what suggest has
        assert_eq!(suggest_pow(32 * 576 - 3), has(128, 5));
        assert_eq!(suggest_pow(20000), has(128, 5));
        assert_eq!(suggest_pow(24000), has(128, 6));
        assert_eq!(suggest_pow(max_bits()), has(128, 24));
        assert_eq!(suggest_pow(max_bits() + 1), None);
        // every suggestion is compiled and holds its modulus
        for bits in [
            1, 28, 252, 253, 1000, 4096, 18428, 18429, 24572, 24573, 98300, 98301,
        ] {
            if let Some(s) = suggest_pow(bits) {
                assert!(is_compiled(s) && s.max_bits() >= bits, "{bits} bits: {s}");
            }
        }
    }

    #[test]
    fn suggest_ladder_has_ladders() {
        if ladder_max_l() == 0 {
            assert_eq!(suggest_ladder(1024), None);
            return;
        }
        // the default shape wherever it has ladders, another one wherever
        // it has not: every size the build can give ladders for gets one
        for bits in 1..=max_bits().min(32 * 2048 - 4) {
            let shape = suggest_ladder(bits).expect("a shape with ladders");
            assert!(
                has_ladders(shape) && shape.max_bits() >= bits,
                "{bits} bits: {shape}"
            );
            let default = suggest(bits).expect("compiled");
            if has_ladders(default) {
                assert_eq!(shape, default, "{bits} bits");
            }
        }
        // in the default build: the fewest threads whose L has ladders at
        // the sizes whose default shape has none, and nothing past them
        if ladder_max_l() == 16 && max_bits() == 32 * 3072 - 4 {
            assert!(!has_ladders(suggest(16384).unwrap()));
            assert_eq!(suggest_ladder(16384), Some(Shape::new(64, 9)));
            assert_eq!(suggest_ladder(40960), Some(Shape::new(128, 11)));
            assert_eq!(suggest_ladder(65532), suggest(65532));
            assert_eq!(suggest_ladder(65533), None);
        }
    }
}
