//! The tuning table and the constants of the prover, as in FLINT's `ecpp.h`
//! and `ecpp_tune`.

/// Expected number of probable prime cofactors per round of the search.
pub const MIN_PRIME: f64 = 4.0;

/// From this size on, the pool admits every discriminant with a cheap class
/// field tower, not only those with a small genus factor.
pub const BIGPOOL_BITS: usize = 2500;

/// From this size on, a class field tower is built with the Kummer data of
/// its levels of degree 5 to 13 when the step can use them (n = +-1 mod p):
/// the numerics grow, and a level costs a p-th root instead of the powers of
/// a degree-p polynomial.
pub const KUMMER_BITS: usize = 1500;

/// Class number and odd part bounds of the pool.
pub const POOL_HMAX: u32 = 400;
pub const POOL_OMAX: u32 = 16;

/// Bound on the size of the discriminants of the pool, as a power of two,
/// for an input of `bits` bits: CM's `ecpp` rule, the largest power of two
/// below the square of the size, 2^(ceil(log2(bits^2)) - 1), so between
/// bits^2 / 2 and bits^2; 2^20 at least and 2^35 at most.  (Until 4000
/// bits this is FLINT's bound within a factor of two; from 5000 bits on
/// FLINT's stayed at 2^23.)  The class numbers are sieved up to it
/// ([`crate::disc::class_data`]) in a time proportional to its 3/2 power:
/// on 24 threads a sixth of a second at 2^23, 1 s at 2^25 (8192 bits), 9 s
/// at 2^27 (12288 bits), 26 s at 2^28 (20000 bits), and an hour at 2^33
/// (98304 bits); they take 6 bytes each, 1.6 GB at 2^28.
pub fn dmax_bits(bits: usize) -> u32 {
    if bits <= 1 {
        return 20;
    }
    let e = usize::BITS - 1 - bits.leading_zeros();
    // ceil(log2(bits^2)) - 1: 2e - 1 for a power of two, 2e while bits^2 is at most 2^(2e+1), one more after
    let ceil = if bits.is_power_of_two() {
        2 * e - 1
    } else if (bits as u128) * (bits as u128) <= 1u128 << (2 * e + 1) {
        2 * e
    } else {
        2 * e + 1
    };
    ceil.clamp(20, 35)
}

/// The number of pieces the primorial below 2^`e` is cut into for the batch
/// factoring when threads are used ([`crate::nt::trees::remainder_tree_of_pieces`]):
/// one up to 2^19, twice as many every two exponents, eight from 2^24 on.
/// Measured on 24 threads, on 400 leaves of 8192 bits, 600 of 12288 and 1200
/// of 22551: a piece pays for its division by the root of the tree, the
/// dearer the larger it is, and goes down the whole tree, which the pieces
/// make dearer.  With eight pieces throughout, as before, the trees of 2^23
/// took 1.2 to 1.5 times the time of the best (4 pieces), those of 2^21 1.2
/// to 2.7 (1 piece: 0.10 s against 0.26 at 22551 bits); from 2^24 on eight
/// is the best count or within 3% of it (2^29, 1200 leaves of 22551 bits:
/// 3.0 s against 2.95 for 16 and 4.7 for 4).
pub const fn primorial_pieces(e: u32) -> usize {
    match e {
        0..=19 => 1,
        20..=21 => 2,
        22..=23 => 4,
        _ => 8,
    }
}

/// Largest number of odd prime factors of a discriminant of the pool.
pub const DISC_MAXFAC: usize = 8;

/// Cost bound for admission into the big pool.
pub const DISC_COST_MAX: f64 = 20.0;

/// Candidates realised for one number before giving up.
pub const MAX_TRIES: usize = 16;

/// Threads are only used from this size on.
pub const THREAD_BITS: usize = 1000;

/// bits, largest prime of the set, class number bound, trial division
/// exponent: FLINT's table, with a lower trial division exponent from 1500
/// bits on.  FLINT's was tuned on its arithmetic; here the remainder tree of
/// the batch factoring costs more and the primality tests less, and the
/// proofs of 2048 bits on one thread and of 3000 and 4096 bits on 24 threads
/// are 10 to 25 per cent faster with 21 than with FLINT's 23 to 25 (measured
/// on four or five primes each).  Above 4000 bits it is a guess: FLINT's
/// less 4.
const TUNE: [[usize; 4]; 19] = [
    [300, 100, 4, 16],
    [400, 120, 5, 17],
    [600, 150, 6, 18],
    [700, 250, 8, 20],
    [1000, 350, 14, 21],
    [1200, 400, 16, 21],
    [1500, 450, 18, 21],
    [2000, 450, 22, 21],
    [2500, 500, 26, 21],
    [3000, 500, 32, 21],
    [3500, 500, 38, 21],
    [4000, 500, 44, 21],
    [4500, 550, 50, 21],
    [5000, 600, 56, 22],
    [6000, 700, 68, 23],
    [7000, 800, 80, 23],
    [8000, 900, 92, 24],
    [9000, 1000, 104, 25],
    [10000, 1100, 116, 26],
];

/// The parameters for an input of `bits` bits: the largest prime of the set,
/// the class number bound and the trial division exponent.  Beyond the table
/// they are extrapolated: 2 per 5 bits, 1 per 80 bits, and 1 per 4000 bits
/// up to 30.
pub fn tune(bits: usize) -> (u64, u32, u32) {
    let Some(row) = TUNE.iter().find(|&&row| bits <= row[0]) else {
        let [b, pmax, hmax, tdivexp] = TUNE[TUNE.len() - 1];
        let beyond = bits - b;
        return (
            (pmax + beyond * 2 / 5) as u64,
            (hmax + beyond / 80) as u32,
            (tdivexp + beyond / 4000).min(30) as u32,
        );
    };
    (row[1] as u64, row[2] as u32, row[3] as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_and_extrapolation() {
        assert_eq!(tune(1), (100, 4, 16));
        assert_eq!(tune(300), (100, 4, 16));
        assert_eq!(tune(301), (120, 5, 17));
        assert_eq!(tune(10000), (1100, 116, 26));
        assert_eq!(tune(10500), (1100 + 200, 116 + 6, 26));
        // the trial division exponent: FLINT's below 1500 bits, then 21
        assert_eq!(tune(1200), (400, 16, 21));
        assert_eq!(tune(1499), (450, 18, 21));
        assert_eq!(tune(2048), (500, 26, 21));
        assert_eq!(tune(4096), (550, 50, 21));
        assert_eq!(tune(5000), (600, 56, 22));
        assert_eq!(
            tune(10_usize.pow(6)),
            (1100 + 990_000 * 2 / 5, (116 + 990_000 / 80) as u32, 30)
        );
        assert_eq!((primorial_pieces(16), primorial_pieces(19), primorial_pieces(20), primorial_pieces(21), primorial_pieces(22), primorial_pieces(23), primorial_pieces(24), primorial_pieces(26), primorial_pieces(30)), (1, 1, 2, 2, 4, 4, 8, 8, 8));
        // the bound on the discriminants: CM's rule, 2^20 at least, 2^35 at most
        assert_eq!(dmax_bits(1), 20);
        assert_eq!(dmax_bits(1000), 20);
        assert_eq!(dmax_bits(1499), 21);
        assert_eq!(dmax_bits(1500), 21);
        assert_eq!(dmax_bits(2048), 21);
        assert_eq!(dmax_bits(3000), 23);
        assert_eq!(dmax_bits(4000), 23);
        assert_eq!(dmax_bits(4096), 23);
        assert_eq!(dmax_bits(5000), 24);
        assert_eq!(dmax_bits(8192), 25);
        assert_eq!(dmax_bits(10000), 26);
        assert_eq!(dmax_bits(12288), 27);
        assert_eq!(dmax_bits(16384), 27);
        assert_eq!(dmax_bits(20000), 28);
        assert_eq!(dmax_bits(22551), 28);
        assert_eq!(dmax_bits(32768), 29);
        assert_eq!(dmax_bits(65536), 31);
        assert_eq!(dmax_bits(98304), 33);
        assert_eq!(dmax_bits(1 << 18), 35);
        assert_eq!(dmax_bits(1 << 24), 35);
        // the bound is between half the square of the size and the square
        for bits in [1500usize, 3000, 4097, 5000, 8191, 10000, 12288, 22551, 32769, 100000] {
            let bound = 1u128 << dmax_bits(bits);
            let square = bits as u128 * bits as u128;
            assert!(square / 2 <= bound && bound <= square, "{bits}: 2^{} against {square}", dmax_bits(bits));
        }
    }
}
