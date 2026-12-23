//! The transform family ([`Family::Nmul`](crate::shape::Family::Nmul)): the
//! tables of its transforms, and the constants of a ring's moduli.
//!
//! The family computes with numbers of D = 2^lg digits of b bits,
//! B = 2^b, and its products divide by R' = B^D - 1
//! (`kernels/gpu_nmul.cuh`).  The host makes what the kernels need: the
//! twiddle tables of the two primes, once a transform length ([`tables`]);
//! and per modulus N the digits of N, of R' mod N, of N' = -N^-1 mod R' and
//! of the constants that take a number between the buffers of the crate,
//! where it is x R mod N with R = 2^(32 W), and the digit domain, where it
//! is x R' ([`modulus`]; the kernels make their hats, and read them:
//! `kernels/nmul_kernels.cuh`).
//!
//! Everything here is host arithmetic on [`UBig`]; nothing needs a GPU.

use dashu_int::ops::{BitTest, ExtendedGcd};
use dashu_int::{IBig, Sign, UBig, Word};

use crate::error::Error;
use crate::limbs;
use crate::ring::{distinct_of, neg_inverse_mod_2_32};

/// The primes of the transforms (`NM_P0`, `NM_P1`): below 2^30, with
/// 2^23 dividing p - 1.
pub(crate) const PRIMES: [u32; 2] = [998_244_353, 897_581_057];

/// How many hats a modulus has.
pub(crate) const HATS: usize = 6;

/// One prime's tables, as the kernels read them: each entry is a value in
/// its low 32 bits with its Shoup constant, floor(value 2^32 / p), in the
/// high ones (a `uint2`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PrimeTables {
    pub p: u32,
    /// -1/p mod 2^32.
    pub pinv: u32,
    /// 2^32 / D mod p.
    pub sc: u32,
    /// Its Shoup constant.
    pub sc_sh: u32,
    /// w^k and w^-k, k < D/2.
    pub w: Vec<u64>,
    pub wi: Vec<u64>,
    /// psi^i and psi^-i 2^32 / D, i < D.
    pub psi: Vec<u64>,
    pub ipsi: Vec<u64>,
}

/// The tables of a transform length: those of the two primes, and what the
/// CRT between them takes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Tables {
    pub primes: [PrimeTables; 2],
    /// 1/p0 mod p1.
    pub g: u32,
    /// Its Shoup constant.
    pub g_sh: u32,
    pub p01: u64,
}

/// The tables of the transforms of length 2^`lg` (lg 8 to 12), as the
/// upstream file builds them: psi is a primitive 2^(lg+1)-th root of unity,
/// from the smallest primitive root of p, and w = psi^2 one of order 2^lg;
/// the inverse transforms scale by 2^32 / D, which undoes the Montgomery
/// factor of the pointwise products and the length.
pub(crate) fn tables(lg: u32) -> Tables {
    let d = 1usize << lg;
    let primes = PRIMES.map(|p| prime_tables(p, d));
    let [p0, p1] = PRIMES.map(u64::from);
    let g = pow_mod(p0, p1 - 2, p1) as u32;
    Tables {
        primes,
        g,
        g_sh: shoup(u64::from(g), PRIMES[1]),
        p01: p0 * p1,
    }
}

fn prime_tables(p: u32, d: usize) -> PrimeTables {
    let lg = d.trailing_zeros();
    // -1/p mod 2^32: Newton iteration from 1, which is right in one bit
    let mut inv: u32 = 1;
    for _ in 0..5 {
        inv = inv.wrapping_mul(2u32.wrapping_sub(p.wrapping_mul(inv)));
    }
    let pp = u64::from(p);
    let psi = pow_mod(u64::from(primitive_root(p)), (pp - 1) >> (lg + 1), pp);
    let w = psi * psi % pp;
    let (wi, psii) = (pow_mod(w, pp - 2, pp), pow_mod(psi, pp - 2, pp));
    // 2^32 / D mod p
    let sc = (1u64 << 32) % pp * pow_mod(d as u64, pp - 2, pp) % pp;
    let mut t = PrimeTables {
        p,
        pinv: inv.wrapping_neg(),
        sc: sc as u32,
        sc_sh: shoup(sc, p),
        w: Vec::with_capacity(d / 2),
        wi: Vec::with_capacity(d / 2),
        psi: Vec::with_capacity(d),
        ipsi: Vec::with_capacity(d),
    };
    let (mut a, mut ai) = (1, 1);
    for _ in 0..d / 2 {
        t.w.push(pair(a, p));
        t.wi.push(pair(ai, p));
        a = a * w % pp;
        ai = ai * wi % pp;
    }
    let (mut a, mut ai) = (1, sc);
    for _ in 0..d {
        t.psi.push(pair(a, p));
        t.ipsi.push(pair(ai, p));
        a = a * psi % pp;
        ai = ai * psii % pp;
    }
    t
}

/// base^exp mod p for a p below 2^32.
fn pow_mod(mut base: u64, mut exp: u64, p: u64) -> u64 {
    let mut r = 1;
    base %= p;
    while exp != 0 {
        if exp & 1 != 0 {
            r = (r as u128 * base as u128 % p as u128) as u64;
        }
        base = (base as u128 * base as u128 % p as u128) as u64;
        exp >>= 1;
    }
    r
}

/// A value below p with its Shoup constant, as the kernels read a pair.
fn pair(a: u64, p: u32) -> u64 {
    a | u64::from(shoup(a, p)) << 32
}

/// floor(a 2^32 / p), for an a below p below 2^30.
fn shoup(a: u64, p: u32) -> u32 {
    ((a << 32) / u64::from(p)) as u32
}

/// The smallest primitive root modulo the prime p, as the upstream file
/// looks for it: g from 2 on, with g^((p-1)/f) different from 1 for every
/// prime factor f of p - 1.
fn primitive_root(p: u32) -> u32 {
    let mut m = u64::from(p - 1);
    let mut factors = Vec::new();
    let mut f = 2;
    while m > 1 {
        if m % f == 0 {
            factors.push(f);
            while m % f == 0 {
                m /= f;
            }
        }
        f += 1;
    }
    (2..)
        .find(|&g| {
            factors
                .iter()
                .all(|&f| pow_mod(u64::from(g), u64::from(p - 1) / f, u64::from(p)) != 1)
        })
        .expect("a prime has a primitive root")
}

/// The canonical digits of a number below B^D: D of them, least significant
/// first.
pub(crate) fn digits(x: &UBig, d: usize, b: u32) -> Vec<i32> {
    let words = x.as_words();
    let mask = (1u128 << b) - 1;
    let width = Word::BITS as usize;
    (0..d)
        .map(|i| {
            let bit = i * b as usize;
            let (w, sh) = (bit / width, bit % width);
            // a digit is in one word or in two
            let lo = words.get(w).map_or(0, |&x| x as u128);
            let hi = words.get(w + 1).map_or(0, |&x| x as u128);
            ((((hi << width) | lo) >> sh) & mask) as i32
        })
        .collect()
}

/// The value of signed digits: sum of d_i B^i.
#[cfg(test)]
pub(crate) fn value(dg: &[i32], b: u32) -> IBig {
    let big = IBig::from(UBig::ONE << b as usize);
    dg.iter()
        .rev()
        .fold(IBig::from(0u8), |acc, &x| acc * &big + x)
}

/// The constants of one modulus N of a ring of the transform family, as the
/// kernels read them: the canonical digits (D each) of N; of N' = -N^-1
/// mod R' (`np`); and of the constants of the products that take a number
/// between the two domains, K = R' / R, K2 = R'^2 / R, S = R and SR = R' R
/// (mod N): the buffers hold x R, the digit domain x R'.  `one` is R' mod
/// N, the Montgomery form of 1 in the digit domain.  Then the top of N,
/// for the quotient estimates, and 2 N in limbs.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Modulus {
    pub n: Vec<i32>,
    pub one: Vec<i32>,
    pub np: Vec<i32>,
    pub k: Vec<i32>,
    pub k2: Vec<i32>,
    pub s: Vec<i32>,
    pub sr: Vec<i32>,
    /// The index of N's top nonzero digit.
    pub ntop: i32,
    /// N / B^(ntop - 3), from its top four digits.
    pub nhi: f64,
    pub n2: Vec<u32>,
}

/// The constants of every modulus, a few at a time on the host's threads.
/// A modulus repeated in `ns` (the square roots' batch) is computed once.
pub(crate) fn moduli(ns: &[UBig], lg: u32, b: u32, limbs: usize) -> Result<Vec<Modulus>, Error> {
    let (distinct, of) = distinct_of(ns);
    let workers = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(distinct.len());
    let chunk = distinct.len().div_ceil(workers);
    let consts = std::thread::scope(|scope| {
        let parts: Vec<_> = distinct
            .chunks(chunk)
            .map(|part| {
                scope.spawn(move || {
                    part.iter()
                        .map(|n| modulus(n, lg, b, limbs))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        let mut out = Vec::with_capacity(distinct.len());
        for part in parts {
            for r in part.join().expect("a worker panicked") {
                out.push(r?);
            }
        }
        Ok::<_, Error>(out)
    })?;
    // the constants of every entry, the repeated ones shared
    Ok(of.into_iter().map(|i| consts[i].clone()).collect())
}

/// The constants of a modulus for a shape of the transform family: 2^`lg`
/// digits of `b` bits, a number of `limbs` limbs in the buffers.
///
/// N' needs N^-1 mod R', which one extended Euclidean algorithm gives; the
/// other constants need R^-1 mod N, which costs nothing: -N^-1 mod R comes
/// by Newton iteration from -N^-1 mod 2^32, and R^-1 mod N is (N x + 1) / R
/// for it.
///
/// Fails with [`Error::TransformNotCoprime`] when N shares a factor with R'
/// (the transforms cannot compute with it: another digit size may do), and
/// with [`Error::ModulusTooSmall`] when N is below B^4 (the kernels
/// estimate quotients from the top four digits of N).
pub(crate) fn modulus(n: &UBig, lg: u32, b: u32, limbs: usize) -> Result<Modulus, Error> {
    let d = 1usize << lg;
    let bits = n.bit_len();
    let m = (UBig::ONE << (d * b as usize)) - UBig::ONE;
    let s = UBig::ONE << (32 * limbs);
    let m_mod = &m % n;
    let s_mod = &s % n;
    // x N + y R' = 1: x is N^-1 mod R'
    let (g, x, _) = n.gcd_ext(&m);
    if g != UBig::ONE {
        return Err(Error::TransformNotCoprime { bits });
    }
    let n_inv = reduced(x, &m);
    // x = -N^-1 mod 2^k, k doubling from 32 bits up to the R of the buffers
    let bits_r = 32 * limbs;
    let mut x = UBig::from(u64::from(neg_inverse_mod_2_32(n.as_words()[0] as u32)));
    let mut known = 32;
    while known < bits_r {
        known = (2 * known).min(bits_r);
        let mask = (UBig::ONE << known) - UBig::ONE;
        let t = ((n * &x) & &mask) + UBig::from(2u8);
        x = (&x * &t) & &mask;
    }
    // N x + 1 = w R with N w = 1 (mod R): w is R^-1 mod N
    let s_inv = ((n * &x + UBig::ONE) >> bits_r) % n;
    // K = R' / R, K2 = R'^2 / R, SR = R' R (mod N)
    let k = &m_mod * &s_inv % n;
    let k2 = &k * &m_mod % n;
    let sr = &m_mod * &s_mod % n;
    let nd = digits(n, d, b);
    let mut ntop = d - 1;
    while ntop > 0 && nd[ntop] == 0 {
        ntop -= 1;
    }
    if ntop < 3 {
        return Err(Error::ModulusTooSmall {
            bits,
            min_bits: 4 * b as usize,
        });
    }
    // the top digit first: d_ntop B^3 + ... + d_(ntop - 3)
    let mut nhi = 0f64;
    for &x in nd[ntop - 3..=ntop].iter().rev() {
        nhi = nhi * (1u64 << b) as f64 + f64::from(x);
    }
    let mut n2 = vec![0u32; limbs];
    assert!(limbs::to_limbs(&(n + n), &mut n2));
    Ok(Modulus {
        n: nd,
        one: digits(&m_mod, d, b),
        np: digits(&(&m - &n_inv), d, b),
        k: digits(&k, d, b),
        k2: digits(&k2, d, b),
        s: digits(&s_mod, d, b),
        sr: digits(&sr, d, b),
        ntop: ntop as i32,
        nhi,
        n2,
    })
}

/// Whether N shares a factor with R' = B^D - 1, so that the transforms
/// cannot compute with it.  R' is divisible by 2^k - 1 for every k that
/// divides b D, so always by 3, 5, 17 and 257: a number taken at random has
/// only even odds, while a large prime (ECPP's candidates) or a product of
/// large ones (ECM's) is coprime to it for all practical purposes.
pub(crate) fn shares_factor(n: &UBig, lg: u32, b: u32) -> bool {
    let m = (UBig::ONE << ((1usize << lg) * b as usize)) - UBig::ONE;
    crate::host::gcd(&(&m % n), n) != UBig::ONE
}

/// x mod m for a signed x, in [0, m).
fn reduced(x: IBig, m: &UBig) -> UBig {
    let (sign, mag) = x.into_parts();
    let r = &mag % m;
    if sign == Sign::Negative && r != UBig::ZERO {
        m - r
    } else {
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::Shape;
    use crate::test_util::Rng;

    /// The first of n, n + 2, ... the transforms can compute with.
    fn coprime(n: UBig, lg: u32, b: u32) -> UBig {
        let mut n = n;
        while shares_factor(&n, lg, b) {
            n += UBig::from(2u8);
        }
        n
    }

    #[test]
    fn tables_are_consistent() {
        let low = |x: u64| x & 0xffff_ffff;
        let high = |x: u64| x >> 32;
        for lg in [8, 10, 11, 12] {
            let d = 1usize << lg;
            let t = tables(lg);
            for pt in &t.primes {
                let p = u64::from(pt.p);
                // -1/p mod 2^32
                assert_eq!((p * u64::from(pt.pinv)) as u32, u32::MAX);
                // w is of order D and psi of order 2D
                let (w, psi) = (low(pt.w[1]), low(pt.psi[1]));
                assert_eq!(pow_mod(w, (d / 2) as u64, p), p - 1);
                assert_eq!(pow_mod(w, d as u64, p), 1);
                assert_eq!(pow_mod(psi, d as u64, p), p - 1);
                assert_eq!((low(pt.w[1]), low(pt.psi[1])), (w, psi));
                for k in 0..d / 2 {
                    let (x, xi) = (low(pt.w[k]), low(pt.wi[k]));
                    assert_eq!(x, pow_mod(w, k as u64, p));
                    assert_eq!(xi, pow_mod(x, p - 2, p));
                    assert_eq!(high(pt.w[k]), u64::from(shoup(x, pt.p)));
                    assert_eq!(high(pt.wi[k]), u64::from(shoup(xi, pt.p)));
                }
                for i in 0..d {
                    let (x, xi) = (low(pt.psi[i]), low(pt.ipsi[i]));
                    assert_eq!(x, pow_mod(psi, i as u64, p));
                    // psi^-i 2^32 / D
                    assert_eq!(xi * x % p, u64::from(pt.sc));
                    assert_eq!(high(pt.psi[i]), u64::from(shoup(x, pt.p)));
                    assert_eq!(high(pt.ipsi[i]), u64::from(shoup(xi, pt.p)));
                }
                // 2^32 / D mod p
                assert_eq!(u64::from(pt.sc) * d as u64 % p, (1u64 << 32) % p);
                assert_eq!(
                    u64::from(pt.sc_sh),
                    u64::from(shoup(u64::from(pt.sc), pt.p))
                );
            }
            let [p0, p1] = PRIMES.map(u64::from);
            assert_eq!((p0 * u64::from(t.g)) % p1, 1);
            assert_eq!(
                u64::from(t.g_sh),
                u64::from(shoup(u64::from(t.g), PRIMES[1]))
            );
            assert_eq!(t.p01, p0 * p1);
        }
    }

    #[test]
    fn digits_round_trip() {
        let mut rng = Rng::new(71);
        for (lg, b) in [(10, 14), (11, 17), (12, 20)] {
            let d = 1usize << lg;
            let cap = UBig::ONE << (d * b as usize);
            for _ in 0..8 {
                let x = rng.below(&cap);
                let dg = digits(&x, d, b);
                assert!(dg.iter().all(|&v| v >= 0 && (v as u64) < 1 << b));
                assert_eq!(value(&dg, b), IBig::from(x));
            }
            // signed digits, summed another way
            let dg: Vec<i32> = (0..d).map(|i| (i as i32 % 7) - 3).collect();
            let want = dg.iter().enumerate().fold(IBig::from(0u8), |acc, (i, &x)| {
                acc + IBig::from(x) * IBig::from(UBig::ONE << (i * b as usize))
            });
            assert_eq!(value(&dg, b), want);
        }
    }

    /// The value as a double, from its leading 53 bits.
    fn leading(x: &UBig) -> f64 {
        let shift = x.bit_len().saturating_sub(53);
        let top = (x >> shift).to_string().parse::<f64>().unwrap();
        top * 2f64.powi(shift as i32)
    }

    #[test]
    fn modulus_constants() {
        let mut rng = Rng::new(72);
        let zero = IBig::from(0u8);
        for (lg, b) in [(10, 14), (10, 21), (11, 17), (12, 16), (12, 20)] {
            let shape = Shape::nmul(lg, b);
            let (d, limbs) = (8 * shape.tpi as usize, shape.limbs());
            let s = UBig::ONE << (32 * limbs);
            let m = (UBig::ONE << (d * b as usize)) - UBig::ONE;
            let full = shape.max_bits();
            let big = UBig::ONE << b as usize;
            let ns = [
                coprime(rng.odd_ubig(full), lg, b),
                coprime((UBig::ONE << (full - 7)) - UBig::from(1u8), lg, b),
                coprime(rng.odd_ubig(1000), lg, b),
                // a top digit of B - 1 over two zeros and a 1: the top four
                // digits read the wrong way round would overestimate N by
                // the top digit's factor
                coprime(
                    (&big - UBig::from(1u8)) << (b as usize * (d - 4))
                        | UBig::ONE << (b as usize * (d - 7))
                        | rng.odd_ubig(b as usize * (d - 7)),
                    lg,
                    b,
                ),
            ];
            for n in &ns {
                let c = modulus(n, lg, b, limbs).unwrap();
                let (ni, mi, si) = (
                    IBig::from(n.clone()),
                    IBig::from(m.clone()),
                    IBig::from(s.clone()),
                );
                assert_eq!(c.n, digits(n, d, b));
                // R' mod N (the digit domain's 1) and R mod N
                assert_eq!(value(&c.one, b), IBig::from(&m % n));
                assert_eq!(value(&c.s, b), IBig::from(&s % n));
                // N' = -N^-1 mod R'
                assert_eq!((value(&c.np, b) * &ni + 1) % &mi, zero);
                assert!(value(&c.np, b) > zero && value(&c.np, b) < mi);
                // K = R' / R, K2 = R'^2 / R, SR = R' R (mod N)
                assert_eq!((value(&c.k, b) * &si - &mi) % &ni, zero);
                assert_eq!((value(&c.k2, b) * &si - &mi * &mi) % &ni, zero);
                assert_eq!((value(&c.sr, b) - &mi * &si) % &ni, zero);
                // the top of N
                let top = n >> (c.ntop as usize * b as usize);
                assert!(top >= UBig::ONE && top < UBig::ONE << b as usize);
                // the top four digits, the top one first, as a double
                assert!(c.nhi >= 2f64.powi(3 * 14) && c.nhi <= 2f64.powi(4 * b as i32 + 1));
                let want = leading(&(n >> (b as usize * (c.ntop as usize - 3))));
                assert!(
                    (c.nhi - want).abs() <= want * 2f64.powi(-50),
                    "nhi {} is not N / B^(ntop - 3) = {want}",
                    c.nhi
                );
                assert_eq!(limbs::from_limbs(&c.n2), n + n);
            }
            // a modulus that shares a factor with R' = B^D - 1: B - 1 divides it
            let factor = (UBig::ONE << b as usize) - UBig::from(1u8);
            let n = factor.clone() * rng.odd_ubig(full - b as usize);
            assert!(matches!(
                modulus(&n, lg, b, limbs),
                Err(Error::TransformNotCoprime { bits }) if bits == n.bit_len()
            ));
            // too small for the quotient estimates (89 divides no B^D - 1
            // here: the order of 2 mod 89 is 11, and no b is a multiple)
            let n = UBig::from(89u8);
            assert!(matches!(
                modulus(&n, lg, b, limbs),
                Err(Error::ModulusTooSmall { bits: 7, min_bits }) if min_bits == 4 * b as usize
            ));
            // and the smallest that does: four digits (2^(4b) + 1 itself
            // divides B^D - 1)
            let n = coprime((UBig::ONE << (4 * b as usize)) + UBig::from(1u8), lg, b);
            assert_eq!(n.bit_len(), 4 * b as usize + 1);
            modulus(&n, lg, b, limbs).unwrap();
        }
        // several at a time: what one at a time gives
        let shape = Shape::nmul(10, 14);
        let ns: Vec<UBig> = (0..5)
            .map(|_| coprime(rng.odd_ubig(3000), 10, 14))
            .collect();
        let want: Vec<_> = ns
            .iter()
            .map(|n| modulus(n, 10, 14, shape.limbs()).unwrap())
            .collect();
        assert_eq!(moduli(&ns, 10, 14, shape.limbs()).unwrap(), want);
    }
}
