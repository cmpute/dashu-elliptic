//! One root of a monic polynomial that splits completely over the prime
//! field of a large n: the random splitting of dashu-poly, with the
//! powering carried by integer products.  A product of two polynomials is
//! one product of integers (Kronecker substitution), the reduction modulo
//! the monic divisor goes through the inverse of its reverse, and as the
//! base of the powering is linear, its multiplications are a shift and a
//! scalar product.  dashu-poly multiplies coefficient by coefficient and
//! divides at every step.  The splitting is by the k-th power character for
//! the largest k at most the degree with k | n - 1, where dashu-poly takes
//! the quadratic character: k parts at every exponentiation instead of two,
//! so fewer exponentiations.  Below [`BITS`], and when the splitting does
//! not come apart, [`super::roots::root_of`] stays with dashu-poly.

use dashu_base::BitTest as _;
use dashu_int::fast_div::ConstDivisor;
use dashu_int::monty::{Montgomery, MontgomeryRepr};
use dashu_int::UBig;
use dashu_poly::PolyInCtx;

use super::roots::RootError;
use crate::rng::Rng;
use crate::scan::mod_small;

/// From this size of n on, the root of a polynomial of degree 5 or more
/// comes from here: measured on this machine, the root takes a third of
/// dashu-poly's time at 256 bits, a fifth at 8192; at 128 bits as long.
pub(crate) const BITS: usize = 256;

/// Random draws offered to a factor before the splitting gives up on it,
/// as dashu-poly: d linear factors stay together after one draw with
/// probability k^(1-d), k at most the degree.
const TRIES: usize = 16;

/// The prime field: the odd modulus, and its divisor, which reduces what a
/// product lets grow beyond it.
struct Field {
    n: UBig,
    divisor: ConstDivisor,
}

impl Field {
    fn new(n: UBig) -> Self {
        Self { divisor: ConstDivisor::new(n.clone()), n }
    }

    /// x modulo n, in 0..n.
    fn reduce(&self, x: UBig) -> UBig {
        self.divisor.reduce(x).residue()
    }

    /// a + b modulo n, both in 0..n.
    fn sum(&self, a: &UBig, b: &UBig) -> UBig {
        let s = a + b;
        if &s < &self.n { s } else { &s - &self.n }
    }

    /// a - b modulo n, both in 0..n.
    fn difference(&self, a: &UBig, b: &UBig) -> UBig {
        if a >= b { a - b } else { &self.n - (b - a) }
    }
}

/// The coefficients of `a` and of `b` packed at windows of `w` words: two
/// integers whose product holds the convolution, every coefficient of which
/// is below min(m, n) (n - 1)^2 < 2^(64 w).  `None` when a side is empty.
fn pack(a: &[UBig], b: &[UBig], bits: usize) -> Option<(usize, UBig, UBig)> {
    if a.is_empty() || b.is_empty() {
        return None;
    }
    let shortest = a.len().min(b.len());
    let w = (2 * bits + (usize::BITS - shortest.leading_zeros()) as usize + 1).div_ceil(u64::BITS as usize);
    let one = |p: &[UBig]| {
        let mut words = vec![0u64; p.len() * w];
        for (i, c) in p.iter().enumerate() {
            words[i * w..i * w + c.as_words().len()].copy_from_slice(c.as_words());
        }
        UBig::from_words(&words)
    };
    Some((w, one(a), one(b)))
}

/// The `len` coefficients of a convolution read back from its integer
/// product, each reduced.
fn unpack(field: &Field, w: usize, len: usize, product: UBig) -> Vec<UBig> {
    let mut words = vec![0u64; len * w];
    let top = product.as_words();
    let prefix = top.len().min(words.len());
    words[..prefix].copy_from_slice(&top[..prefix]);
    words.chunks_exact(w).map(|window| field.reduce(UBig::from_words(window))).collect()
}

/// a·b over the field, its first `len` coefficients: the convolution by
/// one integer product.
fn product(field: &Field, a: &[UBig], b: &[UBig], len: usize) -> Vec<UBig> {
    match pack(a, b, field.n.bit_len()) {
        Some((w, pa, pb)) => unpack(field, w, len, pa * pb),
        None => Vec::new(),
    }
}

/// The monic polynomial the powers are taken modulo, with the inverse of
/// its reverse over the field: the reduction of a product.
struct Modulus<'a> {
    field: &'a Field,
    /// The coefficients, ascending, the leading one being 1.
    g: Vec<UBig>,
    /// (x^d g(1/x))^(-1) modulo x^(d-1), d the degree of g: d - 1
    /// coefficients, by inv_0 = 1 and inv_k = -sum g_(d-i) inv_(k-i).
    inverse: Vec<UBig>,
}

impl<'a> Modulus<'a> {
    fn new(field: &'a Field, g: Vec<UBig>) -> Self {
        let d = g.len() - 1;
        let mut inverse = Vec::with_capacity(d);
        if d >= 2 {
            inverse.push(UBig::from(1u8));
            for k in 1..d - 1 {
                let mut sum = UBig::from(0u8);
                for i in 1..=k {
                    sum += &g[d - i] * &inverse[k - i];
                }
                let sum = field.reduce(sum);
                inverse.push(if sum.is_zero() { sum } else { &field.n - sum });
            }
        }
        Self { field, g, inverse }
    }

    /// a·b modulo g, the reduced polynomials `a` and `b` (d coefficients
    /// each): the product, the quotient q of it by g from its top d - 1
    /// coefficients and the inverse of the reverse of g, and the remainder
    /// a·b - q·g.
    fn product(&self, a: &[UBig], b: &[UBig]) -> Vec<UBig> {
        let (d, field) = (self.g.len() - 1, self.field);
        // every coefficient of the product is wanted: the top d - 1 for the quotient, the rest for the remainder
        let mut p = product(field, a, b, 2 * d - 1);
        p.resize(2 * d - 1, UBig::from(0u8));
        // rev (q) is rev (the top d - 1 coefficients of p) . inverse, modulo x^(d-1)
        let top: Vec<UBig> = p[d..].iter().rev().cloned().collect();
        let mut q = product(field, &top, &self.inverse, d - 1);
        q.resize(d - 1, UBig::from(0u8));
        q.reverse();
        // the coefficients of q·g below x^d: the leading 1 of g plays in none of them
        let qg = product(field, &q, &self.g[..d], d);
        let zero = UBig::from(0u8);
        (0..d).map(|i| field.difference(&p[i], qg.get(i).unwrap_or(&zero))).collect()
    }

    fn square(&self, a: &[UBig]) -> Vec<UBig> {
        self.product(a, a)
    }

    /// a·(x + c) modulo g, the reduced polynomial `a`: a shift and a scalar
    /// product, the coefficient of x^d folded back through g.
    fn times(&self, a: &[UBig], c: &UBig) -> Vec<UBig> {
        let (d, field) = (self.g.len() - 1, self.field);
        let zero = UBig::from(0u8);
        let mut t: Vec<UBig> = (0..=d)
            .map(|i| {
                let scaled = if i < d { field.reduce(c * &a[i]) } else { zero.clone() };
                if i > 0 { field.sum(&a[i - 1], &scaled) } else { scaled }
            })
            .collect();
        let top = t.pop().expect("d + 1 coefficients");
        if !top.is_zero() {
            for i in 0..d {
                t[i] = field.difference(&t[i], &field.reduce(&top * &self.g[i]));
            }
        }
        t
    }

    /// (x + c)^e modulo g, from the top bit of e: a square at every bit, a
    /// multiplication by x + c at every 1.
    fn power(&self, c: &UBig, e: &UBig) -> Vec<UBig> {
        let d = self.g.len() - 1;
        let mut result = vec![UBig::from(0u8); d];
        if e.bit_len() == 0 {
            result[0] = UBig::from(1u8);
            return result;
        }
        (result[0], result[1]) = (c.clone(), UBig::from(1u8));
        for i in (0..e.bit_len() - 1).rev() {
            result = self.square(&result);
            if e.bit(i) {
                result = self.times(&result, c);
            }
        }
        result
    }
}

/// gcd(g, h - z) over the field of the ring, as dashu-poly computes it:
/// monic; `Err` when a leading coefficient has no inverse.
fn gcd(ring: &MontgomeryRepr, g: &[UBig], h: &[UBig], z: &UBig) -> Result<Vec<UBig>, RootError> {
    let to = |p: &[UBig]| p.iter().map(|c| ring.reduce(c.clone())).collect::<Vec<_>>();
    let mut hm = to(h);
    hm.resize(g.len(), ring.reduce(0u8));
    hm[0] = &hm[0] - &ring.reduce(z.clone());
    PolyInCtx::from_vec(ring, to(g)).gcd_mod(&PolyInCtx::from_vec(ring, hm)).map(|d| d.coeffs().iter().map(|c| c.residue()).collect()).map_err(|_| RootError::NotInvertible)
}

/// A primitive k-th root of unity of the field, from a random element that
/// is not a k-th power: zeta = w^((n-1)/k), of order k: zeta^(k/p) != 1
/// for every prime p | k.
fn root_of_unity(ring: &MontgomeryRepr, field: &Field, k: u64, rng: &mut Rng) -> Option<UBig> {
    let one = UBig::from(1u8);
    let e = (&field.n - &one) / &UBig::from(k);
    (0..100).find_map(|_| {
        let zeta = ring.reduce(rng.next_below(&field.n)).pow(&e).residue();
        let power = |e: u64| ring.reduce(zeta.clone()).pow(&UBig::from(e)).residue();
        let primitive = (2..=k).filter(|p| k % p == 0 && dashu_ntheory::is_probable_prime(&UBig::from(*p))).all(|p| power(k / p) != one);
        (zeta != one && primitive).then_some(zeta)
    })
}

/// One root of the monic `f`, of degree at least 2, which splits
/// completely over the field of the ring; `Err(NotFound)` when a factor
/// does not come apart in [`TRIES`] draws, `Err(NotInvertible)` when a
/// leading coefficient of the euclidean algorithm has no inverse.  The
/// draws follow the coefficients, so that a polynomial has the same root
/// wherever it is asked for.
pub(super) fn root(ring: &MontgomeryRepr, f: &[Montgomery<'_>]) -> Result<UBig, RootError> {
    let field = Field::new(ring.reduce(1u8).modulus().clone());
    let f: Vec<UBig> = f.iter().map(|c| c.residue()).collect();
    let mut seed = 0x9e3779b97f4a7c15u64;
    for c in &f {
        for &w in c.as_words() {
            seed = (seed ^ w.wrapping_mul(0xbf58476d1ce4e5b9)).rotate_left(29);
        }
    }
    let mut rng = Rng::from_seed(seed);
    let mut g = f.clone();
    // the character of the current factor: the k, its exponent and its root of unity
    let (mut k, mut e, mut zeta) = (u64::MAX, UBig::from(0u8), UBig::from(0u8));
    loop {
        if g.len() == 2 {
            return Ok(if g[0].is_zero() { g[0].clone() } else { &field.n - &g[0] });
        }
        let degree = g.len() - 1;
        if k as usize > degree {
            k = (2..=degree as u64).rev().find(|k| mod_small(&(&field.n - UBig::from(1u8)), *k) == 0).expect("n - 1 is even");
            e = (&field.n - UBig::from(1u8)) / &UBig::from(k);
            zeta = root_of_unity(ring, &field, k, &mut rng).ok_or(RootError::NotFound)?;
        }
        let modulus = Modulus::new(&field, g.clone());
        let mut split: Option<Vec<UBig>> = None;
        for _ in 0..TRIES {
            let h = modulus.power(&rng.next_below(&field.n), &e);
            let mut power = UBig::from(1u8);
            for _ in 0..k {
                // the roots of g by the k-th power character of (root + r):
                // h is zeta^j at a root, the gcd takes those of one j
                let d = gcd(ring, &g, &h, &power)?;
                if d.len() > 1 && d.len() < g.len() && split.as_ref().is_none_or(|s| d.len() < s.len()) {
                    split = Some(d);
                }
                power = &power * &zeta % &field.n;
            }
            if split.is_some() {
                break;
            }
        }
        g = split.ok_or(RootError::NotFound)?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_poly::fp::FpMontyRing;

    fn field_of(p: UBig) -> (MontgomeryRepr, Field) {
        let ring = MontgomeryRepr::new(p);
        let field = Field::new(ring.reduce(1u8).modulus().clone());
        (ring, field)
    }

    /// A prime of `bits` bits and its field.
    fn prime(bits: usize, rng: &mut Rng) -> (MontgomeryRepr, Field) {
        if bits <= 2048 {
            let top = UBig::from(1u8) << (bits - 1);
            field_of(dashu_ntheory::next_prime(&(rng.next_below(&top) | &top)))
        } else {
            field_of(crate::testutil::prime_of_size(bits, rng))
        }
    }

    /// The field of a prime of `bits` bits with n = 1 (mod p): as at a
    /// level of degree p of a tower, where the k-th power character is the
    /// p-th, and the powering splits all p roots apart at once.
    fn prime_of_level(bits: usize, rng: &mut Rng, p: u64) -> (MontgomeryRepr, Field) {
        field_of(crate::testutil::prime_in_class(bits, rng, p, 1))
    }

    fn random<'a>(field: &Field, rng: &mut Rng, len: usize) -> Vec<UBig> {
        (0..len).map(|_| rng.next_below(&field.n)).collect()
    }

    fn monic<'a>(field: &Field, rng: &mut Rng, degree: usize) -> Vec<UBig> {
        let mut g = random(field, rng, degree + 1);
        g[degree] = UBig::from(1u8);
        g
    }

    fn monty<'a>(ring: &'a MontgomeryRepr, p: &[UBig]) -> Vec<Montgomery<'a>> {
        p.iter().map(|c| ring.reduce(c.clone())).collect()
    }

    fn residues(p: &[Montgomery<'_>]) -> Vec<UBig> {
        p.iter().map(|c| c.residue()).collect()
    }

    /// prod (X - root) over the field, ascending and monic.
    fn product_of_roots(field: &Field, roots: &[UBig]) -> Vec<UBig> {
        let mut out = vec![UBig::from(1u8)];
        for r in roots {
            let mut next = vec![UBig::from(0u8); out.len() + 1];
            for (i, c) in out.iter().enumerate() {
                next[i + 1] = field.sum(&next[i + 1], c);
                next[i] = field.difference(&next[i], &field.reduce(r * c));
            }
            out = next;
        }
        out
    }

    #[test]
    fn the_product_is_the_convolution() {
        let mut rng = Rng::from_seed(3);
        for bits in [31usize, 127, 1024] {
            let (_, field) = prime(bits, &mut rng);
            for (m, n) in [(1usize, 1usize), (2, 3), (5, 5), (11, 7), (23, 23)] {
                let (a, b) = (random(&field, &mut rng, m), random(&field, &mut rng, n));
                let schoolbook = |k: usize| {
                    let mut s = UBig::from(0u8);
                    for i in 0..m {
                        for j in 0..n {
                            if i + j == k {
                                s += &a[i] * &b[j];
                            }
                        }
                    }
                    field.reduce(s)
                };
                assert_eq!(product(&field, &a, &b, m + n - 1), (0..m + n - 1).map(schoolbook).collect::<Vec<_>>(), "{bits} bits, {m} x {n}");
            }
            assert!(product(&field, &[], &random(&field, &mut rng, 3), 3).is_empty());
        }
    }

    #[test]
    fn the_power_is_dashu_poly_s() {
        // the remainder of a product and (x + c)^e as dashu-poly has them
        let mut rng = Rng::from_seed(5);
        for bits in [31usize, 127, 1024] {
            let (ring, field) = prime(bits, &mut rng);
            for degree in 2..=12 {
                let g = monic(&field, &mut rng, degree);
                let modulus = Modulus::new(&field, g.clone());
                let gm = PolyInCtx::from_vec(&ring, monty(&ring, &g));
                let expected = |p: PolyInCtx<Montgomery<'_>>| {
                    let mut p = residues(p.coeffs());
                    p.resize(degree, UBig::from(0u8));
                    p
                };
                for _ in 0..3 {
                    let (a, b) = (random(&field, &mut rng, degree), random(&field, &mut rng, degree));
                    let (am, bm) = (PolyInCtx::from_vec(&ring, monty(&ring, &a)), PolyInCtx::from_vec(&ring, monty(&ring, &b)));
                    assert_eq!(modulus.product(&a, &b), expected(am.mul(&bm).rem(&gm).unwrap()), "{bits} bits, degree {degree}");
                    assert_eq!(modulus.times(&a, &b[0]), expected(am.mul(&PolyInCtx::from_vec(&ring, monty(&ring, &[b[0].clone(), UBig::from(1u8)]))).rem(&gm).unwrap()), "{bits} bits, degree {degree}");
                }
                for e in [0u64, 1, 2, 3, 255, 256, 65537] {
                    let c = rng.next_below(&field.n);
                    let base = PolyInCtx::from_vec(&ring, monty(&ring, &[c.clone(), UBig::from(1u8)]));
                    assert_eq!(modulus.power(&c, &UBig::from(e)), expected(base.powmod(&UBig::from(e), &gm).unwrap()), "{bits} bits, degree {degree}, e = {e}");
                }
            }
        }
    }

    #[test]
    fn one_root_of_a_splitting_polynomial() {
        // every k the degree and n - 1 allow: the root is one of them, and the one dashu-poly verifies
        let mut rng = Rng::from_seed(7);
        for bits in [31usize, 127, 1024, 2048] {
            let (ring, field) = prime(bits, &mut rng);
            for degree in 2..=12 {
                for _ in 0..6 {
                    let roots: Vec<UBig> = (0..degree).map(|_| rng.next_below(&field.n)).collect();
                    let f = product_of_roots(&field, &roots);
                    let fm = monty(&ring, &f);
                    let root = root(&ring, &fm).unwrap_or_else(|error| panic!("{bits} bits, degree {degree}: {error:?}"));
                    assert!(roots.contains(&root), "{bits} bits, degree {degree}: a root that is not one of them");
                    assert!(crate::poly::roots::is_root(&ring, &fm, &ring.reduce(root)), "{bits} bits, degree {degree}");
                }
            }
        }
    }

    #[test]
    fn the_same_polynomial_has_the_same_root() {
        let mut rng = Rng::from_seed(9);
        let (ring, field) = prime(2048, &mut rng);
        let roots: Vec<UBig> = (0..7).map(|_| rng.next_below(&field.n)).collect();
        let f = monty(&ring, &product_of_roots(&field, &roots));
        let first = root(&ring, &f).expect("a root");
        assert!(roots.contains(&first));
        assert_eq!(root(&ring, &f), Ok(first));
    }

    #[test]
    fn a_polynomial_that_does_not_split() {
        // an irreducible factor stays whole: the root finding gives up on it,
        // and a linear factor next to it is found all the same
        let mut rng = Rng::from_seed(11);
        let (ring, field) = prime(127, &mut rng);
        let fp = FpMontyRing::new(&ring).unwrap();
        let irreducible = loop {
            let g = monic(&field, &mut rng, 4);
            if fp.poly(monty(&ring, &g)).is_irreducible() {
                break g;
            }
        };
        let zero = UBig::from(0u8);
        let times = |a: &[UBig], b: &[UBig]| {
            let mut out = vec![UBig::from(0u8); a.len() + b.len() - 1];
            for (i, x) in a.iter().enumerate() {
                for (j, y) in b.iter().enumerate() {
                    out[i + j] = field.sum(&out[i + j], &field.reduce(x * y));
                }
            }
            out
        };
        assert_eq!(root(&ring, &monty(&ring, &irreducible)), Err(RootError::NotFound));
        assert_eq!(root(&ring, &monty(&ring, &times(&irreducible, &[UBig::from(1u8)]))), Err(RootError::NotFound));
        let (r, other) = (rng.next_below(&field.n), rng.next_below(&field.n));
        let f = times(&times(&irreducible, &[field.difference(&zero, &r), UBig::from(1u8)]), &[field.difference(&zero, &other), UBig::from(1u8)]);
        let found = root(&ring, &monty(&ring, &f)).unwrap();
        assert!(found == r || found == other);
    }

    #[test]
    #[ignore]
    fn the_time_of_the_pieces() {
        // what the pieces of a square cost at the sizes of the proofs, next
        // to a Montgomery multiplication: the reduction of a coefficient, the
        // integer products of the convolutions, and the square whole
        let mut rng = Rng::from_seed(17);
        fn time(reps: usize, mut run: impl FnMut()) -> f64 {
            let start = std::time::Instant::now();
            for _ in 0..reps {
                run();
            }
            start.elapsed().as_secs_f64() / reps as f64
        }
        for bits in [4096usize, 8192, 16384] {
            let (ring, field) = prime(bits, &mut rng);
            let words = (2 * bits + 8).div_ceil(64);
            let x = ring.reduce(UBig::from(0x9e3779b97f4a7c15u64).pow(40) % &field.n);
            let mut y = x.clone();
            let modmul = time(2000, || y = &y * &x);
            let double = &field.n * &field.n;
            let mut r = double.clone();
            let reduction = time(200, || r = field.reduce(double.clone()));
            let mut line = format!("bits {bits}: modmul {:.0} us; the reduction of n^2 {:.0} us;", modmul * 1e6, reduction * 1e6);
            for m in [3usize, 5, 7, 11, 23] {
                let a = UBig::from_words(&vec![0x9e3779b97f4a7c15u64; m * words]);
                let b = UBig::from_words(&vec![0xbf58476d1ce4e5b9u64; m * words]);
                let product = time(30, || r = &a * &b);
                let square = time(30, || r = a.sqr());
                let mut a = random(&field, &mut rng, m);
                let modulus = Modulus::new(&field, monic(&field, &mut rng, m));
                let whole = time(10, || a = modulus.square(&a));
                line += &format!(" {m} x {m} words: {:.0} us, squared {:.0} us, a square of the polynomial {:.0} us;", product * 1e6, square * 1e6, whole * 1e6);
            }
            eprintln!("{line}");
        }
    }

    #[test]
    #[ignore]
    fn the_time_of_a_root_below() {
        // where the products take over from dashu-poly: the small sizes,
        // both ways, five polynomials by degree
        let mut rng = Rng::from_seed(29);
        for bits in [256usize, 512, 1024, 2048] {
            for degree in [5usize, 7, 11, 13, 19, 23] {
                let (ring, field) = prime_of_level(bits, &mut rng, degree as u64);
                let fp = FpMontyRing::new(&ring).unwrap();
                let (mut theirs, mut ours) = (0.0, 0.0);
                for _ in 0..5 {
                    let f = monty(&ring, &product_of_roots(&field, &(0..degree).map(|_| rng.next_below(&field.n)).collect::<Vec<_>>()));
                    let start = std::time::Instant::now();
                    root(&ring, &f).expect("a root");
                    ours += start.elapsed().as_secs_f64();
                    let start = std::time::Instant::now();
                    fp.poly(f.to_vec()).root_split().expect("a root");
                    theirs += start.elapsed().as_secs_f64();
                }
                eprintln!("degree {degree} at {bits} bits: here {:.4} s, dashu-poly {:.4} s, {:.1} x", ours / 5.0, theirs / 5.0, theirs / ours);
            }
        }
    }

    #[test]
    #[ignore]
    fn the_time_of_a_root() {
        // a root at the degrees of the levels and the sizes of the proofs,
        // n = 1 (mod p) as at a level: three polynomials by degree at 4096
        // bits, two at 8192, one at 16384; dashu-poly where it takes less
        // than a minute
        let mut rng = Rng::from_seed(13);
        for (bits, count) in [(4096usize, 3), (8192, 2), (16384, 1)] {
            for degree in [5usize, 7, 11, 13, 19, 23] {
                let (ring, field) = prime_of_level(bits, &mut rng, degree as u64);
                let fp = FpMontyRing::new(&ring).unwrap();
                let (mut ours, mut theirs) = (0.0, 0.0);
                for _ in 0..count {
                    let f = monty(&ring, &product_of_roots(&field, &(0..degree).map(|_| rng.next_below(&field.n)).collect::<Vec<_>>()));
                    let start = std::time::Instant::now();
                    let root = root(&ring, &f).expect("a root");
                    ours += start.elapsed().as_secs_f64();
                    assert!(crate::poly::roots::is_root(&ring, &f, &ring.reduce(root)));
                    if bits == 4096 {
                        let start = std::time::Instant::now();
                        let root = fp.poly(f.to_vec()).root_split().expect("a root");
                        theirs += start.elapsed().as_secs_f64();
                        assert!(crate::poly::roots::is_root(&ring, &f, &root));
                    }
                }
                eprintln!("degree {degree} at {bits} bits: {:.2} s{}", ours / count as f64, if theirs > 0.0 { format!(", dashu-poly {:.2} s, {:.1} x", theirs / count as f64, theirs / ours) } else { String::new() });
            }
        }
    }

    #[test]
    #[ignore]
    fn the_time_of_a_big_root() {
        // beyond the degree 23 the price is a line: a root at the degrees
        // of the factors of H_D over the genus field, where the pool has
        // such steps; n = 1 (mod the largest prime of the degree)
        let mut rng = Rng::from_seed(23);
        for (bits, count) in [(4096usize, 2), (8192, 1)] {
            for degree in [29usize, 85] {
                let p = [29u64, 17][usize::from(degree == 85)];
                let (ring, field) = prime_of_level(bits, &mut rng, p);
                let mut ours = 0.0;
                for _ in 0..count {
                    let f = monty(&ring, &product_of_roots(&field, &(0..degree).map(|_| rng.next_below(&field.n)).collect::<Vec<_>>()));
                    let start = std::time::Instant::now();
                    let root = root(&ring, &f).expect("a root");
                    ours += start.elapsed().as_secs_f64();
                    assert!(crate::poly::roots::is_root(&ring, &f, &ring.reduce(root)));
                }
                eprintln!("degree {degree} at {bits} bits: {:.2} s", ours / count as f64);
            }
        }
    }
}
