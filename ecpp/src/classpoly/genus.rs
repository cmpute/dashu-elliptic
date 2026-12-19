//! The factor of the Hilbert class polynomial over the genus field.
//!
//! Translated from FLINT's `genus_poly.c`.
//!
//! Let D = p_1^* ... p_g^* be a fundamental discriminant (with q0 in {-4, 8,
//! -8} counted among the p_i^* when D is even), K = Q(sqrt D), H its Hilbert
//! class field and L = K(sqrt(p_1^*), ..., sqrt(p_g^*)) the genus field, the
//! fixed field of the squares of the class group Cl = Gal(H / K), so that
//! [L : K] = 2^(g-1).  Accordingly H_D = prod_gamma F_gamma, where F_gamma is
//! the product of the (X - j(a)) over the classes a of a coset gamma of the
//! squares in Cl.  The F_gamma are the conjugates over K of F_0, the factor
//! of the principal genus, whose coefficients lie in L: by Artin reciprocity
//! the class a acts on sqrt(p_i^*) through the genus character
//! chi_i(a) = (p_i^* / a).  A coefficient c of F_0, written as
//! sum_S kappa_S b_S over the subsets S of {1, ..., g-1} with
//! b_S = prod_(i in S) sqrt(p_i^*), is recovered from its conjugates c_gamma
//! by the character sum kappa_S b_S = 2^(1-g) sum_gamma chi_gamma(S) c_gamma,
//! and the kappa_S = (U + V sqrt D) / 2^(g+1) / den(S) of a coefficient of
//! F_0 have integers U, V, with den(S) = prod_(i in S) |p_i^*|.
//!
//! Modulo a prime n with all chi_i(n) = 1 the square roots of the p_i^*
//! exist, and F_0 maps to a factor of H_D modulo n of degree o = h / 2^(g-1),
//! whose roots are j-invariants of curves with CM by the maximal order of K
//! just as well as those of H_D: a root of F_0 instead of H_D costs the
//! fraction 2^(1-g) of the work.

use std::f64::consts::{LOG2_E, PI};

use dashu_ball::{Ball, CBall};
use dashu_int::IBig;
use dashu_int::monty::{Montgomery, MontgomeryRepr};
use num_modular::ModularSymbols as _;


use super::numeric::{self as num};
use super::store::{Decoder, Encoder};
use dashu_quadratic::{QuadraticForm, reduced_forms};

use super::tower::parts;

/// The genus data of a discriminant: the part of the factor of H_D over the
/// genus field that depends on D only.
pub(crate) struct Genus {
    /// The degree of the factor: the odd part of the class number.
    o: usize,
    /// The prime discriminants p_i^*, D = prod p_i^*.
    pstar: Vec<i64>,
    /// For each coefficient k < o and each subset S of {1, ..., g-1} (a bit
    /// mask): kappa_{S,k} = (U + V sqrt D) / 2^(g+1) / den(S).
    kappa: Vec<Vec<(IBig, IBig)>>,
}

/// The Kronecker symbol (p / x) for a prime discriminant p and x > 0.
fn kronecker(p: i64, x: i64) -> i8 {
    let mut symbol = 1;
    let mut x = x;
    if p % 2 != 0 {
        // (p / 2) = (-1)^((p^2 - 1) / 8)
        while x % 2 == 0 {
            x /= 2;
            if p.rem_euclid(8) != 1 && p.rem_euclid(8) != 7 {
                symbol = -symbol;
            }
        }
    }
    if x == 1 {
        return symbol;
    }
    symbol
        * match p {
            // (-4 / x) = (-1 / x)
            -4 => (-1i8).pow(((x - 1) / 2) as u32),
            // (8 / x) = (2 / x)^2, (-8 / x) = (-2 / x) = 1 for x = 1, 3 (mod 8)
            8 => 1,
            -8 => if x % 8 == 1 || x % 8 == 3 { 1 } else { -1 },
            _ => crate::IBig::from(p).kronecker(&crate::UBig::from(x.unsigned_abs())),
        }
}

/// The genus of the form (a, b, c): the bit i is set when the genus
/// character (p_i^* / .) is -1 there, the character being taken at a, or at
/// c when p_i^* divides a (the two are equal since b^2 = D (mod 4 a c), and
/// one of them is prime to p_i^* since the form is primitive); for q0, at
/// the odd one of a and c.
fn genus(a: i64, c: i64, pstar: &[i64]) -> usize {
    pstar
        .iter()
        .enumerate()
        .filter(|&(_, p)| {
            let modulus = if p.abs() == 4 || p.abs() == 8 { 2 } else { p.abs() };
            let x = if a % modulus != 0 { a } else { c };
            kronecker(*p, x) == -1
        })
        .map(|(i, _)| 1 << i)
        .sum()
}

impl Genus {
    /// The genus data of the fundamental discriminant `d` = prod `pstar`;
    /// `None` for less than two prime discriminants, when the forms do not
    /// form 2^(g-1) genera (d is not fundamental), or when the kappa_S could
    /// not be identified.
    pub(crate) fn new(d: i64, pstar: &[i64]) -> Option<Genus> {
        let g = pstar.len();
        if g < 2 {
            return None;
        }
        let forms = reduced_forms(d);
        let genera: Vec<usize> = forms.iter().map(|form| { let (a, _, c) = parts(form); genus(a, c, pstar) }).collect();
        // the genera in the order of the forms: the principal form comes first
        let mut code_of = Vec::new();
        let mut index_of = vec![usize::MAX; 1 << g];
        for &code in &genera {
            if index_of[code] == usize::MAX {
                index_of[code] = code_of.len();
                code_of.push(code);
            }
        }
        let ngenus = 1 << (g - 1);
        if code_of.len() != ngenus || code_of[0] != 0 {
            return None;
        }
        let class_of: Vec<usize> = genera.iter().map(|&code| index_of[code]).collect();
        // the precision follows the height of the largest of the factors
        let lgmax = (0..ngenus)
            .map(|gamma| forms.iter().zip(&class_of).filter(|&(_, c)| *c == gamma).map(|(form, _)| 1.0 / parts(form).0 as f64).sum::<f64>())
            .fold(0.0, f64::max);
        let bound = PI * (d.unsigned_abs() as f64).sqrt() * lgmax * LOG2_E;
        let mut prec = (bound * 1.01) as usize + 40 + 2 * g;
        // a coefficient that is not identified at four precisions never will be
        for _ in 0..4 {
            if let Some(genus) = build(d, &forms, &class_of, &code_of, ngenus, pstar, prec) {
                return Some(genus);
            }
            prec = (prec as f64 * 1.5) as usize + 50;
        }
        None
    }

    /// The degree of the factor.
    #[cfg(test)]
    pub(crate) fn degree(&self) -> usize {
        self.o
    }

    /// The data for the cache ([`super::store`]).
    pub(super) fn encode(&self, out: &mut Encoder) {
        out.put_usize(self.o);
        out.put_list(&self.pstar, |out, p| out.put_usize(((*p << 1) ^ (*p >> 63)) as u64 as usize));
        out.put_list(&self.kappa, |out, row| {
            out.put_list(row, |out, (u, v)| {
                out.put_int(u);
                out.put_int(v);
            })
        });
    }

    /// The genus data of the discriminant `d` from the cache; `None` unless
    /// the prime discriminants are those of d and the data have their shape.
    pub(super) fn decode(d: i64, input: &mut Decoder) -> Option<Genus> {
        let zigzag = |value: usize| -> i64 { ((value as u64 >> 1) as i64) ^ -((value as u64 & 1) as i64) };
        let o = input.take_usize()?;
        let pstar = input.take_list(|input| input.take_usize().map(zigzag))?;
        let kappa = input.take_list(|input| {
            input.take_list(|input| {
                let u = input.take_int()?;
                Some((u, input.take_int()?))
            })
        })?;
        if !input.is_empty() || o == 0 || pstar.len() < 2 || kappa.len() != o || kappa.iter().any(|row| row.len() != kappa[0].len() || row.is_empty()) {
            return None;
        }
        (pstar.iter().product::<i64>() == d).then_some(Genus { o, pstar, kappa })
    }

    /// Whether the factor serves the prime discriminants `pstar` of d.
    pub(super) fn fits(&self, pstar: &[i64]) -> bool {
        pstar.len() == self.pstar.len() && pstar.iter().all(|p| self.pstar.contains(p))
    }

    /// The factor modulo the prime n, the modulus of `ring`: monic, of degree
    /// o, and dividing H_D modulo n.  `sqrts[i]` is a square root of
    /// `pstar[i]` modulo n, the prime discriminants of d in any order.
    /// `None` when a denominator is not invertible modulo n.
    pub(crate) fn factor<'a>(&self, ring: &'a MontgomeryRepr, pstar: &[i64], sqrts: &[Montgomery<'a>]) -> Option<Vec<Montgomery<'a>>> {
        // the square roots in the order of the coefficients
        let sqrts: Vec<&Montgomery<'a>> = self
            .pstar
            .iter()
            .map(|p| {
                let i = pstar.iter().position(|q| q == p)?;
                sqrts.get(i)
            })
            .collect::<Option<_>>()?;
        // sqrt(D) modulo n, consistent with the square roots of the p_i^*
        let sqrt_d = sqrts.iter().fold(ring.reduce(1u8), |acc, root| &acc * *root);
        let inv = |x: u64| ring.reduce(x).inv();
        let inv2 = inv(1u64 << (self.pstar.len() + 1))?;
        let mut factor = vec![ring.reduce(0u8); self.o + 1];
        factor[self.o] = ring.reduce(1u8);
        let mut b = vec![ring.reduce(1u8)];
        let mut den = vec![1u64];
        // the subsets S: b_S and den(S) from those of S without its lowest bit
        for s in 0..self.kappa[0].len() {
            if s > 0 {
                let low = s.trailing_zeros() as usize;
                b.push(&b[s & (s - 1)] * sqrts[low]);
                den.push(den[s & (s - 1)] * self.pstar[low].unsigned_abs());
            }
            let scale = &inv2 * &inv(den[s])?;
            for (k, row) in self.kappa.iter().enumerate() {
                let (u, v) = &row[s];
                // b_S (U + V sqrt D) / 2^(g+1) / den(S)
                let term = ring.reduce(v.clone()) * &sqrt_d;
                let term = (term + ring.reduce(u.clone())) * &scale * &b[s];
                factor[k] = &factor[k] + term;
            }
        }
        Some(factor)
    }
}

/// The genus data at the precision `prec`: the factors F_gamma as products
/// of real linear and quadratic factors, and the kappa_S rounded.
fn build(d: i64, forms: &[QuadraticForm], class_of: &[usize], code_of: &[usize], ngenus: usize, pstar: &[i64], prec: usize) -> Option<Genus> {
    let g = pstar.len();
    let mut factors: Vec<Vec<Vec<Ball>>> = vec![Vec::new(); ngenus];
    super::hilbert::real_factors(d, forms, prec, |i, factor| factors[class_of[i]].push(factor));
    let factors: Vec<Vec<Ball>> = factors.into_iter().map(|factors| num::product(factors, prec)).collect();
    let o = factors[0].len() - 1;
    if factors.iter().any(|f| f.len() != o + 1) {
        return None;
    }
    // the square roots of the p_i^*: the positive root, i sqrt(-p_i^*) for a negative p_i^*
    let roots: Vec<CBall> = pstar
        .iter()
        .map(|&p| {
            let root = Ball::from_int(IBig::from(p.unsigned_abs())).sqrt(prec);
            if p > 0 { CBall::from_re(root) } else { CBall::from_re(root).mul_i(false) }
        })
        .collect();
    let sqrt_d = roots.iter().fold(CBall::ONE, |acc, root| acc.mul(root, prec));
    let one = CBall::ONE;
    let mut b = vec![one.clone()];
    let mut den = vec![1u64];
    let scale = IBig::from(1u64 << (g + 1));
    let mut kappa = Vec::with_capacity(o);
    for k in 0..o {
        let coefficient: Vec<&Ball> = factors.iter().map(|f| &f[k]).collect();
        let mut row = Vec::with_capacity(ngenus);
        for s in 0..ngenus {
            if s > 0 {
                let low = s.trailing_zeros() as usize;
                b.push(b[s & (s - 1)].mul(&roots[low], prec));
                den.push(den[s & (s - 1)] * pstar[low].unsigned_abs());
            }
            // kappa_S b_S = 2^(1-g) sum_gamma chi_gamma(S) c_gamma,k
            let mut t = Ball::ZERO;
            for (c, &code) in coefficient.iter().zip(code_of) {
                if (code & s).count_ones() % 2 == 1 {
                    t = t.sub(c, prec);
                } else {
                    t = t.add(c, prec);
                }
            }
            let kappa_s = CBall::from_re(t.mul_pow2(1 - g as isize)).div(&b[s], prec);
            // kappa_S = (U + V sqrt D) / 2^(g+1) den(S)
            let big = IBig::from(den[s]);
            let u = kappa_s.re().mul_int(&scale, prec).mul_int(&big, prec).get_unique_int()?;
            let v = kappa_s.im().div(sqrt_d.im(), prec).mul_int(&scale, prec).mul_int(&big, prec).get_unique_int()?;
            row.push((u, v));
        }
        kappa.push(row);
    }
    Some(Genus { o, pstar: pstar.to_vec(), kappa })
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_poly::PolyInCtx;

    use crate::testutil::{evaluate, pstar, splitting_prime};

    /// F divides H_D modulo a prime that splits completely in the Hilbert
    /// class field, in the right degree, and its roots are roots of H_D.
    fn check(d: i64, y: u64, start: u64) {
        let pstar = pstar(d);
        let genus = Genus::new(d, &pstar).unwrap_or_else(|| panic!("D = {d}: no genus data"));
        let h = reduced_forms(d).len();
        assert_eq!(genus.degree() * (1 << (pstar.len() - 1)), h, "D = {d}");
        let ring = MontgomeryRepr::new(splitting_prime(d, y, start));
        let sqrts: Vec<_> = pstar.iter().map(|&p| ring.reduce(IBig::from(p)).sqrt().expect("a square modulo n")).collect();
        let factor = PolyInCtx::from_vec(&ring, genus.factor(&ring, &pstar, &sqrts).expect("a prime"));
        let hilbert = crate::poly::monic_mod(&ring, &crate::classpoly::ClassData::new().hilbert(d).unwrap()).unwrap();
        let hilbert = PolyInCtx::from_vec(&ring, hilbert);
        // F | H_D
        let remainder = hilbert.rem(&factor).expect("a monic divisor");
        assert!(remainder.coeffs().iter().all(Montgomery::is_zero), "D = {d}");
        assert_eq!(factor.degree(), Some(genus.degree()));
        for _ in 0..3 {
            let fp = crate::poly::roots::fp_ring(&ring).unwrap();
            let root = crate::poly::roots::root_of(&fp, factor.coeffs()).unwrap();
            assert!(evaluate(&ring, hilbert.coeffs(), &ring.reduce(root)).is_zero(), "D = {d}");
        }
    }

    #[test]
    fn the_prime_discriminants() {
        // odd D: the p^* of its prime factors, 1 mod 4 each, so that their product is D
        for (d, list) in [
            (-15i64, vec![-3i64, 5]),
            (-35, vec![5, -7]),
            (-231, vec![-3, -7, -11]),
            (-1155, vec![-3, 5, -7, -11]),
            // q0 = -4, 8, -8
            (-20, vec![5, -4]),
            (-24, vec![-3, 8]),
            (-40, vec![5, -8]),
            (-56, vec![-7, 8]),
            (-84, vec![-3, -7, -4]),
            (-120, vec![-3, 5, 8]),
            (-1848, vec![-3, -7, -11, 8]),
        ] {
            assert_eq!(pstar(d), list, "D = {d}");
        }
    }

    #[test]
    fn factors_divide_the_hilbert_class_polynomial() {
        // beyond the small table: two to four characters, q0 = -4, 8, -8, odd D, F linear and of higher degree
        for d in [-296, -404, -1256, -132, -84, -420, -520, -660, -1848] {
            check(d, 2, 3);
        }
        for d in [-1147, -455, -615, -1155] {
            check(d, 2, 3);
        }
    }

    #[test]
    fn every_discriminant_of_the_small_table() {
        // the "D h c0 ... ch" lines with at least two characters
        let mut count = 0;
        for line in include_str!("../../tests/data/hilbert-small.txt").lines() {
            if line.starts_with(['#', '\\']) || line.is_empty() {
                continue;
            }
            let d: i64 = line.split(' ').next().unwrap().parse().unwrap();
            if pstar(d).len() < 2 {
                continue;
            }
            check(d, 2, 3);
            count += 1;
        }
        assert!(count >= 100, "{count}");
    }

    #[test]
    fn no_genus_data() {
        // D = -23: a single genus character, the factor would be H_D itself
        assert_eq!(pstar(-23), vec![-23]);
        assert!(Genus::new(-23, &pstar(-23)).is_none());
        assert!(Genus::new(-4, &pstar(-4)).is_none());
        // D = -140 = -4 . 35 is not fundamental (D / 4 = -35 is): its classes do not form 2^(g-1) genera
        assert!(Genus::new(-140, &[5, -7, -4]).is_none());
    }
}
