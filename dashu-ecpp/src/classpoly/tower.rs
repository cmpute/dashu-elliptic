//! A root of the Hilbert class polynomial modulo a prime n that splits
//! completely in the Hilbert class field, through the class field tower.
//!
//! Translated from FLINT's `tower.c`; the representation follows Enge's CM
//! library.  The Galois group of the Hilbert class field H over K = Q(sqrt D)
//! is the class group Cl.  A composition series 1 = S_0 < S_1 < ... < S_L = Cl
//! with prime quotients p_i = |S_i / S_(i-1)| gives a tower of fields
//! K = L_L < ... < L_0 = H, where L_i is the fixed field of S_i and
//! [L_(i-1) : L_i] = p_i.  The j-values are ordered so that consecutive blocks
//! of size |S_i| are cosets of S_i.  From the top: the relative minimal
//! polynomial U of j over L_1 has degree p_1; one of its coefficients, y,
//! generates L_1 over K, with a minimal polynomial V of integer coefficients.
//! The other coefficients c of U are written in Hecke form c V'(y) = W_c(y),
//! with W_c the Lagrange numerator sum_k c_k prod_(l != k) (X - y_l), which has
//! integer coefficients as well: no denominators appear.  Then the conjugates
//! of y take the role of the roots at the next level down, until the bottom
//! polynomial over K.  Modulo n every polynomial splits completely, so a root
//! of the bottom polynomial gives an embedding, the Hecke forms evaluated at
//! it give the relative polynomial of the next level, and so on up to a root
//! of U, which is a root of H_D.  Every root finding is in a prime degree
//! p_i instead of h.
//!
//! For D = -4m with m = 1, 2, 3, 5, 6, 7 (mod 8) the Weber invariant
//! replaces j ([`super::weber`]), and the precision falls by the height
//! factor.

use std::f64::consts::{LOG2_E, PI};

use dashu_ball::CBall;
use dashu_int::monty::MontgomeryRepr;
use dashu_int::{IBig, UBig};

use super::numeric::{self as num};
use super::weber;
use crate::poly::{self, roots::RootError};
use crate::qfb::{composition_series, reduced_forms, Form};
use crate::rng::Rng;

/// The class field tower of a discriminant: the data that depends on D only.
pub(crate) struct Tower {
    d: i64,
    /// The Weber invariant instead of j.
    weber: bool,
    /// The polynomial over K at the bottom of the tower, ascending.
    bottom: Vec<IBig>,
    /// The levels above the bottom polynomial, from the bottom up.
    levels: Vec<Level>,
}

/// One level of the tower, of relative degree m.
struct Level {
    /// The relative degree: a prime.
    m: usize,
    /// The Hecke numerators W_c of the m coefficients c of the relative
    /// polynomial U, ascending.
    hecke: Vec<Vec<IBig>>,
    /// The minimal polynomial V of the generator of the field below, and
    /// its derivative: c V'(y) = W_c(y).
    generator: (Vec<IBig>, Vec<IBig>),
}

/// The height of H_D in bits: pi sqrt|D| times the sum of 1/a over the
/// reduced forms of D.
pub(super) fn height(d: i64, lgh: f64) -> f64 {
    PI * ((-d) as f64).sqrt() * lgh * LOG2_E
}

/// The sum of 1/a over the reduced forms.
pub(super) fn lgh(forms: &[Form]) -> f64 {
    forms.iter().map(|form| 1.0 / form.a as f64).sum()
}

/// The precision for the tower of the fundamental discriminant `d` of class
/// number `h`, in bits: the Lagrange numerators are sums of terms of the
/// size of V times the coefficients, with heavy cancellation, at every
/// level, so about one and a half times the height of H_D is needed, divided
/// by the height factor of the Weber invariant when it serves; and 64 + 4h
/// guard bits.
pub(super) fn precision(d: i64, h: usize, lgh: f64) -> usize {
    (height(d, lgh) * 1.5 / if weber::ok(d) { weber::factor(d) } else { 1.0 }) as usize + 64 + 4 * h
}

impl Tower {
    /// The tower of the fundamental discriminant `d`; `None` when no
    /// composition series was found or the coefficients could not be
    /// identified.
    pub(crate) fn new(d: i64) -> Option<Tower> {
        let forms = reduced_forms(d);
        let weber = weber::ok(d);
        if forms.len() == 1 {
            // j itself: the polynomial of a single class
            return Some(Tower { d, weber: false, bottom: super::hilbert::hilbert(d, &forms)?, levels: Vec::new() });
        }
        let (perm, degs) = composition_series(&forms, d)?;
        let mut prec = precision(d, forms.len(), lgh(&forms));
        // a coefficient that is not identified at four precisions never will be
        for _ in 0..4 {
            if let Some(tower) = build(d, &forms, &perm, &degs, weber, prec) {
                return Some(tower);
            }
            prec = prec * 3 / 2 + 64;
        }
        None
    }

    /// A root of the class polynomial modulo the modulus of `ring`; n must
    /// split completely in the ring class field, as a prime with a CM curve
    /// of this discriminant does.
    pub(crate) fn root(&self, ring: &MontgomeryRepr, rng: &mut Rng) -> Result<UBig, RootError> {
        let bottom = poly::monic_mod(ring, &self.bottom).map_err(|_| RootError::NotInvertible)?;
        let mut r = poly::roots::poly_root(ring, &bottom, rng)?;
        for level in &self.levels {
            // the coefficients of the relative polynomial: c = W_c(r) / V'(r)
            let value = ring.reduce(r.clone());
            // undefined when n divides the discriminant of V: the caller falls back to H_D
            let denominator = poly::eval_mod(ring, &level.generator.1, &value).inv().ok_or(RootError::NotInvertible)?;
            let mut f: Vec<_> = level.hecke[..level.m].iter().map(|w| poly::eval_mod(ring, w, &value) * &denominator).collect();
            f.push(ring.reduce(1u8));
            r = poly::roots::poly_root(ring, &f, rng)?;
        }
        Ok(if self.weber { weber::to_j(ring, &ring.reduce(r), self.d) } else { r })
    }
}

/// The values of the invariant at the classes, in class group order; the
/// conjugate classes share one evaluation.
fn values(d: i64, forms: &[Form], perm: &[usize], weber: bool, prec: usize) -> Vec<CBall> {
    let sqrt = num::sqrt_abs(d, prec);
    let one = |form: &Form| {
        if weber { weber::value(form.a, form.b, d, prec) } else { num::j(&num::tau(form.a, form.b, &sqrt, prec), prec) }
    };
    let mut by_form: Vec<Option<CBall>> = vec![None; forms.len()];
    for &i in perm {
        if by_form[i].is_some() {
            continue;
        }
        let form = forms[i];
        let value = one(&form);
        by_form[i] = Some(value.clone());
        let ambiguous = form.b == 0 || form.a == form.c || form.a == form.b.abs();
        if !ambiguous {
            // the conjugate class has the conjugate value
            if let Ok(twin) = forms.binary_search_by(|other| (other.a, other.b).cmp(&(form.a, -form.b))) {
                by_form[twin] = Some(value.conj());
            }
        }
    }
    perm.iter().map(|&i| by_form[i].clone().expect("computed above")).collect()
}

/// The tower at precision `prec`.
fn build(d: i64, forms: &[Form], perm: &[usize], degs: &[usize], weber: bool, prec: usize) -> Option<Tower> {
    let h = forms.len();
    let mut values = values(d, forms, perm, weber, prec);
    // the number of values at the current level, and their blocks of size m
    let mut num = h;
    // filled from the top down
    let mut levels = Vec::new();
    for &m in degs.iter().skip(1).rev() {
        let blocks = num / m;
        // the relative polynomial U_k = prod (X - value) of each block k
        let relative: Vec<Vec<CBall>> =
            (0..blocks).map(|k| num::product((0..m).map(|i| num::linear(&values[m * k + i])).collect(), prec)).collect();
        let coefficient = |jj: usize| -> Vec<CBall> {
            relative.iter().map(|u| u.get(jj).cloned().unwrap_or(CBall::ZERO)).collect()
        };
        // a coefficient that generates the next field: its values on the blocks are distinct; the trace first
        let jj = (0..m).rev().find(|&jj| {
            let ys = coefficient(jj);
            (1..blocks).all(|k| !(&ys[0] - &ys[k]).contains_zero())
        })?;
        // V = prod (X - y_k), and the Hecke numerators of the coefficients of the U_k
        let ys = coefficient(jj);
        let cs: Vec<Vec<CBall>> = (0..m).map(coefficient).collect();
        let (v, w) = num::hecke_tree(&ys, &cs, 0, blocks, prec);
        let hecke: Vec<Vec<IBig>> = w.iter().map(|w| num::round_complex(w)).collect::<Option<_>>()?;
        let v = num::round_complex(&v)?;
        levels.push(Level { m, hecke, generator: (v.clone(), poly::derivative(&v)) });
        values = ys;
        num = blocks;
    }
    levels.reverse();
    let bottom = num::round_complex(&num::product(values.iter().map(num::linear).collect(), prec))?;
    Some(Tower { d, weber, bottom, levels })
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_poly::PolyInCtx;
    use crate::testutil::{evaluate, splitting_prime};

    /// Whether a minimal polynomial of the tower (the bottom one included)
    /// has a multiple root modulo the prime n: n divides its discriminant,
    /// and the Hecke forms may not be defined at that root.
    fn multiple_root(tower: &Tower, ring: &MontgomeryRepr) -> bool {
        let mut minimal = std::iter::once(&tower.bottom).chain(tower.levels.iter().map(|level| &level.generator.0));
        minimal.any(|v| {
            let monic = |p: &[IBig]| PolyInCtx::from_vec(ring, poly::monic_mod(ring, p).expect("monic modulo a prime"));
            let g = monic(v).gcd_mod(&monic(&poly::derivative(v))).expect("a prime modulus");
            g.len() > 1
        })
    }

    /// The roots of the tower modulo a prime that splits completely in the
    /// Hilbert class field are roots of H_D.
    fn check(d: i64, y: u64, start: u64) {
        let start_time = std::time::Instant::now();
        let tower = Tower::new(d).unwrap_or_else(|| panic!("D = {d}: no tower"));
        // a prime of the principal form at which the Hecke forms are defined
        let mut skipped = 0;
        let ring = loop {
            let ring = MontgomeryRepr::new(splitting_prime(d, y, start + 10 * skipped));
            if !multiple_root(&tower, &ring) {
                break ring;
            }
            skipped += 1;
        };
        let hilbert = crate::classpoly::ClassData::new().hilbert(d).unwrap();
        let hilbert = poly::monic_mod(&ring, &hilbert).unwrap();
        for seed in 0..3u64 {
            let mut rng = Rng::from_seed(seed);
            let root = tower.root(&ring, &mut rng).unwrap_or_else(|error| panic!("D = {d}: {error:?}"));
            assert!(evaluate(&ring, &hilbert, &ring.reduce(root)).is_zero(), "D = {d}, seed {seed}");
        }
        let degrees: Vec<usize> = tower.levels.iter().map(|level| level.m).collect();
        let height: usize = degrees.iter().sum();
        eprintln!(
            "D = {d}: h = {height}, levels {degrees:?}, weber {}, {skipped} skipped, {:.2?}",
            tower.weber,
            start_time.elapsed()
        );
    }

    #[test]
    fn the_discriminants_of_flint_tests() {
        for d in [-119, -215, -591, -296, -404, -1256, -132, -40, -140, -84, -88, -60, -420, -520, -780, -660, -1848, -924] {
            check(d, 2, 3);
        }
        // odd discriminants: the tower of the order of conductor 2, with the Weber invariant
        for d in [-1147, -455, -615, -1155] {
            check(4 * d, 1, 2);
        }
    }

    #[test]
    fn a_prime_dividing_a_discriminant() {
        // The minimal polynomial of the level of D = -55 has the discriminant
        // 3^14 5^3 7^2 23^2 47^2 71^2.  71 = 3^2 + 3 . 2 + 14 . 2^2 splits
        // completely in the Hilbert class field, but the tower cannot be
        // descended there: the caller has to use H_D itself.
        let tower = Tower::new(-55).unwrap();
        let ring = MontgomeryRepr::new(UBig::from(71u8));
        assert!(multiple_root(&tower, &ring));
        assert_eq!(tower.root(&ring, &mut Rng::from_seed(0)), Err(RootError::NotInvertible));
    }

    #[test]
    fn every_discriminant_with_a_class() {
        // the fundamental discriminants of tests/data/class-numbers.txt with 2 <= h <= 24; the balls are
        // slow in a debug build, which stops at h = 8
        let max = if cfg!(debug_assertions) { 8 } else { 24 };
        for (d, h) in crate::qfb::tests::class_numbers() {
            if !(2..=max).contains(&h) {
                continue;
            }
            check(d, 2, 3);
        }
    }
}
