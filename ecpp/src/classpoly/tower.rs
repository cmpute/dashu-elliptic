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
//!
//! A tower built with them also carries, at its levels of prime degree 5 to
//! 13, the Kummer data ([`super::kummer`]): their descent is then a single
//! p-th root when n = +-1 (mod p), where the powers of a degree-p polynomial
//! are the dearest part of the root finding.  They enlarge the numerics.

use std::cmp::Ordering;
use std::f64::consts::{LOG2_E, PI};

use dashu_ball::{Ball, CBall, Radius};
use dashu_int::monty::MontgomeryRepr;
use dashu_int::{IBig, UBig};
use dashu_poly::fp::FpMontyRing;

use super::kummer::{self, Kummer, KPoly, Site};
use super::numeric::{self as num};
use super::store::{Decoder, Encoder};
use super::weber;
use crate::poly::{self, roots::RootError};
use dashu_quadratic::{QuadraticForm, reduced_forms};
use crate::rng::Rng;

/// The class field tower of a discriminant: the data that depends on D only.
pub(crate) struct Tower {
    d: i64,
    /// The Weber invariant instead of j.
    weber: bool,
    /// Whether the tower was built with the Kummer data of its levels.
    with_kummer: bool,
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
    /// The Kummer data ([`super::kummer`]): at the levels of degree 5 to 13
    /// of a tower built with them, where they are algebraic integers.
    kummer: Option<Kummer>,
}

/// How the levels of a tower were descended.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Descents {
    /// The levels descended through the Kummer data in F_n.
    pub kummer: usize,
    /// The levels descended through the Kummer data in F_(n^2).
    pub kummer_f2: usize,
}

/// The height of H_D in bits: pi sqrt|D| times the sum of 1/a over the
/// reduced forms of D.
pub(super) fn height(d: i64, lgh: f64) -> f64 {
    PI * ((-d) as f64).sqrt() * lgh * LOG2_E
}

/// The sum of 1/a over the reduced forms.
pub(super) fn lgh(forms: &[QuadraticForm]) -> f64 {
    forms.iter().map(|form| 1.0 / parts(form).0 as f64).sum()
}

/// The coefficients `(a, b, c)` of a reduced form: below `sqrt(|D| / 3)` for
/// every discriminant that fits an `i64`, far inside the range.
pub(crate) fn parts(form: &QuadraticForm) -> (i64, i64, i64) {
    let (a, b, c) = form.to_parts();
    (
        i64::try_from(a).expect("a reduced coefficient"),
        i64::try_from(b).expect("a reduced coefficient"),
        i64::try_from(c).expect("a reduced coefficient"),
    )
}

/// The composition series of the class group of the reduced `forms` of one
/// fundamental discriminant, in the order the class field tower needs.
///
/// Returns the classes in the order `perm` (consecutive blocks of size |S_i|
/// are cosets of the subgroups 1 = S_0 < S_1 < ... < S_L = Cl of prime index)
/// and the relative degrees `degs` from the bottom of the tower up (so the
/// product is h).  FLINT's `_classgroup_series`.
pub(crate) fn composition_series(forms: &[QuadraticForm]) -> Option<(Vec<usize>, Vec<usize>)> {
    let h = forms.len();
    // the principal form
    let identity = (0..h).find(|&i| forms[i].is_principal())?;
    let mut perm = Vec::with_capacity(h);
    perm.push(identity);
    let mut in_subgroup = vec![false; h];
    in_subgroup[identity] = true;
    // degs from the top (S_1 first)
    let mut degs = Vec::new();
    // the (a, b) of the forms, which identify them: a reduced form is the
    // only one of its (a, b) at a discriminant
    let keys: Vec<(i64, i64)> = forms.iter().map(|form| { let (a, b, _) = parts(form); (a, b) }).collect();
    let index_of = |form: &QuadraticForm| -> Option<usize> {
        let (a, b, _) = parts(form);
        keys.binary_search(&(a, b)).ok()
    };
    while perm.len() < h {
        // An element x outside the current subgroup S, of prime order p
        // modulo S, among the first few candidates: p the largest prime
        // factor of the order of x modulo S, so that the large primes are
        // the top levels of the tower and 2 and 3 the bottom.
        let mut best: Option<(usize, usize, usize)> = None; // (p, index, order)
        let mut candidates = 0;
        for cand in 0..h {
            if in_subgroup[cand] {
                continue;
            }
            candidates += 1;
            if candidates > 16 {
                break;
            }
            let x = &forms[cand];
            let mut t = x.clone();
            let mut order = 1;
            // t = x^order; order >= 2 since x is outside the subgroup
            loop {
                t = t.compose(x);
                order += 1;
                let i = index_of(&t)?;
                if in_subgroup[i] {
                    break;
                }
                if order > h {
                    return None;
                }
            }
            let mut rest = order;
            let mut p = 1;
            for q in 2..=order {
                if rest % q == 0 {
                    p = q;
                    while rest % q == 0 {
                        rest /= q;
                    }
                }
            }
            if best.is_none_or(|(bp, _, _)| p > bp) {
                best = Some((p, cand, order));
            }
        }
        let (p, idx, order) = best?;
        // x^(order / p) has the order p modulo the subgroup
        let x = if order != p { forms[idx].powi(order / p) } else { forms[idx].clone() };
        let size = perm.len();
        for k in 1..p {
            for i in 0..size {
                let t = x.compose(&forms[perm[(k - 1) * size + i]]);
                let pos = index_of(&t)?;
                if in_subgroup[pos] {
                    return None;
                }
                perm.push(pos);
                in_subgroup[pos] = true;
            }
        }
        degs.push(p);
    }
    degs.reverse();
    debug_assert_eq!(degs.iter().product::<usize>(), h);
    Some((perm, degs))
}

/// The precision for the tower of the fundamental discriminant `d` of class
/// number `h`, in bits: the Lagrange numerators are sums of terms of the
/// size of V times the coefficients, with heavy cancellation, at every
/// level, so about one and a half times the height of H_D is needed, divided
/// by the height factor of the Weber invariant when it serves; and 64 + 4h
/// guard bits.
pub(super) fn precision(d: i64, h: usize, lgh: f64) -> usize {
    precision_for(d, h, lgh, weber::ok(d))
}

/// [`precision`] for the class invariant given.
fn precision_for(d: i64, h: usize, lgh: f64, weber: bool) -> usize {
    (height(d, lgh) * 1.5 / if weber { weber::factor(d) } else { 1.0 }) as usize + 64 + 4 * h
}

/// The guard bits above the size of the Kummer numerators: the sums of the
/// trees and of the coordinates lose less than p log p + log(blocks) bits
/// more than their largest term, and their errors add up to theirs.
const KUMMER_GUARD: usize = 128;

/// [`precision_for`] for a tower of class number `h` built with the Kummer
/// data, which needs a level of degree 5, 7, 11 or 13: the same, unless the
/// numerators of the data are taller than the class polynomial.  The largest
/// of them, at the level of degree p (the largest one, at the top), is about
/// p X + H bits: the p-th power of the resolvents (X the size of the largest
/// value of the class invariant, scaled by p^(p-1)), times the H - X bits of
/// the other values, H being the height of the class polynomial.  The tower
/// is built at that precision straight away ([`Tower::with_invariant`]),
/// where FLINT tries the precision of the polynomials first.
pub(super) fn kummer_precision(d: i64, h: usize, prec: usize, weber: bool) -> usize {
    let height = (prec as f64 - 64.0 - 4.0 * h as f64) / 1.5;
    // the largest value is at the principal form: exp(pi sqrt|D|) for j, and
    // exp(pi sqrt|D| e / 48) for Weber's invariant, of height factor 72 / e
    let largest = PI * (d.unsigned_abs() as f64).sqrt() * LOG2_E / if weber { weber::factor(d) / 1.5 } else { 1.0 };
    let p = kummer::DEGREES.iter().rev().find(|&&p| h % p == 0).copied().unwrap_or(5) as f64;
    (height + (p - 1.0) * (largest + p.log2()) + KUMMER_GUARD as f64).ceil() as usize
}

/// The bits of the largest coefficient of `vector`: the e with every |c| <
/// 2^e, as [`dashu_ball::Radius::cmp_pow2`] compares them.
fn bits(vector: &[CBall]) -> usize {
    let largest = vector.iter().map(|c| c.re().mag().max(c.im().mag())).max().unwrap_or(Radius::ZERO);
    let (mut low, mut high) = (0, 1);
    while largest.cmp_pow2(high) == Ordering::Greater {
        high *= 2;
    }
    while high - low > 1 {
        let mid = (low + high) / 2;
        if largest.cmp_pow2(mid) == Ordering::Greater {
            low = mid;
        } else {
            high = mid;
        }
    }
    high as usize
}

impl Tower {
    /// The tower of the fundamental discriminant `d`, with Weber's function
    /// as the class invariant when it can serve, and with the Kummer data of
    /// the levels of degree 5 to 13 when `kummer` (they enlarge the
    /// numerics); `None` when no composition series was found or the
    /// coefficients could not be identified.
    pub(crate) fn new(d: i64, kummer: bool) -> Option<Tower> {
        Self::with_invariant(d, kummer, weber::ok(d))
    }

    /// [`Tower::new`] with the class invariant given: Weber's function,
    /// which needs D = 0 (mod 4), or j.
    fn with_invariant(d: i64, kummer: bool, weber: bool) -> Option<Tower> {
        let forms = reduced_forms(d);
        if forms.len() == 1 {
            // j itself: the polynomial of a single class
            return Some(Tower { d, weber: false, with_kummer: false, bottom: super::hilbert::hilbert(d, &forms)?, levels: Vec::new() });
        }
        let (perm, degs) = composition_series(&forms)?;
        // the Kummer data only where the numerics are cheap: with the Weber
        // invariant, or for a small class number; and only at the degrees 5 to 13
        let h = forms.len();
        let kummer = kummer && (weber || h <= 64) && kummer::DEGREES.iter().any(|&p| h % p == 0);
        let mut prec = precision_for(d, h, lgh(&forms), weber);
        if kummer {
            prec = kummer_precision(d, h, prec, weber);
        }
        Self::built(d, &forms, &perm, &degs, weber, kummer, prec)
    }

    /// [`Tower::with_invariant`] at `prec` bits first: a coefficient that is
    /// not identified, and the Kummer data whose numerators are taller than
    /// `prec`, are tried again at a higher precision.
    fn built(d: i64, forms: &[QuadraticForm], perm: &[usize], degs: &[usize], weber: bool, kummer: bool, mut prec: usize) -> Option<Tower> {
        let mut retries = 0;
        let mut kummer_retries = 0;
        loop {
            match build(d, forms, perm, degs, weber, kummer, prec) {
                Some((tower, None)) => return Some(tower),
                // The numerators are taller than they were thought to be: once
                // more at their size.  Those within the precision that do not
                // round are not algebraic integers: the levels keep their
                // polynomials.
                Some((tower, Some(largest))) => {
                    let need = largest + KUMMER_GUARD;
                    if kummer_retries >= 1 || need <= prec {
                        return Some(tower);
                    }
                    kummer_retries += 1;
                    prec = need.max(prec + 192);
                }
                // a coefficient that is not identified at four precisions never will be
                None => {
                    retries += 1;
                    if retries == 4 {
                        return None;
                    }
                    prec = prec * 3 / 2 + 64;
                }
            }
        }
    }

    /// Whether the tower was built with the Kummer data.
    pub(crate) fn with_kummer(&self) -> bool {
        self.with_kummer
    }

    /// Whether the level of degree `p` carries its Kummer data: they are
    /// asked for with the tower, but may not be algebraic integers.
    pub(super) fn kummer_at(&self, p: usize) -> bool {
        self.levels.iter().any(|level| level.m == p && level.kummer.is_some())
    }

    /// The tower for the cache ([`super::store`]): the invariant, the bottom
    /// polynomial, and the levels with their Kummer data.
    pub(super) fn encode(&self, out: &mut Encoder) {
        out.put_usize(usize::from(self.weber));
        out.put_ints(&self.bottom);
        out.put_list(&self.levels, |out, level| {
            out.put_usize(level.m);
            out.put_list(&level.hecke, |out, w| out.put_ints(w));
            out.put_ints(&level.generator.0);
            out.put_usize(usize::from(level.kummer.is_some()));
            if let Some(kummer) = &level.kummer {
                kummer.encode(out);
            }
        });
    }

    /// The tower of the discriminant `d` from the cache, with the Kummer
    /// data when `with_kummer`; `None` when the data are not those of the
    /// tower of `d`, or do not end where the data end.
    pub(super) fn decode(d: i64, with_kummer: bool, input: &mut Decoder) -> Option<Tower> {
        let weber = input.take_usize()? == 1;
        let bottom = input.take_ints()?;
        let levels: Vec<Level> = input
            .take_list(|input| {
                let m = input.take_usize()?;
                let hecke = input.take_list(|input| input.take_ints())?;
                let v = input.take_ints()?;
                let kummer = if input.take_usize()? == 1 { Some(Kummer::decode(m, input)?) } else { None };
                Some(Level { m, hecke, generator: (v.clone(), poly::derivative(&v)), kummer })
            })?;
        if !input.is_empty() {
            return None;
        }
        // the tower of the h classes of d: h = 1 has the polynomial of the single class,
        // else the degrees of the levels add up to h, and every polynomial is monic
        let monic = |p: &[IBig], degree: usize| p.len() == degree + 1 && p[degree].is_one();
        let h = reduced_forms(d).len();
        let well_formed = if levels.is_empty() {
            h == 1 && monic(&bottom, 1)
        } else {
            levels.iter().map(|level| level.m).sum::<usize>() == h
                && monic(&bottom, levels[0].m)
                && levels.iter().all(|level| level.m >= 2 && level.hecke.len() == level.m && monic(&level.generator.0, level.m))
        };
        well_formed.then_some(Tower { d, weber, with_kummer, bottom, levels })
    }


    /// A root of the class polynomial modulo the modulus of `ring`; n must
    /// split completely in the ring class field, as a prime with a CM curve
    /// of this discriminant does.  (The class data descend with
    /// [`Tower::descend`] instead, to know what the Kummer data did.)
    #[cfg(test)]
    pub(crate) fn root(&self, ring: &MontgomeryRepr, rng: &mut Rng) -> Result<UBig, RootError> {
        self.descend(&poly::roots::fp_ring(ring).ok_or(RootError::NotInvertible)?, rng, &mut Descents::default())
    }

    /// [`Tower::root`], telling how the levels were descended.
    pub(crate) fn descend<'a>(&self, fp: &FpMontyRing<'a>, rng: &mut Rng, descents: &mut Descents) -> Result<UBig, RootError> {
        let ring: &'a MontgomeryRepr = fp.ctx();
        let bottom = poly::monic_mod(ring, &self.bottom).map_err(|_| RootError::NotInvertible)?;
        let mut r = poly::roots::root_of(fp, &bottom)?;
        // sqrt(D) mod n, which the Kummer data need: either sign goes with one
        // of the two conjugate data sets, both are tried.  A tower is asked
        // for a prime, so D is a square unless n is composite, in which case
        // the levels are descended by polynomial powers and n is rejected later.
        let sqrt_d = if self.levels.iter().any(|level| level.kummer.is_some()) {
            ring.reduce(IBig::from(self.d)).sqrt().map(|root| root.residue())
        } else {
            None
        };
        let n = ring.reduce(1u8).modulus().clone();
        for level in &self.levels {
            // the coefficients of the relative polynomial: c = W_c(r) / V'(r)
            let value = ring.reduce(r.clone());
            // undefined when n divides the discriminant of V: the caller falls back to H_D
            let denominator = poly::eval_mod(ring, &level.generator.1, &value).inv().ok_or(RootError::NotInvertible)?;
            let mut f: Vec<_> = level.hecke[..level.m].iter().map(|w| poly::eval_mod(ring, w, &value) * &denominator).collect();
            f.push(ring.reduce(1u8));
            r = match level.kummer.as_ref().zip(sqrt_d.as_ref()) {
                // by the Kummer data when n = +-1 (mod p) and cheaper than the powers; else, or when they do not fit n, by the polynomial
                Some((kummer, sqrt_d)) => {
                    let site = Site { ring, n: n.clone(), value, denominator, f };
                    match kummer.descent(&site, &ring.reduce(sqrt_d.clone()), rng) {
                        Some((root, in_f2)) => {
                            if in_f2 {
                                descents.kummer_f2 += 1;
                            } else {
                                descents.kummer += 1;
                            }
                            root
                        }
                        None => poly::roots::root_of(fp, &site.f)?,
                    }
                }
                None => poly::roots::root_of(fp, &f)?,
            };
        }
        Ok(if self.weber { weber::to_j(ring, &ring.reduce(r), self.d) } else { r })
    }
}

/// The values of the invariant at the classes, in class group order; the
/// conjugate classes share one evaluation.
fn values(d: i64, forms: &[QuadraticForm], perm: &[usize], weber: bool, sqrt: &Ball, prec: usize) -> Vec<CBall> {
    let one = |form: &QuadraticForm| {
        let (a, b, _) = parts(form);
        if weber { weber::value(a, b, d, prec) } else { num::j(&num::tau(a, b, sqrt, prec), prec) }
    };
    let mut by_form: Vec<Option<CBall>> = vec![None; forms.len()];
    for &i in perm {
        if by_form[i].is_some() {
            continue;
        }
        let form = &forms[i];
        let (a, b, c) = parts(form);
        let value = one(form);
        by_form[i] = Some(value.clone());
        let ambiguous = b == 0 || a == c || a == b.abs();
        if !ambiguous {
            // the conjugate class has the conjugate value
            if let Ok(twin) = forms.binary_search_by(|other| {
                let (other_a, other_b, _) = parts(other);
                (other_a, other_b).cmp(&(a, -b))
            }) {
                by_form[twin] = Some(value.conj());
            }
        }
    }
    perm.iter().map(|&i| by_form[i].clone().expect("computed above")).collect()
}

/// The tower at precision `prec`, and whether the Kummer data of a level
/// could not be identified (that level then keeps its polynomial only);
/// `None` when a coefficient of a polynomial was not identified.
/// The tower at `prec` bits; with the size of the largest Kummer numerator
/// when one of them could not be rounded to the order of K (the tower then
/// has the polynomials only, and the numerics are tried again at a
/// precision above that size, see [`Tower::built`]).
fn build(d: i64, forms: &[QuadraticForm], perm: &[usize], degs: &[usize], weber: bool, kummer: bool, prec: usize) -> Option<(Tower, Option<usize>)> {
    let mut kummer_failed = None;

    let h = forms.len();
    let sqrt = num::sqrt_abs(d, prec);
    let mut values = values(d, forms, perm, weber, &sqrt, prec);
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
        let mut cs: Vec<Vec<CBall>> = (0..m).map(coefficient).collect();
        // ... with the vectors of the Kummer data: their numerators are
        // larger than the polynomial ones, so only at the degrees 5 to 13
        let nk = if kummer && kummer::DEGREES.contains(&m) { kummer::count(m) } else { 0 };
        if nk > 0 {
            let minv = kummer::minverse(m, prec);
            let mut extra = vec![vec![CBall::ZERO; blocks]; nk];
            for (k, block) in values.chunks_exact(m).enumerate() {
                for (vector, value) in extra.iter_mut().zip(kummer::values(block, &minv, prec)) {
                    vector[k] = value;
                }
            }
            cs.extend(extra);
        }
        let (v, w) = num::hecke_tree(&ys, &cs, 0, blocks, prec);
        let hecke: Vec<Vec<IBig>> = w.iter().take(m).map(|w| num::round_complex(w)).collect::<Option<_>>()?;
        let v = num::round_complex(&v)?;
        // the Kummer data may fail to be integral: the level then keeps its
        // polynomial only
        let data = if nk == 0 {
            None
        } else {
            let mut rounded: Vec<KPoly> = Vec::with_capacity(nk);
            for vector in &w[m..] {
                match kummer::round(vector, &sqrt, prec) {
                    Some(data) => rounded.push(data),
                    None => {
                        kummer_failed = Some(w[m..].iter().map(|vector| bits(vector)).max().unwrap_or(0));
                        break;
                    }
                }
            }
            (rounded.len() == nk).then(|| Kummer::new(m, rounded))
        };
        levels.push(Level { m, hecke, generator: (v.clone(), poly::derivative(&v)), kummer: data });
        values = ys;
        num = blocks;
    }
    levels.reverse();
    let bottom = num::round_complex(&num::product(values.iter().map(num::linear).collect(), prec))?;
    Some((Tower { d, weber, with_kummer: kummer, bottom, levels }, kummer_failed))
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_base::BitTest as _;
    use dashu_poly::PolyInCtx;
    use crate::testutil::{evaluate, splitting_prime, splitting_prime_of_size};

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
        // without and with the Kummer data
        for kummer in [false, true] {
            let start_time = std::time::Instant::now();
            let tower = Tower::new(d, kummer).unwrap_or_else(|| panic!("D = {d}: no tower"));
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
                let mut descents = Descents::default();
                let root = tower.descend(&poly::roots::fp_ring(&ring).unwrap(), &mut rng, &mut descents).unwrap_or_else(|error| panic!("D = {d}: {error:?}"));
                assert!(evaluate(&ring, &hilbert, &ring.reduce(root)).is_zero(), "D = {d}, seed {seed}");
            }
            let degrees: Vec<usize> = tower.levels.iter().map(|level| level.m).collect();
            let height: usize = degrees.iter().sum();
            let data: Vec<usize> = tower.levels.iter().filter(|level| level.kummer.is_some()).map(|level| level.m).collect();
            eprintln!(
                "D = {d}: h = {height}, levels {degrees:?}, weber {}, Kummer data {data:?}, {skipped} skipped, {:.2?}",
                tower.weber,
                start_time.elapsed()
            );
        }
    }

    /// How a level is descended: through its Kummer data in F_n or in
    /// F_(n^2), by the polynomial, or anyway ([`Any`]: for data that need not
    /// be integral).
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Way {
        InFn,
        InF2,
        Polynomial,
        Any,
    }

    /// The tower of D has Kummer data at its level of degree p, and descends
    /// the prime n, of the class `class` = (modulus, residue), by them, the
    /// `way` ([`Way::Any`] asks for the data nowhere); to a root of H_D.
    fn check_kummer(tower: &Tower, d: i64, p: usize, class: (u64, u64), way: Way) {
        if way != Way::Any {
            assert!(tower.levels.iter().any(|level| level.m == p && level.kummer.is_some()), "D = {d}: no Kummer data at the degree {p}");
        }
        let n = splitting_prime_of_size(d, 150, class.0, class.1);
        assert_eq!(n.bit_len(), 150);
        assert_eq!(crate::scan::mod_small(&n, class.0), class.1);
        let ring = MontgomeryRepr::new(n);
        let hilbert = crate::classpoly::ClassData::new().hilbert(d).unwrap();
        let hilbert = poly::monic_mod(&ring, &hilbert).unwrap();
        for seed in 0..3u64 {
            let mut rng = Rng::from_seed(seed);
            let mut descents = Descents::default();
            let root = tower.descend(&poly::roots::fp_ring(&ring).unwrap(), &mut rng, &mut descents).unwrap_or_else(|error| panic!("D = {d}: {error:?}"));
            assert!(evaluate(&ring, &hilbert, &ring.reduce(root)).is_zero(), "D = {d}, seed {seed}: n = {} mod {}", class.1, class.0);
            let found = (descents.kummer, descents.kummer_f2);
            assert_eq!(
                found,
                match way {
                    Way::InFn => (1, 0),
                    Way::InF2 => (0, 1),
                    Way::Polynomial => (0, 0),
                    Way::Any => found,
                },
                "D = {d}, seed {seed}: n = {} mod {}",
                class.1,
                class.0
            );
        }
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
    fn the_kummer_descents() {
        // the discriminants of FLINT's test: h(-119) = 10, h(-215) = 14, h(-591) = 22 (odd D,
        // hence j); h(-296) = 10, h(-404) = 14, h(-1256) = 26 (Weber's function)
        for (d, p) in [(-119i64, 5usize), (-215, 7), (-591, 11), (-296, 5), (-404, 7), (-1256, 13)] {
            let start = std::time::Instant::now();
            let tower = Tower::new(d, true).unwrap_or_else(|| panic!("D = {d}: no tower"));
            // n = 1 (mod p): in F_n; n = -1 (mod p), but p^2 not dividing n + 1: in F_(n^2);
            // n = 2 (mod p): by the polynomial
            check_kummer(&tower, d, p, (p as u64, 1), Way::InFn);
            check_kummer(&tower, d, p, ((p * p) as u64, p as u64 - 1), Way::InF2);
            check_kummer(&tower, d, p, (p as u64, 2), Way::Polynomial);
            eprintln!("D = {d}: {:.2?}", start.elapsed());
        }
        // j on an even discriminant, where the numerators of the data are far
        // larger than the class polynomial: the roots are right whatever the
        // data did
        let tower = Tower::with_invariant(-1256, true, false).unwrap();
        check_kummer(&tower, -1256, 13, (13, 1), Way::Any);
        check_kummer(&tower, -1256, 13, (169, 12), Way::Any);
        check_kummer(&tower, -1256, 13, (13, 2), Way::Any);
        // a discrete logarithm in the p-Sylow subgroup: p^2 divides n - 1
        let tower = Tower::new(-296, true).unwrap();
        check_kummer(&tower, -296, 5, (25, 1), Way::InFn);
        let tower = Tower::new(-404, true).unwrap();
        check_kummer(&tower, -404, 7, (49, 1), Way::InFn);
        // and in F_(n^2): p^2 and p^3 divide n + 1.  A level is descended by
        // the data when they are the cheaper there ([`disc::kummer_root`]),
        // by the polynomial otherwise; here they are
        for (d, p) in [(-119i64, 5usize), (-215, 7), (-591, 11), (-296, 5), (-404, 7), (-1256, 13)] {
            let tower = Tower::new(d, true).unwrap();
            let way = |residue: u64| if crate::disc::kummer_root(p, 150, residue) < crate::disc::root_finding(p as u32, 150) { Way::InF2 } else { Way::Polynomial };
            check_kummer(&tower, d, p, ((p * p) as u64, (p * p - 1) as u64), way((p * p - 1) as u64));
            check_kummer(&tower, d, p, ((p * p * p) as u64, (p * p * p - 1) as u64), way((p * p * p - 1) as u64));
            assert_eq!(way((p * p - 1) as u64), Way::InF2);
        }
    }

    /// The tower as the cache keeps it.
    #[cfg(not(debug_assertions))]
    fn kept(tower: &Tower) -> Vec<u8> {
        let mut encoder = Encoder::new();
        tower.encode(&mut encoder);
        encoder.finish()
    }

    /// The time of one descent through the Kummer data of the level of degree
    /// `p` of the tower of `d`, on one thread: in F_n when n = 1 (mod p) and
    /// in F_(n^2) when n = -1 (mod p), with p dividing n -/+ 1 exactly once
    /// (a power) or twice (a discrete logarithm in the p-Sylow subgroup).
    /// The levels below it are descended as [`Tower::descend`] does, untimed.
    #[test]
    #[ignore = "minutes in a release build"]
    fn the_time_of_a_kummer_descent() {
        // the least of at least three runs with as many seeds, for two
        // seconds at least: the search for zeta repeats with probability
        // 1 / p, a twentieth more at the degree 13 and a twelfth at the 5
        fn time(mut run: impl FnMut(u64) -> bool) -> f64 {
            let (mut best, mut total, mut reps) = (f64::MAX, 0.0, 0);
            while reps < 3 || total < 2.0 {
                let start = std::time::Instant::now();
                assert!(run(reps));
                best = best.min(start.elapsed().as_secs_f64());
                total += start.elapsed().as_secs_f64();
                reps += 1;
            }
            best
        }
        for (d, p, sizes) in [
            (-119i64, 5usize, &[1024, 2048, 4096, 8192, 12_288, 16_384][..]),
            (-215, 7, &[2048, 4096, 8192][..]),
            (-591, 11, &[2048, 4096, 8192][..]),
            (-1256, 13, &[1024, 2048, 4096, 8192, 12_288, 16_384][..]),
        ] {
            let tower = Tower::new(d, true).unwrap();
            assert!(tower.levels.iter().filter(|level| level.m == p).count() == 1, "D = {d}");
            for &bits in sizes {
                for (modulus, residue, name) in [((p * p) as u64, 1 + p as u64, "F_n, p | n-1"), ((p * p) as u64, 1, "F_n, p^2 | n-1"), ((p * p) as u64, (p - 1) as u64, "F_(n^2), p | n+1"), ((p * p) as u64, (p * p - 1) as u64, "F_(n^2), p^2 | n+1")] {
                    let n = splitting_prime_of_size(d, bits, modulus, residue);
                    let ring = MontgomeryRepr::new(n);
                    let fp = poly::roots::fp_ring(&ring).unwrap();
                    let mut r = poly::roots::root_of(&fp, &poly::monic_mod(&ring, &tower.bottom).unwrap()).unwrap();
                    let sqrt_d = ring.reduce(IBig::from(tower.d)).sqrt().unwrap().residue();
                    for level in tower.levels.iter() {
                        let value = ring.reduce(r.clone());
                        let denominator = poly::eval_mod(&ring, &level.generator.1, &value).inv().unwrap();
                        let mut f: Vec<_> = level.hecke[..level.m].iter().map(|w| poly::eval_mod(&ring, w, &value) * &denominator).collect();
                        f.push(ring.reduce(1u8));
                        r = match level.kummer.as_ref() {
                            Some(kummer) if level.m == p => {
                                let n = ring.reduce(1u8).modulus();
                                // the descent itself, whatever its price against the polynomial,
                                // with one sign: either serves ([`Kummer::descent`])
                                let descent = |kummer: &Kummer, site: &Site<'_>, sqrt_d: &dashu_int::monty::Montgomery<'_>, rng: &mut Rng| {
                                    if residue % p as u64 == 1 { kummer.in_fn(site, sqrt_d, rng) } else { kummer.in_f2(site, sqrt_d, rng) }
                                };
                                let seconds = time(|seed| {
                                    let site = Site { ring: &ring, n: n.clone(), value: value.clone(), denominator: denominator.clone(), f: f.clone() };
                                    descent(kummer, &site, &ring.reduce(sqrt_d.clone()), &mut Rng::from_seed(seed)).is_some()
                                });
                                eprintln!("degree {p} at {bits} bits, {name}: {:.3} s", seconds);
                                let site = Site { ring: &ring, n, value: value.clone(), denominator: denominator.clone(), f: f.clone() };
                                descent(kummer, &site, &ring.reduce(sqrt_d.clone()), &mut Rng::from_seed(0)).unwrap()
                            }
                            Some(kummer) => kummer.descent(&Site { ring: &ring, n: ring.reduce(1u8).modulus(), value, denominator, f }, &ring.reduce(sqrt_d.clone()), &mut Rng::from_seed(3)).unwrap().0,
                            None => poly::roots::root_of(&fp, &f).unwrap(),
                        };
                    }
                }
            }
        }
    }

    #[test]
    #[cfg(not(debug_assertions))]
    fn the_kummer_data_are_built_at_their_size() {
        // The numerators of the Kummer data of -1996332 (h = 336 = 2^4 . 3 . 7)
        // are taller than its class polynomial: at the precision of the
        // polynomials they do not round, and the numerics are taken again at
        // their size (measured: 2.7 s against 0.8 s); the estimate of that
        // size, [`kummer_precision`], gives the same tower at once.
        let d = -1996332;
        let forms = reduced_forms(d);
        let (perm, degs) = composition_series(&forms).unwrap();
        let plain = precision(d, forms.len(), lgh(&forms));
        let planned = kummer_precision(d, forms.len(), plain, true);
        assert!((planned as f64 / plain as f64 - 1.2).abs() < 0.01, "{planned} for {plain}");
        let at_once = Tower::new(d, true).unwrap();
        assert!(at_once.with_kummer() && at_once.levels.iter().any(|level| level.kummer.is_some()));
        let again = Tower::built(d, &forms, &perm, &degs, true, true, plain).unwrap();
        assert!(again.with_kummer() && again.levels.iter().any(|level| level.kummer.is_some()));
        assert_eq!(kept(&at_once), kept(&again));
        // the tower of the polynomials alone is not asked for the data
        assert!(!Tower::new(d, false).unwrap().with_kummer());
    }

    #[test]
    fn a_prime_dividing_a_discriminant() {
        // The minimal polynomial of the level of D = -55 has the discriminant
        // 3^14 5^3 7^2 23^2 47^2 71^2.  71 = 3^2 + 3 . 2 + 14 . 2^2 splits
        // completely in the Hilbert class field, but the tower cannot be
        // descended there: the caller has to use H_D itself.
        let tower = Tower::new(-55, false).unwrap();
        let ring = MontgomeryRepr::new(UBig::from(71u8));
        assert!(multiple_root(&tower, &ring));
        assert_eq!(tower.root(&ring, &mut Rng::from_seed(0)), Err(RootError::NotInvertible));
    }

    #[test]
    fn every_discriminant_with_a_class() {
        // the fundamental discriminants of tests/data/class-numbers.txt with 2 <= h <= 24; the balls are
        // slow in a debug build, which stops at h = 8
        let max = if cfg!(debug_assertions) { 8 } else { 24 };
        for (d, h) in class_numbers() {
            if !(2..=max).contains(&h) {
                continue;
            }
            check(d, 2, 3);
        }
    }

    /// The fundamental discriminants and class numbers of
    /// tests/data/class-numbers.txt.
    pub(crate) fn class_numbers() -> Vec<(i64, u32)> {
        include_str!("../../tests/data/class-numbers.txt")
            .lines()
            .take_while(|line| !line.starts_with('#'))
            .map(|line| line.split_once(' ').unwrap())
            .map(|(d, h)| (d.parse().unwrap(), h.parse().unwrap()))
            .collect()
    }

    #[test]
    fn the_forms_match_the_class_numbers() {
        for (d, h) in class_numbers() {
            assert_eq!(reduced_forms(d).len(), h as usize, "D = {d}");
        }
        assert_eq!(reduced_forms(-23).len(), 3);
        // not fundamental: the primitive forms only
        let forms = reduced_forms(-20);
        assert_eq!(
            forms,
            vec![QuadraticForm::new(1, 0, 5), QuadraticForm::new(2, 2, 3)],
        );
    }

    #[test]
    fn the_composition_series_of_the_class_group() {
        // D = -56: cyclic of order 4, two levels of degree 2
        let forms = reduced_forms(-56);
        assert_eq!(forms.len(), 4);
        let (perm, degs) = composition_series(&forms).unwrap();
        assert_eq!(degs, vec![2, 2]);
        assert!(forms[perm[0]].is_principal());
        // D = -47: cyclic of order 5
        let forms = reduced_forms(-47);
        assert_eq!(composition_series(&forms).unwrap().1, vec![5]);
        // every fundamental discriminant below 10^4 in the test data
        for (d, h) in class_numbers() {
            if h == 1 {
                continue;
            }
            let forms = reduced_forms(d);
            let (perm, degs) = composition_series(&forms).unwrap_or_else(|| panic!("D = {d}"));
            assert_eq!(degs.iter().product::<usize>(), h as usize, "D = {d}");
            let mut sorted = perm.clone();
            sorted.sort_unstable();
            assert!(sorted.into_iter().eq(0..h as usize), "D = {d}");
        }
    }
}





