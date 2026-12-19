//! The Hilbert class polynomial H_D.

use dashu_ball::Ball;
use dashu_int::IBig;
use dashu_quadratic::QuadraticForm;

use super::numeric::{self as num};
use super::tower::parts;

/// The precision for H_D in bits: CM's rigorous bound (Sutherland, *Accelerating
/// the CM method*, 2011, lemma 8), the sum over the reduced forms of
/// log2(e^(pi sqrt|D| / a) + 2114.567), and 64 guard bits.
pub(super) fn precision(d: i64, forms: &[QuadraticForm]) -> usize {
    let sqrt = (d.unsigned_abs() as f64).sqrt();
    let bits: f64 = forms
        .iter()
        // log2(e^x + 2114.567) = (x + ln(1 + 2114.567 e^-x)) / ln 2 for x = pi sqrt|D| / a > 0
        .map(|form| {
            let (a, _, _) = parts(form);
            let x = std::f64::consts::PI * sqrt / a as f64;
            (x + (2114.567 * (-x).exp()).ln_1p()) / std::f64::consts::LN_2
        })
        .sum();
    bits.ceil() as usize + 64
}

/// H_D, ascending; `None` when the coefficients could not be identified,
/// which the retries at higher precision make practically impossible.
pub(super) fn hilbert(d: i64, forms: &[QuadraticForm]) -> Option<Vec<IBig>> {
    let bound = precision(d, forms);
    let mut prec = bound;
    loop {
        if let Some(poly) = num::round_real(&build(d, forms, prec)) {
            return Some(poly);
        }
        if prec > 8 * bound {
            return None;
        }
        prec = prec * 3 / 2 + 64;
    }
}

/// H_D at precision `prec`: the product over the reduced forms.
pub(super) fn build(d: i64, forms: &[QuadraticForm], prec: usize) -> Vec<Ball> {
    let mut factors = Vec::with_capacity(forms.len());
    real_factors(d, forms, prec, |_, factor| factors.push(factor));
    num::product(factors, prec)
}

/// The factors of the product over the reduced forms of (X - j(a)), as real
/// polynomials: linear for a class fixed by conjugation (j is real then),
/// X^2 - 2 Re(j) X + |j|^2 for a conjugate pair.  Each factor is passed to
/// `put` with the index of its form.
pub(super) fn real_factors(d: i64, forms: &[QuadraticForm], prec: usize, mut put: impl FnMut(usize, Vec<Ball>)) {
    let sqrt = num::sqrt_abs(d, prec);
    let mut used = vec![false; forms.len()];
    for (i, form) in forms.iter().enumerate() {
        if used[i] {
            continue;
        }
        let (a, b, c) = parts(form);
        let ambiguous = a == c || a == b.abs();
        let value = num::j(&num::tau(a, b, &sqrt, prec), prec);
        if b >= 0 || ambiguous {
            put(i, num::linear(value.re()));
        } else {
            // the form (a, -b) of the conjugate class: (X - j)(X - conj j)
            let twin = forms
                .binary_search_by(|other| {
                    let (other_a, other_b, _) = parts(other);
                    (other_a, other_b).cmp(&(a, -b))
                })
                .expect("the conjugate of a reduced form is reduced");
            used[twin] = true;
            let twice_re = value.re().mul_pow2(1);
            let norm = value.re().hypot(value.im(), prec).sqr(prec);
            put(i, vec![norm, twice_re.neg(), Ball::ONE]);
        }
    }
}
