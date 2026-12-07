//! The numerics of the class polynomials: the j-invariant and the Dedekind
//! eta function as series, polynomials with ball coefficients, and the
//! rounding to integer coefficients.
//!
//! Everything that depends on the floating-point library is in this module.
//! The values are computed in balls, and an integer coefficient is accepted
//! only when its ball contains exactly one integer; otherwise the caller
//! computes again at a higher precision.

use std::f64::consts::{LN_2, PI};

use dashu_ball::{Ball, CBall};
use dashu_base::Sign;
use dashu_int::IBig;

/// Coefficients for the polynomials below: real and complex balls.
pub(crate) trait Coef: Clone {
    fn zero() -> Self;
    fn one() -> Self;
    fn is_zero(&self) -> bool;
    fn neg(&self) -> Self;
    fn add(&self, other: &Self, prec: usize) -> Self;
    /// self * other + addend
    fn fma(&self, other: &Self, addend: &Self, prec: usize) -> Self;
}

impl Coef for Ball {
    fn zero() -> Self {
        Ball::ZERO
    }
    fn one() -> Self {
        Ball::ONE
    }
    fn is_zero(&self) -> bool {
        Ball::is_zero(self)
    }
    fn neg(&self) -> Self {
        Ball::neg(self)
    }
    fn add(&self, other: &Self, prec: usize) -> Self {
        Ball::add(self, other, prec)
    }
    fn fma(&self, other: &Self, addend: &Self, prec: usize) -> Self {
        Ball::fma(self, other, addend, Sign::Positive, prec)
    }
}

impl Coef for CBall {
    fn zero() -> Self {
        CBall::ZERO
    }
    fn one() -> Self {
        CBall::ONE
    }
    fn is_zero(&self) -> bool {
        CBall::is_zero(self)
    }
    fn neg(&self) -> Self {
        CBall::neg(self)
    }
    fn add(&self, other: &Self, prec: usize) -> Self {
        CBall::add(self, other, prec)
    }
    fn fma(&self, other: &Self, addend: &Self, prec: usize) -> Self {
        CBall::fma(self, other, addend, Sign::Positive, prec)
    }
}

/// The coefficients of `p` without trailing zeros.
fn trim<C: Coef>(mut p: Vec<C>) -> Vec<C> {
    while p.last().is_some_and(Coef::is_zero) {
        p.pop();
    }
    p
}

/// a + b.
pub(crate) fn add<C: Coef>(a: &[C], b: &[C], prec: usize) -> Vec<C> {
    let (long, short) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let mut out = long.to_vec();
    for (x, y) in out.iter_mut().zip(short) {
        *x = x.add(y, prec);
    }
    trim(out)
}

/// The product of two polynomials.
pub(crate) fn mul<C: Coef>(a: &[C], b: &[C], prec: usize) -> Vec<C> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut out = vec![C::zero(); a.len() + b.len() - 1];
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            out[i + j] = x.fma(y, &out[i + j], prec);
        }
    }
    trim(out)
}

/// The product of the factors.  Only products enter, through a balanced
/// tree, so that the error bounds stay tight.
pub(crate) fn product<C: Coef>(factors: Vec<Vec<C>>, prec: usize) -> Vec<C> {
    let mut level: Vec<Vec<C>> = factors.into_iter().filter(|factor| !factor.is_empty()).collect();
    if level.is_empty() {
        return vec![C::one()];
    }
    while level.len() > 1 {
        level = level
            .chunks(2)
            .map(|pair| if pair.len() == 2 { mul(&pair[0], &pair[1], prec) } else { pair[0].clone() })
            .collect();
    }
    level.pop().expect("nonempty")
}

/// (X - root).
pub(crate) fn linear<C: Coef>(root: &C) -> Vec<C> {
    vec![root.neg(), C::one()]
}

/// The integer polynomial when every coefficient is a real ball containing
/// exactly one integer.
pub(crate) fn round_real(poly: &[Ball]) -> Option<Vec<IBig>> {
    poly.iter().map(|c| c.get_unique_int()).collect()
}

/// The integer polynomial when every coefficient is a complex ball whose
/// imaginary part contains zero and whose real part contains exactly one
/// integer.
pub(crate) fn round_complex(poly: &[CBall]) -> Option<Vec<IBig>> {
    poly.iter().map(|c| c.im().contains_zero().then(|| c.re().get_unique_int()).flatten()).collect()
}

/// The terms of a series in q = e^(pi i tau) with |q|^(n^2) below 2^-prec,
/// for the imaginary part `im` of tau.
fn terms(prec: usize, im: f64) -> usize {
    ((prec as f64) * LN_2 / (PI * im)).sqrt().ceil() as usize + 1
}

/// The imaginary part of tau as a floating-point number, for the series
/// lengths (a margin is included in them).
pub(super) fn imaginary(tau: &CBall) -> f64 {
    tau.im().to_f64().value().max(1e-300)
}

/// sqrt(|D|).
pub(crate) fn sqrt_abs(d: i64, prec: usize) -> Ball {
    Ball::from_int(IBig::from(-d)).sqrt(prec)
}

/// tau = (-b + sqrt(D)) / (2a) for the form (a, b, c) of the discriminant D < 0.
pub(crate) fn tau(a: i64, b: i64, sqrt: &Ball, prec: usize) -> CBall {
    let two_a = IBig::from(2 * a);
    CBall::from_parts(Ball::from_ratio(&IBig::from(-b), &two_a, prec), sqrt.div_int(&two_a, prec))
}

/// j(tau) from the theta constants, with q = e^(pi i tau), S3 = 1 + 2 sum q^(n^2)
/// and S2 = sum q^(n(n+1)): lambda = (theta2 / theta3)^4 = 16 q (S2 / S3)^4 and
/// j = 256 (1 - lambda + lambda^2)^3 / (lambda^2 (1 - lambda)^2).
pub(crate) fn j(tau: &CBall, prec: usize) -> CBall {
    let n = terms(prec + 32, imaginary(tau));
    let q = tau.exp_pi_i(prec);
    let q2 = q.sqr(prec);
    let mut s3 = CBall::ONE;
    let mut qn = q.clone();
    let mut qodd = q.clone();
    for k in 1..=n {
        if k > 1 {
            qodd = qodd.mul(&q2, prec);
            qn = qn.mul(&qodd, prec);
        }
        s3 = s3.add(&qn, prec).add(&qn, prec);
    }
    let mut s2 = CBall::ONE;
    let mut qe = q2.clone();
    qn = q2.clone();
    for k in 1..=n {
        if k > 1 {
            qe = qe.mul(&q2, prec);
            qn = qn.mul(&qe, prec);
        }
        s2 = s2.add(&qn, prec);
    }
    let lambda = s2.div(&s3, prec).powi(4, prec).mul(&q, prec).mul(&CBall::from_int(IBig::from(16)), prec);
    let one_minus = CBall::ONE.sub(&lambda, prec);
    let numerator = one_minus.add(&lambda.sqr(prec), prec).powi(3, prec).mul(&CBall::from_int(IBig::from(256)), prec);
    numerator.div(&lambda.sqr(prec).mul(&one_minus.sqr(prec), prec), prec)
}

// e^(i pi / 12) = (sqrt 6 + sqrt 2)/4 + i (sqrt 6 - sqrt 2)/4 and its square
// root e^(i pi / 24), for the precision: the shifts of the argument of eta
// need powers of the former.
thread_local! {
    static ZETA: std::cell::RefCell<(usize, Option<(CBall, CBall)>)> = const { std::cell::RefCell::new((0, None)) };
}

fn zetas(prec: usize) -> (CBall, CBall) {
    ZETA.with_borrow_mut(|cached| {
        if cached.0 != prec {
            let (six, two) = (Ball::from_int(IBig::from(6u8)).sqrt(prec), Ball::from_int(IBig::from(2u8)).sqrt(prec));
            let zeta24 = CBall::from_parts(six.add(&two, prec).mul_pow2(-2), six.sub(&two, prec).mul_pow2(-2));
            *cached = (prec, Some((zeta24.clone(), zeta24.sqrt(prec))));
        }
        cached.1.as_ref().expect("computed above").clone()
    })
}

/// z^n.
pub(super) fn power(z: &CBall, n: u64, prec: usize) -> CBall {
    let mut result = CBall::ONE;
    let mut base = z.clone();
    let mut e = n;
    while e > 0 {
        if e & 1 == 1 {
            result = result.mul(&base, prec);
        }
        e >>= 1;
        if e > 0 {
            base = base.sqr(prec);
        }
    }
    result
}

/// The imaginary part from which on eta is evaluated where its argument lies:
/// below, the argument is moved up, a round of the moves costing less than
/// the terms it saves.
pub(super) const ETA_IMAGINARY: f64 = 0.5;

/// z moved to an imaginary part of at least [`ETA_IMAGINARY`] by the
/// transformations eta(-1/z) = sqrt(-i z) eta(z) and
/// eta(z + n) = e^(i pi n / 12) eta(z): (z, phase, scale) with
/// eta(z_0) = phase eta(z) / scale.
///
/// The representatives of a class in a Schertz N-system have a small
/// imaginary part: the series there would be much too long.  With the real
/// part in [-1/2, 1/2], the imaginary part grows by the factor
/// 1 / (Re^2 + Im^2) per round, more than 2 as long as Im < 1/2.
fn lift(z: &CBall, prec: usize) -> (CBall, CBall, CBall) {
    let mut z = z.clone();
    let mut phase = CBall::ONE;
    let mut scale = CBall::ONE;
    while imaginary(&z) < ETA_IMAGINARY {
        // the real part to [-1/2, 1/2]
        let re = z.re().to_f64().value();
        if re.is_finite() && re.abs() < 1e15 {
            let n = re.round() as i64;
            if n != 0 {
                z = z.sub(&CBall::from_int(IBig::from(n)), prec);
                phase = phase.mul(&power(&zetas(prec).0, n.rem_euclid(24) as u64, prec), prec);
            }
        }
        // z <- -1/z
        let next = CBall::ONE.div(&z, prec).neg();
        if imaginary(&next) <= imaginary(&z) {
            // the real part is not known well enough to centre it
            break;
        }
        scale = scale.mul(&z.mul_i(true).sqrt(prec), prec);
        z = next;
    }
    (z, phase, scale)
}

/// Whether |z| < 2^limit.
fn below(z: &CBall, limit: isize) -> bool {
    z.re().mag().add(&z.im().mag()).cmp_pow2(limit) == std::cmp::Ordering::Less
}

/// prod (1 - Q^n) by Euler's pentagonal number theorem,
/// 1 + sum_k (-1)^k (Q^(k(3k-1)/2) + Q^(k(3k+1)/2)) = 1 - Q - Q^2 + Q^5 + Q^7 - ...:
/// about sqrt(prec) terms when |Q| is close to 1, against prec terms for the
/// product itself.
pub(super) fn pentagonal(q: &CBall, prec: usize) -> CBall {
    let (q2, q3) = (q.sqr(prec), q.sqr(prec).mul(q, prec));
    // A_k = Q^(k(3k-1)/2) and B_k = Q^(k(3k+1)/2) for k = 1, and the factors
    // Q^(3k+1) and Q^(3k+2) to the next k
    let (mut a, mut b) = (q.clone(), q2.clone());
    let (mut ra, mut rb) = (q2.sqr(prec), q2.sqr(prec).mul(q, prec));
    let mut sum = CBall::ONE.sub(q, prec).sub(&q2, prec);
    // the terms (-1)^k (A_k + B_k) from k = 2 on, until they are negligible
    let limit = -(prec as isize + 16);
    let mut positive = true;
    loop {
        a = a.mul(&ra, prec);
        b = b.mul(&rb, prec);
        ra = ra.mul(&q3, prec);
        rb = rb.mul(&q3, prec);
        if positive {
            sum = sum.add(&a, prec).add(&b, prec);
        } else {
            sum = sum.sub(&a, prec).sub(&b, prec);
        }
        positive = !positive;
        if below(&a, limit) && below(&b, limit) {
            return sum;
        }
    }
}

/// The Dedekind eta function with the nome Q = e^(2 pi i z), Im z > 0:
/// eta(z) = Q^(1/24) prod (1 - Q^n), the product by [`pentagonal`].
pub(crate) fn eta(z: &CBall, prec: usize) -> CBall {
    eta_from_root(z, None, prec)
}

/// [`eta`] with Q^(1/24) = e^(pi i z / 12) given (`root`), which saves the
/// exponential when the imaginary part of z is at least [`ETA_IMAGINARY`]:
/// the series is then evaluated at z itself.
pub(crate) fn eta_from_root(z: &CBall, root: Option<&CBall>, prec: usize) -> CBall {
    let (z, phase, scale) = if imaginary(z) >= ETA_IMAGINARY { (z.clone(), CBall::ONE, CBall::ONE) } else { lift(z, prec) };
    let own;
    let root = match root {
        Some(root) => root,
        None => {
            own = z.mul(&CBall::from_re(Ball::from_ratio(&IBig::from(1), &IBig::from(12), prec)), prec).exp_pi_i(prec);
            &own
        }
    };
    pentagonal(&power(root, 24, prec), prec).mul(root, prec).mul(&phase, prec).div(&scale, prec)
}

/// Over the range `lo..hi` of the values `ys`: P = prod (X - y_k), and for each
/// j the Lagrange numerator W_j = sum_k cs[j][k] prod_{l != k} (X - y_l), by a
/// subproduct tree: W = W1 P2 + W2 P1 over the two halves.  Products only,
/// so that the error bounds stay tight.
pub(crate) fn hecke_tree<C: Coef>(
    ys: &[C],
    cs: &[Vec<C>],
    lo: usize,
    hi: usize,
    prec: usize,
) -> (Vec<C>, Vec<Vec<C>>) {
    if hi - lo == 1 {
        return (linear(&ys[lo]), cs.iter().map(|c| vec![c[lo].clone()]).collect());
    }
    let mid = lo + (hi - lo) / 2;
    let (p1, w1) = hecke_tree(ys, cs, lo, mid, prec);
    let (p2, w2) = hecke_tree(ys, cs, mid, hi, prec);
    let p = mul(&p1, &p2, prec);
    let w = w1
        .iter()
        .zip(&w2)
        .map(|(first, second)| add(&mul(first, &p2, prec), &mul(second, &p1, prec), prec))
        .collect();
    (p, w)
}
