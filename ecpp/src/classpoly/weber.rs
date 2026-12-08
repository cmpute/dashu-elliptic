//! Weber's function f as a class invariant, for fundamental D = -4m with
//! m = 1, 2, 3, 5, 6, 7 (mod 8).
//!
//! The theorems on which values are class invariants are those of Weber and
//! of Yui and Zagier (Math. Comp. 66, 1997), and Schertz (J. Theor. Nombres
//! Bordeaux 14, 2002, whose N-systems fix the form representatives).  The
//! normalisations are those of Enge's CM library, which FLINT's `tower.c`
//! follows and this module translates: they are the ones for which the class
//! polynomial has integer coefficients.
//!
//! The value is taken at tau = (-b + sqrt(D)) / (2a) for a form of the class
//! in a 48-system: gcd(a, 48) = 1 and b = 0 (mod 96).  With
//! f = zeta_48^(-1) eta((tau + 1) / 2) / eta(tau) and f1 = eta(tau / 2) / eta(tau),
//!
//! - m = 1 (mod 8): g = f^2 / sqrt 2, and m = 5 (mod 8): g = f^4 / 2,
//! - m = 3 (mod 8): g = f, and m = 7 (mod 8): g = f / sqrt 2,
//! - m = 2, 6 (mod 8): g = f1^2 / sqrt 2,
//!
//! then g = g^3 if 3 divides D, and g = -g if (2 / a) = -1 (except for m = 3, 5).
//! The class polynomial of g has integer coefficients and a height smaller
//! than that of H_D by the factor 72 / e, e in {1, 2, 4} times 3 if 3 | D.

use dashu_ball::{Ball, CBall};
use dashu_int::monty::{Montgomery, MontgomeryRepr};
use dashu_int::{IBig, UBig};

use super::numeric::{self as num};

/// Whether the Weber invariant is a class invariant for the fundamental
/// discriminant `d`: d = -4m with m = 1, 2, 3, 5, 6, 7 (mod 8).
pub(crate) fn ok(d: i64) -> bool {
    let m = ((-d) >> 2) & 7;
    d < 0 && d % 4 == 0 && (1..=7).contains(&m) && m != 4
}

/// The height factor 72 / e.
pub(crate) fn factor(d: i64) -> f64 {
    let m = ((-d) >> 2) & 7;
    let mut e = if m == 5 { 4.0 } else if m == 3 || m == 7 { 1.0 } else { 2.0 };
    if (-d) % 3 == 0 {
        e *= 3.0;
    }
    72.0 / e
}

/// (2 / a) for odd a > 0.
fn jacobi_two(a: i64) -> i32 {
    if a % 8 == 1 || a % 8 == 7 {
        1
    } else {
        -1
    }
}

/// An equivalent form (a', b') of the form (a, b) of the discriminant `d`
/// with gcd(a', 48) = 1 and b' = 0 (mod 96): an N-system entry in the sense
/// of Schertz.
///
/// The first coefficient of the form transformed by [[x, u], [y, v]] in SL_2(Z)
/// is Q(x, y) = a x^2 + b x y + c y^2; a pair (x, y) with gcd(Q(x, y), 48) = 1
/// exists among small coprime pairs since the form is primitive, and is
/// completed to a matrix by the extended Euclidean algorithm.  A translation
/// by k then moves b to b + 2 a' k = 0 (mod 96).
fn system_entry(a: i64, b: i64, d: i64) -> (i64, i64) {
    const N: i64 = 48;
    let c = (b * b - d) / (4 * a);
    // a small coprime pair (x, y) with Q(x, y) coprime to 48
    let candidates = std::iter::once((1, 0)).chain((1..=8).flat_map(|r| (-r..=r).flat_map(move |s| [(r, s), (s, r)])));
    let (x, y, ap) = candidates
        .filter(|&(x, y)| gcd(x, y) == 1)
        .find_map(|(x, y)| {
            let q = a * x * x + b * x * y + c * y * y;
            (gcd(q, N) == 1).then_some((x, y, q))
        })
        .expect("a primitive form represents numbers coprime to 48");
    // complete (x, y) to [[x, u], [y, v]] with x v - y u = 1: x v + y w = 1, u = -w
    let (mut v, mut w) = {
        let (g, s, t) = xgcd(x.abs(), y.abs());
        debug_assert_eq!(g, 1);
        (s, t)
    };
    if x < 0 {
        v = -v;
    }
    if y < 0 {
        w = -w;
    }
    let u = -w;
    let bp = 2 * a * x * u + b * (x * v + y * u) + 2 * c * y * v;
    // translate by k = -b' / 2 * a'^(-1) (mod 48), which moves b' to 0 (mod 96)
    let k = (-(bp / 2)).rem_euclid(N) * inverse_mod_small(ap.rem_euclid(N), N) % N;
    (ap, bp + 2 * ap * k)
}

fn gcd(a: i64, b: i64) -> i64 {
    let (mut a, mut b) = (a.abs(), b.abs());
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// (g, x, y) with a x + b y = g = gcd(a, b), for a, b >= 0.
fn xgcd(a: i64, b: i64) -> (i64, i64, i64) {
    let (mut old_r, mut r) = (a, b);
    let (mut old_s, mut s) = (1, 0);
    let (mut old_t, mut t) = (0, 1);
    while r != 0 {
        let q = old_r / r;
        (old_r, r) = (r, old_r - q * r);
        (old_s, s) = (s, old_s - q * s);
        (old_t, t) = (t, old_t - q * t);
    }
    (old_r, old_s, old_t)
}

fn inverse_mod_small(a: i64, m: i64) -> i64 {
    let (g, x, _) = xgcd(a, m);
    debug_assert_eq!(g, 1);
    x.rem_euclid(m)
}

/// eta(tau) and eta(tau / 2), or with `shifted` eta(tau) and
/// zeta_48^(-1) eta((tau + 1) / 2) for zeta_48 = e^(pi i / 24), at the
/// precision.
///
/// A high tau lets the two share one exponential: with w = e^(pi i tau / 24),
/// the nomes of tau, tau / 2 and (tau + 1) / 2 are w^48, w^24 and -w^24,
/// e^(pi i tau / 12) = w^2, and zeta_48^(-1) e^(pi i (tau + 1) / 24) = w.
fn etas(tau: &CBall, shifted: bool, prec: usize) -> (CBall, CBall) {
    let half = CBall::from_re(Ball::from_ratio(&IBig::from(1), &IBig::from(2), prec));
    if num::imaginary(tau) < 2.0 * num::ETA_IMAGINARY {
        // (tau + 1) / 2 and tau / 2 lie too low for the shared exponential
        let eta_tau = num::eta(tau, prec);
        let other = if shifted {
            let zeta = CBall::from_re(Ball::from_ratio(&IBig::from(-1), &IBig::from(24), prec)).exp_pi_i(prec);
            num::eta(&CBall::ONE.add(tau, prec).mul(&half, prec), prec).mul(&zeta, prec)
        } else {
            num::eta(&tau.mul(&half, prec), prec)
        };
        return (eta_tau, other);
    }
    let w = tau.mul(&CBall::from_re(Ball::from_ratio(&IBig::from(1), &IBig::from(24), prec)), prec).exp_pi_i(prec);
    let w2 = w.sqr(prec);
    let w24 = num::power(&w2, 12, prec);
    let eta_tau = w2.mul(&num::pentagonal(&w24.sqr(prec), prec), prec);
    let product = num::pentagonal(&if shifted { w24.neg() } else { w24 }, prec);
    (eta_tau, w.mul(&product, prec))
}

/// g at the class of the form (a, b) of the discriminant `d`.
pub(crate) fn value(a: i64, b: i64, d: i64, prec: usize) -> CBall {
    let m = (-d) >> 2;
    let (a, b) = system_entry(a, b, d);
    let tau = num::tau(a, b, &num::sqrt_abs(d, prec), prec);
    let half = CBall::from_re(Ball::from_ratio(&IBig::from(1), &IBig::from(2), prec));
    let sqrt2_over_2 = CBall::from_re(Ball::from_int(IBig::from(2)).sqrt(prec).mul_pow2(-1));
    let f1 = m % 8 == 2 || m % 8 == 6;
    let (eta_tau, other) = etas(&tau, !f1, prec);
    let g = if f1 {
        // f1 = eta(tau / 2) / eta(tau)
        other.div(&eta_tau, prec).sqr(prec).mul(&sqrt2_over_2, prec)
    } else {
        // f = zeta_48^(-1) eta((tau + 1) / 2) / eta(tau)
        let f = other.div(&eta_tau, prec);
        match m % 8 {
            5 => f.powi(4, prec).mul(&half, prec),
            3 => f,
            7 => f.mul(&sqrt2_over_2, prec),
            _ => f.sqr(prec).mul(&sqrt2_over_2, prec),
        }
    };
    let g = if (-d) % 3 == 0 {
        g.powi(3, prec)
    } else {
        g
    };
    if m % 8 != 3 && m % 8 != 5 && jacobi_two(a) == -1 {
        g.neg()
    } else {
        g
    }
}

/// j from a root g of the class polynomial of the Weber invariant, modulo the
/// modulus of `ring`.
///
/// With k = 3 if 3 | D and 1 otherwise, F = f^24 (resp. f1^24) is
/// (8 g^(6/k))^2 for m = 1, 2, 6 (mod 8), 64 g^(6/k) for m = 5,
/// g^(24/k) for m = 3 and (8 g^(6/k))^4 for m = 7; then
/// j = (F - 16)^3 / F for m odd and (F + 16)^3 / F for m even.
pub(crate) fn to_j<'a>(ring: &'a MontgomeryRepr, g: &Montgomery<'a>, d: i64) -> UBig {
    let m = (-d) >> 2;
    // F = f^24 (resp. f1^24), k = 3 if 3 | D
    let big = g.pow(&UBig::from(if (-d) % 3 == 0 { 2u8 } else { 6u8 }));
    let big = match m % 8 {
        5 => &big * &ring.reduce(64u8),
        3 => big.pow(&UBig::from(4u8)),
        7 => (&big * &ring.reduce(8u8)).pow(&UBig::from(4u8)),
        _ => {
            let eight = ring.reduce(8u8);
            &(&big * &eight) * &(&big * &eight)
        }
    };
    let sixteen = ring.reduce(16u8);
    let t = if m % 2 == 1 { &big - &sixteen } else { &big + &sixteen };
    // the root of a class polynomial is never 0 for a prime n
    (&t * &t * &t * &big.inv().expect("the root of the class polynomial is not 0")).residue()
}
