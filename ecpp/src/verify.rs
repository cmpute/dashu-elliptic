//! The verifier: CPU only, strict for every n.
//!
//! A certificate proves that n is prime when each step proves its number
//! under the assumption that the next number is prime, and the last number
//! is a prime below 2^64, which [`dashu_ntheory::is_probable_prime`] decides
//! there by deterministic Miller-Rabin.
//!
//! Translated from FLINT's `verify.c`, in Primo's notation; the rules for
//! the N-1 and N+1 steps are those of Brillhart, Lehmer and Selfridge (1975),
//! Theorem 4 and Theorem 15.
//!
//! # Why the rules prove primality
//!
//! Let p be any prime factor of n.
//!
//! - **Elliptic curve step.**  The point arithmetic is legitimate modulo p:
//!   every quantity that was assumed invertible was multiplied into `acc`,
//!   and `gcd(acc, n) = 1`.  So R = S P is a point of the curve over F_p,
//!   R is not the point at infinity, and q R = O: R has the order q (q is
//!   prime by the rest of the chain).  By Hasse the curve has at most
//!   (sqrt(p) + 1)^2 points over F_p, so q <= (sqrt(p) + 1)^2, i.e.
//!   (sqrt(q) - 1)^2 <= p, i.e. (sqrt(q) - 1)^4 <= p^2.  With
//!   (sqrt(q) - 1)^4 > n >= p^2 this is impossible: n has no prime factor.
//! - **N-1 step.**  The order of b in F_p^* divides n - 1 = S q but not S;
//!   as q is prime, q divides it, and the order divides p - 1: p = 1 (mod q),
//!   so p >= q + 1.  If n had two prime factors, n would be at least
//!   (q + 1)^2 > n.  (Pocklington, with the factored part q > sqrt(n),
//!   i.e. S < q.)
//! - **N+1 step.**  Let pi be a root of x^2 - P x + Q in an algebraic closure
//!   of F_p and alpha = pi / pi' with pi' the conjugate (Q is invertible),
//!   and r = (n + 1)/S be the next number.  V_k = 0 says alpha^k = -1, so
//!   the order e of alpha divides n + 1 = S r but not (n + 1)/2.
//!   `gcd(V_(S/2), n) = 1` says alpha^(S/2) is not -1 modulo p; nor 1,
//!   since its r-th power is -1.  So e does not divide S.  Hence r divides
//!   e.
//!   Now e divides p - (D/p) with D = P^2 - 4Q: alpha has norm 1, and is
//!   fixed by Frobenius when (D/p) = 1 and inverted when (D/p) = -1.  So
//!   p = +-1 (mod r) and p >= r - 1; if n had two prime factors, n would
//!   be at least (r - 1)^2 > n.
//!
//! The condition on V_(S/2) has to be `gcd(V_(S/2), n) = 1`, not only
//! `V_(S/2) != 0 (mod n)` as in the ecpp-verifier: the latter lets the
//! factors of a composite n split the roles, one with alpha^(S/2) = -1 and
//! another with alpha^(S/2) = 1.  It holds for every genuine certificate.
//! The size conditions (S < q for N-1, (r - 1)^2 > n for N+1) are likewise
//! necessary, and missing in the ecpp-verifier.

use dashu_base::{BitTest as _, DivRem as _, Gcd, SquareRoot as _, UnsignedAbs as _};
use dashu_int::monty::MontgomeryRepr;
use dashu_int::{IBig, UBig};
use num_modular::ModularSymbols as _;

use crate::cert::{Certificate, Curve, Step};
use crate::engine::{Engine, PointJob, PointOutcome, Twist};
use crate::error::VerifyError;
use crate::nt::lucas::lucas_v;
use crate::point::{Curve as JacobianCurve, Order};
use std::time::Instant;

/// Checks that the certificate proves that `n` is prime.
///
/// Only the CPU is used, one thread; see [`verify_with_threads`].  `n` must
/// be the number of the certificate.
pub fn verify(n: &UBig, cert: &Certificate) -> Result<(), VerifyError> {
    verify_with_threads(n, cert, 1)
}

/// [`verify`] with the steps checked on `threads` threads, which matters for
/// certificates of many thousands of bits.  The result is the same.
pub fn verify_with_threads(n: &UBig, cert: &Certificate, threads: usize) -> Result<(), VerifyError> {
    verify_timed(n, cert, threads).0
}

/// The wall time of one step's check: the step's index in the certificate,
/// the kind of the step, the bits of the number it checks, and the time the
/// check took (a thread's wall time when the steps run in parallel, so the
/// sum over the steps is the verification on many cores).
#[derive(Clone, Debug)]
pub struct StepTiming {
    pub index: usize,
    pub kind: &'static str,
    pub bits: usize,
    pub ms: u64,
}

fn kind_of(step: &Step) -> &'static str {
    match step {
        Step::Ec { .. } => "ec",
        Step::N1 { .. } => "n-1",
        Step::NPlus1 { .. } => "n+1",
    }
}

/// [`verify_with_threads`] with the wall time of every step's check, for the
/// log and the profiling of long verifications.
pub fn verify_timed(n: &UBig, cert: &Certificate, threads: usize) -> (Result<(), VerifyError>, Vec<StepTiming>) {
    verify_timed_with(n, cert, threads, &|_, _, _| {})
}

/// The same, and `on_step` sees a step's timing as its check returns: `done`
/// of `total` steps have been checked by then, in no particular order, the
/// steps running in parallel.
pub fn verify_timed_with(
    n: &UBig,
    cert: &Certificate,
    threads: usize,
    on_step: &(dyn Fn(&StepTiming, usize, usize) + Sync),
) -> (Result<(), VerifyError>, Vec<StepTiming>) {
    verify_timed_in(n, cert, threads, None, on_step)
}

/// [`verify_timed_with`], with the elliptic-curve steps of a long
/// certificate riding the engine's batches of order checks when the engine
/// runs them together: they are the descent's own order checks, on the
/// certificate's curves.  A step the batch cannot give a verdict for falls
/// back to the check by hand, whose verdicts are the same.
pub fn verify_timed_in(
    n: &UBig,
    cert: &Certificate,
    threads: usize,
    engine: Option<&dyn Engine>,
    on_step: &(dyn Fn(&StepTiming, usize, usize) + Sync),
) -> (Result<(), VerifyError>, Vec<StepTiming>) {
    let mut timings = Vec::new();
    let result = verify_timed_inner(n, cert, threads, &mut timings, engine, on_step);
    (result, timings)
}

fn verify_timed_inner(
    n: &UBig,
    cert: &Certificate,
    threads: usize,
    timings: &mut Vec<StepTiming>,
    engine: Option<&dyn Engine>,
    on_step: &(dyn Fn(&StepTiming, usize, usize) + Sync),
) -> Result<(), VerifyError> {
    let timed = |index: usize, number: &UBig, step: &Step| {
        let start = Instant::now();
        let next = check_step(index, number, step);
        let timing = StepTiming { index, kind: kind_of(step), bits: number.bit_len(), ms: start.elapsed().as_millis() as u64 };
        (next, timing)
    };
    if *n != cert.n {
        return Err(VerifyError::Chain { step: 0 });
    }
    // the chain ends in a prime below 2^64; for n itself below 2^64 the certificate is empty
    if cert.steps.is_empty() {
        return endpoint(n);
    }
    // the elliptic-curve steps of a long certificate ride the engine's
    // batches when it runs them together
    if let Some(engine) = engine.filter(|engine| engine.batches() && cert.steps.len() >= 16) {
        if let Some(result) = batched_steps(n, cert, timings, on_step, engine) {
            return result;
        }
    }
    if threads > 1 {
        // each number of the chain follows from the step above alone, without any
        // point arithmetic, so the steps hold or fail independently of each other
        if let Some(numbers) = cert.chain() {
            let done = std::sync::atomic::AtomicUsize::new(0);
            let total = cert.steps.len();
            let checks: Vec<(Result<UBig, VerifyError>, StepTiming)> = crate::par::map(cert.steps.len(), threads, |index| {
                let (next, timing) = timed(index, &numbers[index], &cert.steps[index]);
                let done = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                on_step(&timing, done, total);
                (next, timing)
            });
            timings.extend(checks.iter().map(|(_, timing)| timing.clone()));
            // the failure of the first step that fails, as the serial verification reports it
            if let Some(index) = checks.iter().position(|(next, _)| next.is_err()) {
                return check_step(index, &numbers[index], &cert.steps[index]).map(|_| ());
            }
            return endpoint(numbers.last().expect("nonempty"));
        }
    }
    let mut current = n.clone();
    for (index, step) in cert.steps.iter().enumerate() {
        let (next, timing) = timed(index, &current, step);
        on_step(&timing, index + 1, cert.steps.len());
        timings.push(timing);
        current = next?;
    }
    endpoint(&current)
}

/// Checks one step for the number it applies to; returns the next number.
fn check_step(index: usize, n: &UBig, step: &Step) -> Result<UBig, VerifyError> {
    match step {
        Step::Ec { s, w, curve, t } => elliptic_curve(index, n, s, w, curve, t),
        Step::N1 { s, b } => n_minus_1(index, n, s, b),
        Step::NPlus1 { s, q } => n_plus_1(index, n, s, q),
    }
}

fn endpoint(number: &UBig) -> Result<(), VerifyError> {
    if number.bit_len() <= 64 && dashu_ntheory::is_probable_prime(number) {
        Ok(())
    } else {
        Err(VerifyError::Endpoint)
    }
}

fn failure(index: usize, reason: &'static str) -> VerifyError {
    VerifyError::Step { step: index, reason }
}

/// q > (n^(1/4) + 1)^2, checked as (floor(sqrt(q)) - 1)^4 > n.
fn q_large_enough(n: &UBig, q: &UBig) -> bool {
    let root = q.sqrt();
    root > UBig::ONE && (root - UBig::ONE).pow(4) > *n
}

/// The arithmetic of an elliptic-curve step that does not involve the
/// point: the order and its divisibility by S, Hasse, the sizes, and the
/// nonsingularity of the twisted curve.  The engine's order checks do not
/// redo these, so a verification that rides them runs this first, and
/// returns the curve as an order-check job for the engine.  (This is
/// [`elliptic_curve`] without its last part.)
fn elliptic_precheck(
    index: usize,
    n: &UBig,
    s: &UBig,
    w: &IBig,
    curve: &Curve,
    t: &UBig,
) -> Result<(UBig, UBig, Twist), VerifyError> {
    let check = |condition: bool, reason: &'static str| -> Result<(), VerifyError> {
        if condition {
            Ok(())
        } else {
            Err(failure(index, reason))
        }
    };
    check(*n > UBig::from(3u8) && n.bit(0), "n is not an odd number above 3")?;
    check(!((n % UBig::from(3u8)).is_zero()), "n is divisible by 3")?;
    check(!s.is_zero(), "S is zero")?;

    // the order m = n + 1 - w = s q
    let order = n.as_ibig() + IBig::ONE - w;
    check(!order.is_zero() && order.sign() == dashu_int::Sign::Positive, "n + 1 - W is not positive")?;
    // Hasse: |w| <= 2 sqrt(n)
    check(w * w <= n.as_ibig() * 4, "|W| is above 2 sqrt(n)")?;
    let order = order.unsigned_abs();
    let (q, remainder) = (&order).div_rem(s);
    check(remainder.is_zero(), "n + 1 - W is not a multiple of S")?;
    check(q > UBig::ONE, "q is not above 1")?;
    check(q_large_enough(n, &q), "q is not above (n^(1/4) + 1)^2")?;

    // the curve: the base curve twisted by l = t^3 + a t + b
    let ring = MontgomeryRepr::new(n.clone());
    let (a, b) = curve.coefficients();
    let (am, bm, tr) = (ring.reduce(a.clone()), ring.reduce(b.clone()), ring.reduce(t.clone()));
    let l = &(tr.sqr() * &tr) + &(&am * &tr) + &bm;
    check(!l.is_zero(), "T^3 + aT + b is zero modulo n")?;
    let (l2, l3) = (l.sqr(), l.sqr() * &l);
    let (am, bm) = (&am * &l2, &bm * &l3);
    // the curve must be nonsingular modulo every prime factor of n:
    // gcd(4a^3 + 27b^2, n) = 1
    let four = ring.reduce(4u8);
    let twenty_seven = ring.reduce(27u8);
    let discriminant = am.sqr() * &am * &four + bm.sqr() * &twenty_seven;
    check(Gcd::gcd(&discriminant.residue(), n).is_one(), "the curve is singular modulo a factor of n")?;
    Ok((order, q, Twist { a: a, b: b, t: t.clone() }))
}

/// An elliptic curve step; returns q.
fn elliptic_curve(index: usize, n: &UBig, s: &UBig, w: &IBig, curve: &Curve, t: &UBig) -> Result<UBig, VerifyError> {
    let (_order, q, _twist) = elliptic_precheck(index, n, s, w, curve, t)?;

    // the curve: the base curve twisted by l = t^3 + a t + b
    let ring = MontgomeryRepr::new(n.clone());
    let (a, b) = curve.coefficients();
    let (a, b, t) = (ring.reduce(a), ring.reduce(b), ring.reduce(t.clone()));
    let l = &(t.sqr() * &t) + &(&a * &t) + &b;
    let (l2, l3) = (l.sqr(), l.sqr() * &l);
    let (a, _b) = (&a * &l2, &b * &l3);

    // P = (t l, l^2); S P must not be O, and q (S P) must be O
    let curve = JacobianCurve::new(&ring, a);
    let point = curve.affine(&t * &l, l2);
    let mut acc = ring.reduce(1u8);
    match curve.has_order(&point, s, &q, &mut acc) {
        Order::Right => Ok(q),
        Order::Cofactor => Err(failure(index, "S.P is the point at infinity")),
        Order::Multiple => Err(failure(index, "q.(S.P) is not the point at infinity")),
        Order::NotInvertible(_) => Err(failure(index, "a denominator is not invertible modulo n")),
    }
}

/// An N-1 step (Pocklington); returns q.
fn n_minus_1(index: usize, n: &UBig, s: &UBig, b: &UBig) -> Result<UBig, VerifyError> {
    let check = |condition: bool, reason: &'static str| -> Result<(), VerifyError> {
        if condition {
            Ok(())
        } else {
            Err(failure(index, reason))
        }
    };
    check(n.bit(0) && *n > UBig::ONE, "n is not odd")?;
    check(!s.is_zero(), "S is zero")?;
    let (q, remainder) = (n - UBig::ONE).div_rem(s);
    check(remainder.is_zero(), "n - 1 is not a multiple of S")?;
    check(q > UBig::ONE, "q is not above 1")?;
    // the factored part q must exceed sqrt(n)
    check(s < &q, "S is not below q")?;

    let ring = MontgomeryRepr::new(n.clone());
    let base = ring.reduce(b.clone());
    check(base.pow(&(n.clone() - UBig::ONE)) == ring.reduce(1u8), "B^(n-1) is not 1 modulo n")?;
    let power = base.pow(s).residue();
    let g = Gcd::gcd(&(&power + n - UBig::ONE) % n, n);
    check(g.is_one(), "gcd(B^S - 1, n) is not 1")?;
    Ok(q)
}

/// An N+1 step (Brillhart, Lehmer, Selfridge, Theorem 15); returns q.
fn n_plus_1(index: usize, n: &UBig, s: &UBig, q: &UBig) -> Result<UBig, VerifyError> {
    let check = |condition: bool, reason: &'static str| -> Result<(), VerifyError> {
        if condition {
            Ok(())
        } else {
            Err(failure(index, reason))
        }
    };
    check(n.bit(0) && *n > UBig::ONE, "n is not odd")?;
    check(!s.is_zero(), "S is zero")?;
    let (next, remainder) = (n + UBig::ONE).div_rem(s);
    check(remainder.is_zero(), "n + 1 is not a multiple of S")?;
    check(next > UBig::ONE, "q is not above 1")?;
    // every prime factor of n is at least q - 1: a composite n would be at least (q - 1)^2
    check((next.clone() - UBig::ONE).pow(2) > *n, "q is too small for an N+1 step")?;
    check(!s.bit(0), "S is odd")?;

    // the parameters of the Lucas sequence: P = Q mod 2 + 1, Q
    let small_p = if q.bit(0) { 2u8 } else { 1u8 };
    check(Gcd::gcd(&(q * UBig::from(small_p)), n).is_one(), "P.Q is not coprime to n")?;
    // (P^2 - 4Q / n) = -1
    let discriminant = IBig::from(small_p) * IBig::from(small_p) - IBig::from(4) * q.as_ibig();
    check(discriminant.checked_jacobi(n) == Some(-1), "(P^2 - 4Q / n) is not -1")?;

    let ring = MontgomeryRepr::new(n.clone());
    let (p, qq) = (ring.reduce(small_p), ring.reduce(q.clone()));
    // V_((n+1)/2) = 0 (mod n) and gcd(V_(S/2), n) = 1
    let half = (n + UBig::ONE) >> 1usize;
    check(lucas_v(&ring, &p, &qq, &half).is_zero(), "V_((n+1)/2) is not 0 modulo n")?;
    let v = lucas_v(&ring, &p, &qq, &(s >> 1usize)).residue();
    check(Gcd::gcd(&v, n).is_one(), "gcd(V_(S/2), n) is not 1")?;
    Ok(next)
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::cert::PrimoInfo;
    use crate::testutil::{centred, data};
    use dashu_int::monty::MontgomeryRepr;

    const IKE_768: &str = include_str!("../tests/data/primo-768bit-ike-format4.out");
    const SMALL_256: &str = include_str!("../tests/data/primo-4.2.1-256bit-format4.out");
    const OLD_2048: &str = include_str!("../tests/data/primo-2048bit-format3.out");
    const CM_EXAMPLE: &str = include_str!("../tests/data/cm-example-format4.out");

    /// How many steps of each kind: elliptic curve, N-1, N+1.
    fn kinds(cert: &Certificate) -> [usize; 3] {
        let mut counts = [0; 3];
        for step in &cert.steps {
            counts[match step {
                Step::Ec { .. } => 0,
                Step::N1 { .. } => 1,
                Step::NPlus1 { .. } => 2,
            }] += 1;
        }
        counts
    }

    fn certificate(n: UBig, steps: Vec<Step>) -> Certificate {
        Certificate { n, steps, discriminants: Vec::new() }
    }

    fn fails_with(cert: &Certificate, step: usize, reason: &'static str) {
        let n = cert.n.clone();
        match verify(&n, cert) {
            Err(VerifyError::Step { step: at, reason: why }) => {
                assert_eq!((at, why), (step, reason), "a different condition failed first");
            }
            other => panic!("expected step {step} to fail with {reason:?}, got {other:?}"),
        }
    }

    #[test]
    fn certificates_written_by_primo() {
        let cert = Certificate::from_primo(SMALL_256).unwrap();
        assert_eq!(kinds(&cert), [9, 0, 2]);
        verify(&cert.n, &cert).unwrap();

        let cert = Certificate::from_primo(IKE_768).unwrap();
        assert_eq!(kinds(&cert), [34, 5, 2]);
        verify(&cert.n, &cert).unwrap();
        for threads in [0usize, 2, 64] {
            verify_with_threads(&cert.n, &cert, threads).unwrap();
        }
    }

    #[test]
    #[ignore = "about a minute even on 16 threads"]
    fn the_12190_bit_certificate() {
        // read at run time: the certificate is too large for git, and the test
        // has nothing to do while the file is missing
        let Some(certificate) = data("primo-4.3.3-12190bit-format4.out") else {
            return;
        };
        let cert = Certificate::from_primo(&certificate).unwrap();
        assert_eq!(kinds(&cert), [348, 8, 7]);
        let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(16);
        let start = std::time::Instant::now();
        verify_with_threads(&cert.n, &cert, threads).unwrap();
        eprintln!("{} steps of {} bits verified on {threads} threads in {:.2?}", cert.steps.len(), cert.n.bit_len(), start.elapsed());
    }

    #[test]
    fn the_example_of_the_cm_document() {
        // N = nextprime(10^31) in the documentation of CM 0.4.3, as
        // [[N, t, s, a, [x, y]], ...], rewritten in Primo's format
        let raw: [[&str; 6]; 3] = [
            ["10000000000000000000000000000033", "-5882759018432034", "12103604", "25", "3876868516114165308082393519623", "7268598020338906447634857503614"],
            ["826200196239071096737717", "667597927066", "916", "0", "376111257001838975439341", "115218092585553575608847"],
            ["901965279736248361147", "54401389280", "118118316", "0", "282628664937444390372", "352399418333719760852"],
        ];
        let mut steps = Vec::new();
        for [n, w, s, a, x, y] in raw {
            let (n, s, x, y): (UBig, UBig, UBig, UBig) =
                (n.parse().unwrap(), s.parse().unwrap(), x.parse().unwrap(), y.parse().unwrap());
            let a = a.parse::<IBig>().unwrap();
            // the curve through (x, y)
            let b = centred(IBig::from(&y * &y) - IBig::from(&x * &x * &x) - &a * &x, &n);
            let curve = Curve::Ab { a: a.clone(), b: b.clone() };
            // the smallest t with l = t^3 + a t + b a square modulo n, so
            // that the twist by l is the curve of the certificate, and the
            // point (t l, l^2) of the order s q
            let ring = MontgomeryRepr::new(n.clone());
            let (ma, mb) = (ring.reduce(a), ring.reduce(b));
            let w: IBig = w.parse().unwrap();
            let t = (0u64..)
                .find(|&t| {
                    let t = ring.reduce(t);
                    let l = &(t.sqr() * &t) + &(ma.clone() * &t) + &mb;
                    l.residue().checked_jacobi(&n) == Some(1)
                        && elliptic_curve(0, &n, &s, &w, &curve, &t.residue()).is_ok()
                })
                .expect("half of the t work");
            steps.push(Step::Ec { s, w, curve, t: UBig::from(t) });
        }
        let built = certificate(raw[0][0].parse().unwrap(), steps);
        let read = Certificate::from_primo(CM_EXAMPLE).unwrap();
        assert_eq!(read, built, "tests/data/cm-example-format4.out is stale");
        verify(&read.n, &read).unwrap();
    }

    #[test]
    fn format_3_is_refused() {
        let error = Certificate::from_primo(OLD_2048).unwrap_err();
        assert!(error.to_string().contains("Format=3"), "{error}");
    }

    #[test]
    fn round_trip() {
        for text in [SMALL_256, IKE_768, CM_EXAMPLE] {
            let cert = Certificate::from_primo(text).unwrap();
            let written = cert.to_primo();
            assert_eq!(Certificate::from_primo(&written).unwrap(), cert);
        }
        // this crate's own header and comments survive too
        let mut cert = Certificate::from_primo(SMALL_256).unwrap();
        cert.discriminants = vec![-292, -7, -3];
        let info = PrimoInfo { comments: vec!["a test".into(), "".into()], ..Default::default() };
        let mut written = String::new();
        cert.write_primo(&mut written, &info);
        assert!(written.starts_with(&format!("[PRIMO - Primality Certificate]\nVersion=dashu-ecpp {}\nFormat=4\nID=", crate::VERSION)), "{written}");
        assert!(written.contains("\n[Comments]\na test\n\n"), "{written}");
        let read = Certificate::from_primo(&written).unwrap();
        assert_eq!((read.n, read.steps), (cert.n.clone(), cert.steps.clone()));
        assert_eq!(Certificate::from_primo(&Certificate::empty(&UBig::from(97u8)).to_primo()).unwrap().steps.len(), 0);
    }

    #[test]
    fn a_tampered_step_is_caught() {
        let original = Certificate::from_primo(SMALL_256).unwrap();
        for index in 0..original.steps.len() {
            // the cofactor doubled (the next number is an odd prime, so the
            // division is no longer exact), and otherwise a wrong trace or
            // a base that is 0
            let variants: Vec<Step> = match &original.steps[index] {
                Step::Ec { s, w, curve, t } => vec![
                    Step::Ec { s: s.clone(), w: w + IBig::ONE, curve: curve.clone(), t: t.clone() },
                    Step::Ec { s: s * UBig::from(2u8), w: w.clone(), curve: curve.clone(), t: t.clone() },
                ],
                Step::N1 { s, b } => vec![
                    Step::N1 { s: s.clone(), b: UBig::ZERO },
                    Step::N1 { s: s * UBig::from(2u8), b: b.clone() },
                ],
                Step::NPlus1 { s, q } => vec![Step::NPlus1 { s: s * UBig::from(2u8), q: q.clone() }],
            };
            for step in variants {
                let mut cert = original.clone();
                cert.steps[index] = step;
                let serial = verify(&cert.n, &cert);
                match serial {
                    Err(VerifyError::Step { step: at, .. }) => assert_eq!(at, index),
                    other => panic!("step {index} tampered: {other:?}"),
                }
                assert_eq!(verify_with_threads(&cert.n, &cert, 4), serial);
            }
        }
    }

    #[test]
    fn conditions_of_an_elliptic_curve_step() {
        let cert = Certificate::from_primo(SMALL_256).unwrap();
        let Step::Ec { s, w, curve, .. } = &cert.steps[0] else { panic!("not an elliptic curve step") };
        let (s, w, curve) = (s.clone(), w.clone(), curve.clone());
        let n = &cert.n;
        let order = (n.as_ibig() + IBig::ONE - &w).unsigned_abs();
        let step = |s: UBig, w: IBig, curve: Curve, t: UBig| Certificate {
            n: n.clone(),
            steps: vec![Step::Ec { s, w, curve, t }],
            discriminants: Vec::new(),
        };
        // the number
        for bad in [2u8, 3, 4] {
            let cert = Certificate {
                n: UBig::from(bad),
                steps: vec![Step::Ec { s: s.clone(), w: w.clone(), curve: curve.clone(), t: UBig::ZERO }],
                discriminants: Vec::new(),
            };
            fails_with(&cert, 0, "n is not an odd number above 3");
        }
        let nine = Certificate {
            n: UBig::from(9u8),
            steps: vec![Step::Ec { s: s.clone(), w: w.clone(), curve: curve.clone(), t: UBig::ZERO }],
            discriminants: Vec::new(),
        };
        fails_with(&nine, 0, "n is divisible by 3");
        fails_with(&step(UBig::ZERO, w.clone(), curve.clone(), UBig::ZERO), 0, "S is zero");
        fails_with(&step(s.clone(), n.as_ibig() + IBig::ONE, curve.clone(), UBig::ZERO), 0, "n + 1 - W is not positive");
        fails_with(&step(s.clone(), n.as_ibig().clone(), curve.clone(), UBig::ZERO), 0, "|W| is above 2 sqrt(n)");
        fails_with(&step(s.clone(), w.clone() + IBig::ONE, curve.clone(), UBig::ZERO), 0, "n + 1 - W is not a multiple of S");
        fails_with(&step(order.clone(), w.clone(), curve.clone(), UBig::ZERO), 0, "q is not above 1");
        // one of three consecutive traces gives an order divisible by 3
        let delta = (0u64..3).find(|&delta| ((&order - UBig::from(delta)) % UBig::from(3u8)).is_zero()).unwrap();
        let shifted = order.clone() - UBig::from(delta);
        fails_with(&step(shifted / UBig::from(3u8), w.clone() + IBig::from(delta), curve.clone(), UBig::ZERO), 0, "q is not above (n^(1/4) + 1)^2");
        // the curve and the point
        fails_with(&step(s.clone(), w.clone(), Curve::Ab { a: IBig::ZERO, b: IBig::from(-1) }, UBig::ONE), 0, "T^3 + aT + b is zero modulo n");
        fails_with(&step(s.clone(), w.clone(), Curve::Ab { a: IBig::ZERO, b: IBig::ZERO }, UBig::ONE), 0, "the curve is singular modulo a factor of n");
    }

    #[test]
    fn conditions_of_an_n_minus_1_step() {
        // 43 - 1 = 6 . 7
        let n = UBig::from(43u8);
        let with = |s: u8, b: u8| certificate(n.clone(), vec![Step::N1 { s: UBig::from(s), b: UBig::from(b) }]);
        verify(&n, &with(6, 2)).unwrap();
        verify(&n, &with(6, 3)).unwrap();
        fails_with(&with(7, 2), 0, "S is not below q");
        fails_with(&with(8, 2), 0, "n - 1 is not a multiple of S");
        fails_with(&with(0, 2), 0, "S is zero");
        // 7^3 = -1 (mod 43), so the order of 7 does not involve q
        fails_with(&with(6, 7), 0, "gcd(B^S - 1, n) is not 1");
        fails_with(&with(6, 0), 0, "B^(n-1) is not 1 modulo n");
        // a base that is not coprime to a composite number: 45 - 1 = 4 . 11
        let composite = certificate(UBig::from(45u8), vec![Step::N1 { s: UBig::from(4u8), b: UBig::from(3u8) }]);
        fails_with(&composite, 0, "B^(n-1) is not 1 modulo n");
    }

    #[test]
    fn conditions_of_an_n_plus_1_step() {
        let with = |n: u32, s: u32, q: u32| certificate(UBig::from(n), vec![Step::NPlus1 { s: UBig::from(s), q: UBig::from(q) }]);
        // 61 + 1 = 2 . 31 with P = 1, Q = 2; 43 + 1 = 4 . 11 with P = 2, Q = 5
        verify(&with(61, 2, 2).n, &with(61, 2, 2)).unwrap();
        verify(&with(43, 4, 5).n, &with(43, 4, 5)).unwrap();
        fails_with(&with(61, 5, 2), 0, "n + 1 is not a multiple of S");
        fails_with(&with(61, 62, 2), 0, "q is not above 1");
        // the Lucas sequence satisfies V_51 = 0 (mod 101) but also V_3 = 0
        fails_with(&with(101, 6, 34), 0, "gcd(V_(S/2), n) is not 1");
        fails_with(&with(61, 1, 2), 0, "S is odd");
        fails_with(&with(15, 2, 3), 0, "P.Q is not coprime to n");
        fails_with(&with(13, 2, 6), 0, "(P^2 - 4Q / n) is not -1");
        fails_with(&with(61, 2, 3), 0, "V_((n+1)/2) is not 0 modulo n");
        // 3239 = 41 . 79 passes the test as the ecpp-verifier checks it (the
        // next number 5 is not checked to be large enough)
        fails_with(&with(3239, 648, 11), 0, "q is too small for an N+1 step");
    }

    #[test]
    fn chain_and_endpoint() {
        let cert = Certificate::from_primo(SMALL_256).unwrap();
        assert_eq!(verify(&UBig::from(97u8), &cert), Err(VerifyError::Chain { step: 0 }));
        assert_eq!(verify_with_threads(&UBig::from(97u8), &cert, 4), Err(VerifyError::Chain { step: 0 }));
        // a chain that stops too early ends in a number above 2^64
        for keep in 0..cert.steps.len() {
            let mut short = cert.clone();
            short.steps.truncate(keep);
            assert_eq!(verify(&cert.n, &short), Err(VerifyError::Endpoint), "{keep} steps kept");
            assert_eq!(verify_with_threads(&cert.n, &short, 4), Err(VerifyError::Endpoint), "{keep} steps kept, in parallel");
        }
        // the last step alone proves its number
        let mut last = cert.clone();
        last.n = cert.chain().unwrap()[cert.steps.len() - 1].clone();
        last.steps = cert.steps[cert.steps.len() - 1..].to_vec();
        verify(&last.n, &last).unwrap();
        verify(&UBig::from(97u8), &Certificate::empty(&UBig::from(97u8))).unwrap();
        assert_eq!(verify(&UBig::from(100u8), &Certificate::empty(&UBig::from(100u8))), Err(VerifyError::Endpoint));
        assert_eq!(verify(&UBig::ONE, &Certificate::empty(&UBig::ONE)), Err(VerifyError::Endpoint));
    }

    #[test]
    fn a_small_elliptic_curve_step() {
        // a curve over F_1009 with n + 1 - w = s q, q >= 49, and a point
        // (t l, l^2) of each of the three kinds: l a square, l a non-square,
        // l = 0
        let n = UBig::from(1009u32);
        let mut found = None;
        'curves: for a in -5i64..=5 {
            for b in 1i64..=60 {
                let value = |x: i64| (x * x * x + a * x + b).rem_euclid(1009) as u32;
                let mut sum = 0i64;
                for x in 0..1009i64 {
                    sum += i64::from(UBig::from(value(x)).checked_jacobi(&n).unwrap());
                }
                let w = -sum;
                let order = 1010 - w;
                // order = s q with q its largest proper divisor
                let q = (2..=order / 2).find(|d| order % d == 0).map(|d| order / d).unwrap_or(order);
                if q < 49 || !dashu_ntheory::is_probable_prime(&UBig::from(q as u32)) {
                    continue;
                }
                let curve = Curve::Ab { a: IBig::from(a), b: IBig::from(b) };
                let step = |t: u64| {
                    certificate(n.clone(), vec![Step::Ec { s: UBig::from((order / q) as u64), w: IBig::from(w), curve: curve.clone(), t: UBig::from(t) }])
                };
                let symbol = |t: u64| UBig::from(value(t as i64)).checked_jacobi(&n);
                let Some(zero) = (0u64..1009).find(|&t| value(t as i64) == 0) else { continue };
                let Some(nonsquare) = (0u64..1009).find(|&t| symbol(t) == Some(-1)) else { continue };
                fails_with(&step(zero), 0, "T^3 + aT + b is zero modulo n");
                // the point lies on the quadratic twist, whose order is not divisible by q
                match verify(&n, &step(nonsquare)) {
                    Err(VerifyError::Step { step: 0, reason }) => {
                        assert!(reason.starts_with("q.(S.P)") || reason.starts_with("S.P"), "{reason}");
                    }
                    other => panic!("a point on the twist was accepted: {other:?}"),
                }
                let mut square = None;
                for t in (0u64..1009).filter(|&t| symbol(t) == Some(1)) {
                    match verify(&n, &step(t)) {
                        Ok(()) => {
                            square = Some(t);
                            break;
                        }
                        // a point whose order divides s
                        Err(VerifyError::Step { step: 0, reason }) => assert_eq!(reason, "S.P is the point at infinity"),
                        other => panic!("{other:?}"),
                    }
                }
                found = Some((square.expect("most points have the order s q"), nonsquare, zero));
                break 'curves;
            }
        }
        found.expect("a curve with points of the three kinds");
    }
}

/// The elliptic-curve steps of a long certificate, as one batch of the
/// engine's order checks: the certificate's arithmetic runs here first (the
/// engine's checks do not redo it), the steps that pass ride the engine,
/// and the steps without an engine verdict are checked by hand.  The
/// timings are the wall time each step's check took -- the steps of a batch
/// share theirs --, and `None` when the engine could not take the batch, so
/// that the caller checks by hand.
fn batched_steps(
    n: &UBig,
    cert: &Certificate,
    timings: &mut Vec<StepTiming>,
    on_step: &(dyn Fn(&StepTiming, usize, usize) + Sync),
    engine: &dyn Engine,
) -> Option<Result<(), VerifyError>> {
    let Some(numbers) = cert.chain() else { return None };
    let mut started: Vec<Instant> = vec![Instant::now(); cert.steps.len()];
    let mut host_ms: Vec<Option<u64>> = vec![None; cert.steps.len()];

    // the host arithmetic, and the jobs for the engine
    let mut results: Vec<Option<Result<UBig, VerifyError>>> = vec![None; cert.steps.len()];
    let (mut orders, mut qs, mut twists): (Vec<UBig>, Vec<UBig>, Vec<Twist>) = (Vec::new(), Vec::new(), Vec::new());
    let mut job_of: Vec<usize> = Vec::new();
    for (index, (step, number)) in cert.steps.iter().zip(&numbers).enumerate() {
        started[index] = Instant::now();
        match step {
            Step::Ec { s, w, curve, t } => match elliptic_precheck(index, number, s, w, curve, t) {
                Err(failure) => {
                    host_ms[index] = Some(started[index].elapsed().as_millis() as u64);
                    results[index] = Some(Err(failure));
                }
                Ok((order, q, twist)) => {
                    orders.push(order);
                    qs.push(q.clone());
                    twists.push(twist);
                    job_of.push(index);
                }
            },
            other => {
                let (next, ms) = {
                    let start = Instant::now();
                    (check_step(index, number, other), start.elapsed().as_millis() as u64)
                };
                host_ms[index] = Some(ms);
                results[index] = Some(next);
            }
        }
    }
    let mut jobs: Vec<PointJob<'_>> = Vec::new();
    for (slot, twist) in twists.into_iter().enumerate() {
        let index = job_of[slot];
        jobs.push(PointJob { modulus: &numbers[index], twists: vec![twist], m: &orders[slot], q: &qs[slot] });
    }

    // the engine's order checks, all the jobs in one call
    let batch_started = Instant::now();
    let mut rngs: Vec<crate::rng::Rng> = (0..jobs.len()).map(|i| crate::rng::Rng::from_seed(0x5EED_5EED + i as u64)).collect();
    let Ok(outcomes) = engine.check_orders(&jobs, &mut rngs) else { return None };
    for (slot, outcome) in outcomes.into_iter().enumerate() {
        let index = job_of[slot];
        results[index] = Some(match outcome {
            PointOutcome::Found(_) => Ok(qs[slot].clone()),
            PointOutcome::Composite(_) => Err(failure(index, "a denominator is not invertible modulo n")),
            // no verdict of its own: the check by hand says which
            // condition of the step fails
            PointOutcome::WrongOrder => match &cert.steps[index] {
                Step::Ec { s, w, curve, t } => elliptic_curve(index, &numbers[index], s, w, curve, t),
                other => check_step(index, &numbers[index], other),
            },
        });
    }
    let batch_ms = batch_started.elapsed().as_millis() as u64;

    // the timings and the progress, in the order of the steps: the steps of
    // a batch share the batch's wall time, the rest have their own
    let gpu_of: std::collections::HashSet<usize> = job_of.iter().copied().collect();
    for (index, (step, number)) in cert.steps.iter().zip(&numbers).enumerate() {
        let ms = match gpu_of.contains(&index) {
            true => batch_ms,
            false => host_ms[index].expect("a step resolved by hand has its time"),
        };
        let timing = StepTiming { index, kind: kind_of(step), bits: number.bit_len(), ms };
        on_step(&timing, index + 1, cert.steps.len());
        timings.push(timing);
    }

    // the failure of the first step that fails, as the serial verification reports it
    if let Some(index) = results.iter().position(|r| r.as_ref().is_some_and(|r| r.is_err())) {
        let error = results[index].clone().expect("a result").unwrap_err();
        return Some(Err(error));
    }
    match endpoint(numbers.last().expect("nonempty")) {
        Ok(()) => Some(Ok(())),
        Err(error) => Some(Err(error)),
    }
}
