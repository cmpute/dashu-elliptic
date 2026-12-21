//! The certificate: a chain of steps, in Primo's notation.
//!
//! A step proves that a number n is prime, provided the next number is: the
//! step says which.  The first number is `Certificate::n`; the last number
//! must be a prime below 2^64.  This crate writes elliptic curve steps only;
//! it also reads the N-1 and N+1 steps Primo writes, so that Primo's own
//! certificates can be verified here.

mod primo;

pub use primo::{PrimoInfo, PrimoTimes};

use dashu_base::{DivRem as _, RemEuclid as _, UnsignedAbs as _};
use dashu_int::{IBig, Sign, UBig};

use crate::error::ParseError;

/// The base curve of an elliptic curve step, as Primo writes it.
///
/// The curve the step really uses is the twist of this one by
/// l = t^3 + a t + b, i.e. (a l^2, b l^3), on which (t l, l^2) is a point;
/// so no square root is needed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Curve {
    /// Given by its coefficients; one of them is 0 when j is 0 or 1728.
    Ab { a: IBig, b: IBig },
    /// Given by its j-invariant, neither 0 nor 1728: the curve is
    /// a = 3j(1728 - j), b = 2j(1728 - j)^2.
    J(IBig),
}

impl Curve {
    /// The coefficients (a, b) of the base curve.
    pub fn coefficients(&self) -> (IBig, IBig) {
        match self {
            Curve::Ab { a, b } => (a.clone(), b.clone()),
            Curve::J(j) => {
                let factor = IBig::from(1728) - j;
                (IBig::from(3) * j * &factor, IBig::from(2) * j * &factor * &factor)
            }
        }
    }
}

/// One step of the chain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Step {
    /// An elliptic curve step: n + 1 - w = s q.  The curve is the twist of
    /// `curve` by l = t^3 + a t + b, namely (a l^2, b l^3); the point
    /// (t l, l^2) lies on it and must have the order s q.  The next number
    /// is q; `s` is the cofactor and `w` the trace.
    Ec {
        /// The cofactor s >= 1.
        s: UBig,
        /// The trace w = n + 1 - s q, with |w| <= 2 sqrt(n).
        w: IBig,
        /// The base curve.
        curve: Curve,
        /// The parameter t of the point (t l, l^2).
        t: UBig,
    },
    /// An N-1 step (read only): n - 1 = s q with s < q, and the base b
    /// satisfies b^(n-1) = 1 and gcd(b^s - 1, n) = 1 (Pocklington).
    N1 {
        /// The cofactor.
        s: UBig,
        /// The base.
        b: UBig,
    },
    /// An N+1 step (read only): n + 1 = s r with r the next number.  The
    /// Lucas sequence with the parameters P = Q mod 2 + 1 and Q has
    /// (P^2 - 4Q / n) = -1, V_((n+1)/2) = 0 and gcd(V_(s/2), n) = 1
    /// (Brillhart, Lehmer, Selfridge), which proves that every prime factor
    /// of n is at least r - 1.
    NPlus1 {
        /// The cofactor.
        s: UBig,
        /// The parameter Q of the Lucas sequence.
        q: UBig,
    },
}

impl Step {
    /// Whether this is an elliptic curve step.
    pub fn is_elliptic_curve(&self) -> bool {
        matches!(self, Step::Ec { .. })
    }

    /// The next number of the chain when this step is applied to `n`: q
    /// when the step is shaped for `n` (the divisions below are exact),
    /// `None` otherwise.  This is only a sanity check: [`crate::verify`]
    /// decides whether the step holds.
    pub fn next(&self, n: &UBig) -> Option<UBig> {
        let multiple = |value: IBig, s: &UBig| -> Option<UBig> {
            if value.sign() != Sign::Positive || s.is_zero() {
                return None;
            }
            let (quotient, remainder) = value.unsigned_abs().div_rem(s);
            remainder.is_zero().then_some(quotient)
        };
        match self {
            Step::Ec { s, w, .. } => multiple(n.as_ibig() + IBig::ONE - w, s),
            Step::N1 { s, .. } => multiple(n.as_ibig() - IBig::ONE, s),
            Step::NPlus1 { s, .. } => multiple(n.as_ibig() + IBig::ONE, s),
        }
    }
}

/// A primality certificate: the number, and the steps that prove it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Certificate {
    /// The number proved prime.
    pub n: UBig,
    /// The steps, from `n` downwards; empty when `n` is below 2^64.
    pub steps: Vec<Step>,
    /// The discriminant of each elliptic curve step, for information only
    /// (Primo's format does not carry it; empty for a certificate read from a file).
    pub discriminants: Vec<i64>,
}

impl Certificate {
    /// A certificate with no steps, for a number below 2^64.
    pub fn empty(n: &UBig) -> Self {
        Self {
            n: n.clone(),
            steps: Vec::new(),
            discriminants: Vec::new(),
        }
    }

    /// The certificate in Primo's text format (`Format=4`).
    pub fn to_primo(&self) -> String {
        let mut out = String::new();
        self.write_primo(&mut out, &PrimoInfo::default());
        out
    }

    /// [`Self::to_primo`] with the description of the maker.
    pub fn write_primo(&self, out: &mut String, info: &PrimoInfo) {
        primo::write(self, out, info);
    }

    /// The certificate in a Primo `Format=4` file.  Other formats are refused.
    pub fn from_primo(text: &str) -> Result<Certificate, ParseError> {
        primo::read(text)
    }

    /// The certificate in the vector form of a `primecert` of PARI/GP, which
    /// `primecertisvalid` of PARI/GP and the `ecpp-check` of CM verify.  One
    /// line, a `[N, t, s, a, [x, y]]` a step: the number, its trace, the
    /// cofactor, the curve (b is of the point), and the point, which has the
    /// order s·q.  `None` for an N-1 or an N+1 step, which the form has no
    /// place for.
    pub fn to_pari(&self) -> Option<String> {
        let mut entries = Vec::with_capacity(self.steps.len());
        let mut number = self.n.clone();
        for step in &self.steps {
            let Step::Ec { s, w, curve, t } = step else {
                return None;
            };
            let q = step.next(&number)?;
            // the curve of the step is the twist of this one by l = t³ + a·t + b,
            // on which (t·l, l²) is a point of the order s·q
            let (a, b) = curve.coefficients();
            let modulus = number.as_ibig();
            let (a, b) = (a.rem_euclid(modulus.clone()), b.rem_euclid(modulus));
            let t = t % &number;
            let l = (&t * &t * &t + &a * &t + &b) % &number;
            let a = &a * &l * &l % &number;
            let (px, py) = (&t * &l % &number, &l * &l % &number);
            entries.push(format!("[{number}, {w}, {s}, {a}, [{px}, {py}]]"));
            number = q;
        }
        Some(if entries.is_empty() {
            // a prime below 2^64 is a certificate of its own
            format!("{}\n", self.n)
        } else {
            format!("[{}]\n", entries.join(", "))
        })
    }

    /// The numbers of the chain: `n`, then what each step leads to; `None`
    /// when a step is not shaped for its number.
    pub fn chain(&self) -> Option<Vec<UBig>> {
        let mut numbers = vec![self.n.clone()];
        for step in &self.steps {
            numbers.push(step.next(numbers.last().expect("nonempty"))?);
        }
        Some(numbers)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn next_number() {
        // from a Primo file: 256-bit, step 1
        let n: UBig = UBig::from_str_radix("DCDC6B71DC025F85E16C61A216B0CF4DC56C98C8A64C47C37946811C772C79A1", 16).unwrap();
        let s: UBig = UBig::from_str_radix("23730916", 16).unwrap();
        let w: IBig = IBig::from_str_radix("1DB556E4FD86179D244D1689C1C01BF60", 16).unwrap();
        let j: IBig = IBig::from_str_radix("25CC0DD00740CCC8EBF0A646AE8635D165FAF62F6FC19BFE645445352EB7CACC", 16).unwrap();
        let step = Step::Ec { s: s.clone(), curve: Curve::J(j), t: UBig::ZERO, w: w.clone() };
        let q = step.next(&n).unwrap();
        // the second step's W and S must fit q
        assert_eq!(&q * &s, (n.clone() + IBig::ONE - &w).unsigned_abs());
        assert!(step.next(&(n.clone() + UBig::ONE)).is_none());
        // an N-1 step and an N+1 step
        assert_eq!(Step::N1 { s: UBig::from(6u8), b: UBig::from(2u8) }.next(&UBig::from(43u8)), Some(UBig::from(7u8)));
        assert_eq!(Step::N1 { s: UBig::from(5u8), b: UBig::from(2u8) }.next(&UBig::from(43u8)), None);
        // 42 = 7 . 6: shaped, though such a step proves nothing
        assert_eq!(Step::N1 { s: UBig::from(7u8), b: UBig::from(2u8) }.next(&UBig::from(43u8)), Some(UBig::from(6u8)));
        assert_eq!(Step::NPlus1 { s: UBig::from(6u8), q: UBig::from(2u8) }.next(&UBig::from(11u8)), Some(UBig::from(2u8)));
    }

    #[test]
    fn coefficients() {
        let (a, b) = Curve::J(IBig::from(-1728)).coefficients();
        assert_eq!((a, b), (IBig::from(3) * IBig::from(-1728) * IBig::from(3456), IBig::from(2) * IBig::from(-1728) * IBig::from(3456) * IBig::from(3456)));
        assert_eq!(Curve::Ab { a: IBig::from(-35), b: IBig::from(98) }.coefficients(), (IBig::from(-35), IBig::from(98)));
        // j = 0 and j = 1728
        assert_eq!(Curve::J(IBig::ZERO).coefficients(), (IBig::ZERO, IBig::ZERO));
        let (a, b) = Curve::J(IBig::from(1728)).coefficients();
        assert_eq!((a, b), (IBig::ZERO, IBig::ZERO));
    }

    #[test]
    fn chain_of_the_empty_certificate() {
        let cert = Certificate::empty(&UBig::from(97u8));
        assert_eq!(cert.chain(), Some(vec![UBig::from(97u8)]));
        assert!(cert.steps.is_empty());
    }

    #[test]
    fn the_pari_form_of_the_cm_example() {
        // the certificate of the example in CM's documentation, as the vector
        // a `primecertisvalid` of PARI/GP takes (verified with gp 2.15)
        let cert = Certificate::from_primo(include_str!("../../tests/data/cm-example-format4.out")).unwrap();
        assert_eq!(
            cert.to_pari().unwrap(),
            "[[10000000000000000000000000000033, -5882759018432034, 12103604, 16900, [26, 676]], \
             [826200196239071096737717, 667597927066, 916, 0, [9, 81]], \
             [901965279736248361147, 54401389280, 118118316, 0, [84, 784]]]\n"
        );
        assert_eq!(Certificate::empty(&UBig::from(97u8)).to_pari().unwrap(), "97\n");
    }

    #[test]
    fn the_pari_form_refuses_the_n_minus_one_steps() {
        // the 256-bit certificate of Primo 4.2.1 ends in an N-1 step
        let cert = Certificate::from_primo(include_str!("../../tests/data/primo-4.2.1-256bit-format4.out")).unwrap();
        assert!(cert.to_pari().is_none());
    }
}
