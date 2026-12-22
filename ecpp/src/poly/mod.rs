//! Polynomials with integer coefficients (ascending, constant term first),
//! as the class data stores them, and their use modulo n.

pub(crate) mod kron;
pub(crate) mod roots;

use dashu_base::{Sign, UnsignedAbs as _};
use dashu_int::monty::{Montgomery, MontgomeryRepr};
use dashu_int::{IBig, UBig};

use crate::nt::inverse_mod;

/// The coefficients of `p` without trailing zeros.
pub(crate) fn trim(mut p: Vec<IBig>) -> Vec<IBig> {
    while p.last().is_some_and(IBig::is_zero) {
        p.pop();
    }
    p
}

/// p'.
pub(crate) fn derivative(p: &[IBig]) -> Vec<IBig> {
    trim(p.iter().enumerate().skip(1).map(|(i, c)| c * (i as u32)).collect())
}

/// p(x) modulo the modulus of `ring`, by Horner's rule.
pub(crate) fn eval_mod<'a>(ring: &'a MontgomeryRepr, p: &[IBig], x: &Montgomery<'a>) -> Montgomery<'a> {
    let mut acc = ring.reduce(0u8);
    for c in p.iter().rev() {
        acc = &acc * x + &ring.reduce(c.clone());
    }
    acc
}

/// p divided by its leading coefficient, modulo the modulus of `ring`: a
/// monic polynomial.  `Err` gives a nontrivial factor of the modulus, found
/// when the leading coefficient has no inverse.
pub(crate) fn monic_mod<'a>(ring: &'a MontgomeryRepr, p: &[IBig]) -> Result<Vec<Montgomery<'a>>, UBig> {
    let modulus = ring.reduce(1u8).modulus().clone();
    let leading = p.last().expect("a nonzero polynomial");
    let leading = leading % modulus.as_ibig();
    let leading = if leading.sign() == Sign::Negative { leading + modulus.as_ibig() } else { leading };
    let leading = leading.unsigned_abs();
    let inverse = match inverse_mod(&leading, &modulus) {
        Some(inverse) => inverse,
        // a nontrivial factor of the modulus
        None => return Err(dashu_base::Gcd::gcd(&leading, &modulus)),
    };
    let inverse = ring.reduce(inverse);
    Ok(p.iter().map(|c| &ring.reduce(c.clone()) * &inverse).collect())
}
