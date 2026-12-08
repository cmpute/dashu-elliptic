//! Points in Jacobian coordinates on y^2 = x^3 + a x + b modulo n, and the
//! scalar multiplication of the verifier and of the CPU engine.
//!
//! Translated from FLINT's `point_gr.c` and `point.c`.  A point is
//! (X : Y : Z), with Z = 0 for the point at infinity; the coordinates are in
//! Montgomery form.
//!
//! The arithmetic is done in a ring in which every nonzero element is
//! expected to be a unit (n prime).  Every quantity whose invertibility is
//! assumed is multiplied into `acc`, and the functions stop as soon as `acc`
//! is zero.  At the end, `gcd(acc, n) = 1` certifies that each of them was
//! invertible modulo every prime factor of n: a prime dividing one of them
//! would divide `acc`.

use dashu_base::{BitTest as _, Gcd};
use dashu_int::monty::{Montgomery, MontgomeryRepr};
use dashu_int::UBig;

/// Width of the signed sliding window of the scalar multiplication.
const WINDOW: usize = 4;
/// Below this many bits, the scalar multiplication is plain double-and-add.
const WINDOW_BITS: usize = 32;

/// A point (X : Y : Z); Z = 0 is the point at infinity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Point<'a> {
    pub x: Montgomery<'a>,
    pub y: Montgomery<'a>,
    pub z: Montgomery<'a>,
}

/// The outcome of [`Curve::has_order`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Order {
    /// [m]P = O and [k]P ≠ O, with every denominator invertible modulo n.
    Right,
    /// [k]P = O: the order of P divides k.
    Cofactor,
    /// [m]P ≠ O.
    Multiple,
    /// A denominator is not invertible modulo n, which a prime n excludes:
    /// n is composite, with a proper factor if one turned up.
    NotInvertible(Option<UBig>),
}

/// Why points could not be put in affine coordinates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NormaliseError {
    /// A point is the point at infinity.
    Zero,
    /// A Z-coordinate is not invertible modulo n, so n is composite; with a
    /// proper factor if one turned up.
    NotInvertible(Option<UBig>),
}

/// The curve y^2 = x^3 + a x + b modulo n, with the ring its points live in.
pub struct Curve<'a> {
    /// The ring of the coordinates.
    pub ring: &'a MontgomeryRepr,
    /// The coefficient a, in Montgomery form.
    pub a: Montgomery<'a>,
    /// The modulus.
    pub modulus: UBig,
    zero: Montgomery<'a>,
    one: Montgomery<'a>,
}

impl<'a> Curve<'a> {
    /// The curve with the coefficient `a` (in the Montgomery form of `ring`).
    pub fn new(ring: &'a MontgomeryRepr, a: Montgomery<'a>) -> Self {
        Self {
            ring,
            a,
            modulus: ring.reduce(1u8).modulus(),
            zero: ring.reduce(0u8),
            one: ring.reduce(1u8),
        }
    }

    /// The point at infinity.
    pub fn infinity(&self) -> Point<'a> {
        Point {
            x: self.one.clone(),
            y: self.one.clone(),
            z: self.zero.clone(),
        }
    }

    /// An affine point.
    pub fn affine(&self, x: Montgomery<'a>, y: Montgomery<'a>) -> Point<'a> {
        Point {
            x,
            y,
            z: self.one.clone(),
        }
    }

    /// Whether the point is the point at infinity.
    pub fn is_infinity(point: &Point<'a>) -> bool {
        point.z.is_zero()
    }

    // 2 P, and false when acc became zero.
    fn double(&self, p: &Point<'a>, acc: &mut Montgomery<'a>) -> (Point<'a>, bool) {
        if p.z.is_zero() || p.y.is_zero() {
            return (self.infinity(), true);
        }
        *acc = &*acc * &p.y;

        // M = 3 X^2 + a Z^4
        let x2 = p.x.sqr();
        let z2 = p.z.sqr();
        let m = &x2 + &x2;
        let m = m + &x2;
        let m = m + z2.sqr() * &self.a;

        // S = 4 X Y^2
        let y2 = p.y.sqr();
        let s = &p.x * &y2;
        let s = s.dbl().dbl();

        // T = 8 Y^4
        let y4 = y2.sqr();
        let t = y4.dbl().dbl().dbl();

        // Z3 = 2 Y Z
        let z3 = &p.y * &p.z;
        let z3 = z3.dbl();

        // X3 = M^2 - 2 S
        let x3 = m.sqr();
        let x3 = x3 - &s;
        let x3 = x3 - &s;

        // Y3 = M (S - X3) - T
        let y3 = &s - &x3;
        let y3 = y3 * &m;
        let y3 = y3 - t;

        (Point { x: x3, y: y3, z: z3 }, true)
    }

    // P + Q with Q affine (Z = 1), and false when acc became zero.
    fn add_affine(&self, p: &Point<'a>, q: &Point<'a>, acc: &mut Montgomery<'a>) -> (Point<'a>, bool) {
        if p.z.is_zero() {
            return (q.clone(), true);
        }

        // U2 = X2 Z1^2, S2 = Y2 Z1^3
        let z2 = p.z.sqr();
        let u2 = &q.x * &z2;
        let s2 = &q.y * &z2 * &p.z;
        // H = U2 - X1, rho = S2 - Y1
        let h = u2 - &p.x;
        let rho = s2 - &p.y;

        if h.is_zero() {
            if rho.is_zero() {
                return self.double(p, acc);
            }
            // P = -Q
            return (self.infinity(), true);
        }
        *acc = &*acc * &h;

        // Z3 = Z1 H
        let z3 = &p.z * &h;
        // V = X1 H^2
        let h2 = h.sqr();
        let h3 = &h2 * &h;
        let v = &h2 * &p.x;

        // X3 = rho^2 - H^3 - 2 V
        let x3 = rho.sqr();
        let x3 = x3 - &h3;
        let x3 = x3 - &v;
        let x3 = x3 - &v;

        // Y3 = rho (V - X3) - Y1 H^3
        let y3 = &v - &x3;
        let y3 = y3 * &rho;
        let y3 = y3 - &p.y * &h3;

        (Point { x: x3, y: y3, z: z3 }, true)
    }

    // k P by double-and-add, for an affine P: false when acc became zero
    // (the point at infinity then).
    fn mul_binary(&self, p: &Point<'a>, k: &UBig, acc: &mut Montgomery<'a>) -> (Point<'a>, bool) {
        let mut t = p.clone();
        for i in (0..k.bit_len().saturating_sub(1)).rev() {
            let (doubled, mut ok) = self.double(&t, acc);
            t = doubled;
            if ok && k.bit(i) {
                let (sum, added) = self.add_affine(&t, p, acc);
                t = sum;
                ok = added;
            }
            if !ok || acc.is_zero() {
                return (self.infinity(), false);
            }
        }
        (t, true)
    }

    /// Normalises the points to affine coordinates with one inversion,
    /// multiplying `acc` by the product of their Z-coordinates.
    ///
    /// The points are left alone when an error is returned.
    pub fn to_affine(&self, points: &mut [Point<'a>], acc: &mut Montgomery<'a>) -> Result<(), NormaliseError> {
        if points.iter().any(|point| point.z.is_zero()) {
            return Err(NormaliseError::Zero);
        }
        // the running products of the Z-coordinates
        let mut products: Vec<Montgomery<'a>> = Vec::with_capacity(points.len());
        products.push(points[0].z.clone());
        for point in &points[1..] {
            products.push(&products[products.len() - 1] * &point.z);
        }
        *acc = &*acc * &products[products.len() - 1];
        if acc.is_zero() {
            return Err(NormaliseError::NotInvertible(None));
        }
        let product = products.pop().expect("nonempty").residue();
        let g = Gcd::gcd(&product, &self.modulus);
        if !g.is_one() {
            return Err(NormaliseError::NotInvertible(Some(g)));
        }
        let inverse = crate::nt::inverse_mod(&product, &self.modulus).expect("invertible");
        let mut inverse = self.ring.reduce(inverse);
        for (i, point) in points.iter_mut().enumerate().rev() {
            let z_inverse = if i > 0 {
                let z_inverse = &inverse * &products[i - 1];
                inverse = &inverse * &point.z;
                z_inverse
            } else {
                inverse.clone()
            };
            let z_inverse2 = z_inverse.sqr();
            point.x = &point.x * &z_inverse2;
            point.y = &point.y * &z_inverse2 * &z_inverse;
            point.z = self.one.clone();
        }
        Ok(())
    }

    /// Whether the affine point P has the order m = k q, for k >= 1 and the
    /// prime q: [m]P = O and [k]P ≠ O, with [m]P computed as [q]([k]P) after
    /// [k]P has been normalised, so that the cost is one multiplication by q
    /// and one by k.  Every quantity whose invertibility is assumed is
    /// multiplied into `acc`; the denominators are certified at the end.
    pub fn has_order(&self, p: &Point<'a>, k: &UBig, q: &UBig, acc: &mut Montgomery<'a>) -> Order {
        let (multiple, ok) = self.mul(p, k, acc);
        let multiple = if ok { multiple } else { return self.composite(acc, None) };
        if Self::is_infinity(&multiple) {
            return self.composite(acc, Some(Order::Cofactor));
        }
        let mut normalised = [multiple];
        match self.to_affine(&mut normalised, acc) {
            Ok(()) => {}
            Err(NormaliseError::Zero) => return self.composite(acc, Some(Order::Cofactor)),
            Err(NormaliseError::NotInvertible(factor)) => return Order::NotInvertible(factor),
        }
        let (whole, ok) = self.mul(&normalised[0], q, acc);
        if !ok {
            return self.composite(acc, None);
        }
        if !Self::is_infinity(&whole) {
            return self.composite(acc, Some(Order::Multiple));
        }
        self.composite(acc, Some(Order::Right))
    }

    /// `outcome` when the denominators are invertible modulo n, `NotInvertible`
    /// otherwise: with the proper factor of the modulus that the gcd of their
    /// product with n gives, if it is one.
    fn composite(&self, acc: &Montgomery<'a>, outcome: Option<Order>) -> Order {
        let g = Gcd::gcd(&acc.residue(), &self.modulus);
        if g.is_one() {
            outcome.expect("a point of the wrong order")
        } else {
            Order::NotInvertible(if g == self.modulus { None } else { Some(g) })
        }
    }

    /// k P for an affine point P and any k >= 0, multiplying `acc` by every
    /// quantity whose invertibility was assumed.  Returns false, with the
    /// point at infinity, when `acc` became zero; the caller then finds
    /// `gcd(acc, n)` not to be 1.  The point at infinity with true means
    /// k P = O.
    ///
    /// A signed sliding window of width 4 carries the odd multiples of P in
    /// affine coordinates; when a small multiple of P is at infinity or not
    /// normalisable, the plain double-and-add is used instead.
    pub fn mul(&self, p: &Point<'a>, k: &UBig, acc: &mut Montgomery<'a>) -> (Point<'a>, bool) {
        let bits = k.bit_len();
        if bits == 0 || p.z.is_zero() {
            return (self.infinity(), true);
        }
        if bits < WINDOW_BITS {
            return self.mul_binary(p, k, acc);
        }

        // odd multiples: p2 = 2P affine, table[i] = (2i + 1) P
        let count = 1 << (WINDOW - 2);
        let mut table: Vec<Point<'a>> = Vec::with_capacity(count);
        let (p2, mut ok) = self.double(p, acc);
        let mut p2 = p2;
        if ok {
            ok = self.to_affine(std::slice::from_mut(&mut p2), acc).is_ok();
        }
        if ok {
            table.push(p.clone());
            for i in 1..count {
                let (next, added) = self.add_affine(&table[i - 1], &p2, acc);
                table.push(next);
                ok = added;
                if !ok {
                    break;
                }
            }
        }
        if ok {
            ok = self.to_affine(&mut table[1..], acc).is_ok();
        }
        if !ok || acc.is_zero() {
            // some small multiple of P is at infinity, or not normalisable: the plain method
            return if acc.is_zero() { (self.infinity(), false) } else { self.mul_binary(p, k, acc) };
        }
        let negatives: Vec<Point<'a>> = table
            .iter()
            .map(|point| Point {
                x: point.x.clone(),
                y: -&point.y,
                z: self.one.clone(),
            })
            .collect();

        // the digits, most significant first
        let digits = window_digits(k);
        let mut q = self.infinity();
        for &digit in digits.iter().rev() {
            let (doubled, doubled_ok) = self.double(&q, acc);
            q = doubled;
            ok = doubled_ok;
            if ok && digit > 0 {
                let (sum, added) = self.add_affine(&q, &table[(digit - 1) as usize / 2], acc);
                q = sum;
                ok = added;
            } else if ok && digit < 0 {
                let (sum, added) = self.add_affine(&q, &negatives[(-digit - 1) as usize / 2], acc);
                q = sum;
                ok = added;
            }
            if !ok || acc.is_zero() {
                return (self.infinity(), false);
            }
        }
        (q, true)
    }
}

/// The digits of the signed sliding window of width [`WINDOW`] for k > 0:
/// odd digits of absolute value below 2^(WINDOW-1), with at most one nonzero
/// digit in any WINDOW consecutive ones; least significant first.
fn window_digits(k: &UBig) -> Vec<i8> {
    let mut k = k.clone();
    let mut digits = Vec::with_capacity(k.bit_len() + 1);
    let mask = UBig::from((1u16 << WINDOW) - 1);
    while !k.is_zero() {
        if k.bit(0) {
            // k mod 2^WINDOW, as a signed digit
            let low = (&k & &mask).to_be_bytes()[0] as i8;
            let digit = if low >= 1 << (WINDOW - 1) { low - (1 << WINDOW) } else { low };
            digits.push(digit);
            if digit > 0 {
                k -= UBig::from(digit as u8);
            } else {
                k += UBig::from(-(digit as i32) as u32);
            }
        } else {
            digits.push(0);
        }
        k >>= 1usize;
    }
    digits
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::Rng;

    /// A random prime with `bits` bits, top bit set.
    pub(crate) fn prime(rng: &mut Rng, bits: usize) -> UBig {
        loop {
            let top = UBig::ONE << (bits - 1);
            let candidate = (rng.next_below(&top) << 1usize) | &top | UBig::from(1u8);
            if dashu_ntheory::is_probable_prime(&candidate) {
                return candidate;
            }
        }
    }

    /// A random curve through a random affine point modulo the odd `n`: (a, b, x, y).
    pub(crate) fn random_curve_point(rng: &mut Rng, n: &UBig) -> (UBig, UBig, UBig, UBig) {
        let a = rng.next_below(n);
        let x = rng.next_below(n);
        let y = rng.next_below(n);
        // b = y^2 - x^3 - a x
        let x3 = &x * &x % n * &x % n;
        let b = (&y * &y % n + n + n - &x3 - &a * &x % n) % n;
        (a, b, x, y)
    }

    /// Affine coordinates of a Jacobian point over a ring of prime modulus.
    pub(crate) fn affine(curve: &Curve<'_>, point: &Point<'_>) -> Option<(UBig, UBig)> {
        if point.z.is_zero() {
            return None;
        }
        let n = &curve.modulus;
        let z_inverse = crate::nt::inverse_mod(&point.z.residue(), n)?;
        let z2 = &z_inverse * &z_inverse % n;
        let z3 = &z2 * &z_inverse % n;
        Some((&point.x.residue() * &z2 % n, &point.y.residue() * &z3 % n))
    }

    /// The reference: affine addition on y^2 = x^3 + a x + b modulo the odd
    /// prime `n`, with an inversion at every step; `None` is the point at infinity.
    pub(crate) fn affine_add(n: &UBig, a: &UBig, p: Option<(UBig, UBig)>, q: Option<(UBig, UBig)>) -> Option<(UBig, UBig)> {
        if p.is_none() {
            return q;
        }
        if q.is_none() {
            return p;
        }
        let (p, q) = (p?, q?);
        let mul = |x: UBig, y: UBig| &x * &y % n;
        let add = |x: UBig, y: UBig| (x + y) % n;
        let sub = |x: UBig, y: UBig| (x + n - y) % n;
        let (x1, y1, x2, y2) = (p.0, p.1, q.0, q.1);
        let lambda = if x1 == x2 {
            if y1 != y2 || y1.is_zero() {
                // q = -p, or y = 0
                return None;
            }
            // (3 x^2 + a) / (2 y)
            let x1_squared = mul(x1.clone(), x1.clone());
            let slope = add(x1_squared.clone(), add(x1_squared.clone(), add(x1_squared, a.clone())));
            mul(slope, crate::nt::inverse_mod(&mul(y1.clone(), UBig::from(2u8)), n)?)
        } else {
            mul(sub(y2.clone(), y1.clone()), crate::nt::inverse_mod(&sub(x2.clone(), x1.clone()), n)?)
        };
        let x3 = sub(sub(mul(lambda.clone(), lambda.clone()), x1.clone()), x2.clone());
        let y3 = sub(mul(sub(x1, x3.clone()), lambda), y1);
        Some((x3, y3))
    }

    /// The reference scalar multiplication: affine double-and-add.
    pub(crate) fn affine_mul(n: &UBig, a: &UBig, p: (UBig, UBig), k: &UBig) -> Option<(UBig, UBig)> {
        let mut result: Option<(UBig, UBig)> = None;
        for i in (0..k.bit_len()).rev() {
            result = affine_add(n, a, result.clone(), result);
            if k.bit(i) {
                result = affine_add(n, a, result, Some(p.clone()));
            }
        }
        result
    }

    /// k P and (k + 1) P against the reference.
    fn check(n: &UBig, a: &UBig, x: &UBig, y: &UBig, k: &UBig) {
        let ring = MontgomeryRepr::new(n.clone());
        let curve = Curve::new(&ring, ring.reduce(a.clone()));
        let p = curve.affine(ring.reduce(x.clone()), ring.reduce(y.clone()));
        let mut acc = ring.reduce(1u8);
        let (r, ok) = curve.mul(&p, k, &mut acc);
        assert!(ok, "acc became zero for a prime modulus: k = {k}");
        assert!(Gcd::gcd(&acc.residue(), n).is_one(), "acc is a unit for prime n");
        let got = affine(&curve, &r);
        assert_eq!(got, affine_mul(n, a, (x.clone(), y.clone()), k), "k = {k}, n = {n}, a = {a}, x = {x}, y = {y}");
        // (k + 1) P = k P + P in affine coordinates
        let kp1 = k + UBig::ONE;
        let (r2, ok2) = curve.mul(&p, &kp1, &mut acc);
        assert!(ok2);
        assert_eq!(affine(&curve, &r2), affine_add(n, a, got, Some((x.clone(), y.clone()))));
    }

    fn scalars(rng: &mut Rng) -> Vec<UBig> {
        let two = UBig::from(2u8);
        let mut v: Vec<UBig> = [1u64, 2, 3, 7, 15, 16, 31, 2_u64.pow(31), 2_u64.pow(32) - 1, 2_u64.pow(32), 2_u64.pow(32) + 1, 2_u64.pow(63)]
            .iter()
            .map(|&k| UBig::from(k))
            .collect();
        v.extend([two.pow(64) + UBig::from(5u8), two.pow(65) - UBig::from(3u8)]);
        for bits in [8usize, 20, 31, 32, 33, 48, 64, 100, 257] {
            v.push(rng.next_below(&(UBig::ONE << bits)) | UBig::ONE);
            v.push(rng.next_below(&(UBig::ONE << bits)) + UBig::ONE);
        }
        v
    }

    #[test]
    fn digits_of_the_window() {
        let digits = |k: u64| window_digits(&UBig::from(k));
        assert_eq!(digits(1), vec![1]);
        assert_eq!(digits(2), vec![0, 1]);
        assert_eq!(digits(3), vec![3]);
        assert_eq!(digits(15), vec![-1, 0, 0, 0, 1]);
        assert_eq!(digits(16), vec![0, 0, 0, 0, 1]);
        assert_eq!(digits(127), vec![-1, 0, 0, 0, 0, 0, 0, 1]);
        assert_eq!(digits(117), vec![5, 0, 0, 0, 7]);
        // at most one digit more than k has bits
        for k in [UBig::from(2u8).pow(40) + UBig::from(12345u32), UBig::from(2u8).pow(40) + UBig::from(2_u64.pow(32) - 1), UBig::from(2u8).pow(64) - UBig::ONE] {
            let len = window_digits(&k).len();
            assert!(len == k.bit_len() || len == k.bit_len() + 1, "{len} for {} bits", k.bit_len());
        }
        let mut rng = Rng::from_seed(3);
        for _ in 0..200 {
            let k = rng.next_below(&(UBig::ONE << 300)) + UBig::ONE;
            let d = window_digits(&k);
            let mut value = UBig::ZERO;
            for &digit in d.iter().rev() {
                value = &value + &value;
                if digit > 0 {
                    value += UBig::from(digit as u8);
                } else if digit < 0 {
                    value -= UBig::from(-digit as u8);
                }
            }
            assert_eq!(value, k);
            assert!(d.iter().all(|&digit| digit == 0 || digit % 2 != 0), "{d:?}");
            // at most one nonzero digit in any 4 consecutive ones
            assert!(d.windows(WINDOW).all(|w| w.iter().filter(|&&x| x != 0).count() <= 1), "{d:?}");
            assert!(d.iter().all(|&digit| digit.unsigned_abs() < 1 << (WINDOW - 1)));
        }
    }

    #[test]
    fn scalar_multiplication_against_the_affine_reference() {
        let mut rng = Rng::from_seed(7);
        for &bits in &[20usize, 64, 129] {
            let n = prime(&mut rng, bits);
            for _ in 0..3 {
                let (a, _, x, y) = random_curve_point(&mut rng, &n);
                for k in scalars(&mut rng) {
                    check(&n, &a, &x, &y, &k);
                }
            }
        }
        // the coefficients of the curves with j = 0 and j = 1728
        let n = prime(&mut rng, 256);
        for a in [UBig::ZERO, UBig::ONE, &n - UBig::ONE, &n - UBig::from(3u8)] {
            let (_, _, x, y) = random_curve_point(&mut rng, &n);
            for k in scalars(&mut rng) {
                check(&n, &a, &x, &y, &k);
            }
        }
    }

    #[test]
    fn points_of_small_order() {
        // Every point of a few curves over a small prime field: their orders are
        // tiny, so the table of odd multiples runs into the point at infinity and
        // the plain method takes over; at infinity itself, the result must say so.
        let n = UBig::from(1009u32);
        let big = [UBig::from(2u8).pow(40) + UBig::from(7u32), UBig::from(2u8).pow(64) + UBig::from(12345u32), UBig::from(2u8).pow(33) - UBig::ONE];
        let mut tested = 0;
        for a in 0..4u32 {
            let a = UBig::from(a);
            for b in 0..3u32 {
                let b = UBig::from(b);
                for x in 0..1009u32 {
                    for y in 0..1009u32 {
                        let (x, y) = (UBig::from(x), UBig::from(y));
                        let on_curve = (&y * &y % &n) == (&x * &x % &n * &x % &n + &a * &x % &n + &b) % &n;
                        if !on_curve {
                            continue;
                        }
                        for k in &big {
                            check(&n, &a, &x, &y, k);
                        }
                        tested += 1;
                    }
                }
            }
        }
        assert!(tested > 2000, "{tested}");
    }

    #[test]
    fn acc_catches_a_factor_of_a_composite_modulus() {
        // n = p q, and a point of order m modulo p.  For k = m (2^40 + 1) the intermediate
        // points run into the point at infinity modulo p only: a Y-coordinate or a
        // Z-coordinate becomes divisible by p, and the product acc (or the normalisation)
        // says so.
        let mut rng = Rng::from_seed(13);
        let p = UBig::from(1019u32);
        let q = prime(&mut rng, 128);
        let n = &p * &q;
        let two = UBig::from(2u8);
        for _ in 0..30 {
            let (a, _, x, y) = random_curve_point(&mut rng, &n);
            let (a_p, x_p, y_p) = (a.clone() % &p, x.clone() % &p, y.clone() % &p);
            let base = Some((x_p.clone(), y_p.clone()));
            // the order of the point modulo p, by adding it up
            let mut order = UBig::ONE;
            let mut current = base.clone();
            while let Some(point) = current {
                order += UBig::ONE;
                current = affine_add(&p, &a_p, Some(point), base.clone());
            }
            assert!(order.bit_len() <= 11);
            let k = &order * (two.pow(40) + UBig::ONE);
            let ring = MontgomeryRepr::new(n.clone());
            let curve = Curve::new(&ring, ring.reduce(a));
            let point = curve.affine(ring.reduce(x), ring.reduce(y));
            let mut acc = ring.reduce(1u8);
            let (mut r, ok) = curve.mul(&point, &k, &mut acc);
            let detected = !ok
                || !Gcd::gcd(&acc.residue(), &n).is_one()
                || curve.to_affine(std::slice::from_mut(&mut r), &mut acc).is_err();
            // k P is at infinity modulo p; a point at infinity modulo p only cannot be normalised
            assert!(detected, "the composite modulus went unnoticed (order {order} modulo p)");
        }
    }

    #[test]
    fn normalisation() {
        let mut rng = Rng::from_seed(17);
        let n = prime(&mut rng, 128);
        let ring = MontgomeryRepr::new(n.clone());
        let (a, _, x, y) = random_curve_point(&mut rng, &n);
        let curve = Curve::new(&ring, ring.reduce(a.clone()));
        let mut points: Vec<Point<'_>> = Vec::new();
        let mut acc = ring.reduce(1u8);
        for k in 1..6u32 {
            let (r, ok) = curve.mul(&curve.affine(ring.reduce(x.clone()), ring.reduce(y.clone())), &UBig::from(k), &mut acc);
            assert!(ok);
            points.push(r);
        }
        curve.to_affine(&mut points, &mut acc).unwrap();
        assert!(points.iter().all(|point| point.z == ring.reduce(1u8)));
        for (k, point) in points.iter().enumerate() {
            assert_eq!(affine_mul(&n, &a, (x.clone(), y.clone()), &UBig::from(k as u32 + 1)), affine(&curve, point));
        }
        // the point at infinity is refused and the points are left alone
        points[2] = curve.infinity();
        assert_eq!(curve.to_affine(&mut points, &mut acc), Err(NormaliseError::Zero));
        assert!(Curve::is_infinity(&points[2]));
        assert!(Curve::is_infinity(&points[2]));
        // a Z-coordinate that is not invertible gives the factor
        let n2 = &n * UBig::from(1019u32);
        let ring2 = MontgomeryRepr::new(n2.clone());
        let curve2 = Curve::new(&ring2, ring2.reduce(a));
        let mut point = curve2.affine(ring2.reduce(x), ring2.reduce(y));
        point.z = ring2.reduce(UBig::from(1019u32));
        let mut acc2 = ring2.reduce(1u8);
        let err = curve2.to_affine(std::slice::from_mut(&mut point), &mut acc2).unwrap_err();
        assert!(matches!(err, NormaliseError::NotInvertible(_)), "{err:?}");
    }
}
