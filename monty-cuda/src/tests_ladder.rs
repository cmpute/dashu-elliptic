//! The ladders on the GPU, against host implementations written with
//! dashu, and the host module.
//!
//! The host ladders are deliberately not the kernels' formulas: the
//! Montgomery ladder in the A, B, C, D form of GMP-ECM's host code, the
//! Weierstrass one in the direct projective form (and, for prime moduli
//! that fit a small shape, with full affine points), so that a wrong
//! bound, swap or entry state in a kernel cannot agree with both.

use std::sync::Arc;

use dashu_int::ops::BitTest;
use dashu_int::UBig;

use crate::buf::Level;
use crate::shape;
use crate::shape::Family;
use crate::test_util::{inverse, prime, Rng};
use crate::tests_gpu::device;
use crate::{host, CudaStream, Device, Error, LadderInput, MontgomeryRing, Scalar, Shape};

fn one() -> UBig {
    UBig::from(1u8)
}

fn small(v: u32) -> UBig {
    UBig::from(v)
}

// ---- host references ------------------------------------------------------

/// [k]P = (X : Z) on the Montgomery curve with (A + 2) / 4 = a24 and
/// P = (x0 : 1): the x-only ladder in its usual A, B, C, D form.
pub(crate) fn monty_ladder(x0: &UBig, a24: &UBig, k: &UBig, n: &UBig) -> (UBig, UBig) {
    let (zero, one_) = (UBig::from(0u8), one());
    if k.is_zero() {
        return (zero.clone(), zero);
    }
    let div = dashu_int::fast_div::ConstDivisor::new(n.clone());
    let mul = |a: &UBig, b: &UBig| a * b % &div;
    let four = small(4);
    // 2P = ((x0+1)² (x0−1)² : 4 x0 ((x0−1)² + 4 a24 x0))
    let xp1 = (x0 + &one_) % n;
    let xm1 = (x0 + n - &one_) % n;
    let a = mul(&xp1, &xp1);
    let b = mul(&xm1, &xm1);
    let mut ax = x0.clone();
    let mut az = one_.clone();
    let mut bx = mul(&a, &b);
    let inner = (&b + mul(a24, x0) * &four) % n;
    let mut bz = mul(&inner, &mul(x0, &four));
    let mut swapped = false;
    for i in (0..k.bit_len() - 1).rev() {
        if k.bit(i) != swapped {
            swapped = k.bit(i);
            std::mem::swap(&mut ax, &mut bx);
            std::mem::swap(&mut az, &mut bz);
        }
        let aa = (&ax + &az) % n;
        let bb = (&ax + n - &az) % n;
        let cc = (&bx + &bz) % n;
        let dd = (&bx + n - &bz) % n;
        let da = mul(&dd, &aa);
        let cb = mul(&cc, &bb);
        let t1 = mul(&aa, &aa);
        let t2 = mul(&bb, &bb);
        let nabx = mul(&t1, &t2);
        let diff = (&t1 + n - &t2) % n;
        let t3 = (&t2 + mul(&diff, a24)) % n;
        let nabz = mul(&t3, &diff);
        let sum = (&da + &cb) % n;
        let dif = (&da + n - &cb) % n;
        let nbx = mul(&sum, &sum);
        let nbz = mul(&mul(&dif, &dif), x0);
        (ax, az, bx, bz) = (nabx, nabz, nbx, nbz);
    }
    // [m] P is in b when the last bit was a 1
    if swapped {
        std::mem::swap(&mut ax, &mut bx);
        std::mem::swap(&mut az, &mut bz);
    }
    (ax, az)
}

/// [k]P = (X : Z) on y² = x³ + ax + b from x(P) = x: the projective
/// x-only formulas in their direct form
///
///   x(2Q) = [(X² − aZ²)² − 8bXZ³] / [4Z (X³ + aXZ² + bZ³)]
///   x(Q+R) + x(Q−R) = [2 (xQ + xR)(xQ xR + a) + 4b] / (xQ − xR)²
pub(crate) fn weier_ladder(x: &UBig, a: &UBig, b: &UBig, k: &UBig, n: &UBig) -> (UBig, UBig) {
    let (zero, one_) = (UBig::from(0u8), one());
    if k.is_zero() {
        return (zero.clone(), zero);
    }
    let (two, four, eight) = (small(2), small(4), small(8));
    let div = dashu_int::fast_div::ConstDivisor::new(n.clone());
    let mul = |p: &UBig, q: &UBig| p * q % &div;
    let add = |p: &UBig, q: &UBig| (p + q) % &div;
    let sub = |p: &UBig, q: &UBig| (p + n - q) % &div;
    // 2P
    let x2 = mul(x, x);
    let m = sub(&x2, a);
    let bx = sub(&mul(&m, &m), &mul(&mul(b, x), &eight));
    let bz = mul(&add(&add(&mul(x, &x2), &mul(a, x)), b), &four);
    let (mut ax, mut az, mut bx, mut bz) = (x.clone(), one_.clone(), bx, bz);
    let mut swapped = false;
    for i in (0..k.bit_len() - 1).rev() {
        if k.bit(i) != swapped {
            swapped = k.bit(i);
            std::mem::swap(&mut ax, &mut bx);
            std::mem::swap(&mut az, &mut bz);
        }
        // b = a + b, the difference being P
        let p = mul(&ax, &bz);
        let q = mul(&bx, &az);
        let u = add(&p, &q);
        let d = sub(&p, &q);
        let zz = mul(&az, &bz);
        let v = add(&mul(&ax, &bx), &mul(a, &zz));
        let w = mul(&zz, &zz);
        let d2 = mul(&d, &d);
        let nbx = sub(
            &add(&mul(&mul(&u, &v), &two), &mul(&mul(&w, b), &four)),
            &mul(&d2, x),
        );
        let nbz = d2;
        // a = 2a
        let (x2, z2, xz) = (mul(&ax, &ax), mul(&az, &az), mul(&ax, &az));
        let m = sub(&x2, &mul(a, &z2));
        let nax = sub(&mul(&m, &m), &mul(&mul(&mul(b, &xz), &z2), &eight));
        let g = add(
            &add(&mul(&ax, &x2), &mul(&mul(a, &xz), &az)),
            &mul(&mul(b, &z2), &az),
        );
        let naz = mul(&mul(&az, &g), &four);
        (ax, az, bx, bz) = (nax, naz, nbx, nbz);
    }
    // [m] P is in b when the last bit was a 1
    if swapped {
        std::mem::swap(&mut ax, &mut bx);
        std::mem::swap(&mut az, &mut bz);
    }
    (ax, az)
}

/// A point of a short Weierstrass curve over F_n, n prime, in affine
/// coordinates: the reference with a y-coordinate, which the kernels
/// never see.
#[derive(Clone)]
struct Affine {
    x: UBig,
    y: UBig,
}

fn ec_add(p: &Affine, q: &Affine, a: &UBig, n: &UBig) -> Affine {
    let lam = if p.x == q.x {
        let num = (&p.x * &p.x % n * 3u32 + a) % n;
        num * inverse(&(&p.y * 2u32 % n), n) % n
    } else {
        let num = (&q.y + n - &p.y) % n;
        let den = (&q.x + n - &p.x) % n;
        num * inverse(&den, n) % n
    };
    let x3 = (&lam * &lam + n - &p.x + n - &q.x) % n;
    Affine {
        y: (&lam * (&p.x + n - &x3) + n - &p.y) % n,
        x: x3,
    }
}

/// [k]P, or None for the point at infinity.  P must not be of order 2.
fn ec_mul(p: &Affine, k: &UBig, a: &UBig, n: &UBig) -> Option<Affine> {
    let mut r: Option<Affine> = None;
    for i in (0..k.bit_len()).rev() {
        r = r.map(|q| ec_add(&q, &q, a, n));
        if k.bit(i) {
            r = Some(match r {
                None => p.clone(),
                Some(q) => ec_add(&q, p, a, n),
            });
        }
    }
    r
}

// ---- helpers --------------------------------------------------------------

/// The shapes of this build that have the ladder kernels.
fn ladder_shapes(dev: &Device) -> Vec<Shape> {
    let shapes: Vec<Shape> = dev
        .shapes()
        .into_iter()
        .filter(|s| shape::has_ladders(*s))
        .collect();
    assert!(
        !shapes.is_empty(),
        "no shape has ladder kernels in this build (DASHU_MONTY_CUDA_LADDER_MAX_L is 0?)"
    );
    shapes
}

/// An odd modulus that fills the shape.
fn full_modulus(rng: &mut Rng, shape: Shape) -> UBig {
    rng.odd_ubig(shape.max_bits())
}

/// A scalar below 2^`bits` and above 1.
fn scalar(rng: &mut Rng, bits: usize) -> UBig {
    rng.below_pow2(bits) + small(2)
}

/// How many bits of scalar, and how many instances, are worth the host's
/// time at this size of number.
fn effort(bits: usize) -> (usize, usize) {
    if bits <= 4096 {
        (220, usize::MAX)
    } else if bits <= 16384 {
        (100, 9)
    } else {
        (40, 3)
    }
}

pub(crate) fn max_bits(ks: &[UBig]) -> u64 {
    ks.iter().map(|k| k.bit_len()).max().unwrap_or(0) as u64
}

/// Whether (x : z) and (x2 : z2) are the same point mod n.
pub(crate) fn same_point(x: &UBig, z: &UBig, x2: &UBig, z2: &UBig, n: &UBig) -> bool {
    x * z2 % n == x2 * z % n
}

/// Runs the ladder and brings the result back: (X, Z) per instance.
pub(crate) fn run(
    ring: &MontgomeryRing,
    s: &Arc<CudaStream>,
    input: &LadderInput<'_>,
    k: &Scalar<'_>,
    bits: std::ops::Range<u64>,
) -> (Vec<UBig>, Vec<UBig>) {
    let (x, z) = ring.ladder(s, input, k, bits).expect("ladder");
    assert_eq!(x.level(), Level::Lazy2);
    assert_eq!(z.level(), Level::Lazy2);
    (
        ring.to_ubig(s, &x).expect("X"),
        ring.to_ubig(s, &z).expect("Z"),
    )
}

pub(crate) fn check_points(
    ring: &MontgomeryRing,
    n: &UBig,
    got: &(Vec<UBig>, Vec<UBig>),
    want: &dyn Fn(usize) -> (UBig, UBig),
    what: &str,
) {
    for i in 0..got.0.len() {
        let (ex, ez) = want(i);
        assert!(
            same_point(&got.0[i], &got.1[i], &ex, &ez, n),
            "{what}, instance {i}, shape {}: got ({} : {}), want ({} : {})",
            ring.shape(),
            got.0[i],
            got.1[i],
            ex,
            ez
        );
        // (2 : 1) is where a ladder with x(P) = 2 starts: a kernel that
        // did not run leaves it behind
        let is_entry = |x: &UBig, z: &UBig| x % n == z * small(2) % n;
        if !is_entry(&ex, &ez) {
            assert!(
                !is_entry(&got.0[i], &got.1[i]),
                "{what}, instance {i}: the entry state (2 : 1) came back",
            );
        }
    }
}

/// The curve of a sigma: P = (2 : 1) and a24 = σ / 2³² mod n.
pub(crate) fn sigma_curve(sigma: u32, n: &UBig) -> (UBig, UBig) {
    let inv32 = inverse(&(one() << 32), n);
    (small(2), &inv32 * UBig::from(sigma) % n)
}

/// Checks the Montgomery ladder on `ks`, once by the sigma form and once
/// by the general one (per-instance scalars), against monty_ladder.
pub(crate) fn check_montgomery(
    ring: &MontgomeryRing,
    s: &Arc<CudaStream>,
    n: &UBig,
    sigmas: &[u32],
    ks: &[UBig],
    what: &str,
) {
    let curves: Vec<(UBig, UBig)> = sigmas.iter().map(|&g| sigma_curve(g, n)).collect();
    let (x0s, a24s): (Vec<UBig>, Vec<UBig>) = curves.iter().cloned().unzip();
    let bits = 0..max_bits(ks);
    let want = |i: usize| monty_ladder(&x0s[i], &a24s[i], &ks[i], n);
    let got = run(
        ring,
        s,
        &LadderInput::Suyama { sigmas },
        &Scalar::PerInstance(ks),
        bits.clone(),
    );
    check_points(ring, n, &got, &want, &format!("{what}, sigmas"));
    let got = run(
        ring,
        s,
        &LadderInput::Montgomery {
            x0: &x0s,
            a24: &a24s,
        },
        &Scalar::PerInstance(ks),
        bits,
    );
    check_points(ring, n, &got, &want, &format!("{what}, a24"));
}

/// A small shape with some limbs to a thread, for the tests that are about
/// the scalars rather than the arithmetic.
fn workhorse(dev: &Device) -> Shape {
    let shapes = ladder_shapes(dev);
    shapes
        .iter()
        .copied()
        .filter(|s| s.tpi == 1 && s.l >= 4)
        .find(|s| s.l <= 8)
        .or(shapes.iter().copied().find(|s| s.tpi == 1))
        .unwrap_or(shapes[0])
}

// ---- the Montgomery ladder -------------------------------------------------

/// Every shape with ladders: a batch that is not a whole number of blocks,
/// curves by sigma and by a24, scalars per instance of many lengths (zero
/// and one among them), then random curves with a shared scalar and a
/// window of a scalar.
#[test]
fn montgomery_ladder_every_shape() {
    let Some(dev) = device() else { return };
    let s = dev.default_stream();
    let mut rng = Rng::new(21);
    for shape in ladder_shapes(&dev) {
        eprintln!("checking {shape}");
        let n = full_modulus(&mut rng, shape);
        let ring = dev.ring(n.clone(), Some(shape)).unwrap();
        let (kbits, cap) = effort(n.bit_len());
        let count = (2 * shape.instances_per_block() + 3).min(cap);
        let ks: Vec<UBig> = (0..count)
            .map(|i| match i % 8 {
                0 => UBig::from(0u8),
                1 => one(),
                2 => small(2),
                3 => (one() << 32) + small(5),
                4 => (one() << 37) - one(),
                _ => scalar(&mut rng, kbits),
            })
            .collect();
        // the padding instances come after a zero sigma
        let sigmas: Vec<u32> = (0..count)
            .map(|i| {
                if i + 1 < count {
                    6 + i as u32 * 7919
                } else {
                    0
                }
            })
            .collect();
        check_montgomery(&ring, &s, &n, &sigmas, &ks, "per-instance scalars");

        // arbitrary curves, all multiplied by the same scalar
        let x0s: Vec<UBig> = (0..count).map(|_| rng.below(&n)).collect();
        let a24s: Vec<UBig> = (0..count).map(|_| rng.below(&n)).collect();
        let k = scalar(&mut rng, kbits);
        let want = |i: usize| monty_ladder(&x0s[i], &a24s[i], &k, &n);
        let got = run(
            &ring,
            &s,
            &LadderInput::Montgomery {
                x0: &x0s,
                a24: &a24s,
            },
            &Scalar::Shared(&k),
            0..k.bit_len() as u64,
        );
        check_points(&ring, &n, &got, &want, "shared scalar");

        // a window in the middle of a longer scalar: bits [33, 190)
        let k = scalar(&mut rng, kbits.max(64) + 100);
        let width = 157.min(k.bit_len() - 33);
        let m = (&k >> 33) & &((one() << width) - one());
        let want = |i: usize| monty_ladder(&x0s[i], &a24s[i], &m, &n);
        let got = run(
            &ring,
            &s,
            &LadderInput::Montgomery {
                x0: &x0s,
                a24: &a24s,
            },
            &Scalar::Shared(&k),
            33..33 + width as u64,
        );
        check_points(&ring, &n, &got, &want, "scalar window");
    }
}

/// Scalars of every kind, each on its own and all in one batch whose
/// instances have different lengths of scalar.
#[test]
fn montgomery_ladder_scalar_kinds() {
    let Some(dev) = device() else { return };
    let s = dev.default_stream();
    let mut rng = Rng::new(22);
    let shape = workhorse(&dev);
    let n = full_modulus(&mut rng, shape);
    let ring = dev.ring(n.clone(), Some(shape)).unwrap();
    let ks = vec![
        UBig::from(0u8),
        one(),
        small(2),
        small(3),
        one() << 16,
        (one() << 16) - one(),
        one() << 31,
        (one() << 32) - one(),
        one() << 32,
        (one() << 33) - one(),
        (one() << 61) - one(),
        scalar(&mut rng, 5),
        scalar(&mut rng, 33),
        scalar(&mut rng, 64),
        scalar(&mut rng, 127),
    ];
    for (i, k) in ks.iter().enumerate() {
        let sigmas = [11u32];
        check_montgomery(
            &ring,
            &s,
            &n,
            &sigmas,
            std::slice::from_ref(k),
            &format!("scalar {i}"),
        );
    }
    let sigmas: Vec<u32> = (0..ks.len() as u32).map(|i| 6 + i).collect();
    check_montgomery(
        &ring,
        &s,
        &n,
        &sigmas,
        &ks,
        "scalars of every length in one batch",
    );
}

/// Batches of one instance, less than a block, a block, not a whole number
/// of blocks, and more than the ladders can run at once.
#[test]
fn montgomery_ladder_batch_lengths() {
    let Some(dev) = device() else { return };
    let s = dev.default_stream();
    let mut rng = Rng::new(23);
    let shape = workhorse(&dev);
    let n = full_modulus(&mut rng, shape);
    let ring = dev.ring(n.clone(), Some(shape)).unwrap();
    let ipb = shape.instances_per_block();
    let k = scalar(&mut rng, 160);
    for len in [1, ipb - 1, ipb, ipb + 1, 3 * ipb + 5] {
        let ks: Vec<UBig> = (0..len).map(|_| scalar(&mut rng, 90)).collect();
        let sigmas: Vec<u32> = (0..len).map(|i| 6 + i as u32).collect();
        check_montgomery(&ring, &s, &n, &sigmas, &ks, &format!("batch of {len}"));
        let (x, _) = ring
            .ladder(
                &s,
                &LadderInput::Suyama { sigmas: &sigmas },
                &Scalar::Shared(&k),
                0..k.bit_len() as u64,
            )
            .unwrap();
        assert_eq!(x.len(), len);
    }
    // more than the kernel runs at once: one curve and one scalar everywhere,
    // so the host has one point to expect
    let len = 2 * ring.ladder_capacity().unwrap().max(2 * ring.capacity());
    eprintln!("{shape}: {len} instances of one curve");
    let sigmas = vec![11u32; len];
    let (x0, a24) = sigma_curve(11, &n);
    let want = monty_ladder(&x0, &a24, &k, &n);
    let got = run(
        &ring,
        &s,
        &LadderInput::Suyama { sigmas: &sigmas },
        &Scalar::Shared(&k),
        0..k.bit_len() as u64,
    );
    check_points(&ring, &n, &got, &|_| want.clone(), "more than capacity");
}

// ---- the Weierstrass ladder ------------------------------------------------

pub(crate) fn check_weierstrass(
    ring: &MontgomeryRing,
    s: &Arc<CudaStream>,
    n: &UBig,
    curves: &[(UBig, UBig, UBig)],
    ks: &[UBig],
    what: &str,
) {
    let as_: Vec<UBig> = curves.iter().map(|c| c.0.clone()).collect();
    let bs: Vec<UBig> = curves.iter().map(|c| c.1.clone()).collect();
    let xs: Vec<UBig> = curves.iter().map(|c| c.2.clone()).collect();
    let got = run(
        ring,
        s,
        &LadderInput::Weierstrass {
            a: &as_,
            b: &bs,
            x: &xs,
        },
        &Scalar::PerInstance(ks),
        0..max_bits(ks),
    );
    check_points(
        ring,
        n,
        &got,
        &|i| weier_ladder(&xs[i], &as_[i], &bs[i], &ks[i], n),
        what,
    );
}

/// Random curves, points and scalars of many lengths on every shape with
/// ladders, against the direct projective formulas.
#[test]
fn weierstrass_ladder_every_shape() {
    let Some(dev) = device() else { return };
    let s = dev.default_stream();
    let mut rng = Rng::new(31);
    for shape in ladder_shapes(&dev) {
        eprintln!("checking {shape}");
        let n = full_modulus(&mut rng, shape);
        let ring = dev.ring(n.clone(), Some(shape)).unwrap();
        let (kbits, cap) = effort(n.bit_len());
        let count = (2 * shape.instances_per_block() + 3).min(cap);
        let ks: Vec<UBig> = (0..count)
            .map(|i| match i % 8 {
                0 => UBig::from(0u8),
                1 => one(),
                2 => small(2),
                3 => (one() << 32) + small(5),
                4 => (one() << 37) - one(),
                _ => scalar(&mut rng, kbits),
            })
            .collect();
        let curves: Vec<(UBig, UBig, UBig)> = (0..count)
            .map(|i| {
                if i + 1 < count {
                    (rng.below(&n), rng.below(&n), rng.below(&n))
                } else {
                    (UBig::from(0u8), UBig::from(0u8), UBig::from(0u8))
                }
            })
            .collect();
        check_weierstrass(
            &ring,
            &s,
            &n,
            &curves,
            &ks,
            "Weierstrass, per-instance scalars",
        );

        let k = scalar(&mut rng, kbits);
        let curves: Vec<(UBig, UBig, UBig)> = (0..count)
            .map(|_| (rng.below(&n), rng.below(&n), rng.below(&n)))
            .collect();
        check_weierstrass(
            &ring,
            &s,
            &n,
            &curves,
            &vec![k.clone(); count],
            "Weierstrass, shared",
        );
    }
}

/// Against points with a y-coordinate on a prime field: the curve is made
/// to pass through a random (x, y), so the reference needs no square root.
#[test]
fn weierstrass_ladder_affine_points() {
    let Some(dev) = device() else { return };
    let s = dev.default_stream();
    let mut rng = Rng::new(32);
    // one solo and one multi-threaded shape that hold the 300-bit modulus
    let shapes = ladder_shapes(&dev);
    let fitting: Vec<Shape> = shapes
        .iter()
        .copied()
        .filter(|sh| sh.max_bits() >= 300)
        .collect();
    let solo = fitting.iter().copied().find(|sh| sh.tpi == 1);
    let shared = fitting.iter().copied().find(|sh| sh.tpi > 1);
    let picked: Vec<Shape> = solo.into_iter().chain(shared).collect();
    assert!(!picked.is_empty());
    let zero = UBig::from(0u8);
    for shape in picked {
        eprintln!("checking {shape}");
        let p = prime(&mut rng, 300);
        let ring = dev.ring(p.clone(), Some(shape)).unwrap();
        let count = (2 * shape.instances_per_block() + 3).min(40);
        let (mut as_, mut bs, mut xs, mut ks, mut expected) =
            (vec![], vec![], vec![], vec![], vec![]);
        let two_p = &p + &p;
        for i in 0..count {
            let (x, y, a) = (rng.below(&p), rng.below(&p), rng.below(&p));
            // b = y² − x³ − a x, so that (x, y) is on the curve
            let x3 = &x * &x % &p * &x % &p;
            let ax = &a * &x % &p;
            let b = (&y * &y + &two_p - &x3 - &ax) % &p;
            let k = if i % 5 == 0 {
                zero.clone()
            } else {
                scalar(&mut rng, 70)
            };
            expected.push(ec_mul(&Affine { x: x.clone(), y }, &k, &a, &p));
            as_.push(a);
            bs.push(b);
            xs.push(x);
            ks.push(k);
        }
        let got = run(
            &ring,
            &s,
            &LadderInput::Weierstrass {
                a: &as_,
                b: &bs,
                x: &xs,
            },
            &Scalar::PerInstance(&ks),
            0..max_bits(&ks),
        );
        for i in 0..count {
            match &expected[i] {
                None => assert_eq!(got.1[i], zero, "instance {i}: not the point at infinity"),
                Some(pt) => {
                    assert_ne!(got.1[i], zero, "instance {i}: unexpectedly at infinity");
                    let x = &got.0[i] * inverse(&got.1[i], &p) % &p;
                    assert_eq!(x, pt.x, "instance {i}, shape {shape}");
                }
            }
        }
    }
}

/// A curve of known order: p ≡ 3 (mod 4) makes y² = x³ + ax supersingular,
/// so every point P has [p + 1]P = O and [p]P = −P.  With P = (1, y) and
/// a = y² − 1, that tells a zero Z from a non-zero one; the two scalars
/// share one batch.
#[test]
fn weierstrass_ladder_point_at_infinity() {
    let Some(dev) = device() else { return };
    let s = dev.default_stream();
    let mut rng = Rng::new(33);
    let (zero, four) = (UBig::from(0u8), small(4));
    for shape in ladder_shapes(&dev) {
        if shape.max_bits() < 64 {
            continue;
        }
        eprintln!("checking {shape}");
        let bits = shape.max_bits().min(300);
        let p = loop {
            let c = rng.odd_ubig(bits);
            if &c % &four == small(3) && dashu_ntheory::is_probable_prime(&c) {
                break c;
            }
        };
        let ring = dev.ring(p.clone(), Some(shape)).unwrap();
        let count = shape.instances_per_block() + 1;
        let y = rng.below(&p);
        let a = (&y * &y + &p - one()) % &p; // P = (1, y) is on y² = x³ + ax
        let (as_, bs, xs) = (
            vec![a; count],
            vec![zero.clone(); count],
            vec![one(); count],
        );
        let (m1, mm1) = (&p + one(), p.clone());
        let ks: Vec<UBig> = (0..count)
            .map(|i| if i % 2 == 0 { m1.clone() } else { mm1.clone() })
            .collect();
        let got = run(
            &ring,
            &s,
            &LadderInput::Weierstrass {
                a: &as_,
                b: &bs,
                x: &xs,
            },
            &Scalar::PerInstance(&ks),
            0..m1.bit_len() as u64,
        );
        for i in 0..count {
            if i % 2 == 0 {
                assert_eq!(got.1[i], zero, "[p + 1]P, instance {i}, shape {shape}");
            } else {
                assert_ne!(got.1[i], zero, "[p]P, instance {i}, shape {shape}");
                assert_eq!(
                    &got.0[i] % &p,
                    &got.1[i] % &p,
                    "[p]P = −P has x = 1, instance {i}, shape {shape}"
                );
            }
        }
    }
}

#[test]
fn ladder_errors() {
    let Some(dev) = device() else { return };
    let s = dev.default_stream();
    let mut rng = Rng::new(34);
    let shape = workhorse(&dev);
    let n = full_modulus(&mut rng, shape);
    let ring = dev.ring(n.clone(), Some(shape)).unwrap();
    let k = scalar(&mut rng, 40);
    let bits = 0..k.bit_len() as u64;
    let (x, x2) = (rng.below(&n), vec![rng.below(&n), rng.below(&n)]);
    let shared = Scalar::Shared(&k);
    assert!(matches!(
        ring.ladder(
            &s,
            &LadderInput::Suyama { sigmas: &[] },
            &shared,
            bits.clone()
        ),
        Err(Error::EmptyBatch)
    ));
    assert!(matches!(
        ring.ladder(
            &s,
            &LadderInput::Montgomery {
                x0: &x2,
                a24: std::slice::from_ref(&x)
            },
            &shared,
            bits.clone()
        ),
        Err(Error::LengthMismatch { a: 2, b: 1 })
    ));
    assert!(matches!(
        ring.ladder(
            &s,
            &LadderInput::Weierstrass {
                a: std::slice::from_ref(&x),
                b: std::slice::from_ref(&x),
                x: &x2
            },
            &shared,
            bits.clone()
        ),
        Err(Error::LengthMismatch { a: 1, b: 2 })
    ));
    assert!(matches!(
        ring.ladder(
            &s,
            &LadderInput::Suyama {
                sigmas: &[11, 12, 13]
            },
            &Scalar::PerInstance(&x2),
            bits.clone()
        ),
        Err(Error::LengthMismatch { a: 3, b: 2 })
    ));
    assert!(matches!(
        ring.ladder(
            &s,
            &LadderInput::Montgomery {
                x0: &[x.clone(), n.clone()],
                a24: &[x.clone(), x.clone()]
            },
            &Scalar::PerInstance(&[k.clone(), k.clone()]),
            bits.clone()
        ),
        Err(Error::ValueNotReduced { index: 1 })
    ));
    assert!(matches!(
        ring.ladder(
            &s,
            &LadderInput::Weierstrass {
                a: &[x.clone(), x.clone()],
                b: &[x.clone(), n.clone()],
                x: &[x.clone(), x.clone()]
            },
            &Scalar::PerInstance(&[k.clone(), k.clone()]),
            bits
        ),
        Err(Error::ValueNotReduced { index: 1 })
    ));
    // a shape built without ladders, when the build has one
    if let Some(shape) = dev
        .shapes()
        .into_iter()
        .find(|sh| !shape::has_ladders(*sh) && sh.max_bits() >= n.bit_len())
    {
        let plain = dev.ring(n.clone(), Some(shape)).unwrap();
        assert!(matches!(
            plain.ladder(
                &s,
                &LadderInput::Suyama { sigmas: &[11] },
                &Scalar::Shared(&k),
                0..k.bit_len() as u64
            ),
            Err(Error::LadderUnavailable { .. })
        ));
    }
}

// ---- end to end -----------------------------------------------------------

/// The stage 1 exponent: every prime power up to `b1` (sieve of
/// Eratosthenes).
fn stage1_exponent(b1: u64) -> UBig {
    assert!(b1 >= 2);
    let mut sieve = vec![true; b1 as usize + 1];
    let mut k = UBig::from(1u8);
    for p in 2..=b1 {
        if sieve[p as usize] {
            let mut m = p * p;
            while m <= b1 {
                sieve[m as usize] = false;
                m += p;
            }
            let (mut e, mut q) = (0u32, p);
            while q <= b1 {
                e += 1;
                q *= p;
            }
            k *= UBig::from(p).pow(e as usize);
        }
    }
    k
}

/// ECM stage 1 on a number with a 26-bit factor: some curve among a few
/// hundred has an order that is 2000-smooth modulo it, and the factor
/// shows in gcd(z, N).
#[test]
fn ecm_stage1_finds_a_factor() {
    let Some(dev) = device() else { return };
    let s = dev.default_stream();
    let mut rng = Rng::new(35);
    let (p, q) = (prime(&mut rng, 26), prime(&mut rng, 300));
    let n = &p * &q;
    // a shape with ladders for the modulus (a small build may leave the
    // default shape without them)
    let ring = dev
        .ring(n.clone(), shape::suggest_ladder(n.bit_len()))
        .unwrap();
    let k = stage1_exponent(2000);
    let curves = 256usize;
    let mut sigma = 6u32;
    for batch in 0..8 {
        let sigmas: Vec<u32> = (0..curves).map(|i| sigma + i as u32).collect();
        sigma += curves as u32;
        let (x, z) = ring
            .ladder(
                &s,
                &LadderInput::Suyama { sigmas: &sigmas },
                &Scalar::Shared(&k),
                0..k.bit_len() as u64,
            )
            .unwrap();
        let points = host::recover(
            &ring.to_ubig(&s, &x).unwrap(),
            &ring.to_ubig(&s, &z).unwrap(),
            &n,
        );
        let found: Vec<&UBig> = points
            .iter()
            .filter_map(|pt| match pt {
                host::Point::Factor(g) => Some(g),
                _ => None,
            })
            .collect();
        if !found.is_empty() {
            for g in found {
                assert!(*g == p || *g == q, "a factor that is not one of ours: {g}");
            }
            eprintln!("factor found in batch {batch}");
            return;
        }
    }
    panic!("no factor found in 8 batches");
}

/// The stage 1 residues are GMP-ECM's.  The reference implementation runs
/// blocks of 11776 curves whatever `-c` says, and its CPU stage 2 takes
/// minutes, so its save file is produced by hand, once, with N a prime of
/// 1024 bits (every curve then ends with a residue):
///
/// ```text
/// echo $N | ecm -gpu -gpudevice 1 -cpustage2 -param 3 -sigma 6 -save ecm.txt 10000
/// DASHU_MONTY_CUDA_TEST_ECM_SAVE=ecm.txt cargo test --release -- --ignored
/// ```
///
/// A line of the file reads `METHOD=ECM; PARAM=3; SIGMA=<s>; B1=<b1>;
/// N=<n>; X=0x<x>; ...`.
#[test]
#[ignore = "needs the save file of a run of GMP-ECM"]
fn agrees_with_gmp_ecm() {
    let Some(dev) = device() else { return };
    let path = std::env::var("DASHU_MONTY_CUDA_TEST_ECM_SAVE").expect("the save file of GMP-ECM");
    let text = std::fs::read_to_string(&path).unwrap();
    // the value of `tag` in a line: what follows `tag=` up to the semicolon
    fn field<'a>(line: &'a str, tag: &str) -> &'a str {
        let at = line
            .find(&format!("; {tag}="))
            .unwrap_or_else(|| panic!("no {tag} in {line}"))
            + tag.len()
            + 3;
        &line[at..at + line[at..].find(';').expect("a further field")]
    }
    let (mut n, mut k): (Option<UBig>, Option<UBig>) = (None, None);
    let (mut sigmas, mut want): (Vec<u32>, Vec<UBig>) = (Vec::new(), Vec::new());
    for line in text.lines().filter(|l| l.starts_with("METHOD=ECM")) {
        assert_eq!(field(line, "PARAM"), "3", "{line}");
        let (n_i, k_i) = (
            field(line, "N").parse().unwrap(),
            stage1_exponent(field(line, "B1").parse().unwrap()),
        );
        if let Some(n) = &n {
            assert_eq!(n, &n_i, "one N per file");
        }
        n = Some(n_i);
        k = Some(k_i);
        sigmas.push(field(line, "SIGMA").parse().unwrap());
        let x = field(line, "X");
        want.push(UBig::from_str_radix(x.strip_prefix("0x").expect("hex"), 16).unwrap());
    }
    let (n, k) = (n.expect("a curve"), k.expect("a curve"));
    assert!(sigmas.len() > 1);
    // a shape with ladders for the modulus (a small build may leave the
    // default shape without them)
    let ring = dev
        .ring(n.clone(), shape::suggest_ladder(n.bit_len()))
        .unwrap();
    let s = dev.default_stream();
    let (x, z) = ring
        .ladder(
            &s,
            &LadderInput::Suyama { sigmas: &sigmas },
            &Scalar::Shared(&k),
            0..k.bit_len() as u64,
        )
        .unwrap();
    let points = host::recover(
        &ring.to_ubig(&s, &x).unwrap(),
        &ring.to_ubig(&s, &z).unwrap(),
        &n,
    );
    for ((sigma, want), point) in sigmas.iter().zip(&want).zip(&points) {
        assert_eq!(point, &host::Point::Affine(want.clone()), "sigma {sigma}");
    }
    eprintln!("{} curves agree with GMP-ECM", sigmas.len());
}

// ---- several moduli -------------------------------------------------------

/// Primes of three sizes for a ring with several moduli in `shape`: none
/// larger than 600 bits, so that they are quick to find.
fn per_moduli(rng: &mut Rng, shape: Shape) -> Vec<UBig> {
    let top = shape.max_bits().saturating_sub(5).min(600);
    let (mid, low) = (top / 2 + 20, top / 4 + 20);
    vec![prime(rng, low), prime(rng, top), prime(rng, mid)]
}

/// Both ladders on a ring with several moduli, on one shape of a family.
fn check_per_modulus(dev: &Device, rng: &mut Rng, shape: Shape) {
    let s = dev.default_stream();
    let moduli = per_moduli(rng, shape);
    let ring = dev.ring_per_modulus(&moduli, Some(shape)).expect("ring");
    assert_eq!(ring.moduli(), moduli);
    let m = |i: usize| &moduli[i % moduli.len()];
    // two rounds of the moduli and one more: neither a multiple of them
    // nor of a block
    let count = 2 * moduli.len() + 1;
    assert_eq!(ring.modulus_of(count - 1), m(0));

    // scalars of very different lengths, and a zero: [0] P is at infinity
    let sizes = [12usize, 1, 200, 0, 64, 97, 33];
    let ks: Vec<UBig> = sizes
        .iter()
        .map(|&b| if b == 0 { small(0) } else { scalar(rng, b) })
        .collect();
    let bits = 0..max_bits(&ks);

    // Montgomery: by sigma with a scalar per instance, then by a24 with
    // one scalar for all
    let sigmas: Vec<u32> = (0..count as u32).map(|i| 6 + 11111 * i).collect();
    let curves: Vec<(UBig, UBig)> = (0..count).map(|i| sigma_curve(sigmas[i], m(i))).collect();
    let (x0s, a24s): (Vec<UBig>, Vec<UBig>) = curves.iter().cloned().unzip();
    let got = run(
        &ring,
        &s,
        &LadderInput::Suyama { sigmas: &sigmas },
        &Scalar::PerInstance(&ks),
        bits.clone(),
    );
    for i in 0..count {
        let (ex, ez) = monty_ladder(&x0s[i], &a24s[i], &ks[i], m(i));
        assert!(
            same_point(&got.0[i], &got.1[i], &ex, &ez, m(i)),
            "sigma, instance {i}, shape {shape}: got ({} : {}), want ({ex} : {ez})",
            got.0[i],
            got.1[i]
        );
    }
    let points = host::recover_per_modulus(&got.0, &got.1, ring.moduli());
    for (i, point) in points.iter().enumerate() {
        if ks[i].is_zero() {
            assert_eq!(point, &host::Point::Zero, "instance {i}, shape {shape}");
        } else {
            let n = m(i);
            let want = host::Point::Affine(&got.0[i] * inverse(&got.1[i], n) % n);
            assert_eq!(point, &want, "instance {i}, shape {shape}");
        }
    }
    let k = scalar(rng, 150);
    let got = run(
        &ring,
        &s,
        &LadderInput::Montgomery {
            x0: &x0s,
            a24: &a24s,
        },
        &Scalar::Shared(&k),
        0..k.bit_len() as u64,
    );
    for i in 0..count {
        let (ex, ez) = monty_ladder(&x0s[i], &a24s[i], &k, m(i));
        assert!(
            same_point(&got.0[i], &got.1[i], &ex, &ez, m(i)),
            "a24, instance {i}, shape {shape}"
        );
    }

    // Weierstrass: points with a y-coordinate, so that the affine result
    // can be checked too
    let (mut as_, mut bs, mut xs, mut ys) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for i in 0..count {
        let n = m(i);
        let (a, x, y) = (rng.below(n), rng.below(n), rng.below(n));
        // b puts (x, y) on y² = x³ + ax + b
        let x3 = &x * &x % n * &x % n;
        let b = (&y * &y + n + n + n - &x3 - &a * &x % n) % n;
        as_.push(a);
        bs.push(b);
        xs.push(x);
        ys.push(y);
    }
    let (x, z) = ring
        .ladder(
            &s,
            &LadderInput::Weierstrass {
                a: &as_,
                b: &bs,
                x: &xs,
            },
            &Scalar::PerInstance(&ks),
            bits,
        )
        .expect("ladder");
    let zero = ring.is_zero(&s, &z).expect("is_zero");
    let got = (
        ring.to_ubig(&s, &x).expect("X"),
        ring.to_ubig(&s, &z).expect("Z"),
    );
    for i in 0..count {
        let n = m(i);
        let (ex, ez) = weier_ladder(&xs[i], &as_[i], &bs[i], &ks[i], n);
        assert!(
            same_point(&got.0[i], &got.1[i], &ex, &ez, n),
            "Weierstrass, instance {i}, shape {shape}: got ({} : {}), want ({ex} : {ez})",
            got.0[i],
            got.1[i]
        );
        let affine = ec_mul(
            &Affine {
                x: xs[i].clone(),
                y: ys[i].clone(),
            },
            &ks[i],
            &as_[i],
            n,
        );
        match affine {
            Some(q) => {
                let xk = q.x;
                assert!(!zero[i], "instance {i}, shape {shape}");
                assert_eq!(
                    &got.0[i] * inverse(&got.1[i], n) % n,
                    xk,
                    "instance {i}, shape {shape}"
                );
            }
            None => assert!(zero[i], "instance {i}, shape {shape}"),
        }
    }
}

/// The ladders on rings with several moduli: one shape of each family, a
/// solo, a warp and a wide one.  The instances have moduli of very
/// different sizes, and the kernels read a modulus per instance.
#[test]
fn ladders_with_per_instance_moduli() {
    let Some(dev) = device() else { return };
    let mut rng = Rng::new(41);
    let shapes = ladder_shapes(&dev);
    for family in [Family::Solo, Family::Warp, Family::Wide] {
        if let Some(shape) = shapes
            .iter()
            .copied()
            .find(|sh| sh.family() == Some(family) && sh.l >= 4)
        {
            check_per_modulus(&dev, &mut rng, shape);
        }
    }
}

/// ECM stage 1 on several numbers at once: their curves share a batch, and
/// each number's factor shows in the gcd of its own instances.
#[test]
fn ecm_stage1_per_modulus() {
    let Some(dev) = device() else { return };
    let s = dev.default_stream();
    let mut rng = Rng::new(36);
    let numbers = 3usize;
    let ps: Vec<UBig> = (0..numbers).map(|_| prime(&mut rng, 26)).collect();
    let qs: Vec<UBig> = (0..numbers).map(|_| prime(&mut rng, 300)).collect();
    let ns: Vec<UBig> = ps.iter().zip(&qs).map(|(p, q)| p * q).collect();
    let ring = dev
        .ring_per_modulus(&ns, shape::suggest_ladder(ns[0].bit_len()))
        .expect("ring");
    let k = stage1_exponent(2000);
    let per = 256usize;
    let count = per * numbers;
    let mut sigma = 6u32;
    for _ in 0..8 {
        // instance i is a curve of number i % numbers
        let sigmas: Vec<u32> = (0..count as u32)
            .map(|i| sigma + i / numbers as u32)
            .collect();
        sigma += per as u32;
        let (x, z) = ring
            .ladder(
                &s,
                &LadderInput::Suyama { sigmas: &sigmas },
                &Scalar::Shared(&k),
                0..k.bit_len() as u64,
            )
            .expect("ladder");
        let points = host::recover_per_modulus(
            &ring.to_ubig(&s, &x).expect("X"),
            &ring.to_ubig(&s, &z).expect("Z"),
            ring.moduli(),
        );
        let mut found = vec![false; numbers];
        for (i, point) in points.iter().enumerate() {
            if let host::Point::Factor(g) = point {
                let number = i % numbers;
                assert!(
                    *g == ps[number] || *g == qs[number],
                    "number {number}: a factor that is not one of ours: {g}"
                );
                found[number] = true;
            }
        }
        if found.iter().all(|f| *f) {
            return;
        }
    }
    panic!("not every number gave its factor in 8 batches");
}
