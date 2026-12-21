//! Powers on the GPU, against the host: dashu's Montgomery power by way of
//! [`host::pow_mod`], over every shape, every kind of exponent and every
//! level of base; and Fermat tests of numbers whose answer is known, in
//! the shape of a batch of candidates (one modulus each).

use std::sync::Arc;

use dashu_int::ops::BitTest;
use dashu_int::UBig;

use crate::buf::{Level, MontgomeryBuf};
use crate::shape::Family;
use crate::test_util::{prime, Rng};
use crate::tests_gpu::device;
use crate::{host, CudaStream, Device, Error, MontgomeryRing, Shape};

fn one() -> UBig {
    UBig::from(1u8)
}

fn small(v: u32) -> UBig {
    UBig::from(v)
}

/// An odd modulus that fills the shape.
fn full_modulus(rng: &mut Rng, shape: Shape) -> UBig {
    rng.odd_ubig(shape.max_bits())
}

/// How long a random exponent is worth the device's time at this size of
/// number: a round is two products whatever the shape.
fn effort(bits: usize) -> usize {
    if bits <= 4096 {
        200
    } else if bits <= 16384 {
        64
    } else {
        16
    }
}

/// The exponents of the tests: zero, one, two, the powers of two and their
/// neighbours at the word boundaries, and random ones.
pub(crate) fn exponents(rng: &mut Rng, bits: usize) -> Vec<UBig> {
    vec![
        UBig::from(0u8),
        one(),
        small(2),
        (one() << 31) - one(),
        one() << 31,
        (one() << 32) - one(),
        one() << 32,
        (one() << 33) - one(),
        (one() << 61) - one(),
        (one() << 64) - one(),
        one() << 64,
        (one() << 64) + small(5),
        rng.ubig(bits),
        rng.ubig(bits),
        rng.ubig(bits / 2),
        rng.ubig(bits / 3),
    ]
}

/// Runs the power and compares every instance with the host.  `plain` are
/// the bases as they stand mod N: what the device holds in Montgomery form.
pub(crate) fn check(
    ring: &MontgomeryRing,
    s: &Arc<CudaStream>,
    a: &MontgomeryBuf<'_>,
    exps: &[UBig],
    plain: &[UBig],
    what: &str,
) {
    let got = ring.pow(s, a, exps).expect("pow");
    assert_eq!(got.level(), Level::Lazy2);
    assert_eq!(got.len(), a.len());
    let got = ring.to_ubig(s, &got).expect("download");
    for (i, g) in got.iter().enumerate() {
        let want = host::pow_mod(&plain[i], &exps[i], ring.modulus_of(i));
        assert_eq!(
            *g,
            want,
            "{what}, instance {i}, shape {}: base {} bits, exponent {} bits",
            ring.shape(),
            plain[i].bit_len(),
            exps[i].bit_len()
        );
    }
}

/// A small shape with some limbs to a thread, for the tests that are about
/// the batch rather than the arithmetic.
fn workhorse(dev: &Device) -> Shape {
    let shapes = dev.shapes();
    shapes
        .iter()
        .copied()
        .find(|s| s.tpi == 1 && s.l == 4)
        .or(shapes.iter().copied().find(|s| s.tpi == 1))
        .unwrap_or(shapes[0])
}

/// Every compiled shape: bases at every level (the edge values included),
/// exponents of every length in one batch whose length is not a whole
/// number of blocks, then random bases with long exponents.
#[test]
fn pow_every_shape() {
    let Some(dev) = device() else { return };
    let s = dev.default_stream();
    let mut rng = Rng::new(51);
    for shape in dev.shapes() {
        eprintln!("checking {shape}");
        let n = full_modulus(&mut rng, shape);
        let ring = dev.ring(n.clone(), Some(shape)).unwrap();
        let (ebits, count) = (
            effort(n.bit_len()),
            (2 * shape.instances_per_block() + 3).max(16),
        );
        let kinds = exponents(&mut rng, ebits);
        // the base values of each level, as Montgomery forms
        let (two_n, three_n, four_n) = (&n * 2u32, &n * 3u32, &n * 4u32);
        let levels = [
            (
                Level::Lazy2,
                vec![
                    UBig::from(0u8),
                    one(),
                    &n - one(),
                    n.clone(),
                    &two_n - one(),
                    rng.below(&n),
                ],
            ),
            (Level::Lazy3, vec![two_n, &three_n - one()]),
            (Level::Wide4, vec![three_n, &four_n - one()]),
        ];
        let bits_r = 32 * shape.limbs();
        // the arrays of Montgomery form that stand for the bases
        let r_mod = (one() << bits_r) % &n;
        for (l, (level, vals)) in levels.into_iter().enumerate() {
            let plain: Vec<UBig> = (0..count).map(|i| vals[i % vals.len()].clone()).collect();
            let monty: Vec<UBig> = plain.iter().map(|x| x * &r_mod % &n).collect();
            let a = ring.upload_monty(&s, &monty, level).expect("upload");
            // each level starts the kinds elsewhere
            let exps: Vec<UBig> = (0..count)
                .map(|i| kinds[(i + l) % kinds.len()].clone())
                .collect();
            check(&ring, &s, &a, &exps, &plain, &format!("bases at {level:?}"));
        }
        let plain: Vec<UBig> = (0..count).map(|_| rng.below(&n)).collect();
        let a = ring.from_ubig(&s, &plain).unwrap();
        let exps: Vec<UBig> = (0..count).map(|_| rng.ubig(ebits)).collect();
        check(&ring, &s, &a, &exps, &plain, "random bases");
    }
}

/// Each kind of exponent on its own, then all of them in one batch over
/// bases 0, 1, N-1 and random ones.
#[test]
fn pow_exponent_kinds() {
    let Some(dev) = device() else { return };
    let s = dev.default_stream();
    let mut rng = Rng::new(52);
    let shape = workhorse(&dev);
    let n = full_modulus(&mut rng, shape);
    let ring = dev.ring(n.clone(), Some(shape)).unwrap();
    let kinds = exponents(&mut rng, 100);
    for e in &kinds {
        let plain = vec![rng.below(&n)];
        let a = ring.from_ubig(&s, &plain).unwrap();
        check(
            &ring,
            &s,
            &a,
            std::slice::from_ref(e),
            &plain,
            &format!("exponent {} bits, alone", e.bit_len()),
        );
    }
    let plain: Vec<UBig> = (0..kinds.len() + 3)
        .map(|i| match i % 4 {
            0 => UBig::from(0u8),
            1 => one(),
            2 => &n - one(),
            _ => rng.below(&n),
        })
        .collect();
    let exps: Vec<UBig> = (0..plain.len())
        .map(|i| kinds[i % kinds.len()].clone())
        .collect();
    let a = ring.from_ubig(&s, &plain).unwrap();
    check(
        &ring,
        &s,
        &a,
        &exps,
        &plain,
        "exponents of every length in one batch",
    );
}

/// Batches of one instance, less than a block, a block, not a whole number
/// of blocks, and more than the kernel runs at once.
#[test]
fn pow_batch_lengths() {
    let Some(dev) = device() else { return };
    let s = dev.default_stream();
    let mut rng = Rng::new(53);
    let shape = workhorse(&dev);
    let n = full_modulus(&mut rng, shape);
    let ring = dev.ring(n.clone(), Some(shape)).unwrap();
    let ipb = shape.instances_per_block();
    for len in [1, ipb - 1, ipb, ipb + 1, 3 * ipb + 5, 2 * ring.capacity()] {
        let plain: Vec<UBig> = (0..len).map(|_| rng.below(&n)).collect();
        let exps: Vec<UBig> = (0..len).map(|i| rng.ubig(30 + i % 40)).collect();
        let a = ring.from_ubig(&s, &plain).unwrap();
        check(&ring, &s, &a, &exps, &plain, &format!("batch of {len}"));
    }
}

fn check_per_modulus(dev: &Device, s: &Arc<CudaStream>, rng: &mut Rng, shape: Shape) {
    // odd moduli of different sizes, the largest filling the shape
    let full = shape.max_bits();
    let moduli = [
        rng.odd_ubig(40),
        rng.odd_ubig(full * 2 / 3),
        rng.odd_ubig(full),
        rng.odd_ubig(full / 2 + 10),
    ];
    let ring = dev.ring_per_modulus(&moduli, Some(shape)).expect("ring");
    let count = 2 * shape.instances_per_block() + 3;
    // per instance: a base below its own modulus, and an exponent
    let plain: Vec<UBig> = (0..count)
        .map(|i| rng.below(&moduli[i % moduli.len()]))
        .collect();
    let kinds = exponents(rng, 80);
    let exps: Vec<UBig> = (0..count).map(|i| kinds[i % kinds.len()].clone()).collect();
    let a = ring.from_ubig(s, &plain).expect("upload");
    check(&ring, s, &a, &exps, &plain, "per-instance moduli");
}

/// Powers on a ring with several moduli: one shape of each family, a solo,
/// a warp and a wide one, with moduli of very different sizes.
#[test]
fn pow_with_per_instance_moduli() {
    let Some(dev) = device() else { return };
    let s = dev.default_stream();
    let mut rng = Rng::new(54);
    let shapes = dev.shapes();
    for family in [Family::Solo, Family::Warp, Family::Wide] {
        if let Some(shape) = shapes
            .iter()
            .copied()
            .find(|sh| sh.family() == Some(family) && sh.l >= 2)
        {
            eprintln!("checking {shape}");
            check_per_modulus(&dev, &s, &mut rng, shape);
        }
    }
}

#[test]
fn pow_errors() {
    let Some(dev) = device() else { return };
    let s = dev.default_stream();
    let mut rng = Rng::new(55);
    let shape = workhorse(&dev);
    let n = full_modulus(&mut rng, shape);
    let ring = dev.ring(n.clone(), Some(shape)).unwrap();
    let other = dev.ring(rng.odd_ubig(120), Some(shape)).unwrap();
    let a = ring.from_ubig(&s, &[rng.below(&n), rng.below(&n)]).unwrap();
    let (one_of, two_of) = (vec![small(3)], vec![small(3), small(5)]);
    assert!(matches!(
        ring.pow(&s, &a, &one_of),
        Err(Error::LengthMismatch { a: 2, b: 1 })
    ));
    assert!(matches!(
        ring.pow(&s, &a, &[]),
        Err(Error::LengthMismatch { a: 2, b: 0 })
    ));
    let b = other.from_ubig(&s, &[small(1)]).unwrap();
    assert!(matches!(
        ring.pow(&s, &b, &one_of),
        Err(Error::RingMismatch)
    ));
    // the other ring takes the batch it belongs to
    other.pow(&s, &b, &one_of).unwrap();
    ring.pow(&s, &a, &two_of).unwrap();
}

/// The test behind the primality sieve: 2^(n-1) mod n for a batch of
/// candidates, one modulus each, in one power.  The prime passes, and so do
/// the base-2 pseudoprimes 341 and 561 (why BPSW goes on to other tests),
/// on the GPU as on the host.
#[test]
fn fermat_batch() {
    let Some(dev) = device() else { return };
    let s = dev.default_stream();
    let mut rng = Rng::new(56);
    let bits = 512;
    let random = 61;
    let mut ns: Vec<UBig> = (0..random).map(|_| rng.odd_ubig(bits)).collect();
    // 341 = 11 · 31 and 561 = 3 · 11 · 17 pass the Fermat test base 2
    ns.extend([small(341), small(561), prime(&mut rng, bits)]);
    let count = ns.len();
    let exps: Vec<UBig> = ns.iter().map(|n| n - one()).collect();
    let ring = dev.ring_per_modulus(&ns, None).expect("ring");
    let base = ring.from_ubig(&s, &vec![small(2); count]).unwrap();
    let got = ring.pow(&s, &base, &exps).unwrap();
    let got = ring.to_ubig(&s, &got).unwrap();
    let mut passed = 0;
    for (i, g) in got.iter().enumerate() {
        let expected = host::pow_mod(&small(2), &exps[i], &ns[i]) == one();
        assert_eq!(*g == one(), expected, "instance {i}");
        passed += expected as usize;
    }
    for g in &got[random..] {
        assert_eq!(
            *g,
            one(),
            "341, 561 and a prime pass the Fermat test base 2"
        );
    }
    eprintln!(
        "{passed} of {count} odd numbers pass the Fermat test base 2, \
         the same ones on the GPU as on the host"
    );
}
