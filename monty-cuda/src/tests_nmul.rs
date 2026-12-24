//! The transform family on the GPU, against the host: every compiled shape
//! with the edge values of every level, operation by operation; powers as
//! in tests_pow.rs; rings with several moduli, a wave's worth among them;
//! and the errors.

use std::sync::Arc;
use std::time::Instant;

use dashu_int::ops::BitTest;
use dashu_int::UBig;

use crate::buf::{Level, MontgomeryBuf};
use crate::limbs;
use crate::shape::{self, Shape};
use crate::test_util::{inverse, Rng};
use crate::tests_gpu::device;
use crate::tests_ladder::{
    check_montgomery, check_weierstrass, max_bits, monty_ladder, run, same_point, sigma_curve,
    weier_ladder,
};
use crate::tests_pow::{check as check_pow, exponents};
use crate::{CudaStream, Device, Error, LadderInput, MontgomeryRing, Scalar};

fn one() -> UBig {
    UBig::from(1u8)
}

/// An odd number of `bits` bits that the transforms can compute with on
/// `shape`: a random one, moved up by twos until it shares no factor with
/// B^D - 1 (which 3, 5, 17, 257 divide, so half of the random ones do).
fn odd_modulus(rng: &mut Rng, bits: usize, shape: Shape) -> UBig {
    let mut n = rng.odd_ubig(bits);
    while !shape.nmul_coprime(&n) {
        n += UBig::from(2u8);
    }
    assert_eq!(n.bit_len(), bits);
    n
}

/// `count` of the values, taken in a cycle from `at` on.
fn take(vals: &[UBig], at: usize, count: usize) -> Vec<UBig> {
    (0..count)
        .map(|i| vals[(at + i) % vals.len()].clone())
        .collect()
}

/// The values as the buffers hold them: x R mod N.
fn monty(ring: &MontgomeryRing, xs: &[UBig]) -> Vec<UBig> {
    let n = ring.modulus();
    let r_mod = (one() << (32 * ring.limbs())) % n;
    xs.iter().map(|x| x * &r_mod % n).collect()
}

/// What a buffer holds, limb for limb: not reduced.
fn raw(ring: &MontgomeryRing, s: &Arc<CudaStream>, buf: &MontgomeryBuf<'_>) -> Vec<UBig> {
    let n = ring.limbs();
    let words = s
        .clone_dtoh(&buf.data.slice(..buf.len() * n))
        .expect("download");
    words.chunks_exact(n).map(limbs::from_limbs).collect()
}

/// An operation's result: below `below` N and at `level` (None to skip
/// the level), and what it should be, mod N.
fn check(
    ring: &MontgomeryRing,
    s: &Arc<CudaStream>,
    got: Result<MontgomeryBuf<'_>, Error>,
    below: u32,
    level: Option<Level>,
    want: &dyn Fn(usize) -> UBig,
    what: &str,
) {
    let got = got.unwrap_or_else(|e| panic!("{what} on {}: {e}", ring.shape()));
    if let Some(level) = level {
        assert_eq!(got.level(), level, "{what} on {}", ring.shape());
    }
    let raw = raw(ring, s, &got);
    let got = ring.to_ubig(s, &got).expect("download");
    for i in 0..got.len() {
        let n = ring.modulus_of(i);
        assert!(
            raw[i] < n * below,
            "{what}, instance {i}, shape {}: the result is not below {below} N",
            ring.shape()
        );
        let want = want(i) % n;
        assert_eq!(got[i], want, "{what}, instance {i}, shape {}", ring.shape());
    }
}

/// Every operation on every pair of levels, with the edge values of each.
fn check_elementwise(ring: &MontgomeryRing, s: &Arc<CudaStream>, rng: &mut Rng) {
    let n = ring.modulus().clone();
    let count = 7;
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
        (Level::Lazy3, vec![two_n.clone(), &three_n - one()]),
        (Level::Wide4, vec![three_n.clone(), &four_n - one()]),
    ];
    let inv_2_32 = inverse(&(one() << 32), &n);
    let d = 0xffff_fff1u32;
    for (level_a, vals_a) in levels.iter() {
        let xs = take(vals_a, 0, count);
        let a = ring
            .upload_monty(s, &monty(ring, &xs), *level_a)
            .expect("upload");
        let below: Vec<UBig> = xs.iter().map(|x| x % &n).collect();
        check(
            ring,
            s,
            ring.from_ubig(s, &below),
            2,
            Some(Level::Lazy2),
            &|i| below[i].clone(),
            "from_ubig",
        );
        for (lb, (level_b, vals_b)) in levels.iter().enumerate() {
            let ys = take(vals_b, lb + 1, count);
            let b = ring
                .upload_monty(s, &monty(ring, &ys), *level_b)
                .expect("upload");
            // operands at any level
            check(
                ring,
                s,
                ring.mul(s, &a, &b),
                2,
                Some(Level::Lazy2),
                &|i| &xs[i] * &ys[i] % &n,
                "mul",
            );
            check(
                ring,
                s,
                ring.sqr(s, &a),
                2,
                Some(Level::Lazy2),
                &|i| &xs[i] * &xs[i] % &n,
                "sqr",
            );
            check(
                ring,
                s,
                ring.reduce(s, &a),
                1,
                Some(Level::Lazy2),
                &|i| &xs[i] % &n,
                "reduce",
            );
            let zero = ring.is_zero(s, &a).expect("is_zero");
            for i in 0..count {
                assert_eq!(zero[i], &xs[i] % &n == UBig::from(0u8), "is_zero, {i}");
            }
            let bits: Vec<u32> = (0..count).map(|i| (i % 3 == 0) as u32).collect();
            let flags = s.clone_htod(&bits).expect("flags");
            check(
                ring,
                s,
                ring.select(s, &a, &b, &flags),
                4,
                None,
                &|i| {
                    if bits[i] == 1 {
                        xs[i].clone()
                    } else {
                        ys[i].clone()
                    }
                },
                "select",
            );
            // operands below 2 N
            if *level_a == Level::Lazy2 && *level_b == Level::Lazy2 {
                check(
                    ring,
                    s,
                    ring.add(s, &a, &b),
                    4,
                    Some(Level::Wide4),
                    &|i| &xs[i] + &ys[i],
                    "add",
                );
                check(
                    ring,
                    s,
                    ring.sub(s, &a, &b),
                    2,
                    Some(Level::Lazy2),
                    &|i| &xs[i] + &two_n - &ys[i],
                    "sub",
                );
                check(
                    ring,
                    s,
                    ring.dbl(s, &a),
                    4,
                    Some(Level::Wide4),
                    &|i| &xs[i] * 2u32,
                    "dbl",
                );
                check(
                    ring,
                    s,
                    ring.neg(s, &a),
                    2,
                    Some(Level::Lazy2),
                    &|i| &two_n - &xs[i] % &n,
                    "neg",
                );
                check(
                    ring,
                    s,
                    ring.mul_small(s, &a, d),
                    3,
                    Some(Level::Lazy3),
                    &|i| &xs[i] * UBig::from(d) * &inv_2_32,
                    "mul_small",
                );
            }
        }
    }
}

/// Every compiled shape, with a modulus that fills it and a much smaller one.
#[test]
fn nmul_every_shape() {
    let Some(dev) = device() else {
        return;
    };
    let s = dev.default_stream();
    let mut rng = Rng::new(61);
    let shapes = shape::compiled_nmul();
    assert!(!shapes.is_empty());
    for shape in shapes {
        eprintln!("checking {shape:?}");
        let ns = [
            odd_modulus(&mut rng, shape.max_bits(), shape),
            odd_modulus(&mut rng, 1000, shape),
        ];
        for (i, n) in ns.iter().enumerate() {
            let started = Instant::now();
            let ring = dev.ring(n.clone(), Some(shape)).expect("ring");
            if i == 0 {
                eprintln!(
                    "  the ring takes {:?}, capacity {}",
                    started.elapsed(),
                    ring.capacity()
                );
            }
            assert_eq!(ring.shape(), shape);
            check_elementwise(&ring, &s, &mut rng);
        }
    }
}

/// Powers on every compiled shape: bases at every level with the edge
/// values, exponents of every length, as tests_pow.rs does the schoolbook
/// shapes.
#[test]
fn nmul_pow_every_shape() {
    let Some(dev) = device() else {
        return;
    };
    let s = dev.default_stream();
    let mut rng = Rng::new(62);
    for shape in shape::compiled_nmul() {
        eprintln!("checking {shape:?}");
        let n = odd_modulus(&mut rng, shape.max_bits(), shape);
        let ring = dev.ring(n.clone(), Some(shape)).unwrap();
        let count = 16;
        let kinds = exponents(&mut rng, 64);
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
        for (l, (level, vals)) in levels.into_iter().enumerate() {
            let plain = take(&vals, l, count);
            let a = ring
                .upload_monty(&s, &monty(&ring, &plain), level)
                .expect("upload");
            let exps: Vec<UBig> = (0..count)
                .map(|i| kinds[(i + l) % kinds.len()].clone())
                .collect();
            check_pow(
                &ring,
                &s,
                &a,
                &exps,
                &plain,
                &format!("bases at {level:?} on {shape:?}"),
            );
        }
        let plain: Vec<UBig> = (0..count).map(|_| rng.below(&n)).collect();
        let a = ring.from_ubig(&s, &plain).unwrap();
        let exps: Vec<UBig> = (0..count).map(|i| rng.ubig(16 + i % 200)).collect();
        check_pow(
            &ring,
            &s,
            &a,
            &exps,
            &plain,
            "random bases on transform shapes",
        );
    }
}

fn check_per_modulus(
    dev: &Device,
    s: &Arc<CudaStream>,
    rng: &mut Rng,
    shape: Shape,
    moduli: &[UBig],
) {
    let started = Instant::now();
    let ring = dev.ring_per_modulus(moduli, Some(shape)).expect("ring");
    eprintln!(
        "a ring of {} moduli (the largest {} bits) on {shape:?}: {:?} to make, capacity {}",
        moduli.len(),
        moduli.iter().map(|m| m.bit_len()).max().unwrap(),
        started.elapsed(),
        ring.capacity()
    );
    let count = 2 * moduli.len() + 3;
    let len = count.min(ring.capacity());
    assert!(len > moduli.len(), "the batch has to wrap the moduli");
    let of = |i: usize| &moduli[i % moduli.len()];
    // every operation with the instance's own modulus
    let xs: Vec<UBig> = (0..len).map(|i| rng.below(of(i))).collect();
    let ys: Vec<UBig> = (0..len).map(|i| rng.below(of(i))).collect();
    let a = ring.from_ubig(s, &xs).expect("upload");
    let b = ring.from_ubig(s, &ys).expect("upload");
    check(
        &ring,
        s,
        ring.mul(s, &a, &b),
        2,
        Some(Level::Lazy2),
        &|i| &xs[i] * &ys[i],
        "mul, per-instance moduli",
    );
    check(
        &ring,
        s,
        ring.add(s, &a, &b),
        4,
        Some(Level::Wide4),
        &|i| &xs[i] + &ys[i],
        "add, per-instance moduli",
    );
    check(
        &ring,
        s,
        ring.sub(s, &a, &b),
        2,
        Some(Level::Lazy2),
        &|i| &xs[i] + of(i) * 4u32 - &ys[i],
        "sub, per-instance moduli",
    );
    check(
        &ring,
        s,
        ring.reduce(s, &a),
        1,
        Some(Level::Lazy2),
        &|i| xs[i].clone(),
        "reduce, per-instance moduli",
    );
    let zero = ring
        .is_zero(s, &ring.sub(s, &a, &a).unwrap())
        .expect("is_zero");
    assert!(zero.iter().all(|z| *z));
    let exps: Vec<UBig> = (0..len).map(|i| rng.ubig(96 + i % 64)).collect();
    check_pow(&ring, s, &a, &exps, &xs, "per-instance moduli");
}

/// Rings with several moduli: every operation with the instance's own
/// modulus, on the largest digit size of every transform length; then a
/// wave's worth of moduli of 32768 bits, and how long the ring takes.
#[test]
fn nmul_with_per_instance_moduli() {
    let Some(dev) = device() else {
        return;
    };
    let s = dev.default_stream();
    let mut rng = Rng::new(63);
    for lg in shape::nmul_lgs() {
        let shape = Shape::nmul(lg, (53 - lg) / 2);
        let full = shape.max_bits();
        let moduli = [
            odd_modulus(&mut rng, full, shape),
            odd_modulus(&mut rng, full * 2 / 3, shape),
            odd_modulus(&mut rng, 1000, shape),
            odd_modulus(&mut rng, full / 2, shape),
        ];
        check_per_modulus(&dev, &s, &mut rng, shape, &moduli);
    }
    let shape = shape::suggest_nmul(32768).expect("a shape for 32768 bits");
    let moduli: Vec<UBig> = (0..192)
        .map(|_| odd_modulus(&mut rng, 32768, shape))
        .collect();
    check_per_modulus(&dev, &s, &mut rng, shape, &moduli);
}

/// A batch with one modulus repeated (the square roots' batch: every
/// element modulo the same n): its constants are computed once, and every
/// instance still takes the modulus of its entry.
#[test]
fn nmul_with_repeated_moduli() {
    let Some(dev) = device() else {
        return;
    };
    let s = dev.default_stream();
    let mut rng = Rng::new(66);
    let shape = shape::suggest_nmul(16384).expect("a shape for 16384 bits");
    let one = odd_modulus(&mut rng, 16384, shape);
    let other = odd_modulus(&mut rng, 16384, shape);
    // the repeats in a pattern, so that the entries wrap them
    let moduli: Vec<UBig> = [0, 0, 1, 0, 1, 1]
        .into_iter()
        .map(|i| if i == 0 { one.clone() } else { other.clone() })
        .collect();
    check_per_modulus(&dev, &s, &mut rng, shape, &moduli);
}

/// The opened digit sizes of lg = 12 (b = 12 to 15): the arithmetic and the
/// powers agree with the host at the band's operand sizes -- a full-width
/// modulus is the worst case of the quotient estimates, and the full-size
/// exponents the longest chains of powers.
#[test]
fn nmul_at_the_band() {
    let Some(dev) = device() else { return };
    let s = dev.default_stream();
    let mut rng = Rng::new(67);
    for b in 12u32..=15 {
        let shape = Shape::nmul(12, b);
        let full = shape.max_bits();
        let moduli = [
            odd_modulus(&mut rng, full, shape),
            odd_modulus(&mut rng, full * 3 / 4, shape),
            odd_modulus(&mut rng, 1000, shape),
            odd_modulus(&mut rng, full / 2, shape),
        ];
        let ring = dev.ring_per_modulus(&moduli, Some(shape)).expect("ring");
        let count = 2 * moduli.len() + 3;
        let len = count.min(ring.capacity()).max(moduli.len());
        let of = |i: usize| &moduli[i % moduli.len()];
        let xs: Vec<UBig> = (0..len).map(|i| rng.below(of(i))).collect();
        let ys: Vec<UBig> = (0..len).map(|i| rng.below(of(i))).collect();
        let a = ring.from_ubig(&s, &xs).expect("upload");
        let b = ring.from_ubig(&s, &ys).expect("upload");
        check(
            &ring,
            &s,
            ring.mul(&s, &a, &b),
            2,
            Some(Level::Lazy2),
            &|i| &xs[i] * &ys[i],
            "mul, the band",
        );
        let exps: Vec<UBig> = (0..len).map(|i| rng.ubig(96 + i % 64)).collect();
        check_pow(&ring, &s, &a, &exps, &xs, "pow, the band");
        // the full-size exponents: the longest chains the shape runs
        let exps_full: Vec<UBig> = (0..len).map(|_| rng.below_pow2(full - 16)).collect();
        check_pow(&ring, &s, &a, &exps_full, &xs, "pow of full exponents, the band");
    }
}

#[test]
fn nmul_errors() {
    let Some(dev) = device() else {
        return;
    };
    let s = dev.default_stream();
    let mut rng = Rng::new(64);
    let shape = shape::suggest_nmul(16384).expect("a shape for 16384 bits");
    let (lg, b) = (shape.nmul_lg(), shape.nmul_b());
    // a modulus with B - 1 in it, a factor of B^D - 1
    let factor = (one() << b as usize) - one();
    let n = factor * rng.odd_ubig(shape.max_bits() - b as usize);
    assert!(matches!(
        dev.ring(n.clone(), Some(shape)),
        Err(Error::TransformNotCoprime { bits }) if bits == n.bit_len()
    ));
    assert!(matches!(
        dev.ring_per_modulus(&[odd_modulus(&mut rng, 16384, shape), n], Some(shape)),
        Err(Error::TransformNotCoprime { .. })
    ));
    // below four digits (89 divides no B^D - 1: the order of 2 mod 89 is
    // 11), and more than the shape holds
    assert!(matches!(
        dev.ring(UBig::from(89u8), Some(shape)),
        Err(Error::ModulusTooSmall { bits: 7, .. })
    ));
    let n = rng.odd_ubig(shape.max_bits() + 1);
    assert!(matches!(
        dev.ring(n, Some(shape)),
        Err(Error::ModulusTooLarge { .. })
    ));
    assert!(matches!(
        dev.ring(UBig::from(2u8), Some(shape)),
        Err(Error::EvenModulus)
    ));
    // a digit size out of range, or a transform length the build has not
    for shape in [Shape::nmul(lg, (53 - lg) / 2 + 1), Shape::nmul(9, 14)] {
        if !shape::nmul_lgs().contains(&shape.nmul_lg()) || !shape::is_compiled(shape) {
            assert!(matches!(
                dev.ring(rng.odd_ubig(1000), Some(shape)),
                Err(Error::ShapeUnavailable { .. })
            ));
        }
    }
    // the family's ladders are in the build or not, as the others'
    let ring = dev
        .ring(odd_modulus(&mut rng, 16384, shape), Some(shape))
        .unwrap();
    let k = rng.ubig(64);
    if shape::has_ladders(shape) {
        assert!(ring.ladder_capacity().unwrap() > 0);
        ring.ladder(
            &s,
            &LadderInput::Suyama {
                sigmas: &[6, 8, 10],
            },
            &Scalar::Shared(&k),
            0..k.bit_len() as u64,
        )
        .unwrap();
    } else {
        assert!(matches!(
            ring.ladder(
                &s,
                &LadderInput::Suyama {
                    sigmas: &[6, 8, 10]
                },
                &Scalar::Shared(&k),
                0..k.bit_len() as u64
            ),
            Err(Error::LadderUnavailable { .. })
        ));
        assert!(matches!(
            ring.ladder_capacity(),
            Err(Error::LadderUnavailable { .. })
        ));
    }
    // a power with each instance's modulus is the host's (a prime of this
    // size would take the host minutes to find: odd numbers will do)
    let ns = [
        odd_modulus(&mut rng, 16384, shape),
        odd_modulus(&mut rng, 16000, shape),
    ];
    let exps: Vec<UBig> = (0..ns.len()).map(|i| rng.ubig(100 + i * 7)).collect();
    let ring = dev.ring_per_modulus(&ns, Some(shape)).unwrap();
    let base = ring
        .from_ubig(&s, &vec![UBig::from(2u32); ns.len()])
        .unwrap();
    let got = ring.pow(&s, &base, &exps).unwrap();
    let got = ring.to_ubig(&s, &got).unwrap();
    for (i, g) in got.iter().enumerate() {
        assert_eq!(
            *g,
            crate::host::pow_mod(&UBig::from(2u32), &exps[i], &ns[i]),
            "instance {i}"
        );
    }
}

/// Scalars for a ladder test: the edge values, then random ones of `bits`
/// bits.
fn scalars(rng: &mut Rng, bits: usize, count: usize) -> Vec<UBig> {
    (0..count)
        .map(|i| match i % 8 {
            0 => UBig::from(0u8),
            1 => one(),
            2 => UBig::from(2u32),
            3 => (one() << 32) + UBig::from(5u32),
            4 => (one() << 37) - one(),
            _ => rng.below_pow2(bits) + UBig::from(2u32),
        })
        .collect()
}

fn random_curves(rng: &mut Rng, n: &UBig, count: usize) -> Vec<(UBig, UBig, UBig)> {
    (0..count)
        .map(|i| {
            if i + 1 < count {
                (rng.below(n), rng.below(n), rng.below(n))
            } else {
                (UBig::from(0u8), UBig::from(0u8), UBig::from(0u8))
            }
        })
        .collect()
}

/// Both ladders on the edge digit sizes of every transform length the
/// build has ladder kernels for, against the host references of
/// tests_ladder.rs (scalars of many lengths among one batch, a shared
/// scalar, a window of a scalar); then rings with per-instance moduli,
/// a batch that wraps them.
#[test]
fn nmul_ladders() {
    let Some(dev) = device() else {
        return;
    };
    let s = dev.default_stream();
    let mut rng = Rng::new(66);
    let edges: Vec<Shape> = shape::nmul_lgs()
        .into_iter()
        .flat_map(|lg| {
            let range = shape::nmul_b_range(lg);
            [*range.start(), *range.end()].map(|b| Shape::nmul(lg, b))
        })
        .collect();
    let with: Vec<Shape> = edges
        .into_iter()
        .filter(|&shape| shape::has_ladders(shape))
        .collect();
    if with.is_empty() {
        eprintln!("no transform shape has ladder kernels in this build");
        return;
    }
    for shape in with {
        eprintln!("checking {shape}");
        let n = odd_modulus(&mut rng, shape.max_bits(), shape);
        let ring = dev.ring(n.clone(), Some(shape)).unwrap();
        assert!(ring.ladder_capacity().unwrap() > 0);
        // the host's references are the slower the larger the numbers
        let (kbits, count) = if shape.max_bits() > 43_036 {
            (96, 4)
        } else {
            (200, 5)
        };
        let ks = scalars(&mut rng, kbits, count);
        let sigmas: Vec<u32> = (0..count)
            .map(|i| [6u32, 8, 10, 11, 9][i % 5] + (i / 5) as u32 * 64)
            .collect();
        check_montgomery(&ring, &s, &n, &sigmas, &ks, "the transform family's");
        let curves = random_curves(&mut rng, &n, count);
        check_weierstrass(&ring, &s, &n, &curves, &ks, "the transform family's");
        // a shared scalar
        let k = rng.below_pow2(kbits) + UBig::from(2u32);
        check_weierstrass(
            &ring,
            &s,
            &n,
            &curves,
            &vec![k.clone(); count],
            "the transform family's, shared scalar",
        );
        // and a window of one: bits 10 and up
        let (x0s, a24s): (Vec<UBig>, Vec<UBig>) = sigmas
            .iter()
            .map(|&g| sigma_curve(g, &n))
            .collect::<Vec<_>>()
            .into_iter()
            .unzip();
        let k = rng.below_pow2(kbits) + UBig::from(2u32);
        let (got_x, got_z) = run(
            &ring,
            &s,
            &LadderInput::Montgomery {
                x0: &x0s,
                a24: &a24s,
            },
            &Scalar::Shared(&k),
            10..max_bits(std::slice::from_ref(&k)),
        );
        let k = &k >> 10;
        for i in 0..count {
            let (ex, ez) = monty_ladder(&x0s[i], &a24s[i], &k, &n);
            assert!(
                same_point(&got_x[i], &got_z[i], &ex, &ez, &n),
                "a window of a scalar, instance {i}, shape {shape}"
            );
        }
    }
    // per-instance moduli, the largest digit size of every length: a batch
    // that wraps three moduli of different sizes
    for lg in shape::nmul_lgs() {
        let shape = Shape::nmul(lg, (53 - lg) / 2);
        if !shape::has_ladders(shape) {
            continue;
        }
        let full = shape.max_bits();
        let moduli = [full, 1000, full * 2 / 3].map(|bits| odd_modulus(&mut rng, bits, shape));
        let ring = dev.ring_per_modulus(&moduli, Some(shape)).unwrap();
        eprintln!(
            "checking {shape} with per-instance moduli: ladder capacity {}",
            ring.ladder_capacity().unwrap()
        );
        let count = 2 * moduli.len() + 3;
        let ks = scalars(&mut rng, 150, count);
        let of = |i: usize| &moduli[i % moduli.len()];
        let sigmas: Vec<u32> = (0..count).map(|i| 6 + i as u32 * 2).collect();
        let (x0s, a24s): (Vec<UBig>, Vec<UBig>) = (0..count)
            .map(|i| sigma_curve(sigmas[i], of(i)))
            .collect::<Vec<_>>()
            .into_iter()
            .unzip();
        let (got_x, got_z) = run(
            &ring,
            &s,
            &LadderInput::Suyama { sigmas: &sigmas },
            &Scalar::PerInstance(&ks),
            0..max_bits(&ks),
        );
        for i in 0..count {
            let n = of(i);
            let (ex, ez) = monty_ladder(&x0s[i], &a24s[i], &ks[i], n);
            assert!(
                same_point(&got_x[i], &got_z[i], &ex, &ez, n),
                "the transform family's by sigmas, per-instance moduli, instance {i}, shape {shape}"
            );
        }
        let (mut as_, mut bs, mut xs) = (
            Vec::with_capacity(count),
            Vec::with_capacity(count),
            Vec::with_capacity(count),
        );
        for i in 0..count {
            as_.push(rng.below(of(i)));
            bs.push(rng.below(of(i)));
            xs.push(rng.below(of(i)));
        }
        let (got_x, got_z) = run(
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
            let n = of(i);
            let (ex, ez) = weier_ladder(&xs[i], &as_[i], &bs[i], &ks[i], n);
            assert!(
                same_point(&got_x[i], &got_z[i], &ex, &ez, n),
                "the transform family's Weierstrass, per-instance moduli, instance {i}, shape {shape}"
            );
        }
    }
}

/// Nothing to do with the family but worth a number: what the host spends
/// on the constants of a ring, which the bench sets against the GPU's time.
#[test]
fn nmul_ring_creation_time() {
    let Some(dev) = device() else {
        return;
    };
    let mut rng = Rng::new(65);
    for bits in [16384, 32768, 65536] {
        let shape = shape::suggest_nmul(bits).expect("a shape");
        let n = odd_modulus(&mut rng, bits, shape);
        let started = Instant::now();
        let _ring = dev.ring(n, Some(shape)).expect("ring");
        let one_modulus = started.elapsed();
        let moduli: Vec<UBig> = (0..48)
            .map(|_| odd_modulus(&mut rng, bits, shape))
            .collect();
        let started = Instant::now();
        let ring = dev.ring_per_modulus(&moduli, Some(shape)).expect("ring");
        eprintln!(
            "{bits} bits on {shape:?}: one modulus {one_modulus:?}, 48 moduli {:?} (capacity {})",
            started.elapsed(),
            ring.capacity()
        );
    }
}
