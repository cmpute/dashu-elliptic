//! Tests on the GPU.  They run only with `DASHU_MONTY_CUDA_TEST_GPU=1`
//! (`DASHU_MONTY_CUDA_TEST_DEVICE` picks the GPU); otherwise each one
//! returns at once.  They live in the crate to reach the frames and the
//! launch path, which the public API does not show.

use cudarc::driver::{CudaSlice, DevicePtr};
use dashu_int::ops::BitTest;
use std::sync::Arc;

use crate::limbs;
use crate::CudaStream;

use crate::buf::{Level, MontgomeryBuf};
use crate::ring::neg_inverse_mod_2_32;
use crate::shape::Shape;
use crate::sys::Frame;
use crate::sys::Op;
use crate::test_util::{inverse, Rng};
use crate::{Device, Error, MontgomeryRing, UBig};

pub(crate) fn device() -> Option<Device> {
    if std::env::var_os("DASHU_MONTY_CUDA_TEST_GPU").is_none() {
        eprintln!("GPU tests skipped: set DASHU_MONTY_CUDA_TEST_GPU=1 to run them");
        return None;
    }
    let ordinal: usize = std::env::var("DASHU_MONTY_CUDA_TEST_DEVICE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    Some(Device::new(ordinal).expect("open the device"))
}

/// The values at each level that stress the bounds: multiples of N and just
/// below the next one.
fn adversarial(n: &UBig) -> [Vec<UBig>; 3] {
    let one = UBig::from(1u8);
    let k = |times: u32| n.clone() * UBig::from(times);
    let two = k(2);
    let three = k(3);
    let four = k(4);
    [
        vec![
            UBig::from(0u8),
            one.clone(),
            n.clone() - one.clone(),
            n.clone(),
            two.clone() - one.clone(),
        ],
        vec![two.clone(), three.clone() - one.clone()],
        vec![three, four - one],
    ]
}

/// A ring whose modulus fills the shape: 2^(32n - 4) - 1.
fn full_ring(dev: &Device, shape: Shape) -> MontgomeryRing {
    let n = shape.limbs();
    dev.ring(
        (UBig::from(1u8) << (32 * n - 4)) - UBig::from(1u8),
        Some(shape),
    )
    .expect("ring")
}

/// Downloads and compares every instance.
fn expect(
    ring: &MontgomeryRing,
    s: &std::sync::Arc<crate::CudaStream>,
    got: &MontgomeryBuf<'_>,
    want: impl Fn(usize) -> UBig,
    what: &str,
) {
    let out = ring.to_ubig(s, got).expect("download");
    for (i, g) in out.iter().enumerate() {
        assert_eq!(
            *g,
            want(i),
            "{what}, instance {i}, shape {}, modulus {} bits",
            ring.shape(),
            ring.modulus().bit_len()
        );
    }
}

/// Checks every operation of one (family, L, TPI) on the adversarial
/// values, with a batch that is not a whole number of blocks.
fn check_shape(dev: &Device, shape: Shape) {
    let s = dev.default_stream();
    let ring = full_ring(dev, shape);
    let n_mod = ring.modulus().clone();
    let count = 2 * shape.instances_per_block() + 3;
    let vals = adversarial(&n_mod);
    let levels = [Level::Lazy2, Level::Lazy3, Level::Wide4];
    let bufs: Vec<MontgomeryBuf<'_>> = levels
        .iter()
        .zip(&vals)
        .map(|(level, xs)| {
            let batch: Vec<UBig> = (0..count).map(|i| xs[i % xs.len()].clone()).collect();
            ring.upload_monty(&s, &batch, *level).expect("upload")
        })
        .collect();
    let val = |l: usize, i: usize| vals[l][i % vals[l].len()].clone();
    // the values are in Montgomery form: v on the device stands for v / R
    let bits_r = 32 * shape.limbs();
    let r_inv = inverse(&(UBig::from(1u8) << bits_r), &n_mod);
    let r_inv2 = &r_inv * &r_inv % &n_mod;
    let r32_inv = inverse(&(UBig::from(1u8) << (bits_r + 32)), &n_mod);
    let t = |x: &UBig| x * &r_inv % &n_mod;

    // mul, sqr, reduce and is_zero take every level
    for (la, a) in bufs.iter().enumerate() {
        let got = ring.sqr(&s, a).expect("sqr");
        expect(
            &ring,
            &s,
            &got,
            |i| val(la, i) * val(la, i) * &r_inv2 % &n_mod,
            "sqr",
        );
        for (lb, b) in bufs.iter().enumerate() {
            let got = ring.mul(&s, a, b).expect("mul");
            expect(
                &ring,
                &s,
                &got,
                |i| val(la, i) * val(lb, i) * &r_inv2 % &n_mod,
                "mul",
            );
        }
        let got = ring.reduce(&s, a).expect("reduce");
        expect(&ring, &s, &got, |i| t(&val(la, i)), "reduce");
        let zero = ring.is_zero(&s, a).expect("is_zero");
        for (i, z) in zero.iter().enumerate() {
            assert_eq!(
                *z,
                val(la, i) % &n_mod == UBig::from(0u8),
                "is_zero, instance {i}, shape {shape}"
            );
        }
    }

    // the operations that need Lazy2 operands: a, and b with other values
    let rot = vals[0].len();
    let b = ring
        .upload_monty(
            &s,
            &(0..count)
                .map(|i| vals[0][(i + 2) % rot].clone())
                .collect::<Vec<_>>(),
            Level::Lazy2,
        )
        .expect("upload");
    let (a, a3, a4) = (&bufs[0], &bufs[1], &bufs[2]);
    let (x, y, x3, x4) = (
        |i: usize| val(0, i),
        |i: usize| vals[0][(i + 2) % rot].clone(),
        |i: usize| val(1, i),
        |i: usize| val(2, i),
    );
    let two_n = n_mod.clone() * UBig::from(2u32);
    let four_n = n_mod.clone() * UBig::from(4u32);
    let u = |d: u32| UBig::from(d);
    let got = ring.add(&s, a, &b).expect("add");
    expect(&ring, &s, &got, |i| t(&(x(i) + y(i))), "add");
    let got = ring.sub(&s, a, &b).expect("sub");
    expect(&ring, &s, &got, |i| t(&(x(i) + &two_n - y(i))), "sub");
    let got = ring.dbl(&s, a).expect("dbl");
    expect(&ring, &s, &got, |i| t(&(x(i) + x(i))), "dbl");
    let got = ring.neg(&s, a).expect("neg");
    expect(&ring, &s, &got, |i| t(&(two_n.clone() - x(i))), "neg");
    for d in [1u32, 1000, u32::MAX] {
        let got = ring.mul_small(&s, a, d).expect("mul_small");
        expect(
            &ring,
            &s,
            &got,
            |i| x(i) * u(d) * &r32_inv % &n_mod,
            "mul_small",
        );
    }
    // wider operands are reduced first
    let got = ring.add(&s, a3, a).expect("add");
    expect(&ring, &s, &got, |i| t(&(x3(i) + x(i))), "add of a Lazy3");
    let got = ring.sub(&s, a4, a3).expect("sub");
    expect(
        &ring,
        &s,
        &got,
        |i| t(&(x4(i) + &four_n - x3(i))),
        "sub of a Wide4",
    );
    let got = ring.dbl(&s, a4).expect("dbl");
    expect(&ring, &s, &got, |i| t(&(x4(i) + x4(i))), "dbl of a Wide4");
    let got = ring.neg(&s, a4).expect("neg");
    expect(
        &ring,
        &s,
        &got,
        |i| t(&(four_n.clone() - x4(i))),
        "neg of a Wide4",
    );
    let got = ring.mul_small(&s, a4, 7).expect("mul_small");
    expect(
        &ring,
        &s,
        &got,
        |i| x4(i) * u(7) * &r32_inv % &n_mod,
        "mul_small of a Wide4",
    );
    // select between a Lazy2 and a Wide4 buffer
    let flags = s
        .clone_htod(
            &(0..count)
                .map(|i| u32::from(i % 3 == 0))
                .collect::<Vec<u32>>(),
        )
        .expect("flags");
    let got = ring.select(&s, a4, &b, &flags).expect("select");
    expect(
        &ring,
        &s,
        &got,
        |i| t(&if i % 3 == 0 { x4(i) } else { y(i) }),
        "select",
    );
    let got = ring.select(&s, a, &b, &flags).expect("select");
    expect(
        &ring,
        &s,
        &got,
        |i| t(&if i % 3 == 0 { x(i) } else { y(i) }),
        "select",
    );
}

#[test]
fn smoke_roundtrip() {
    let Some(dev) = device() else { return };
    eprintln!("{dev:?}");
    let s = dev.default_stream();
    let mut rng = Rng::new(1);
    let n = rng.odd_ubig(500);
    let ring = dev.ring(n.clone(), None).expect("ring");
    eprintln!("{ring:?}");
    let xs: Vec<UBig> = (0..300).map(|_| rng.below(&n)).collect();
    let ys: Vec<UBig> = (0..300).map(|_| rng.below(&n)).collect();
    let a = ring.from_ubig(&s, &xs).unwrap();
    let b = ring.from_ubig(&s, &ys).unwrap();
    let c = ring.add(&s, &ring.mul(&s, &a, &b).unwrap(), &a).unwrap();
    assert_eq!(c.level(), Level::Wide4);
    let got = ring.to_ubig(&s, &c).unwrap();
    for i in 0..300 {
        assert_eq!(got[i], (&xs[i] * &ys[i] + &xs[i]) % &n, "instance {i}");
    }
    assert_eq!(ring.to_ubig(&s, &a).unwrap(), xs);
    assert_eq!(a.len(), 300);
    assert!(!a.is_empty());
}

#[test]
fn every_compiled_shape_and_tpi() {
    let Some(dev) = device() else { return };
    let shapes = dev.shapes();
    assert!(!shapes.is_empty());
    for shape in shapes {
        eprintln!("checking {shape}");
        check_shape(&dev, shape);
    }
}

#[test]
fn capacity_is_whole_blocks() {
    let Some(dev) = device() else { return };
    for shape in [Shape::new(1, 2), Shape::new(8, 4), Shape::new(32, 8)] {
        if !crate::shape::is_compiled(shape) {
            continue;
        }
        let mut rng = Rng::new(3);
        let ring = dev
            .ring(rng.odd_ubig(shape.max_bits()), Some(shape))
            .unwrap();
        let capacity = ring.capacity();
        assert!(
            capacity >= shape.instances_per_block(),
            "{shape}: {capacity}"
        );
        assert_eq!(
            capacity % shape.instances_per_block(),
            0,
            "{shape}: {capacity}"
        );
        eprintln!("{shape}: capacity {capacity}");
    }
}

/// A ring made with several moduli, through the public API: every
/// instance computes with its own, the smaller ones padded in the shape of
/// the largest.
#[test]
fn ring_with_per_instance_moduli() {
    let Some(dev) = device() else { return };
    let s = dev.default_stream();
    let mut rng = Rng::new(21);
    for shape in [
        Shape::new(1, 4),
        Shape::new(4, 3),
        Shape::new(32, 2),
        Shape::new(64, 4),
        Shape::new(128, 3),
    ] {
        if crate::shape::is_compiled(shape) {
            check_ring_per_modulus(&dev, &s, &mut rng, shape);
        }
    }
}

fn check_ring_per_modulus(dev: &Device, s: &Arc<CudaStream>, rng: &mut Rng, shape: Shape) {
    use crate::host;
    // odd moduli of different sizes, the largest filling the shape
    let full = shape.max_bits();
    let moduli = [
        rng.odd_ubig(40),
        rng.odd_ubig(full * 2 / 3),
        rng.odd_ubig(full),
        rng.odd_ubig(full / 2 + 10),
    ];
    let m = |i: usize| &moduli[i % moduli.len()];
    let ring = dev.ring_per_modulus(&moduli, Some(shape)).expect("ring");
    assert_eq!(ring.moduli(), moduli);
    for i in 0..2 * moduli.len() + 1 {
        assert_eq!(ring.modulus_of(i), m(i));
    }
    // the one-modulus accessors are for one-modulus rings
    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| { ring.modulus() })).is_err());

    let count = 2 * shape.instances_per_block() + 3;
    // below the instance's modulus, and coprime to it: the moduli are
    // random odd numbers, so composite
    let coprime = |rng: &mut Rng, i: usize| -> UBig {
        loop {
            let x = rng.below(m(i));
            if host::gcd(&x, m(i)) == UBig::ONE {
                break x;
            }
        }
    };
    let xs: Vec<UBig> = (0..count).map(|i| coprime(rng, i)).collect();
    let ys: Vec<UBig> = (0..count).map(|i| coprime(rng, i)).collect();
    let a = ring.from_ubig(s, &xs).expect("upload");
    let b = ring.from_ubig(s, &ys).expect("upload");
    let check = |what: &str, got: Vec<UBig>, want: &dyn Fn(usize) -> UBig| {
        for (i, g) in got.iter().enumerate() {
            assert_eq!(*g, want(i), "{what}, instance {i}, shape {shape}");
        }
    };
    check("round trip", ring.to_ubig(s, &a).expect("download"), &|i| {
        xs[i].clone()
    });
    check(
        "mul",
        ring.to_ubig(s, &ring.mul(s, &a, &b).expect("mul"))
            .expect("download"),
        &|i| &xs[i] * &ys[i] % m(i),
    );
    check(
        "sqr",
        ring.to_ubig(s, &ring.sqr(s, &a).expect("sqr"))
            .expect("download"),
        &|i| &xs[i] * &xs[i] % m(i),
    );
    check(
        "add",
        ring.to_ubig(s, &ring.add(s, &a, &b).expect("add"))
            .expect("download"),
        &|i| (&xs[i] + &ys[i]) % m(i),
    );
    check(
        "sub",
        ring.to_ubig(s, &ring.sub(s, &a, &b).expect("sub"))
            .expect("download"),
        &|i| (&xs[i] + m(i) - &ys[i]) % m(i),
    );
    check(
        "dbl",
        ring.to_ubig(s, &ring.dbl(s, &a).expect("dbl"))
            .expect("download"),
        &|i| &xs[i] * 2u32 % m(i),
    );
    check(
        "neg",
        ring.to_ubig(s, &ring.neg(s, &a).expect("neg"))
            .expect("download"),
        &|i| (m(i) - &xs[i]) % m(i),
    );
    check(
        "mul_small",
        ring.to_ubig(s, &ring.mul_small(s, &a, 0xDEAD_BEEF).expect("mul_small"))
            .expect("download"),
        // a · d / 2^32 mod N
        &|i| &xs[i] * 0xDEAD_BEEFu32 * inverse(&(UBig::from(1u8) << 32), m(i)) % m(i),
    );
    check(
        "reduce",
        ring.to_ubig(s, &ring.reduce(s, &a).expect("reduce"))
            .expect("download"),
        &|i| xs[i].clone(),
    );
    // is_zero sees zero on every modulus, and nothing else
    let zeros = ring.zeros(s, count).expect("zeros");
    assert!(ring.is_zero(s, &zeros).expect("is_zero").iter().all(|z| *z));
    assert!(!ring.is_zero(s, &a).expect("is_zero").iter().any(|z| *z));
    // select takes by a flag
    let flags: Vec<u32> = (0..count).map(|i| (i % 2) as u32).collect();
    let flags = s.clone_htod(&flags).expect("flags");
    let got = ring
        .to_ubig(s, &ring.select(s, &a, &b, &flags).expect("select"))
        .expect("download");
    check("select", got, &|i| {
        if i % 2 == 1 {
            xs[i].clone()
        } else {
            ys[i].clone()
        }
    });
    // and the three that go through the host
    let exps: Vec<UBig> = (0..count).map(|_| rng.ubig(64)).collect();
    check(
        "pow",
        ring.to_ubig(s, &ring.pow(s, &a, &exps).expect("pow"))
            .expect("download"),
        &|i| host::pow_mod(&xs[i], &exps[i], m(i)),
    );
    let (inverses, failed) = ring.inv(s, &a).expect("inv");
    assert!(failed.iter().all(|f| !*f));
    check("inv", ring.to_ubig(s, &inverses).expect("download"), &|i| {
        host::invert_mod(&xs[i], m(i)).expect("invertible")
    });
    for (i, g) in ring.gcd(s, &a).expect("gcd").iter().enumerate() {
        assert_eq!(*g, UBig::ONE, "gcd, instance {i}, shape {shape}");
    }
}

/// The errors of a ring with several moduli.
#[test]
fn per_modulus_errors() {
    let Some(dev) = device() else { return };
    let s = dev.default_stream();
    let mut rng = Rng::new(22);
    let shape = Shape::new(4, 3);
    if !crate::shape::is_compiled(shape) {
        return;
    }
    let max_bits = shape.max_bits();
    let (small, big) = (rng.odd_ubig(100), rng.odd_ubig(max_bits));
    let full = (UBig::from(1u8) << max_bits) - UBig::from(1u8);
    assert!(matches!(
        dev.ring_per_modulus(&[], Some(shape)),
        Err(Error::EmptyBatch)
    ));
    assert!(matches!(
        dev.ring_per_modulus(&[small.clone(), UBig::from(10u32)], Some(shape)),
        Err(Error::EvenModulus)
    ));
    // one bit more than the shape holds (and odd)
    let over = (UBig::from(1u8) << (max_bits + 1)) + UBig::from(1u8);
    assert!(matches!(
        dev.ring_per_modulus(&[small.clone(), over], Some(shape)),
        Err(Error::ModulusTooLarge { .. })
    ));
    assert!(matches!(
        dev.ring_per_modulus(std::slice::from_ref(&small), Some(Shape::new(3, 5))),
        Err(Error::ShapeUnavailable { .. })
    ));
    // more moduli than the ring holds constants for: refused at once, so
    // that the caller splits the batch in waves (not at the first operation,
    // when the ring is already built)
    let capacity = dev
        .ring(small.clone(), Some(shape))
        .expect("ring")
        .capacity();
    let too_many: Vec<UBig> = (0..=capacity).map(|_| rng.odd_ubig(100)).collect();
    assert!(matches!(
        dev.ring_per_modulus(&too_many, Some(shape)),
        Err(Error::BatchTooLarge { .. })
    ));
    // one modulus is a ring like any other, with the shared constants
    let one = dev
        .ring_per_modulus(std::slice::from_ref(&small), None)
        .expect("ring");
    assert_eq!(one.moduli(), std::slice::from_ref(&small));
    assert_eq!(one.modulus(), &small);
    let xs = vec![rng.below(&small); 5];
    let buf = one.from_ubig(&s, &xs).expect("upload");
    assert_eq!(one.to_ubig(&s, &buf).expect("download"), xs);

    // several: the batch cannot outrun the moduli the device holds
    let moduli = [big, full, small.clone()];
    let ring = dev.ring_per_modulus(&moduli, Some(shape)).expect("ring");
    assert_eq!(ring.moduli(), moduli);
    let capacity = ring.capacity();
    assert!(matches!(
        ring.zeros(&s, capacity + shape.instances_per_block()),
        Err(Error::BatchTooLarge { .. })
    ));
    let too_many = vec![UBig::from(1u8); capacity + shape.instances_per_block()];
    assert!(matches!(
        ring.from_ubig(&s, &too_many),
        Err(Error::BatchTooLarge { .. })
    ));
    // a value is checked against its own instance's modulus: 2^150 is fine
    // for the two large ones and not for the third, which is `small`
    let value = UBig::from(1u8) << 150;
    assert!(ring.from_ubig(&s, &[value.clone(), value.clone()]).is_ok());
    assert!(matches!(
        ring.from_ubig(&s, &[value.clone(), value.clone(), value]),
        Err(Error::ValueNotReduced { index: 2 })
    ));
}

/// A batch whose instances have a modulus each: frames with n_shared = 0,
/// launched directly.  (The public API has no such ring yet; the kernel ABI
/// reserves it.)  Every kernel gets the same batch, over three blocks that
/// are not all used.
#[test]
fn frame_with_per_instance_moduli() {
    let Some(dev) = device() else { return };
    let s = dev.default_stream();
    let mut rng = Rng::new(11);
    for shape in [
        Shape::new(1, 4),
        Shape::new(4, 3),
        Shape::new(32, 2),
        Shape::new(64, 4),
        Shape::new(128, 3),
    ] {
        if crate::shape::is_compiled(shape) {
            check_per_instance(&dev, &s, &mut rng, shape);
        }
    }
}

fn check_per_instance(dev: &Device, s: &Arc<CudaStream>, rng: &mut Rng, shape: Shape) {
    use crate::ring::{LIN_ADD, LIN_DBL, LIN_NEG, LIN_SUB, REDUCE_PLAIN};
    // the ring only lends the context and the kernels of the shape
    let ring = dev.ring(UBig::from(3u8), Some(shape)).unwrap();
    let n = shape.limbs();
    let count = 2 * shape.instances_per_block() + 3;
    let padded = shape.pad(count);
    // one modulus per instance, each using a different number of limbs
    let moduli: Vec<UBig> = (0..count)
        .map(|i| rng.odd_ubig(32 * (1 + i % n) - 4))
        .collect();
    let mut xs = Vec::with_capacity(count);
    let mut ys = Vec::with_capacity(count);
    for (i, m) in moduli.iter().enumerate() {
        // x = 0 in the first instance: is_zero has a zero to find
        xs.push(if i == 0 {
            UBig::from(0u8)
        } else {
            rng.below(m)
        });
        ys.push(rng.below(m));
    }
    let put = |i: usize, x: &UBig, out: &mut [u32]| {
        let at = i * n;
        limbs::to_limbs(x, &mut out[at..at + n]);
    };
    // the padding repeats the moduli, so that it stays valid
    let mut h_n = vec![0u32; padded * n];
    let mut h_np0 = vec![0u32; padded];
    let mut h_a = vec![0u32; padded * n];
    let mut h_b = vec![0u32; padded * n];
    let mut h_w = vec![0u32; padded * n];
    for i in 0..padded {
        let m = &moduli[i % count];
        put(i, m, &mut h_n);
        h_np0[i] = neg_inverse_mod_2_32(m.as_words()[0] as u32);
    }
    for i in 0..count {
        put(i, &xs[i], &mut h_a);
        put(i, &ys[i], &mut h_b);
        // x + k N for k = 0..3: one value of every level
        let w = &xs[i] + moduli[i].clone() * UBig::from(i as u32 % 4);
        put(i, &w, &mut h_w);
    }
    let d_n = s.clone_htod(&h_n).unwrap();
    let d_np0 = s.clone_htod(&h_np0).unwrap();
    let d_a = s.clone_htod(&h_a).unwrap();
    let d_b = s.clone_htod(&h_b).unwrap();
    let d_w = s.clone_htod(&h_w).unwrap();
    let d_r = s.alloc_zeros::<u32>(padded * n).unwrap();
    let d_f = s.alloc_zeros::<u32>(padded).unwrap();
    let base = Frame {
        n: d_n.device_ptr(s).0,
        np0: d_np0.device_ptr(s).0,
        limbs: n as u32,
        count: count as u32,
        a: 0,
        b: 0,
        flags: 0,
        r: 0,
        d: 0,
        n_shared: 0,
        bcast: 0,
    };
    let run = |op: Op, frame: &Frame| {
        crate::sys::launch(
            ring.context(),
            s,
            ring.funcs().get(op).unwrap(),
            frame,
            None,
            shape.tpi,
            (padded / shape.instances_per_block()) as u32,
        )
        .unwrap();
    };
    let download = |d: &CudaSlice<u32>| -> Vec<UBig> {
        s.synchronize().unwrap();
        let words = s.clone_dtoh(&d.slice(..count * n)).unwrap();
        words.chunks_exact(n).map(limbs::from_limbs).collect()
    };
    let check = |what: &str, got: Vec<UBig>, want: Vec<UBig>| {
        for i in 0..count {
            assert_eq!(
                &got[i] % &moduli[i],
                &want[i] % &moduli[i],
                "{what}, instance {i}, shape {shape}"
            );
        }
    };
    let each = |f: &dyn Fn(usize) -> UBig| -> Vec<UBig> { (0..count).map(f).collect() };
    // mul: x * y / R mod N_i
    let mut f = base;
    f.a = d_a.device_ptr(s).0;
    f.b = d_b.device_ptr(s).0;
    f.r = d_r.device_ptr(s).0;
    run(Op::Mul, &f);
    let want = each(&|i| {
        let r_inv = inverse(&(UBig::from(1u8) << (32 * n)), &moduli[i]);
        &xs[i] * &ys[i] * r_inv
    });
    check("mul", download(&d_r), want);

    let lin = |code: u32, what: &str, want: Vec<UBig>| {
        let mut f = base;
        f.a = d_a.device_ptr(s).0;
        f.b = if code == LIN_DBL || code == LIN_NEG {
            0
        } else {
            d_b.device_ptr(s).0
        };
        f.r = d_r.device_ptr(s).0;
        f.d = code;
        run(Op::Lin, &f);
        check(what, download(&d_r), want);
    };
    lin(LIN_ADD, "add", each(&|i| &xs[i] + &ys[i]));
    lin(LIN_SUB, "sub", each(&|i| &xs[i] + &moduli[i] - &ys[i]));
    lin(LIN_DBL, "dbl", each(&|i| &xs[i] + &xs[i]));
    lin(LIN_NEG, "neg", each(&|i| &moduli[i] - &xs[i]));

    // mul_small: x * d / 2^32 mod N_i
    let mut f = base;
    f.a = d_a.device_ptr(s).0;
    f.r = d_r.device_ptr(s).0;
    f.d = 0xdead_beef;
    run(Op::MulSmall, &f);
    let want = each(&|i| {
        let inv = inverse(&(UBig::from(1u8) << 32), &moduli[i]);
        &xs[i] * UBig::from(0xdead_beefu32) * inv
    });
    check("mul_small", download(&d_r), want);

    // reduce of x + k N (k = 0..3), with the zero flags
    let mut f = base;
    f.a = d_w.device_ptr(s).0;
    f.r = d_r.device_ptr(s).0;
    f.flags = d_f.device_ptr(s).0;
    f.d = REDUCE_PLAIN;
    run(Op::Reduce, &f);
    check("reduce", download(&d_r), xs.clone());
    let flags = s.clone_dtoh(&d_f.slice(..count)).unwrap();
    for (i, flag) in flags.iter().enumerate() {
        assert_eq!(
            *flag,
            u32::from(i == 0),
            "zero flag, instance {i}, shape {shape}"
        );
    }
}

/// Batches of every kind of length (one instance, less than a block, not a
/// whole number of blocks, far more than a block), through a chain that
/// passes every level and makes the library reduce on its own.
#[test]
fn batch_lengths_and_levels() {
    let Some(dev) = device() else { return };
    let s = dev.default_stream();
    let mut rng = Rng::new(5);
    let shape = Shape::new(4, 8);
    let n = rng.odd_ubig(700);
    let ring = dev.ring(n.clone(), Some(shape)).unwrap();
    assert_eq!(shape.instances_per_block(), 32);
    for len in [1, 2, 31, 32, 33, 100, 3 * 32 + 5, 5000] {
        let xs: Vec<UBig> = (0..len).map(|_| rng.below(&n)).collect();
        let a = ring.from_ubig(&s, &xs).unwrap();
        assert_eq!(a.len(), len);
        assert_eq!(a.padded(), shape.pad(len));
        assert_eq!(ring.to_ubig(&s, &a).unwrap(), xs);

        // c = a^2 + a (Lazy2 + Lazy2)      d = 2c       e = c - a^2
        // g = 7 e a / 2^32 (Lazy2 -> Lazy3)      h = g + g
        // every link is checked against the host
        let m = |xs: &[UBig]| xs.iter().map(|x| x % &n).collect::<Vec<_>>();
        let sq = ring.sqr(&s, &a).unwrap();
        assert_eq!(sq.level(), Level::Lazy2);
        let c = ring.add(&s, &sq, &a).unwrap();
        assert_eq!(c.level(), Level::Wide4);
        let d = ring.dbl(&s, &c).unwrap();
        let e = ring.sub(&s, &c, &sq).unwrap();
        let ea = ring.mul(&s, &e, &a).unwrap();
        let g = ring.mul_small(&s, &ea, 7).unwrap();
        assert_eq!(g.level(), Level::Lazy3);
        let h = ring.add(&s, &g, &g).unwrap();
        let h2 = ring.dbl(&s, &g).unwrap();
        let x2: Vec<UBig> = xs.iter().map(|x| x * x).collect();
        let step = |what: &str, got: &MontgomeryBuf<'_>, want: Vec<UBig>| {
            assert_eq!(ring.to_ubig(&s, got).unwrap(), want, "{what}, len {len}");
        };
        step("sqr", &sq, m(&x2));
        step(
            "add",
            &c,
            m(&x2.iter().zip(&xs).map(|(a, b)| a + b).collect::<Vec<_>>()),
        );
        step(
            "dbl of Wide4",
            &d,
            m(&x2
                .iter()
                .zip(&xs)
                .map(|(a, b)| (a + b) * 2u32)
                .collect::<Vec<_>>()),
        );
        step(
            "sub",
            &e,
            m(&x2
                .iter()
                .zip(&xs)
                .map(|(a, b)| a + b + &n - a)
                .collect::<Vec<_>>()),
        );
        step("mul", &ea, m(&x2));
        let inv32 = inverse(&(UBig::from(1u8) << 32), &n);
        let small = |k: u32| m(&x2.iter().map(|a| a * k * &inv32).collect::<Vec<_>>());
        step("mul_small", &g, small(7));
        step("add of Lazy3", &h, small(14));
        step("dbl of Lazy3", &h2, small(14));
    }

    // the _to forms write into a buffer of the caller and reset its level;
    // the two buffers take turns, since none can be operand and result at once
    let len = 37;
    let xs: Vec<UBig> = (0..len).map(|_| rng.below(&n)).collect();
    let ys: Vec<UBig> = (0..len).map(|_| rng.below(&n)).collect();
    let a = ring.from_ubig(&s, &xs).unwrap();
    let b = ring.from_ubig(&s, &ys).unwrap();
    let (mut r, mut r2) = (ring.zeros(&s, len).unwrap(), ring.zeros(&s, len).unwrap());
    ring.mul_to(&s, &mut r, &a, &a).unwrap();
    assert_eq!(r.level(), Level::Lazy2);
    ring.add_to(&s, &mut r2, &r, &b).unwrap();
    assert_eq!(r2.level(), Level::Wide4);
    ring.mul_small_to(&s, &mut r, &r2, 9).unwrap();
    assert_eq!(r.level(), Level::Lazy3);
    ring.sqr_to(&s, &mut r2, &r).unwrap();
    ring.sub_to(&s, &mut r, &r2, &b).unwrap();
    ring.dbl_to(&s, &mut r2, &r).unwrap();
    ring.neg_to(&s, &mut r, &r2).unwrap();
    ring.reduce_to(&s, &mut r2, &r).unwrap();
    assert_eq!(r2.level(), Level::Lazy2);
    let flags = s
        .clone_htod(
            &(0..len)
                .map(|i| u32::from(i % 2 == 0))
                .collect::<Vec<u32>>(),
        )
        .unwrap();
    ring.select_to(&s, &mut r, &a, &r2, &flags).unwrap();
    let out = ring.to_ubig(&s, &r).unwrap();
    for i in 0..len {
        let (x, y) = (&xs[i], &ys[i]);
        let t1 = (x * x + y) % &n;
        let inv32 = inverse(&(UBig::from(1u8) << 32), &n);
        let t2 = t1 * 9u32 * &inv32 % &n;
        let t3 = &t2 * &t2 % &n;
        let t4 = (&t3 + &n - y) % &n;
        let t5 = (&n + &n - (&t4 + &t4) % &n) % &n;
        let want = if i % 2 == 0 { x.clone() } else { t5 };
        assert_eq!(out[i], want, "_to chain, instance {i}");
    }
    // is_zero and copy over the public API
    let flags = ring.is_zero(&s, &a).unwrap();
    assert!(flags.iter().all(|z| !z));
    let z = ring.sub(&s, &a, &a).unwrap();
    assert!(ring.is_zero(&s, &z).unwrap().iter().all(|z| *z));
    let cp = ring.copy(&s, &z).unwrap();
    assert_eq!(cp.level(), z.level());
}

#[test]
fn errors() {
    let Some(dev) = device() else { return };
    let s = dev.default_stream();
    let mut rng = Rng::new(9);
    let n = rng.odd_ubig(300);
    let ring = dev.ring(n.clone(), None).unwrap();
    let other = dev.ring(rng.odd_ubig(301), None).unwrap();
    let one = UBig::from(1u8);

    assert!(matches!(
        dev.ring(UBig::from(0u8), None),
        Err(Error::EvenModulus)
    ));
    assert!(matches!(
        dev.ring(UBig::from(2u8), None),
        Err(Error::EvenModulus)
    ));
    assert!(matches!(
        dev.ring((UBig::from(1u8) << dev.max_bits()) + UBig::from(1u8), None),
        Err(Error::ModulusTooLarge { .. })
    ));
    assert!(matches!(
        dev.ring(n.clone(), Some(Shape::new(1, 1))),
        Err(Error::ModulusTooLarge { bits: 300, .. })
    ));
    assert!(matches!(
        dev.ring(n.clone(), Some(Shape::new(3, 4))),
        Err(Error::ShapeUnavailable { tpi: 3, l: 4 })
    ));
    assert!(matches!(
        dev.ring(n.clone(), Some(Shape::new(1, 200))),
        Err(Error::ShapeUnavailable { .. })
    ));
    assert!(matches!(ring.from_ubig(&s, &[]), Err(Error::EmptyBatch)));
    assert!(matches!(ring.zeros(&s, 0), Err(Error::EmptyBatch)));
    assert!(matches!(
        ring.from_ubig(&s, &[one.clone(), n.clone()]),
        Err(Error::ValueNotReduced { index: 1 })
    ));

    let a = ring.from_ubig(&s, &[one.clone(), one]).unwrap();
    let b = ring.from_ubig(&s, &[UBig::from(1u8)]).unwrap();
    assert!(matches!(
        ring.mul(&s, &a, &b),
        Err(Error::LengthMismatch { a: 2, b: 1 })
    ));
    let flags = s.clone_htod(&[0u32]).unwrap();
    assert!(matches!(
        ring.select(&s, &a, &a, &flags),
        Err(Error::LengthMismatch { a: 2, b: 1 })
    ));
    let c = other.from_ubig(&s, &[UBig::from(1u8)]).unwrap();
    assert!(matches!(ring.mul(&s, &a, &c), Err(Error::RingMismatch)));
    assert!(matches!(ring.to_ubig(&s, &c), Err(Error::RingMismatch)));

    // every error says something
    let shown = [
        Error::EvenModulus.to_string(),
        Error::EmptyBatch.to_string(),
        Error::DriverTooOld {
            driver: 12040,
            toolkit: 13000,
        }
        .to_string(),
        Error::ModulusTooLarge {
            bits: 300,
            max_bits: 60,
        }
        .to_string(),
        Error::ValueNotReduced { index: 3 }.to_string(),
        Error::LengthMismatch { a: 2, b: 1 }.to_string(),
        Error::ShapeUnavailable { tpi: 3, l: 4 }.to_string(),
        Error::KernelNotFound("k".into()).to_string(),
        Error::RingMismatch.to_string(),
    ]
    .join("\n");
    assert!(shown.contains("12.04") && shown.contains("13000") || shown.contains("13.00"));
}
