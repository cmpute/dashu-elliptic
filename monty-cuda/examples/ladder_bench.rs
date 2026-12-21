//! The ladders timed: an odd N, a scalar of half its length, and 1, 2, 4,
//! ... curves up to twice what the shape holds at once; next to them the
//! same ladders on the host, one core, in dashu's Montgomery arithmetic.
//!
//! ```text
//! cargo run --release --example ladder_bench
//! DASHU_MONTY_CUDA_BENCH_BITS=1024,4096 cargo run --release --example ladder_bench
//! DASHU_MONTY_CUDA_BENCH_SHAPES=1 cargo run --release --example ladder_bench   # and one curve by shape
//! DASHU_MONTY_CUDA_BENCH_ROWS=256 cargo run --release --example ladder_bench    # the table up to 256 curves
//! DASHU_MONTY_CUDA_BENCH_DEVICE=1 cargo run --release --example ladder_bench    # the other GPU
//! DASHU_MONTY_CUDA_BENCH_NOHOST=1 cargo run --release --example ladder_bench   # the GPU only
//! DASHU_MONTY_CUDA_BENCH_COUNTS=1,128 DASHU_MONTY_CUDA_BENCH_REPS=1 \
//!   cargo run --release --example ladder_bench   # given batches, one round each
//! # the transform family: the table on one of its shapes, or its shapes in the by-shape table
//! DASHU_MONTY_CUDA_BENCH_BITS=16384 DASHU_MONTY_CUDA_BENCH_SHAPE=n10,17 \
//!   cargo run --release --example ladder_bench
//! ```
//!
//! Run it on an idle GPU: sharing the device with other work, the times
//! mean little.  A Weierstrass ladder of the schoolbook kernels takes
//! 9 s at 16384 bits and minutes from 50000 bits on, so time the batches
//! you need (`DASHU_MONTY_CUDA_BENCH_COUNTS`, `DASHU_MONTY_CUDA_BENCH_REPS`).  The modulus is random and need not be prime: the ladders
//! do not care, and their results are not looked at here.  With a shape
//! of the transform family among the tables it is moved up by twos until
//! it is coprime to B^D - 1 for that shape, which the transforms need.
//!
//! Reading the table: while the ladders are latency-bound the total stays
//! the same, so every further curve is free; from some batch on the
//! multiprocessors are saturated and the time grows.  On an L20 that point
//! is around a quarter of `ladder_capacity`, which is what fits at once,
//! not where the time starts to rise.  The call overhead is a ladder that
//! takes no step: what a call costs besides the bit loop (the entry state
//! on the host, uploads, the launch, the download).  The host line is one
//! core; with as many cores as curves the host does as much in the same
//! time, and the estimate for more assumes they scale linearly.

use std::sync::Arc;
use std::time::Instant;

use dashu_int::monty::MontgomeryRepr;
use dashu_int::ops::BitTest;
use dashu_int::UBig;
use dashu_monty_cuda::{
    shape, CudaStream, Device, Error, LadderInput, MontgomeryRing, Scalar, Shape,
};

fn env(name: &str, default: &str) -> Vec<usize> {
    std::env::var(name)
        .unwrap_or_else(|_| default.to_string())
        .split(',')
        .map(|v| v.trim().parse().expect(name))
        .collect()
}

/// splitmix64, so that the run can be repeated.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A random number of `bits` bits with the top and bottom bits set.
    fn odd(&mut self, bits: usize) -> UBig {
        let mut n = UBig::from(0u8);
        for i in 0..bits.div_ceil(64) {
            n |= UBig::from(self.next()) << (64 * i);
        }
        // the top word may hold more bits than asked for
        n &= (UBig::from(1u8) << bits) - UBig::from(1u8);
        n.set_bit(bits - 1);
        n.set_bit(0);
        n
    }

    fn below(&mut self, n: &UBig) -> UBig {
        loop {
            let x = self.odd(n.bit_len() - 1);
            if &x < n {
                return x;
            }
        }
    }
}

/// The Montgomery ladder on the host: the step of kernels/ladder_monty.cuh
/// with every value reduced.  Returns [k]P as (X, Z), Z not inverted: with
/// a composite N it need not be invertible.
fn host_monty_ladder(a24: &UBig, x0: &UBig, k: &UBig, n: &UBig) -> (UBig, UBig) {
    let ring = MontgomeryRepr::new(n.clone());
    let (a24, x0) = (ring.reduce(a24.clone()), ring.reduce(x0.clone()));
    let one = ring.reduce(1u8);
    // P = (x0 : 1), 2P = ((x0+1)² (x0−1)² : 4 x0 ((x0−1)² + 4 a24 x0))
    let four = ring.reduce(4u8);
    let (a, b) = ((&x0 + &one).sqr(), (&x0 - &one).sqr());
    let bz = &(&x0 * &four) * &(&b + &(&a24 * &x0) * &four);
    let (mut ax, mut az, mut bx, mut bz) = (x0.clone(), one, &a * &b, bz);
    let mut swapped = false;
    for i in (0..k.bit_len() - 1).rev() {
        if k.bit(i) != swapped {
            swapped = k.bit(i);
            std::mem::swap(&mut ax, &mut bx);
            std::mem::swap(&mut az, &mut bz);
        }
        // A = aX + aZ, B = aX − aZ, C = bX + bZ, D = bX − bZ
        let (a, b, c, d) = (&ax + &az, &ax - &az, &bx + &bz, &bx - &bz);
        let (da, cb) = (&d * &a, &c * &b);
        // a = 2a:  (AA BB : (AA − BB) (BB + a24 (AA − BB)))
        let (aa, bb) = (a.sqr(), b.sqr());
        let diff = &aa - &bb;
        az = &diff * &(&bb + &(&diff * &a24));
        ax = &aa * &bb;
        // b = a + b:  ((DA + CB)² : (DA − CB)² x0)
        bx = (&da + &cb).sqr();
        bz = (&da - &cb).sqr();
        bz = &bz * &x0;
    }
    // [m] P is in b when the last bit was a 1
    if swapped {
        std::mem::swap(&mut ax, &mut bx);
        std::mem::swap(&mut az, &mut bz);
    }
    (ax.residue(), az.residue())
}

/// The Weierstrass ladder on the host, from the formulas in the header of
/// kernels/ladder_weier.cuh.  Returns [k]P as (X, Z).
fn host_weier_ladder(a: &UBig, b: &UBig, x: &UBig, k: &UBig, n: &UBig) -> (UBig, UBig) {
    let ring = MontgomeryRepr::new(n.clone());
    let (a, b, x) = (
        ring.reduce(a.clone()),
        ring.reduce(b.clone()),
        ring.reduce(x.clone()),
    );
    let (one, two, four, eight) = (
        ring.reduce(1u8),
        ring.reduce(2u8),
        ring.reduce(4u8),
        ring.reduce(8u8),
    );
    // P = (x : 1), 2P = ((x² − a)² − 8bx : 4 (x³ + ax + b))
    let xx = x.sqr();
    let m = &xx - &a;
    let bx = &m * &m - &(&(&b * &x) * &eight);
    let cubic = &(&x * &xx) + &(&a * &x) + &b;
    let bz = &cubic * &four;
    let (mut ax, mut az, mut bx, mut bz) = (x.clone(), one.clone(), bx, bz);
    let mut swapped = false;
    for i in (0..k.bit_len() - 1).rev() {
        if k.bit(i) != swapped {
            swapped = k.bit(i);
            std::mem::swap(&mut ax, &mut bx);
            std::mem::swap(&mut az, &mut bz);
        }
        // b = a + b:  (2UV + 4bW − x(P) D² : D²)
        let p = &ax * &bz;
        let q = &bx * &az;
        let d = &p - &q;
        let u = &p + &q;
        let zz = &az * &bz;
        let v = &(&ax * &bx) + &(&a * &zz);
        let w = zz.sqr();
        let d2 = d.sqr();
        let nbx = &(&(&u * &v) * &two) + &(&(&w * &b) * &four) - &(&d2 * &x);
        // a = 2a:  (A² − 8 b ZZ XZ : 4 (XZ (XX + a ZZ) + b ZZ²)), A = XX − a ZZ
        let xx = ax.sqr();
        let zz = az.sqr();
        let xz = &ax * &az;
        let a_zz = &a * &zz;
        let b_zz = &b * &zz;
        let b_zz2 = &b_zz * &zz;
        let nax = (&xx - &a_zz).sqr() - &(&b_zz * &xz) * &eight;
        let naz = &(&xz * &(&xx + &a_zz)) + &b_zz2;
        let naz = &naz * &four;
        (ax, az, bx, bz) = (nax, naz, nbx, d2);
    }
    if swapped {
        std::mem::swap(&mut ax, &mut bx);
        std::mem::swap(&mut az, &mut bz);
    }
    (ax.residue(), az.residue())
}

/// What the ladders multiply on: `len` curves; a batch takes the first of
/// them.
struct Curves {
    sigmas: Vec<u32>,
    a: Vec<UBig>,
    b: Vec<UBig>,
    x: Vec<UBig>,
}

impl Curves {
    fn new(len: usize, n: &UBig, rng: &mut Rng) -> Curves {
        Curves {
            sigmas: (0..len as u32).map(|i| 6 + i).collect(),
            a: (0..len).map(|_| rng.below(n)).collect(),
            b: (0..len).map(|_| rng.below(n)).collect(),
            x: (0..len).map(|_| rng.below(n)).collect(),
        }
    }
}

/// One ladder: the first `count` curves by the scalar `k`, Z downloaded.
fn run(
    ring: &MontgomeryRing,
    s: &Arc<CudaStream>,
    weierstrass: bool,
    curves: &Curves,
    count: usize,
    k: &UBig,
) -> Result<(), Error> {
    let bits = 0..k.bit_len() as u64;
    let z = if weierstrass {
        ring.ladder(
            s,
            &LadderInput::Weierstrass {
                a: &curves.a[..count],
                b: &curves.b[..count],
                x: &curves.x[..count],
            },
            &Scalar::Shared(k),
            bits,
        )?
        .1
    } else {
        ring.ladder(
            s,
            &LadderInput::Suyama {
                sigmas: &curves.sigmas[..count],
            },
            &Scalar::Shared(k),
            bits,
        )?
        .1
    };
    ring.to_ubig(s, &z)?;
    Ok(())
}

/// The best wall time of `reps` ladders, after one that warms up.
#[allow(clippy::too_many_arguments)]
fn best_of(
    ring: &MontgomeryRing,
    s: &Arc<CudaStream>,
    weierstrass: bool,
    curves: &Curves,
    count: usize,
    k: &UBig,
    reps: usize,
) -> Result<f64, Error> {
    run(ring, s, weierstrass, curves, count, k)?;
    let mut best = f64::INFINITY;
    for _ in 0..reps {
        let start = Instant::now();
        run(ring, s, weierstrass, curves, count, k)?;
        best = best.min(start.elapsed().as_secs_f64());
    }
    Ok(best)
}

/// Seconds for one ladder of one curve on the host: the median of five.
fn host_time(weierstrass: bool, k: &UBig, n: &UBig, rng: &mut Rng) -> f64 {
    let mut times: Vec<f64> = (0..5)
        .map(|_| {
            let start = Instant::now();
            std::hint::black_box(match weierstrass {
                true => host_weier_ladder(&rng.below(n), &rng.below(n), &rng.below(n), k, n),
                false => host_monty_ladder(&rng.below(n), &rng.below(n), k, n),
            });
            start.elapsed().as_secs_f64()
        })
        .collect();
    times.sort_by(|a, b| a.total_cmp(b));
    times[2]
}

/// The shape of the table: the library's default, when it has ladders;
/// else the candidate with the fewest threads that has them (the default
/// shape has no ladders at some sizes).
fn table_shape(bits: usize) -> Option<Shape> {
    shape::suggest_ladder(bits)
}

/// The shapes of the transform family that have ladders and hold a number
/// of `bits` bits.
fn nmul_shapes(bits: usize) -> Vec<Shape> {
    shape::nmul_lgs()
        .into_iter()
        .flat_map(|lg| shape::nmul_b_range(lg).map(move |b| Shape::nmul(lg, b)))
        .filter(|&shape| shape::has_ladders(shape) && shape.max_bits() >= bits)
        .collect()
}

/// The modulus for the tables: moved up by twos until the transforms can
/// compute with it on every shape of their family among `shapes` (they
/// need it coprime to B^D - 1 for the shape's digit size).
fn coprime(mut n: UBig, shapes: &[Shape]) -> UBig {
    while shapes.iter().any(|shape| !shape.nmul_coprime(&n)) {
        n += UBig::from(2u8);
    }
    n
}

fn ms(t: f64) -> String {
    format!("{:.3} ms", t * 1e3)
}

/// One row of the table: curves, then time, time per curve and curves per
/// second for each ladder, their ratio, and the call overhead.
macro_rules! row {
    ($($arg:tt)*) => {
        println!(
            "  {:>7}  {:>10} {:>10} {:>9}  {:>10} {:>10} {:>9}  {:>4}  {:>10}",
            $($arg)*
        )
    };
}

/// How many shapes the table of one curve lists.
const TABLE_ROWS: usize = 8;

/// One curve on the shapes with ladders that hold N: the best
/// [`TABLE_ROWS`] by the Montgomery ladder, and where the shape of the
/// table stands.  Of the transform family: the shapes of `family`, which
/// hold N.
fn shapes_table(
    dev: &Device,
    s: &Arc<CudaStream>,
    n: &UBig,
    k: &UBig,
    curves: &Curves,
    shown: Shape,
    family: &[Shape],
) -> Result<(), Error> {
    let bits = n.bit_len();
    let limbs = shape::min_limbs(bits);
    let mut candidates: Vec<Shape> = Vec::new();
    // of each TPI only the two smallest L that hold N: a larger one does
    // the work of a larger number
    for tpi in [1u32, 2, 4, 8, 16, 32, 64, 128] {
        for l in limbs.div_ceil(tpi as usize) as u32..=limbs.div_ceil(tpi as usize) as u32 + 1 {
            candidates.push(Shape::new(tpi, l));
        }
    }
    candidates.extend(family.iter().copied());
    let mut rows: Vec<(Shape, usize, f64, f64)> = Vec::new();
    for shape in candidates {
        if !shape::has_ladders(shape) || shape.max_bits() < bits {
            continue;
        }
        let ring = dev.ring(n.clone(), Some(shape))?;
        let m = best_of(&ring, s, false, curves, 1, k, 1)?;
        let w = best_of(&ring, s, true, curves, 1, k, 1)?;
        rows.push((shape, ring.ladder_capacity()?, m, w));
    }
    rows.sort_by(|a, b| a.2.total_cmp(&b.2));
    println!(
        "  one curve by shape, of the {} with ladders that hold N; the best {TABLE_ROWS} by the Montgomery ladder:",
        rows.len()
    );
    println!("     TPI L/b  curves at once   Montgomery   Weierstrass");
    for (shape, capacity, m, w) in rows.iter().take(TABLE_ROWS) {
        // L, or for the transform family the digit bits
        let l = match shape.family() {
            Some(shape::Family::Nmul) => format!("b{}", shape.nmul_b()),
            _ => shape.l.to_string(),
        };
        println!(
            "    {:>4} {:>3} {:>14}  {:>10}  {:>10}",
            shape.tpi,
            l,
            capacity,
            ms(*m),
            ms(*w)
        );
    }
    let (rank, _, m, w) = rows
        .iter()
        .enumerate()
        .find(|(_, r)| r.0 == shown)
        .map(|(i, r)| (i + 1, r.1, r.2, r.3))
        .expect("the shape of the table holds N");
    let last = rows.last().expect("a shape");
    println!(
        "    the shape of the table, {shown} (TPI {}, L = {}), is number {rank} of {} for one curve: {} and {}",
        shown.tpi,
        shown.l,
        rows.len(),
        ms(m),
        ms(w)
    );
    println!(
        "    the slowest, {} (TPI {}, L = {}), takes {:.1}× the best Montgomery ladder",
        last.0,
        last.0.tpi,
        last.0.l,
        last.2 / rows[0].2
    );
    Ok(())
}

fn main() -> Result<(), Error> {
    let sizes = env("DASHU_MONTY_CUDA_BENCH_BITS", "1024,2048,4096,8192,16384");
    // the largest batch of the table: twice what the shape holds at once
    let rows = env("DASHU_MONTY_CUDA_BENCH_ROWS", "0").remove(0);
    let by_shape = std::env::var_os("DASHU_MONTY_CUDA_BENCH_SHAPES").is_some();
    let with_host = std::env::var_os("DASHU_MONTY_CUDA_BENCH_NOHOST").is_none();
    // the rounds a time is the best of
    let reps = std::env::var("DASHU_MONTY_CUDA_BENCH_REPS")
        .map(|v| v.parse().expect("DASHU_MONTY_CUDA_BENCH_REPS"))
        .unwrap_or(3);
    let cores = std::thread::available_parallelism()
        .map(|c| c.get())
        .unwrap_or(1);
    let ordinal = env("DASHU_MONTY_CUDA_BENCH_DEVICE", "0").remove(0);
    // the shape of the table instead of the default one: `TPI,L`, or the
    // transform family's `nLG,B` (the log2 of the transform length and the
    // digit bits)
    let forced = std::env::var("DASHU_MONTY_CUDA_BENCH_SHAPE").ok().map(|v| {
        let (a, b) = v
            .split_once(',')
            .expect("DASHU_MONTY_CUDA_BENCH_SHAPE is TPI,L or nLG,B");
        if let Some(lg) = a.trim().strip_prefix('n') {
            Shape::nmul(lg.parse().expect("LG"), b.trim().parse().expect("B"))
        } else {
            Shape::new(a.trim().parse().expect("TPI"), b.trim().parse().expect("L"))
        }
    });
    let dev = Device::new(ordinal)?;
    let s = dev.default_stream();
    let mut rng = Rng(2026_1204);
    println!("{} ({} cores)", dev.name()?, cores);

    for bits in sizes {
        // the transform family's shapes the tables use: the modulus has to
        // be one they can compute with
        let mut family = nmul_shapes(bits);
        if let Some(shape) = forced {
            family.retain(|&s| s == shape);
        }
        let n = coprime(rng.odd(bits), &family);
        let shape = forced
            .or_else(|| table_shape(bits))
            .expect("no shape with ladders holds this number");
        if !shape::has_ladders(shape) {
            println!("\nN = {bits} bits: {shape} has no ladder kernels in this build");
            continue;
        }
        let ring = dev.ring(n.clone(), Some(shape))?;
        let capacity = ring.ladder_capacity()?;
        let k = rng.odd(bits / 2);
        let curves = Curves::new(capacity * 2, &n, &mut rng);
        println!();
        let which = match shape::suggest(bits) {
            Some(d) if d == shape => "the library's default shape".to_string(),
            Some(d) => format!(
                "the default shape {d} (TPI {}, L = {}) has no ladders in this build; \
                 the fewest threads that has",
                d.tpi, d.l
            ),
            None => String::new(),
        };
        println!(
            "N = {bits} bits, shape {shape} (TPI {}, L = {}), {which}; {capacity} curves at once, scalar {} bits",
            shape.tpi,
            shape.l,
            k.bit_len()
        );
        row!(
            "curves",
            "time",
            "per curve",
            "curves/s",
            "time",
            "per curve",
            "curves/s",
            "W/M",
            "call"
        );
        row!(
            "",
            "Montgomery",
            "",
            "",
            "Weierstrass",
            "",
            "",
            "",
            "overhead"
        );
        // the batches of the table: 1, 2, 4, ... up to the largest, or
        // DASHU_MONTY_CUDA_BENCH_COUNTS
        let largest = if rows > 0 { rows } else { capacity * 2 };
        let batches: Vec<usize> = match std::env::var("DASHU_MONTY_CUDA_BENCH_COUNTS") {
            Ok(list) => list
                .split(',')
                .map(|v| v.trim().parse().expect("DASHU_MONTY_CUDA_BENCH_COUNTS"))
                .collect(),
            Err(_) => std::iter::successors(Some(1usize), |&c| Some(c * 2))
                .take_while(|&c| c <= largest)
                .collect(),
        };
        for count in batches {
            let m = best_of(&ring, &s, false, &curves, count, &k, reps)?;
            let w = best_of(&ring, &s, true, &curves, count, &k, reps)?;
            // a ladder without a step: what the call costs besides the loop
            let o = best_of(&ring, &s, false, &curves, count, &UBig::ONE, 2)?;
            row!(
                count,
                ms(m),
                format!("{:.1} µs", m * 1e6 / count as f64),
                format!("{:.0}", count as f64 / m),
                ms(w),
                format!("{:.1} µs", w * 1e6 / count as f64),
                format!("{:.0}", count as f64 / w),
                format!("{:.1}", w / m),
                ms(o),
            );
        }
        // the host's ladders of a scalar of half the modulus take minutes
        // from 40000 bits on
        if with_host {
            let (m, w) = (
                host_time(false, &k, &n, &mut rng),
                host_time(true, &k, &n, &mut rng),
            );
            println!(
                "  host, one core: Montgomery {}, Weierstrass {} for one curve, {:.2} and {:.2} µs per bit of scalar;",
                ms(m),
                ms(w),
                m * 1e6 / k.bit_len() as f64,
                w * 1e6 / k.bit_len() as f64
            );
            println!(
                "                 as many curves as cores go in parallel in that time ({} cores here); at {cores} cores, if they scaled linearly: {:.0} and {:.0} curves/s",
                cores,
                cores as f64 / m,
                cores as f64 / w
            );
        }
        if by_shape {
            shapes_table(&dev, &s, &n, &k, &curves, shape, &family)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use dashu_monty_cuda::host;

    /// A point of a short Weierstrass curve over F_p; None is O.
    type Pt = Option<(UBig, UBig)>;

    fn on_curve(w: &UBig, p: &UBig, x: UBig) -> Option<(UBig, UBig)> {
        // p ≡ 3 (mod 4): w^((p+1)/4) is a root whenever w is a square
        let y = host::pow_mod(w, &(&(p + 1u32) >> 2), p);
        (&y * &y % p == w % p).then_some((x, y))
    }

    /// The group law of y² = x³ + a2 x² + c x + d (no x y term).
    fn add(p: &Pt, q: &Pt, (a2, c): (&UBig, &UBig), n: &UBig) -> Pt {
        let (Some((x1, y1)), Some((x2, y2))) = (p, q) else {
            return if p.is_none() { q.clone() } else { p.clone() };
        };
        let slope = if x1 == x2 {
            if y1 != y2 {
                return None;
            }
            let num = (x1 * x1 % n * 3u32 + a2 * x1 % n * 2u32 + c) % n;
            num * host::invert_mod(&(y1 << 1), n)? % n
        } else {
            let num = (y2 + n - y1) % n;
            let den = (x2 + n - x1) % n;
            num * host::invert_mod(&den, n)? % n
        };
        let x3 = &slope * &slope % n;
        let x3 = (x3 + n + n + n - a2 - x1 - x2) % n;
        let y3 = &slope * &(x1 + n - &x3) % n;
        Some((x3, (y3 + n - y1) % n))
    }

    /// x of [k]P, with the y-coordinate: the reference of the two ladders.
    fn mul(p: &Pt, k: &UBig, curve: (&UBig, &UBig), n: &UBig) -> Option<UBig> {
        let mut r: Pt = None;
        for i in (0..k.bit_len()).rev() {
            r = add(&r, &r, curve, n);
            if k.bit(i) {
                r = add(&r, p, curve, n);
            }
        }
        r.map(|pt| pt.0)
    }

    #[test]
    fn host_ladders_agree_with_affine_points() {
        let p = UBig::from(1_000_003u32); // prime, 3 mod 4
        let (zero, one, four, two) = (
            UBig::from(0u8),
            UBig::from(1u8),
            UBig::from(4u32),
            UBig::from(2u32),
        );
        let mut rng = Rng(5);
        for k in [1u32, 2, 3, 4, 5, 17, 100, 1000, 999_983] {
            let k = UBig::from(k);
            for _ in 0..10 {
                // y² = x³ + A x² + x with A = 4 a24 − 2
                let a24 = rng.below(&p);
                let big_a = (&a24 * &four + &p - &two) % &p;
                let (x0, y) = loop {
                    let x = rng.below(&p);
                    let w = (&x * &x % &p * &x + &big_a * &x % &p * &x + &x) % &p;
                    if let Some(pt) = on_curve(&w, &p, x.clone()) {
                        break pt;
                    }
                };
                let want = mul(&Some((x0.clone(), y)), &k, (&big_a, &one), &p);
                let (x, z) = host_monty_ladder(&a24, &x0, &k, &p);
                let got = x * host::invert_mod(&z, &p).expect("a prime modulus") % &p;
                assert_eq!(Some(got), want, "Montgomery, k = {k}");

                // y² = x³ + a x + b
                let (a, b) = (rng.below(&p), rng.below(&p));
                let (x, y) = loop {
                    let x = rng.below(&p);
                    let w = (&x * &x % &p * &x + &a * &x % &p + &b) % &p;
                    if let Some(pt) = on_curve(&w, &p, x.clone()) {
                        break pt;
                    }
                };
                let want = mul(&Some((x.clone(), y)), &k, (&zero, &a), &p);
                let (got, z) = host_weier_ladder(&a, &b, &x, &k, &p);
                let got = got * host::invert_mod(&z, &p).expect("a prime modulus") % &p;
                assert_eq!(Some(got), want, "Weierstrass, k = {k}");
            }
        }
    }
}
