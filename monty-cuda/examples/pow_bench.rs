//! Modpows timed: odd candidates N of 1024, 4096 and 20000 bits, each with
//! 2^(N-1) mod N (the test behind BPSW), a batch of 1, 64, 256, ... candidates
//! in one power, every candidate its own modulus; next to them the same powers
//! on the host, one core and as many cores as the quota allows (24 here).
//! Every size has a table for the default shape, one for the shape
//! [`shape::suggest_pow`] picks for it, when that is another, and one for the
//! shape of the transform family ([`shape::suggest_nmul`]), when the build
//! has one that holds it.
//!
//! ```text
//! cargo run --release --example pow_bench
//! DASHU_MONTY_CUDA_BENCH_BITS=1024,4096 cargo run --release --example pow_bench
//! DASHU_MONTY_CUDA_BENCH_THREADS=24 cargo run --release --example pow_bench
//! DASHU_MONTY_CUDA_BENCH_DEVICE=1 cargo run --release --example pow_bench   # the other GPU
//! DASHU_MONTY_CUDA_BENCH_SHAPES=1 cargo run --release --example pow_bench   # and one by shape
//! DASHU_MONTY_CUDA_BENCH_SHAPE=32,5 DASHU_MONTY_CUDA_BENCH_NOHOST=1 \
//!   DASHU_MONTY_CUDA_BENCH_NOCAP=1 cargo run --release --example pow_bench   # one shape, GPU only
//! # the transform family: its sizes, a wave of 192, its shapes one by one
//! DASHU_MONTY_CUDA_BENCH_BITS=16384,20480,24572,32768,49152,65536,81884 \
//!   DASHU_MONTY_CUDA_BENCH_ROWS=1,64,192 DASHU_MONTY_CUDA_BENCH_SHAPES=1 \
//!   cargo run --release --example pow_bench
//! ```
//!
//! Run it on an idle GPU.  A batch on the GPU is four steps, each timed: the
//! ring (the constants of the candidates' moduli), the base up, the power,
//! the results down.  A batch longer than a ring computes at once runs as
//! waves of that many, each with its own ring, as a descent cuts them (the
//! transform family of the largest length takes 92 at once).
//! `DASHU_MONTY_CUDA_BENCH_REPS` sets the rounds: the best of them is the
//! time, and the first round after an idle GPU is not the best.  The host lines are
//! estimates for the batch from one power on one core and from as many at once
//! as there are cores, both assuming they scale linearly.  Every time is the
//! best of a few rounds: the machine is shared, and the least disturbed round
//! is the work's own time.  The first result of every size and shape is
//! checked against the host.

use std::sync::Arc;
use std::time::Instant;

use dashu_int::ops::BitTest;
use dashu_int::UBig;
use dashu_monty_cuda::{host, shape, CudaStream, Device, Error, Shape};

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

    /// A random odd number of `bits` bits with the top bit set: a candidate.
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
}

/// What a batch costs on the GPU, in seconds.
#[derive(Clone, Copy, Default)]
struct Times {
    ring: f64,
    upload: f64,
    power: f64,
    download: f64,
    total: f64,
}

/// The best of `reps` batches of the candidates `ns`, each to the power of
/// itself less one: a new ring every time, as a descent would make them.
/// A batch longer than what a ring computes at once runs as waves of that
/// many, each with its own ring, as the descent cuts them.  Returns the
/// times and the first result.
fn gpu_batch(
    dev: &Device,
    s: &Arc<CudaStream>,
    ns: &[UBig],
    shape: Option<Shape>,
    reps: usize,
) -> Result<(Times, UBig), Error> {
    let exps: Vec<UBig> = ns.iter().map(|n| n - UBig::from(1u8)).collect();
    let base = vec![UBig::from(2u8); ns.len()];
    // warm: loads the kernels of the shape; says how many go at once
    let capacity = dev.ring(ns[0].clone(), shape)?.capacity();
    let mut best = Times {
        total: f64::INFINITY,
        ..Times::default()
    };
    let mut first = UBig::from(0u8);
    for _ in 0..reps {
        let mut times = Times::default();
        let mut got_first = UBig::from(0u8);
        for (w, part) in ns.chunks(capacity).enumerate() {
            let at = w * capacity;
            let (base, exps) = (&base[at..][..part.len()], &exps[at..][..part.len()]);
            let now = Instant::now();
            let ring = dev.ring_per_modulus(part, shape)?;
            times.ring += now.elapsed().as_secs_f64();
            let now = Instant::now();
            let base = ring.from_ubig(s, base)?;
            times.upload += now.elapsed().as_secs_f64();
            let now = Instant::now();
            let powers = ring.pow(s, &base, exps)?;
            s.synchronize()?;
            times.power += now.elapsed().as_secs_f64();
            let now = Instant::now();
            let got = ring.to_ubig(s, &powers)?;
            times.download += now.elapsed().as_secs_f64();
            if w == 0 {
                got_first = got[0].clone();
            }
        }
        times.total = times.ring + times.upload + times.power + times.download;
        if times.total < best.total {
            best = times;
            first = got_first;
        }
    }
    Ok((best, first))
}

/// Seconds for one power on one core: the best of `reps` (the machine is
/// shared: the least disturbed run is the power's own time), with the
/// result.  The inputs go through `black_box` inside the timed region: the
/// clock is read before the power starts, and not before all of them.
fn host_one(n: &UBig, reps: usize) -> (f64, UBig) {
    let (two, exp) = (UBig::from(2u8), n - UBig::from(1u8));
    let mut best = f64::INFINITY;
    let mut result = UBig::from(0u8);
    for _ in 0..reps {
        let now = Instant::now();
        result = host::pow_mod(
            std::hint::black_box(&two),
            std::hint::black_box(&exp),
            std::hint::black_box(n),
        );
        best = best.min(now.elapsed().as_secs_f64());
    }
    std::hint::black_box(&result);
    (best, result)
}

/// Seconds of wall time per instance with `threads` powers at once, one to
/// a thread: the best of `reps` rounds after one that warms the threads'
/// heaps.
fn host_threads(ns: &[UBig], threads: usize, reps: usize) -> f64 {
    let round = || {
        let now = Instant::now();
        std::thread::scope(|scope| {
            for n in ns.iter().take(threads) {
                let n = n.clone();
                scope.spawn(move || {
                    std::hint::black_box(host::pow_mod(
                        std::hint::black_box(&UBig::from(2u8)),
                        std::hint::black_box(&(&n - UBig::from(1u8))),
                        std::hint::black_box(&n),
                    ));
                });
            }
        });
        now.elapsed().as_secs_f64()
    };
    round();
    (0..reps)
        .map(|_| round())
        .min_by(|a, b| a.total_cmp(b))
        .unwrap()
        / threads as f64
}

fn ms(t: f64) -> String {
    if t < 1.0 {
        format!("{:.3} ms", t * 1e3)
    } else {
        format!("{:.3} s", t)
    }
}

/// One row: the batch, the four steps and their sum, the time per instance,
/// and the host's estimates for the batch.
macro_rules! row {
    ($($arg:tt)*) => {
        println!(
            "  {:>7}  {:>10} {:>10} {:>10} {:>10}  {:>10} {:>10}  {:>10} {:>10} {:>9}",
            $($arg)*
        )
    };
}

/// The candidate for a shape: as it is, but for the transform family moved
/// up by twos until it is coprime to B^D - 1 for the shape's digit size
/// (3, 5, 17 and 257 divide it), which its products need.
fn candidate(n: &UBig, shape: Shape) -> UBig {
    let mut n = n.clone();
    if shape.family() == Some(shape::Family::Nmul) {
        while !shape.nmul_coprime(&n) {
            n += UBig::from(2u8);
        }
    }
    n
}

/// One candidate on every shape that holds it: the best by the power, and
/// where the shapes of the tables stand.  Of each thread count only the two
/// smallest limb counts that hold N: a larger one does the work of a larger
/// number.
fn shapes_table(dev: &Device, ns: &[UBig], shown: &[Shape], show: usize) -> Result<(), Error> {
    let bits = ns[0].bit_len();
    let limbs = shape::min_limbs(bits);
    let mut rows: Vec<(Shape, f64)> = Vec::new();
    let mut candidates: Vec<Shape> = Vec::new();
    for tpi in [1u32, 2, 4, 8, 16, 32, 64, 128] {
        for l in limbs.div_ceil(tpi as usize) as u32..=limbs.div_ceil(tpi as usize) as u32 + 1 {
            candidates.push(Shape::new(tpi, l));
        }
    }
    // and every digit size of every transform length that holds N
    for lg in shape::nmul_lgs() {
        candidates.extend(shape::nmul_b_range(lg).map(|b| Shape::nmul(lg, b)));
    }
    for shape in candidates {
        if !shape::is_compiled(shape) || shape.max_bits() < bits {
            continue;
        }
        let one = candidate(&ns[0], shape);
        let (times, _) = gpu_batch(dev, &dev.default_stream(), &[one], Some(shape), 2)?;
        rows.push((shape, times.power));
    }
    rows.sort_by(|a, b| a.1.total_cmp(&b.1));
    println!(
        "  one candidate by shape, of the {} that hold N; the best {show} by the power:",
        rows.len()
    );
    println!("     TPI L/b  instances at once      power");
    for (shape, time) in rows.iter().take(show) {
        let capacity = dev
            .ring(candidate(&ns[0], *shape), Some(*shape))?
            .capacity();
        // L, or for the transform family the digit bits
        let l = match shape.family() {
            Some(shape::Family::Nmul) => format!("b{}", shape.nmul_b()),
            _ => shape.l.to_string(),
        };
        println!(
            "    {:>4} {:>3} {:>17}  {:>10}",
            shape.tpi,
            l,
            capacity,
            ms(*time)
        );
    }
    for (n, shown) in shown.iter().enumerate() {
        let (rank, time) = rows
            .iter()
            .enumerate()
            .find(|(_, r)| &r.0 == shown)
            .map(|(i, r)| (i + 1, r.1))
            .expect("the shapes of the tables hold N");
        println!(
            "    shape {} of the tables, {shown} (TPI {}, L = {}), is number {rank} of {} for one candidate: {}",
            n + 1,
            shown.tpi,
            shown.l,
            rows.len(),
            ms(time)
        );
    }
    Ok(())
}

fn main() -> Result<(), Error> {
    let sizes = env("DASHU_MONTY_CUDA_BENCH_BITS", "1024,4096,20000");
    // the batches of the table, before the one that fills the shape
    let batches = env("DASHU_MONTY_CUDA_BENCH_ROWS", "1,64,256");
    let by_shape = std::env::var_os("DASHU_MONTY_CUDA_BENCH_SHAPES").is_some();
    let threads = env("DASHU_MONTY_CUDA_BENCH_THREADS", "24").remove(0);
    let ordinal = env("DASHU_MONTY_CUDA_BENCH_DEVICE", "0").remove(0);
    // the shape of the table instead of the default ones: `TPI,L`, or the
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
    let with_host = std::env::var_os("DASHU_MONTY_CUDA_BENCH_NOHOST").is_none();
    let with_capacity = std::env::var_os("DASHU_MONTY_CUDA_BENCH_NOCAP").is_none();
    let dev = Device::new(ordinal)?;
    let s = dev.default_stream();
    let mut rng = Rng(2026_1219);
    println!("{} ({} host threads)", dev.name()?, threads);

    for bits in sizes {
        // the ring's constants take the host a while at the largest size:
        // fewer rounds there, unless DASHU_MONTY_CUDA_BENCH_REPS says
        let fewer = if bits <= 4096 { 5 } else { 2 };
        let reps = std::env::var("DASHU_MONTY_CUDA_BENCH_REPS")
            .ok()
            .map(|v| v.parse().expect("DASHU_MONTY_CUDA_BENCH_REPS"))
            .unwrap_or(fewer);
        let largest = batches.iter().next_back().copied().unwrap_or(1);
        // the shapes of the tables: the one asked for, else the default one,
        // the one for powers where that is another, and the transform
        // family's
        let mut shapes: Vec<Shape> = match forced {
            Some(s) => vec![s],
            None => [
                shape::suggest(bits),
                shape::suggest_pow(bits),
                shape::suggest_nmul(bits),
            ]
            .into_iter()
            .flatten()
            .collect(),
        };
        shapes.dedup();
        if shapes.is_empty() {
            println!("\nN = {bits} bits: no shape of this build holds it");
            continue;
        }
        // the transforms need a modulus that shares no factor with B^D - 1
        // (3, 5, 17 and 257 divide it): with a shape of the family in the
        // tables, the candidates are drawn coprime to it
        let nmul = shapes
            .iter()
            .find(|s| s.family() == Some(shape::Family::Nmul))
            .copied();
        let odd = |rng: &mut Rng| {
            let n = rng.odd(bits);
            match nmul {
                Some(shape) => candidate(&n, shape),
                None => n,
            }
        };
        let mut capacities = Vec::with_capacity(shapes.len());
        for shape in &shapes {
            capacities.push(dev.ring(odd(&mut rng), Some(*shape))?.capacity());
        }
        let full = capacities.iter().copied().max().unwrap_or(1);
        let ns: Vec<UBig> = (0..full.max(largest).max(threads))
            .map(|_| odd(&mut rng))
            .collect();
        let (one, first) = if with_host {
            host_one(&ns[0], 3 * reps)
        } else {
            (f64::NAN, UBig::from(0u8))
        };
        let many = if with_host {
            host_threads(&ns, threads, reps)
        } else {
            f64::NAN
        };
        if with_host {
            println!();
            println!(
                "N = {bits} bits.  Host, one core: {} per power; {threads} at once: {} of wall time each (best of a few: the machine is shared)",
                ms(one),
                ms(many)
            );
        }
        for (shape, &capacity) in shapes.iter().zip(&capacities) {
            println!();
            println!(
                "N = {bits} bits, shape {shape} (TPI {}, l = {}), {capacity} instances at once; exponent {bits} bits; power kernel: window {}",
                shape.tpi,
                shape.l,
                shape::pow_window(*shape).unwrap_or(0)
            );
            row!(
                "batch",
                "ring",
                "base up",
                "power",
                "down",
                "total",
                "per inst",
                "host 1 core",
                &format!("host {threads}"),
                "÷ GPU"
            );
            for batch in batches.iter().copied() {
                let (times, got) = gpu_batch(&dev, &s, &ns[..batch], Some(*shape), reps)?;
                if with_host {
                    assert_eq!(got, first, "the GPU's power is the host's");
                }
                row!(
                    batch,
                    ms(times.ring),
                    ms(times.upload),
                    ms(times.power),
                    ms(times.download),
                    ms(times.total),
                    ms(times.total / batch as f64),
                    ms(batch as f64 * one),
                    ms(batch as f64 * many),
                    format!("{:.1}", batch as f64 * many / times.total),
                );
            }
            if with_capacity && !batches.contains(&capacity) {
                let (times, got) = gpu_batch(&dev, &s, &ns[..capacity], Some(*shape), reps)?;
                if with_host {
                    assert_eq!(got, first, "the GPU's power is the host's");
                }
                row!(
                    capacity,
                    ms(times.ring),
                    ms(times.upload),
                    ms(times.power),
                    ms(times.download),
                    ms(times.total),
                    ms(times.total / capacity as f64),
                    ms(capacity as f64 * one),
                    ms(capacity as f64 * many),
                    format!("{:.1}", capacity as f64 * many / times.total),
                );
            }
        }
        if by_shape {
            println!();
            shapes_table(&dev, &ns, &shapes, 8)?;
        }
    }
    Ok(())
}
