//! Modpows timed: odd candidates N of 1024, 4096 and 20000 bits, each with
//! 2^(N-1) mod N (the test behind BPSW), a batch of 1, 64, 256, ... candidates
//! in one power, every candidate its own modulus; next to them the same powers
//! on the host, one core and as many cores as the quota allows (24 here).
//! Every size has a table for the default shape and one for the shape
//! [`shape::suggest_pow`] picks for it, when that is another.
//!
//! ```text
//! cargo run --release --example pow_bench
//! DASHU_MONTY_CUDA_BENCH_BITS=1024,4096 cargo run --release --example pow_bench
//! DASHU_MONTY_CUDA_BENCH_THREADS=24 cargo run --release --example pow_bench
//! DASHU_MONTY_CUDA_BENCH_DEVICE=1 cargo run --release --example pow_bench   # the other GPU
//! DASHU_MONTY_CUDA_BENCH_SHAPES=1 cargo run --release --example pow_bench   # and one by shape
//! DASHU_MONTY_CUDA_BENCH_SHAPE=32,5 DASHU_MONTY_CUDA_BENCH_NOHOST=1 \
//!   DASHU_MONTY_CUDA_BENCH_NOCAP=1 cargo run --release --example pow_bench   # one shape, GPU only
//! ```
//!
//! Run it on an idle GPU.  A batch on the GPU is four steps, each timed: the
//! ring (the constants of the candidates' moduli, for as many instances as the
//! ring holds), the base up, the power, the results down.  The host lines are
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
/// Returns the times and the first result.
fn gpu_batch(
    dev: &Device,
    s: &Arc<CudaStream>,
    ns: &[UBig],
    shape: Option<Shape>,
    reps: usize,
) -> Result<(Times, UBig), Error> {
    let exps: Vec<UBig> = ns.iter().map(|n| n - UBig::from(1u8)).collect();
    let base = vec![UBig::from(2u8); ns.len()];
    // warm: loads the kernels of the shape
    drop(dev.ring_per_modulus(ns, shape)?);
    let mut best = Times {
        total: f64::INFINITY,
        ..Times::default()
    };
    let mut first = UBig::from(0u8);
    for _ in 0..reps {
        let now = Instant::now();
        let ring = dev.ring_per_modulus(ns, shape)?;
        let ring_time = now.elapsed().as_secs_f64();
        let now = Instant::now();
        let base = ring.from_ubig(s, &base)?;
        let upload_time = now.elapsed().as_secs_f64();
        let now = Instant::now();
        let powers = ring.pow(s, &base, &exps)?;
        s.synchronize()?;
        let power_time = now.elapsed().as_secs_f64();
        let now = Instant::now();
        let got = ring.to_ubig(s, &powers)?;
        let download_time = now.elapsed().as_secs_f64();
        let total = ring_time + upload_time + power_time + download_time;
        if total < best.total {
            best = Times {
                ring: ring_time,
                upload: upload_time,
                power: power_time,
                download: download_time,
                total,
            };
            first = got[0].clone();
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

/// One candidate on every shape that holds it: the best by the power, and
/// where the shapes of the tables stand.  Of each thread count only the two
/// smallest limb counts that hold N: a larger one does the work of a larger
/// number.
fn shapes_table(dev: &Device, ns: &[UBig], shown: &[Shape], show: usize) -> Result<(), Error> {
    let bits = ns[0].bit_len();
    let limbs = shape::min_limbs(bits);
    let mut rows: Vec<(Shape, f64)> = Vec::new();
    for tpi in [1u32, 2, 4, 8, 16, 32, 64, 128] {
        for l in limbs.div_ceil(tpi as usize) as u32..=limbs.div_ceil(tpi as usize) as u32 + 1 {
            let shape = Shape::new(tpi, l);
            if !shape::is_compiled(shape) {
                continue;
            }
            let (times, _) = gpu_batch(dev, &dev.default_stream(), &ns[..1], Some(shape), 2)?;
            rows.push((shape, times.power));
        }
    }
    rows.sort_by(|a, b| a.1.total_cmp(&b.1));
    println!(
        "  one candidate by shape, of the {} that hold N; the best {show} by the power:",
        rows.len()
    );
    println!("     TPI   L  instances at once      power");
    for (shape, time) in rows.iter().take(show) {
        let capacity = dev.ring(ns[0].clone(), Some(*shape))?.capacity();
        println!(
            "    {:>4} {:>3} {:>17}  {:>10}",
            shape.tpi,
            shape.l,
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
    // the shape of the table instead of the default one: `TPI,L`
    let forced = std::env::var("DASHU_MONTY_CUDA_BENCH_SHAPE").ok().map(|v| {
        let (tpi, l) = v
            .split_once(',')
            .expect("DASHU_MONTY_CUDA_BENCH_SHAPE is TPI,L");
        Shape::new(
            tpi.trim().parse().expect("TPI"),
            l.trim().parse().expect("L"),
        )
    });
    let with_host = std::env::var_os("DASHU_MONTY_CUDA_BENCH_NOHOST").is_none();
    let with_capacity = std::env::var_os("DASHU_MONTY_CUDA_BENCH_NOCAP").is_none();
    let dev = Device::new(ordinal)?;
    let s = dev.default_stream();
    let mut rng = Rng(2026_1219);
    println!("{} ({} host threads)", dev.name()?, threads);

    for bits in sizes {
        // the ring's constants take the host a while at the largest size:
        // fewer rounds there
        let reps = if bits <= 4096 { 5 } else { 2 };
        let largest = batches.iter().next_back().copied().unwrap_or(1);
        // the shapes of the tables: the one asked for, else the default one
        // and the one for powers where that is another
        let mut shapes: Vec<Shape> = match forced {
            Some(s) => vec![s],
            None => [shape::suggest(bits), shape::suggest_pow(bits)]
                .into_iter()
                .flatten()
                .collect(),
        };
        shapes.dedup();
        if shapes.is_empty() {
            println!("\nN = {bits} bits: no shape of this build holds it");
            continue;
        }
        let mut capacities = Vec::with_capacity(shapes.len());
        for shape in &shapes {
            capacities.push(dev.ring(rng.odd(bits), Some(*shape))?.capacity());
        }
        let full = capacities.iter().copied().max().unwrap_or(1);
        let ns: Vec<UBig> = (0..full.max(largest).max(threads))
            .map(|_| rng.odd(bits))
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
                "N = {bits} bits, shape {shape} (TPI {}, L = {}), {capacity} instances at once; exponent {bits} bits; power kernel: window {}",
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
