//! Ring constants timed: `ring_per_modulus` with identical moduli (a square
//! roots' batch: every element modulo the same n) against distinct moduli (a
//! Miller–Rabin wave: a candidate each), and one single-modulus ring taking
//! a longer batch in one call.
//!
//! ```text
//! DASHU_MONTY_CUDA_BENCH_DEVICE=1 cargo run --release -p dashu-monty-cuda --example ring_bench
//! DASHU_MONTY_CUDA_BENCH_BITS=36910,41007 …            # the moduli's size
//! DASHU_MONTY_CUDA_BENCH_COUNTS=92,229,744 …           # the batch sizes
//! DASHU_MONTY_CUDA_BENCH_EBITS=1000                    # the exponents' size
//! DASHU_MONTY_CUDA_BENCH_REPS=3                        # rounds, best kept
//! ```
//!
//! Run it on an idle GPU.  The host builds the constants while the machine
//! may be busy with a proof: the ring times of identical and distinct moduli
//! share the load, so their ratio is the number, the absolute times are
//! pessimistic.  One result per case is checked against the host.

use std::time::Instant;

use dashu_int::UBig;
use dashu_monty_cuda::{host, shape, Device, Shape};

fn env_usize(name: &str, default: &[usize]) -> Vec<usize> {
    std::env::var(name)
        .unwrap_or_else(|_| {
            default
                .iter()
                .map(|v| v.to_string())
                .collect::<Vec<_>>()
                .join(",")
        })
        .split(',')
        .map(|v| v.trim().parse().expect(name))
        .collect()
}

fn env_one(name: &str, default: usize) -> usize {
    env_usize(name, &[default])[0]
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

    /// A random odd number of `bits` bits with the top bit set, coprime
    /// with the transforms' modulus (a random odd one often is not: it
    /// tends to have the small factors of 2^k - 1).
    fn odd(&mut self, bits: usize, shape: Shape) -> UBig {
        loop {
            let mut n = UBig::from(0u8);
            for i in 0..bits.div_ceil(64) {
                n |= UBig::from(self.next()) << (64 * i);
            }
            n &= (UBig::from(1u8) << bits) - UBig::from(1u8);
            n.set_bit(bits - 1);
            n.set_bit(0);
            if shape.nmul_coprime(&n) {
                return n;
            }
        }
    }
}

fn ms(t: f64) -> String {
    if t >= 1.0 {
        format!("{:.1} ms", 1000.0 * t)
    } else {
        format!("{:.2} ms", 1000.0 * t)
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let device = env_one("DASHU_MONTY_CUDA_BENCH_DEVICE", 0);
    let bits = env_usize("DASHU_MONTY_CUDA_BENCH_BITS", &[36910]);
    let counts = env_usize("DASHU_MONTY_CUDA_BENCH_COUNTS", &[92, 229, 744]);
    let ebits = env_one("DASHU_MONTY_CUDA_BENCH_EBITS", 1000);
    let reps = env_one("DASHU_MONTY_CUDA_BENCH_REPS", 3);
    let dev = Device::new(device)?;
    let s = dev.default_stream();
    let mut rng = Rng(0x5EED_5EED_5EED_5EED);
    println!(
        "device {} ({} SMs), {} rep(s)",
        dev.ordinal(),
        dev.sm_count(),
        reps
    );

    for bits in bits {
        let Some(shape) = shape::suggest_nmul(bits) else {
            println!("{bits} bits: the build has no transform shape for it");
            continue;
        };
        let capacity = dev.ring(rng.odd(bits, shape), Some(shape))?.capacity();
        println!(
            "{bits} bits, shape {} (holds {} bits), a ring takes {} at once",
            shape,
            shape.max_bits(),
            capacity
        );
        for count in counts.iter().copied().filter(|&c| c > 0) {
            let one = rng.odd(bits, shape);
            // a ring holds `capacity` moduli: the build cases stay within it
            let build = count.min(capacity);
            let same: Vec<UBig> = std::iter::repeat(one.clone()).take(build).collect();
            let distinct: Vec<UBig> = (0..build).map(|_| rng.odd(bits, shape)).collect();
            let exps: Vec<UBig> = (0..count).map(|_| rng.odd(ebits, shape)).collect();
            let base = UBig::from(3u8);

            // the constants of K identical moduli, as a square roots' wave has
            let mut best = f64::INFINITY;
            for _ in 0..reps {
                let at = Instant::now();
                let ring = dev.ring_per_modulus(&same, Some(shape))?;
                best = best.min(at.elapsed().as_secs_f64());
                drop(ring);
            }
            let same_ms = best;

            // the constants of K distinct moduli, as a Miller–Rabin wave has
            let mut best = f64::INFINITY;
            for _ in 0..reps {
                let at = Instant::now();
                let ring = dev.ring_per_modulus(&distinct, Some(shape))?;
                best = best.min(at.elapsed().as_secs_f64());
                drop(ring);
            }
            let distinct_ms = best;

            // one modulus, one ring, the whole batch in one call
            let mut best = f64::INFINITY;
            let mut checked = false;
            for _ in 0..reps {
                let at = Instant::now();
                let ring = dev.ring(one.clone(), Some(shape))?;
                let ring_ms = at.elapsed().as_secs_f64();
                let at = Instant::now();
                let a = ring.from_ubig(&s, &vec![base.clone(); count])?;
                let r = ring.pow(&s, &a, &exps)?;
                let r = ring.to_ubig(&s, &r)?;
                let call_ms = at.elapsed().as_secs_f64();
                if !checked {
                    for (e, value) in exps.iter().zip(&r).take(3) {
                        assert_eq!(value, &host::pow_mod(&base, e, &one), "the batch's power");
                    }
                    checked = true;
                }
                best = best.min(ring_ms + call_ms);
            }
            println!(
                "  {count:>4}: identical {} | distinct {} | one ring + batch of {count} {}",
                ms(same_ms),
                ms(distinct_ms),
                ms(best)
            );
        }
    }
    Ok(())
}
