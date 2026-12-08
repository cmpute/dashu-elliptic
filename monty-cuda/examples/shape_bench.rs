//! Times the Montgomery product of every candidate shape for a few sizes,
//! to pick the default shape.
//!
//! ```text
//! DASHU_MONTY_CUDA_BENCH_BITS=256,1024,4096 cargo run --release --example shape_bench
//! ```
//!
//! Each shape gets a batch that fills the GPU (twice its capacity, at most
//! `DASHU_MONTY_CUDA_BENCH_MAX` instances) and a chain of dependent products;
//! the figure is the time of one product for one instance.  The best of
//! several runs is kept, so a GPU busy with something else inflates all the
//! figures but rarely changes the order.

use std::str::FromStr;
use std::time::Instant;

use dashu_monty_cuda::{shape, Device, Error, UBig};

/// An odd modulus of exactly `bits` bits (at least 2), with a non-trivial
/// low limb.
fn modulus_of(bits: usize) -> UBig {
    let low = UBig::from(0x9e37_79b9_7f4a_7c15u64);
    let mut m = if bits > 64 {
        low << (bits - 64)
    } else {
        low % (UBig::from(1u8) << (bits - 1))
    };
    m.set_bit(bits - 1);
    m.set_bit(0);
    m
}

fn main() -> Result<(), Error> {
    let bits_list: Vec<usize> = std::env::var("DASHU_MONTY_CUDA_BENCH_BITS")
        .unwrap_or_else(|_| "256,512,1024,2048,4096,8192,16384".into())
        .split(',')
        .map(|b| usize::from_str(b.trim()).expect("bits"))
        .collect();
    let max_instances: usize = std::env::var("DASHU_MONTY_CUDA_BENCH_MAX")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(400_000);

    let dev = Device::new(0)?;
    let stream = dev.default_stream();
    println!(
        "{}: {} SMs, driver {}",
        dev.name()?,
        dev.sm_count(),
        dev.driver_version()
    );
    println!("   bits  shape  capacity instances  ns/mul-inst  regs   rel");
    // DASHU_MONTY_CUDA_BENCH_SCAN=1: every compiled (TPI, L) near the size, not
    // only the candidates of the reference rule
    let scan = std::env::var_os("DASHU_MONTY_CUDA_BENCH_SCAN").is_some();
    for bits in bits_list {
        let modulus = modulus_of(bits);
        let mut results = Vec::new();
        let n_min = shape::min_limbs(bits);
        let mut shapes = shape::candidates(bits);
        if scan {
            shapes = dev
                .shapes()
                .into_iter()
                .filter(|s| {
                    s.limbs() >= n_min && (s.l - n_min.div_ceil(s.tpi as usize) as u32) % 4 == 0
                })
                .collect();
        }
        for shape in shapes {
            let ring = dev.ring(modulus.clone(), Some(shape))?;
            let capacity = ring.capacity();
            let count = (2 * capacity)
                .min(max_instances)
                .max(shape.instances_per_block());
            // small odd values: below any modulus (the kernels do not branch on data)
            let values = |step: u64| -> Vec<UBig> {
                (0..count)
                    .map(|i| UBig::from(2 * (i as u64) * step + 1))
                    .collect()
            };
            let (mut a, mut b, mut c) = (
                ring.from_ubig(&stream, &values(1))?,
                ring.from_ubig(&stream, &values(3))?,
                ring.zeros(&stream, count)?,
            );
            // a dependent chain; the three buffers take turns
            const ITERS: u32 = 48;
            let mut best = f64::INFINITY;
            for _ in 0..4 {
                let start = Instant::now();
                for _ in 0..ITERS {
                    ring.mul_to(&stream, &mut c, &a, &b)?;
                    std::mem::swap(&mut a, &mut c);
                    ring.mul_to(&stream, &mut c, &a, &b)?;
                    std::mem::swap(&mut b, &mut c);
                }
                stream.synchronize()?;
                best = best.min(start.elapsed().as_secs_f64());
            }
            let per = best * 1e9 / (2.0 * f64::from(ITERS) * count as f64);
            results.push((per, shape, capacity, count, ring.kernel_registers()?));
        }
        let fastest = results.iter().map(|r| r.0).fold(f64::INFINITY, f64::min);
        for (per, shape, capacity, count, regs) in results {
            println!(
                "{:>7} {:>6} {:>9} {:>9} {:>11.1} {:>5} {:>4.2}x",
                bits,
                shape,
                capacity,
                count,
                per,
                regs,
                per / fastest,
            );
        }
    }
    Ok(())
}
