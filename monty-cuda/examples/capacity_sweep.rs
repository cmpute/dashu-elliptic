//! The capacity of every compiled shape, one modulus each: what a wave can
//! hold per transform length and digit size.
//!
//! DASHU_MONTY_CUDA_BENCH_DEVICE=1 cargo run --release -p dashu-monty-cuda --example capacity_sweep

use dashu_int::UBig;
use dashu_monty_cuda::{shape, Device, Shape};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let device = std::env::var("DASHU_MONTY_CUDA_BENCH_DEVICE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let dev = Device::new(device)?;
    let s = dev.default_stream();
    let mut rng_val = 0x5EEDu64;
    let mut next = || {
        rng_val ^= rng_val << 13;
        rng_val ^= rng_val >> 7;
        rng_val ^= rng_val << 17;
        rng_val
    };
    let mut odd = |bits: usize| {
        let mut n = UBig::from(next());
        for i in 1..bits.div_ceil(64) {
            n |= UBig::from(next()) << (64 * i);
        }
        n &= (UBig::from(1u8) << bits) - UBig::from(1u8);
        n.set_bit(bits - 1);
        n.set_bit(0);
        n
    };
    for lg in shape::nmul_lgs() {
        for b in shape::nmul_b_range(lg) {
            let shape = Shape::nmul(lg, b);
            // a random odd one often shares a small factor with 2^(b·2^lg)-1
            let ring = loop {
                match dev.ring(odd(shape.max_bits()), Some(shape)) {
                    Ok(ring) => break ring,
                    Err(dashu_monty_cuda::Error::TransformNotCoprime { .. }) => continue,
                    Err(e) => return Err(e.into()),
                }
            };
            println!(
                "n{lg}:{b} (holds {} bits): capacity {}",
                shape.max_bits(),
                ring.capacity()
            );
        }
    }
    // the schoolbook shapes the pow waves ride at 2000-16000 bits
    for bits in [2000, 3000, 4000, 6000, 8000, 12000, 16384] {
        if let Some(shape) = shape::suggest_pow(bits) {
            let ring = dev.ring(odd(shape.max_bits()), Some(shape))?;
            println!(
                "suggest_pow({bits}) = {shape:?}: capacity {}",
                ring.capacity()
            );
        }
    }
    // the schoolbook shapes `suggest` picks above 18000 bits, where the
    // capacity falls towards the wave counts a square roots' batch needs:
    // walk the sizes, and where `suggest`'s shape changes, its capacity —
    // the exact steps of the capacity, as Rust table lines
    let mut last: Option<(Shape, usize)> = None;
    let mut first_bits = 0usize;
    for bits in (18000..=98300).step_by(32) {
        let Some(shape) = shape::suggest(bits) else { continue };
        let known = last.filter(|(s, _)| *s == shape);
        let capacity = match known {
            Some((_, cap)) => cap,
            None => dev.ring(odd(shape.max_bits()), Some(shape))?.capacity(),
        };
        if last.is_none() || known.is_none() {
            if let Some((s, cap)) = last {
                println!("    ({first_bits}, {cap}), // {s:?} holds {} bits", s.max_bits());
            }
            first_bits = bits;
            last = Some((shape, capacity));
        }
    }
    if let Some((s, cap)) = last {
        println!("    ({first_bits}, {cap}), // {s:?} holds {} bits", s.max_bits());
    }
    // the powers at the opened lg = 12 digit sizes: the kernel's wall time
    // per wave at 46620-bit operands (the band the smaller digits reopen),
    // the anchors the pricing needs
    let counts = [64usize, 92, 184];
    for b in 12u32..=15 {
        let shape = Shape::nmul(12, b);
        let mut moduli: Vec<UBig> = (0..counts[counts.len() - 1]).map(|_| odd(46620)).collect();
        moduli.retain(|m| shape.nmul_coprime(m));
        let ring = loop {
            match dev.ring_per_modulus(&moduli, Some(shape)) {
                Ok(ring) => break ring,
                Err(dashu_monty_cuda::Error::BatchTooLarge { max, .. }) => {
                    moduli.truncate(max);
                }
                Err(e) => return Err(e.into()),
            }
        };
        let exps: Vec<UBig> = moduli.iter().map(|m| m - UBig::ONE).collect();
        let bases = vec![UBig::from(2u8); moduli.len()];
        let a = ring.from_ubig(&s, &bases)?;
        let mut best = f64::INFINITY;
        for _ in 0..2 {
            let at = std::time::Instant::now();
            let r = ring.pow(&s, &a, &exps)?;
            let _ = ring.to_ubig(&s, &r)?;
            best = best.min(at.elapsed().as_secs_f64());
        }
        println!(
            "pow n12:{b} x {} of 46620 bits: {:.2} s (capacity {})",
            moduli.len(),
            best,
            ring.capacity()
        );
    }
    Ok(())
}
