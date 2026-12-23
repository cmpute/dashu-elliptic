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
    Ok(())
}
