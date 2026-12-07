//! ECM stage 1 with the Montgomery ladder: a batch of curves, one scalar
//! (the product of the prime powers up to B1), and the gcd step that finds
//! the factor.
//!
//! ```text
//! cargo run --release --example ecm_stage1
//! DASHU_MONTY_CUDA_ECM_BITS=2048 DASHU_MONTY_CUDA_ECM_FACTOR_BITS=48 \
//!   DASHU_MONTY_CUDA_ECM_B1=50000 cargo run --release --example ecm_stage1
//! ```
//!
//! The number is the product of a small prime (the factor to find) and a
//! large one.  The curves are GMP-ECM's, by sigma.

use std::time::Instant;

use dashu_int::ops::BitTest;
use dashu_monty_cuda::{
    host, shape, CudaStream, Device, Error, LadderInput, MontgomeryRing, Scalar, UBig,
};

fn env(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .map(|v| v.parse().expect(name))
        .unwrap_or(default)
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

    fn prime(&mut self, bits: usize) -> UBig {
        loop {
            let mut n = UBig::from(0u8);
            for i in 0..bits.div_ceil(64) {
                n |= UBig::from(self.next()) << (64 * i);
            }
            // the top word may hold more bits than asked for
            n &= (UBig::from(1u8) << bits) - UBig::from(1u8);
            n.set_bit(bits - 1);
            n.set_bit(0);
            if host::is_probable_prime(&n) {
                return n;
            }
        }
    }
}

/// The stage 1 exponent: every prime power up to `b1`.
fn stage1_exponent(b1: u64) -> UBig {
    let mut sieve = vec![true; b1 as usize + 1];
    let mut k = UBig::from(1u8);
    for p in 2..=b1 {
        if sieve[p as usize] {
            let mut m = p * p;
            while m <= b1 {
                sieve[m as usize] = false;
                m += p;
            }
            let (mut e, mut q) = (0usize, p);
            while q <= b1 {
                e += 1;
                q *= p;
            }
            k *= UBig::from(p).pow(e);
        }
    }
    k
}

fn main() -> Result<(), Error> {
    let bits = env("DASHU_MONTY_CUDA_ECM_BITS", 512);
    let factor_bits = env("DASHU_MONTY_CUDA_ECM_FACTOR_BITS", 40);
    let b1 = env("DASHU_MONTY_CUDA_ECM_B1", 10_000) as u64;
    let curves = std::env::var("DASHU_MONTY_CUDA_ECM_CURVES")
        .ok()
        .map(|v| v.parse().expect("curves"));

    let mut rng = Rng(2026_1204);
    let (p, q) = (rng.prime(factor_bits), rng.prime(bits));
    let n = &p * &q;

    let dev = Device::new(0)?;
    let stream = dev.default_stream();
    // a shape with ladders for the modulus (a small build may leave the
    // default shape without them)
    let ring = dev.ring(n.clone(), shape::suggest_ladder(n.bit_len()))?;
    run(&ring, &stream, p, b1, curves)
}

fn run(
    ring: &MontgomeryRing,
    stream: &std::sync::Arc<CudaStream>,
    p: UBig,
    b1: u64,
    curves: Option<usize>,
) -> Result<(), Error> {
    let n = ring.modulus().clone();
    let capacity = ring.ladder_capacity()?;
    let curves = curves.unwrap_or(capacity).max(1);
    let k = stage1_exponent(b1);
    println!(
        "N = {} bits, B1 = {b1}: the exponent has {} bits",
        n.bit_len(),
        k.bit_len()
    );
    println!(
        "shape {} ({} curves at once; {curves} per batch)",
        ring.shape(),
        capacity
    );

    let mut sigma = 6u32;
    let mut tried = 0usize;
    let start = Instant::now();
    loop {
        let sigmas: Vec<u32> = (0..curves).map(|i| sigma + i as u32).collect();
        sigma += curves as u32;
        let t = Instant::now();
        let (x, z) = ring.ladder(
            stream,
            &LadderInput::Suyama { sigmas: &sigmas },
            &Scalar::Shared(&k),
            0..k.bit_len() as u64,
        )?;
        // to_ubig waits for the kernels: the loop below sees whole batches
        let (xs, zs) = (ring.to_ubig(stream, &x)?, ring.to_ubig(stream, &z)?);
        let points = host::recover(&xs, &zs, &n);
        tried += curves;
        let found: Vec<(usize, &UBig)> = points
            .iter()
            .enumerate()
            .filter_map(|(i, pt)| match pt {
                host::Point::Factor(g) => Some((i, g)),
                _ => None,
            })
            .collect();
        println!(
            "{tried:>7} curves, sigma {first}.., {elapsed:.3} s for the batch",
            first = sigma - curves as u32,
            elapsed = t.elapsed().as_secs_f64()
        );
        if let Some((i, g)) = found.first() {
            println!();
            println!(
                "factor found with sigma {} after {tried} curves:",
                sigmas[*i]
            );
            println!("  {g}");
            let known = if **g == p { "is" } else { "is not" };
            println!("  (it {known} the prime we put in)");
            println!("  {:.3} s in all", start.elapsed().as_secs_f64());
            return Ok(());
        }
        if tried >= 64 * curves {
            println!("no factor in {tried} curves: raise B1 or lower the factor size");
            return Ok(());
        }
    }
}
