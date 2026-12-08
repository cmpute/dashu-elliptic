//! ECPP on several numbers at once: N₁, …, Nₘ in one ring, every (N, D)
//! candidate an instance, and the two scalar multiplications of the test
//! each in one batch.
//!
//! ```text
//! cargo run --release --example ecpp_batch
//! DASHU_MONTY_CUDA_ECPP_BITS=1024 DASHU_MONTY_CUDA_ECPP_NUMBERS=6 \
//!   cargo run --release --example ecpp_batch
//! ```
//!
//! The ring is made with `Device::ring_per_modulus`: instance i computes
//! with `moduli[i % m]`.  All the numbers share one shape, so they should
//! be of about the same size: a smaller modulus is padded up to the largest
//! and costs as much.  Here they differ by eighths of the largest.
//!
//! For a candidate the curve and its point are those of `ecpp_ladder`, and
//! the order m is q·s with q prime.  The test is [s]P ≠ O and [q]([s]P) = O,
//! and that is two ladders:
//!
//! 1. [s]P for every candidate at once.  A Z of 0 is the point at
//!    infinity: the candidate is out.
//! 2. [q]([s]P) for every candidate at once, from x([s]P) mod N, which
//!    `host::recover_per_modulus` brings down in between (one modular
//!    inverse per number).  A Z of 0 is the second half of the test.
//!
//! This is what certifying a proof tree looks like: the nodes wait in a
//! pool, and every batch takes as many of one size as the shape holds.

#[path = "common/ecpp.rs"]
mod ecpp;

use std::time::Instant;

use dashu_int::ops::BitTest;
use dashu_monty_cuda::{host, shape, Device, Error, LadderInput, Scalar, UBig};

use ecpp::{candidates_of, env, Candidate, Rng};

/// Instance i is a candidate of number `i % numbers.len()`: its c-th one,
/// c = i / numbers.len(), repeated when the number has fewer.
fn candidate_of(i: usize, numbers: &[Vec<Candidate>]) -> (usize, usize) {
    let j = i % numbers.len();
    (j, (i / numbers.len()).min(numbers[j].len() - 1))
}

fn main() -> Result<(), Error> {
    let bits = env("DASHU_MONTY_CUDA_ECPP_BITS", 512);
    let wanted = env("DASHU_MONTY_CUDA_ECPP_NUMBERS", 4);
    let dev = Device::new(0)?;
    let stream = dev.default_stream();
    let mut rng = Rng(2026_1205);

    // the pool: probable primes with at least one candidate each, of sizes
    // from `bits` down by eighths
    let mut pool: Vec<(UBig, Vec<Candidate>)> = Vec::new();
    while pool.len() < wanted {
        let size = bits - bits / 8 * pool.len();
        let n = rng.prime(size);
        let candidates = candidates_of(&n, &mut rng);
        if !candidates.is_empty() {
            pool.push((n, candidates));
        }
    }
    for (j, (n, candidates)) in pool.iter().enumerate() {
        println!(
            "N{}: {} bits, {} candidate(s)",
            j + 1,
            n.bit_len(),
            candidates.len()
        );
    }

    // the batch: all the candidates, the numbers in turn
    let numbers: Vec<Vec<Candidate>> = pool.iter().map(|(_, c)| c.clone()).collect();
    let moduli: Vec<UBig> = pool.iter().map(|(n, _)| n.clone()).collect();
    let rounds = numbers.iter().map(|c| c.len()).max().expect("a number");
    let count = numbers.len() * rounds;
    let of = |f: &dyn Fn(&Candidate) -> UBig| -> Vec<UBig> {
        (0..count)
            .map(|i| {
                let (j, c) = candidate_of(i, &numbers);
                f(&numbers[j][c])
            })
            .collect()
    };
    let largest = moduli.iter().map(|n| n.bit_len()).max().expect("a number");
    let ring = dev.ring_per_modulus(&moduli, shape::suggest_ladder(largest))?;
    println!(
        "one ring for them: shape {}, {} curves at once; the {} instances go in one batch",
        ring.shape(),
        ring.ladder_capacity()?,
        count
    );

    // 1. [s]P for every candidate
    let (a, b, x, s) = (
        of(&|c| c.a.clone()),
        of(&|c| c.b.clone()),
        of(&|c| c.point.clone().expect("a point").0),
        of(&|c| c.s.clone()),
    );
    let longest = s.iter().map(|k| k.bit_len()).max().expect("a scalar") as u64;
    let start = Instant::now();
    let (xs, zs) = ring.ladder(
        &stream,
        &LadderInput::Weierstrass {
            a: &a,
            b: &b,
            x: &x,
        },
        &Scalar::PerInstance(&s),
        0..longest,
    )?;
    let points = host::recover_per_modulus(
        &ring.to_ubig(&stream, &xs)?,
        &ring.to_ubig(&stream, &zs)?,
        ring.moduli(),
    );
    println!(
        "\n[s]P for every candidate: {count} instances, {longest} bits of scalar, {:.3} ms",
        start.elapsed().as_secs_f64() * 1e3
    );

    // 2. [q]([s]P): from x([s]P), where there is one
    let (mut xq, q) = (x.clone(), of(&|c| c.q.clone()));
    for (i, point) in points.iter().enumerate() {
        if let host::Point::Affine(x) = point {
            xq[i] = x.clone();
        }
    }
    let longest = q.iter().map(|k| k.bit_len()).max().expect("a scalar") as u64;
    let start = Instant::now();
    let (_, zs) = ring.ladder(
        &stream,
        &LadderInput::Weierstrass {
            a: &a,
            b: &b,
            x: &xq,
        },
        &Scalar::PerInstance(&q),
        0..longest,
    )?;
    let at_infinity = ring.is_zero(&stream, &zs)?;
    println!(
        "[q]([s]P) for every candidate: {count} instances, {longest} bits of scalar, {:.3} ms",
        start.elapsed().as_secs_f64() * 1e3
    );

    println!();
    let mut proven = 0;
    for (j, (_, candidates)) in pool.iter().enumerate() {
        let mut holds = false;
        for (c, cand) in candidates.iter().enumerate() {
            let i = j + c * numbers.len();
            let first = match &points[i] {
                host::Point::Affine(_) => "[s]P is not at infinity",
                host::Point::Zero => "[s]P is at infinity",
                host::Point::Factor(_) => "[s]P found a factor (!)",
            };
            let second = if at_infinity[i] {
                "[q]([s]P) = O"
            } else {
                "[q]([s]P) ≠ O"
            };
            let ok = matches!(points[i], host::Point::Affine(_)) && at_infinity[i];
            holds |= ok;
            println!(
                "  N{}, D = −{:>3}, {}: {first}, {second} ⇒ {}",
                j + 1,
                cand.d,
                cand.side(),
                if ok { "the step holds" } else { "no" }
            );
        }
        proven += holds as usize;
        if !holds {
            println!(
                "  N{j}: no candidate holds here; more D would be tried",
                j = j + 1
            );
        }
    }
    println!(
        "\n{proven} of {} numbers have a candidate that holds",
        pool.len()
    );
    Ok(())
}
