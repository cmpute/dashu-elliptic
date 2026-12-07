//! One ECPP step on the GPU: one prime candidate N, several discriminants
//! D, each with a curve and a scalar of its own, in one batch.
//!
//! ```text
//! cargo run --release --example ecpp_ladder
//! DASHU_MONTY_CUDA_ECPP_BITS=2048 cargo run --release --example ecpp_ladder
//! ```
//!
//! For a discriminant D ≡ 3 (mod 4) with class number 1 and (D/N) = 1,
//! Cornacchia's algorithm gives the trace A, |A| ≤ 2√N with A² − 4N a
//! multiple of |D|, and a curve with
//! j-invariant j(D) mod N, or its quadratic twist, has N + 1 − A points;
//! which of the two is not known before a point is multiplied.  Write the
//! order m as q·s with q prime: if q > (N^{1/4} + 1)², N is prime once a
//! point P of the curve is found with [s]P ≠ O and [q]([s]P) = O.
//!
//! The library computes [s]P for the candidates at once, both sides of A
//! among them, with a scalar of its own per curve: a non-zero Z is the
//! first half of the test, and this program finishes the second on the
//! host.  It then gives the same curves the scalars m: the point at
//! infinity, Z = 0, for the candidates that hold.
//!
//! The curve of j(D): with j = j(D) mod N, y² = x³ + ax + b for
//! a = −3j(j − 1728) and b = −2j(j − 1728)².

#[path = "common/ecpp.rs"]
mod ecpp;

use std::time::Instant;

use dashu_int::ops::BitTest;
use dashu_monty_cuda::{Device, Error, LadderInput, Scalar, UBig};

use ecpp::{candidates_of, ec_mul, env, Candidate, Rng};
fn main() -> Result<(), Error> {
    let bits = env("DASHU_MONTY_CUDA_ECPP_BITS", 512);
    let dev = Device::new(0)?;
    let stream = dev.default_stream();

    let mut rng = Rng(1);

    // a prime candidate with at least one D whose step holds: N is drawn
    // until the host finds one, so that the run shows a positive case (and
    // the candidates of the other side of A, when there are any)
    let (n, candidates) = loop {
        let n = rng.prime(bits);
        let candidates = candidates_of(&n, &mut rng);
        if candidates
            .iter()
            .any(|c| ec_mul(&c.point, &c.order, &c.a, &n).is_none())
        {
            break (n, candidates);
        }
    };
    println!(
        "N is a probable prime of {bits} bits; {} candidate(s):",
        candidates.len()
    );
    for c in &candidates {
        println!(
            "  D = −{:>3}, {}: order {} bits, q {} bits, scalar {} bits",
            c.d,
            c.side(),
            c.order.bit_len(),
            c.q.bit_len(),
            c.s.bit_len()
        );
    }

    let run = |a: &[UBig], b: &[UBig], x: &[UBig], k: &[UBig]| -> Result<Vec<bool>, Error> {
        let ring = dev.ring(n.clone(), None)?;
        let longest = k.iter().map(|v| v.bit_len()).max().unwrap() as u64;
        let t = Instant::now();
        let (_, zs) = ring.ladder(
            &stream,
            &LadderInput::Weierstrass { a, b, x },
            &Scalar::PerInstance(k),
            0..longest,
        )?;
        let zero = ring.is_zero(&stream, &zs)?;
        println!(
            "  shape {}, {} curves at once, {} bits of scalar: {:.3} ms",
            ring.shape(),
            ring.ladder_capacity()?,
            longest,
            t.elapsed().as_secs_f64() * 1e3
        );
        Ok(zero)
    };
    // (a, b, x(P), k) of the candidates `cs`
    let split = |cs: &[usize]| -> (Vec<UBig>, Vec<UBig>, Vec<UBig>, Vec<UBig>) {
        let of = |f: &dyn Fn(&Candidate) -> UBig| cs.iter().map(|&i| f(&candidates[i])).collect();
        (
            of(&|c| c.a.clone()),
            of(&|c| c.b.clone()),
            of(&|c| c.point.clone().unwrap().0),
            of(&|c| c.s.clone()),
        )
    };

    // [s]P for every candidate at once: Z ≠ 0 is the first half of the test
    println!("\n[s]P for every candidate:");
    let all: Vec<usize> = (0..candidates.len()).collect();
    let (a, b, x, s) = split(&all);
    let zero = run(&a, &b, &x, &s)?;

    // the second half on the host, [q]([s]P) = O, here as [m]P = O
    let mut good = Vec::new();
    for (i, c) in candidates.iter().enumerate() {
        let in_order = ec_mul(&c.point, &c.order, &c.a, &n).is_none();
        let ok = !zero[i] && in_order;
        println!(
            "  D = −{:>3}, {}: [s]P {} at infinity, [m]P {} ⇒ {}",
            c.d,
            c.side(),
            if zero[i] { "is" } else { "is not" },
            if in_order { "= O" } else { "≠ O" },
            if ok { "the step holds" } else { "no" }
        );
        if ok {
            good.push(i);
        }
    }

    // the same curves by the full order m: the point at infinity, as the
    // GPU has to see it
    if !good.is_empty() {
        println!("\n[m]P for the candidates that hold:");
        let (a, b, x, _) = split(&good);
        let m: Vec<UBig> = good.iter().map(|&i| candidates[i].order.clone()).collect();
        let zero = run(&a, &b, &x, &m)?;
        for (j, &i) in good.iter().enumerate() {
            println!(
                "  D = −{:>3}: Z {} ⇒ [m]P {}",
                candidates[i].d,
                if zero[j] { "= 0" } else { "≠ 0" },
                if zero[j] {
                    "is the point at infinity"
                } else {
                    "is NOT at infinity"
                }
            );
        }
    }
    Ok(())
}
