//! Timings of the prover: for each size given, a random prime of that many
//! bits is proved on the threads given (the first argument, 0 for all the
//! cores), then verified.
//!
//! ```text
//! cargo run --release --example timing -- [threads] [bits...]
//! cargo run --release --example timing -- [threads] --engine cpu|gpu[N]|auto [bits...]
//! cargo run --release --example timing -- [threads] --schedule auto|two-phase|alternating [bits...]
//! ```

use std::time::Instant;

use dashu_base::BitTest as _;
use dashu_ecpp::{prove, verify_with_threads, EngineChoice, ProveOptions, Rng, Schedule};
use dashu_int::UBig;

fn main() {
    // --engine cpu|gpu[N]|auto comes out of the arguments; then the first
    // number is the thread count, the others the sizes
    let mut engine = EngineChoice::Auto;
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    if let Some(at) = args.iter().position(|arg| arg == "--engine") {
        engine = EngineChoice::parse(args.get(at + 1).expect("--engine needs a name")).expect("--engine needs cpu, gpuN or auto");
        args.drain(at..=at + 1);
    }
    let mut schedule = Schedule::Auto;
    if let Some(at) = args.iter().position(|arg| arg == "--schedule") {
        schedule = Schedule::parse(args.get(at + 1).expect("--schedule needs a name")).expect("--schedule needs auto, two-phase or alternating");
        args.drain(at..=at + 1);
    }
    let mut args = args.into_iter();
    let threads: Option<usize> = args.next().map(|arg| arg.parse().expect("a number of threads")).filter(|&threads| threads > 0);
    let verbose = std::env::var_os("ECPP_TIMING_VERBOSE").is_some();
    let sizes: Vec<usize> = args.map(|arg| arg.parse().expect("a size in bits")).collect();
    let sizes = if sizes.is_empty() { vec![1024, 2048, 4096] } else { sizes };
    let all = || std::thread::available_parallelism().map_or(1, |n| n.get());
    // ECPP_TIMING_SEED picks other random primes than the default ones
    let seed: u64 = std::env::var("ECPP_TIMING_SEED").ok().and_then(|value| value.parse().ok()).unwrap_or(2026);
    let mut rng = Rng::from_seed(seed);
    for bits in sizes {
        let n = random_prime(&mut rng, bits);
        // ECPP_TIMING_TDIVEXP overrides FLINT's trial division bound (a tuning experiment)
        let params = dashu_ecpp::Params {
            tdivexp: std::env::var("ECPP_TIMING_TDIVEXP").ok().map(|value| value.parse().expect("an exponent")),
            ..Default::default()
        };
        // ECPP_TIMING_CACHE names a directory for the class data (the cache)
        let cache_dir = std::env::var_os("ECPP_TIMING_CACHE").map(std::path::PathBuf::from);
        let options = ProveOptions { threads, seed: Some(1), verbose, params, cache_dir, engine: engine.clone(), schedule, ..Default::default() };
        if verbose {
            // the number, to prove it with something else
            eprintln!("ecpp: {bits} bits: n = {n}");
        }
        let start = Instant::now();
        let certificate = prove(&n, &options).unwrap_or_else(|error| panic!("{bits} bits: {error}"));
        let proved = start.elapsed();
        let start = Instant::now();
        verify_with_threads(&n, &certificate, threads.unwrap_or_else(all)).unwrap();
        let verified = start.elapsed();
        // what the steps cost: the largest discriminant and class number among them
        let (mut largest, mut classes) = (0i64, 0usize);
        for d in &certificate.discriminants {
            largest = largest.max(d.unsigned_abs() as i64);
            classes = classes.max(dashu_quadratic::reduced_forms(*d).len());
        }
        let picked = schedule.picked(bits, threads.unwrap_or_else(all));
        eprintln!(
            "{bits} bits (seed {seed}) on {} thread(s) with the {engine} engine, {picked}: proved in {proved:.2?}, verified in {verified:.2?}; {} steps, largest |D| {largest}, largest class number {classes}",
            threads.unwrap_or_else(all),
            certificate.steps.len()
        );
    }
}

/// A random prime with `bits` bits, the three top bits set.  The small
/// factors are tried first: a BPSW of a candidate is dear at the large
/// sizes, and a random odd number is prime once in hundreds of them.
fn random_prime(rng: &mut Rng, bits: usize) -> UBig {
    // the primes below 2000, by the sieve of Eratosthenes
    let primes: Vec<UBig> = {
        let limit = 2000usize;
        let mut sieve = vec![true; limit];
        let mut primes = Vec::new();
        for p in 2..limit {
            if sieve[p] {
                primes.push(UBig::from(p as u32));
                for multiple in (p * p..limit).step_by(p) {
                    sieve[multiple] = false;
                }
            }
        }
        primes
    };
    let top = UBig::ONE << (bits - 2);
    loop {
        let candidate = (rng.next_below(&top) << 2usize) | (&top << 1usize) | &top | UBig::ONE;
        if !primes.iter().all(|p| (&candidate % p) != UBig::ZERO) {
            continue;
        }
        if dashu_ntheory::is_probable_prime(&candidate) {
            assert_eq!(candidate.bit_len(), bits);
            return candidate;
        }
    }
}
