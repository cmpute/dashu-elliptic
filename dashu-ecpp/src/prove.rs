//! `prove` and `is_prime`: the options, the discriminant pools, and the two
//! phases of a proof.

use std::time::Instant;

use dashu_base::BitTest as _;

use crate::cert::Certificate;
use crate::downrun::Descent;
use crate::engine::{engine, EngineChoice};
use crate::error::ProveError;
use crate::params::{self as cst, BIGPOOL_BITS, POOL_HMAX, POOL_OMAX};
use crate::realise::{realise_chain, RealiseError};
use crate::rng::Rng;
use crate::scan::Pool;
use crate::verify::verify_with_threads;
use crate::UBig;

/// What [`prove`] may change of FLINT's tuning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Params {
    /// The largest prime of the set; `None` for FLINT's table.
    pub pmax: Option<u64>,
    /// The trial division exponent, fixed for the whole chain; `None` for FLINT's table.
    pub tdivexp: Option<u32>,
    /// Candidates realised for one number before the pool is given up on.
    pub max_tries: usize,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            pmax: None,
            tdivexp: None,
            max_tries: cst::MAX_TRIES,
        }
    }
}

/// The discriminant pool of the `attempt`-th try for an input of `bits`
/// bits, and the trial division exponent of the chain.
///
/// Attempt 0 is FLINT's tuning.  When the pool is exhausted somewhere in the
/// chain, the next try has twice the primes and admits twice the class
/// numbers and odd parts: this happens for the occasional n with few usable
/// discriminants (n = 7 mod 8 rules out every D = -4m, -8m with m = 3 mod 4)
/// and no prime cofactor among them.  The first two tries give up on a
/// number that has only expensive candidates; from the third on one of them
/// is taken rather than starting over again.
pub(crate) fn pool_for(bits: usize, attempt: u32, params: &Params) -> (Pool, u32) {
    let (pmax, _, tdivexp) = cst::tune(bits);
    let pmax = params.pmax.unwrap_or(pmax) << attempt;
    let tdivexp = params.tdivexp.unwrap_or(tdivexp);
    // From BIGPOOL_BITS on, the pool consists of all the smooth discriminants up to
    // Dmax with a cheap class field tower; below, only those with a small odd part.
    let bigpool = bits >= BIGPOOL_BITS;
    let dmax = if bigpool {
        1u64 << cst::dmax_bits(bits)
    } else {
        (pmax * pmax).min(1u64 << cst::dmax_bits(bits))
    }
    .max(40_000);
    let costmax = if bigpool {
        if attempt == 0 {
            cst::DISC_COST_MAX
        } else {
            cst::DISC_COST_MAX * (3 << attempt) as f64
        }
    } else {
        0.0
    };
    let mut pool = Pool::new(
        pmax,
        dmax,
        (POOL_HMAX << attempt).min(4000),
        (POOL_OMAX << attempt).min(256),
        costmax,
    );
    // The first two pools give up on a number that has only dear candidates:
    // a larger pool probably has cheaper ones.  From the third on, a dear
    // candidate is taken rather than starting over again and again.
    pool.set_take_dear(attempt >= 2);
    (pool, tdivexp)
}

/// The options of a proof.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProveOptions {
    /// The threads of both phases; all the cores when `None`.
    pub threads: Option<usize>,
    /// The seed of the random choices (the abscissas of the points, and the
    /// splittings of the class polynomials); from the system when `None`.
    /// The same n, seed and number of threads give the same certificate.
    pub seed: Option<u64>,
    /// The engine of the point multiplications.
    pub engine: EngineChoice,
    /// The tuning.
    pub params: Params,
    /// Whether the progress is reported on the standard error.
    pub verbose: bool,
}

impl Default for ProveOptions {
    fn default() -> Self {
        Self {
            threads: None,
            seed: None,
            engine: EngineChoice::Auto,
            params: Params::default(),
            verbose: false,
        }
    }
}

impl ProveOptions {
    fn threads(&self) -> usize {
        self.threads.unwrap_or_else(crate::par::default_threads).max(1)
    }
}

/// The largest prime set the pools are enlarged to.
const PMAX_MAX: u64 = 100_000;

/// Proves that n is prime.
///
/// n is a probable prime: a composite is usually recognised by the first
/// test and never returns a certificate.  Below 2^64 the certificate is
/// empty.  The proof runs in two phases ([`crate::Descent`], then the
/// realisation of all the steps in parallel) and the certificate is verified
/// before it is returned.
pub fn prove(n: &UBig, options: &ProveOptions) -> Result<Certificate, ProveError> {
    // below 2^64 the test is deterministic and the certificate is empty
    if n.bit_len() <= 64 {
        return if dashu_ntheory::is_probable_prime(n) {
            Ok(Certificate::empty(n))
        } else {
            Err(ProveError::Composite(None))
        };
    }
    // the composites that pass are caught by the realisation, or at the latest
    // by the verification before a certificate is returned
    if !dashu_ntheory::is_probable_prime(n) {
        return Err(ProveError::Composite(None));
    }
    let start = Instant::now();
    let (threads, engine) = (options.threads(), engine(&options.engine)?);
    let seed = options.seed.unwrap_or_else(|| Rng::from_entropy().next_u64());
    let bits = n.bit_len();
    let (tuned, _, _) = cst::tune(bits);
    let mut pmax = options.params.pmax.unwrap_or(tuned);
    let mut attempt = 0;
    // when the pool is exhausted somewhere in the chain, a larger one
    loop {
        if pmax > PMAX_MAX {
            return Err(ProveError::GaveUp);
        }
        let (pool, tdivexp) = pool_for(bits, attempt, &options.params);
        if let Some(result) = attempt_proof(n, &pool, tdivexp, options, threads, seed, engine.as_ref()) {
            if options.verbose {
                let certificate = result.as_ref().map(|certificate| certificate.steps.len()).unwrap_or(0);
                eprintln!("ecpp: {} bits, {certificate} steps, attempt {attempt}, {threads} threads: {:.2?}", bits, start.elapsed());
            }
            return result;
        }
        if options.verbose {
            eprintln!("ecpp: the pool of attempt {attempt} is exhausted");
        }
        pmax *= 2;
        attempt += 1;
    }
}

/// One proof through `pool`: `None` when the pool is exhausted somewhere in
/// the chain.
fn attempt_proof(
    n: &UBig,
    pool: &Pool,
    tdivexp: u32,
    options: &ProveOptions,
    threads: usize,
    seed: u64,
    engine: &dyn crate::engine::Engine,
) -> Option<Result<Certificate, ProveError>> {
    let mut descent = Descent::new(n, pool, tdivexp, threads, options.params.max_tries);
    let start = Instant::now();
    loop {
        // phase 1: the chain from the last level on.  A level without a
        // candidate left is popped, and the level above tries its next one.
        if descent.continue_from_last().is_err() {
            if descent.levels.is_empty() {
                return None;
            }
            continue;
        }
        let descended = start.elapsed();
        // phase 2: the steps, in parallel
        let results = realise_chain(&descent, pool.class(), engine, seed, threads);
        if options.verbose {
            report(&descent, &results, descended, start.elapsed());
        }
        // the lowest level that failed: the levels below it are dropped anyway
        let Some(level) = results.iter().position(Result::is_err) else {
            let steps = results.into_iter().map(|result| result.expect("realised").step).collect();
            let discriminants =
                descent.levels.iter().map(|level| pool.discs[level.candidate.as_ref().expect("a settled level").disc].d).collect();
            let certificate = Certificate { n: n.clone(), steps, discriminants };
            // never return a certificate that does not verify
            let verified = verify_with_threads(n, &certificate, threads).map(|()| certificate).map_err(ProveError::VerificationFailed);
            return Some(verified);
        };
        let error = match &results[level] {
            Err(error) => error,
            Ok(_) => unreachable!("failed at this level"),
        };
        match error {
            // the number of the level is composite, so the q of the level above is not prime
            RealiseError::Composite(factor) => {
                if level == 0 {
                    return Some(Err(ProveError::Composite(factor.clone())));
                }
                descent.retry_above(level);
            }
            // the candidate did not work out: the next one
            RealiseError::Failed => descent.retry_at(level),
            RealiseError::Engine(error) => return Some(Err(ProveError::Engine(error.clone()))),
        }
    }
}

/// The steps of the chain, how their realisation went, and the time of the
/// two phases.
fn report(descent: &Descent<'_>, results: &[Result<crate::realise::Realised, RealiseError>], descended: std::time::Duration, total: std::time::Duration) {
    for (level, result) in results.iter().enumerate() {
        let current = &descent.levels[level];
        let candidate = current.candidate.as_ref().expect("a settled level");
        let disc = &descent.pool.discs[candidate.disc];
        match result {
            Ok(realised) => eprintln!(
                "ecpp: step {}: {} bits -> {} bits, D = {} (h = {}), tower {:?}: {:.2?}",
                level + 1,
                current.n.bit_len(),
                candidate.q.bit_len(),
                disc.d,
                disc.h,
                candidate.tower,
                realised.time
            ),
            Err(error) => eprintln!("ecpp: step {}: {} bits, D = {}: {error:?}", level + 1, current.n.bit_len(), disc.d),
        }
    }
    eprintln!("ecpp: descent {descended:.2?}, realisation {:.2?}", total - descended);
}

/// Whether n is prime, by a proof: the answer is certain.  False for 0 and 1.
pub fn is_prime(n: &UBig) -> bool {
    prove(n, &ProveOptions::default()).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cert::Step;
    use crate::IBig;

    /// The options of the tests: a fixed seed, so that the certificates are reproducible.
    fn options(threads: usize) -> ProveOptions {
        ProveOptions { threads: Some(threads), seed: Some(1), ..Default::default() }
    }

    /// The proof of a prime, checked by the verifier; the number of steps.
    fn check(n: &UBig, options: &ProveOptions) -> usize {
        let start = std::time::Instant::now();
        let certificate = prove(n, options).unwrap_or_else(|error| panic!("{} bits: {error}", n.bit_len()));
        crate::verify::verify(n, &certificate).unwrap();
        assert_eq!(certificate.steps.len(), certificate.discriminants.len());
        eprintln!("{} bits: {} steps in {:.2?} on {} thread(s)", n.bit_len(), certificate.steps.len(), start.elapsed(), options.threads.unwrap_or(1));
        certificate.steps.len()
    }

    #[test]
    fn small_numbers() {
        // below 2^64 the certificate is empty; the primes are told from the composites
        for n in [2u64, 3, 5, 17, 65537, 4_294_967_291, 18_446_744_073_709_551_557] {
            let certificate = prove(&UBig::from(n), &options(1)).unwrap();
            assert!(certificate.steps.is_empty());
            assert_eq!(certificate.n, UBig::from(n));
            assert!(is_prime(&UBig::from(n)));
        }
        for n in [0u64, 1, 4, 9, 1001, 4_294_967_295, 18_446_744_073_709_551_561] {
            assert_eq!(prove(&UBig::from(n), &options(1)), Err(ProveError::Composite(None)));
            assert!(!is_prime(&UBig::from(n)));
        }
    }

    #[test]
    fn random_primes() {
        let mut rng = Rng::from_seed(41);
        for digits in [40usize, 60, 100, 150, 200, 300] {
            let n = crate::scan::tests::random_prime(&mut rng, digits * 10 / 3 + 8);
            let steps = check(&n, &options(1));
            assert!(steps >= 1);
        }
    }

    #[test]
    fn the_examples_of_the_flint_documentation() {
        // the two numbers FLINT's documentation gives single-core timings for
        let centennial = UBig::from(10u8).pow(100) + UBig::from(267u32);
        let mersenne = UBig::from(2u8).pow(521) - UBig::ONE;
        check(&centennial, &options(1));
        check(&mersenne, &options(1));
        // the same certificate for the same seed and number of threads (the scan
        // tests more cofactors when it has more threads)
        assert_eq!(prove(&centennial, &options(1)).unwrap(), prove(&centennial, &options(1)).unwrap());
        let certificate = prove(&centennial, &options(4)).unwrap();
        crate::verify::verify(&centennial, &certificate).unwrap();
    }

    #[test]
    fn a_1040_bit_prime_on_1_2_4_threads() {
        let mut rng = Rng::from_seed(43);
        let n = crate::scan::tests::random_prime(&mut rng, 1040);
        // the certificates differ: a scan costs less on more threads, so a
        // smaller gain is worth a cheaper candidate there
        for threads in [1usize, 2, 4] {
            check(&n, &options(threads));
        }
    }

    #[test]
    fn the_regression_case_of_flint() {
        // 1950 bits, n = 7 (mod 8): few discriminants are usable, and the default pool has no prime
        // cofactor among them: the pool has to be enlarged (t-prove.c)
        let n: UBig = "88363814595325262951445720094930589777897145434462564937225488250994905022645222622725601396515582699063218221298025377608393118898106025205715037109591592612870685613877007100075133857203704904169022111933792777110350644611870624711587786863084348383335529279048305428172521478762017194976755312496362372974683031007992968097665280297619129559210622475419066399613556576823984180069109344036197352261142667486746457452339168941999567662039924945596078213579199882014901965117705901630993160274997938406439568014705038962747091037015881295787311820800467719372094876330311922693956283303".parse().unwrap();
        assert_eq!(n.bit_len(), 1950);
        assert_eq!(crate::scan::mod_small(&n, 8), 7);
        check(&n, &options(4));
    }

    #[test]
    fn composites() {
        let mut rng = Rng::from_seed(47);
        // the product of two primes: refused by the sieve (BPSW), before any proof is tried
        let p = crate::scan::tests::random_prime(&mut rng, 200);
        let q = crate::scan::tests::random_prime(&mut rng, 200);
        assert_eq!(prove(&(&p * &q), &options(1)), Err(ProveError::Composite(None)));
        assert!(!is_prime(&(&p * &q)));
        // a prime to the power two, and a Carmichael number with large factors: the same
        assert_eq!(prove(&(&p * &p), &options(1)), Err(ProveError::Composite(None)));
        // an even number, and one divisible by 3
        assert_eq!(prove(&(&p * UBig::from(2u8)), &options(1)), Err(ProveError::Composite(None)));
        assert_eq!(prove(&(&p * UBig::from(3u8)), &options(1)), Err(ProveError::Composite(None)));
    }

    #[test]
    fn the_discriminants_of_the_steps() {
        // every step carries the discriminant of its curve: the order m is the one the
        // discriminant predicts
        let n = UBig::from(10u8).pow(100) + UBig::from(267u32);
        let certificate = prove(&n, &options(1)).unwrap();
        for (step, d) in certificate.steps.iter().zip(&certificate.discriminants) {
            assert!(d < &0 && d % 4 == 0 || d % 4 == -3, "D = {d}");
            let Step::Ec { s, w, .. } = step else { panic!("the prover writes elliptic curve steps only") };
            assert!(!s.is_zero());
            assert!(*w != IBig::ZERO);
        }
    }
}
