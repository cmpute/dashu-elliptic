//! `prove` and `is_prime`: the options, the discriminant pools, and the two
//! phases of a proof; `descend`, the first phase alone.  With a progress
//! file, a proof writes what it settles to it and, started again, is gone on
//! with where the file ends ([`crate::Progress`]).

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use dashu_base::BitTest as _;

use crate::cert::{Certificate, Step};
use crate::downrun::{Descent, GaveUp};
use crate::engine::{engine, EngineChoice};
use crate::error::ProveError;
use crate::params::{self as cst, BIGPOOL_BITS, POOL_HMAX, POOL_OMAX};
use crate::progress::{Journal, Progress};
use crate::realise::{realise_chain, Realised, RealiseError};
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
pub(crate) fn pool_for(bits: usize, attempt: u32, params: &Params, cache_dir: Option<&Path>) -> (Pool, u32) {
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
        cache_dir,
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
    /// The same n, seed and number of threads give the same certificate,
    /// whatever the cache directory holds.
    pub seed: Option<u64>,
    /// The engine of the point multiplications.
    pub engine: EngineChoice,
    /// The tuning.
    pub params: Params,
    /// The directory in which the class polynomial data are kept between the
    /// proofs, so that a proof finds there what an earlier one computed;
    /// `None` computes them every time.  The directory is made if it does not
    /// exist; it grows with the data of the discriminants that are used.
    pub cache_dir: Option<std::path::PathBuf>,
    /// The file in which the progress of the proof is kept, so that a proof
    /// that is interrupted is gone on with where it stopped ([`Progress`]):
    /// [`prove`] started again on the same number descends from the last
    /// level whose candidate the file has, and realises the steps it does
    /// not have; a proof that is through returns its certificate at once.
    /// The file is made when it is not there; a file of another number, or
    /// of other tuning, is an error, as is a seed other than the file's once
    /// it has one.  `None` keeps nothing.  [`descend`] needs one.
    pub progress: Option<std::path::PathBuf>,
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
            cache_dir: None,
            progress: None,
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

/// A progress file that cannot be used: `message` says why.
fn progress_error(path: &Path, message: impl std::fmt::Display) -> ProveError {
    ProveError::Progress(format!("{}: {message}", path.display()))
}

/// The journal of the progress file of the options (`None` without one),
/// with what an earlier run of `n` left in it.
fn open_journal(n: &UBig, options: &ProveOptions) -> Result<(Option<Journal>, Option<Progress>), ProveError> {
    let Some(path) = options.progress.as_deref() else {
        return Ok((None, None));
    };
    let resumed = Progress::load(path, n).map_err(|message| progress_error(path, message))?;
    if let Some(progress) = &resumed {
        let tdivexp = options.params.tdivexp.unwrap_or(cst::tune(n.bit_len()).2);
        if (progress.tdivexp, progress.pmax, progress.max_tries) != (tdivexp, options.params.pmax, options.params.max_tries) {
            return Err(progress_error(path, "it was written for other parameters (--tdivexp, --pmax, --max-tries); remove it to start over"));
        }
    }
    let journal = match &resumed {
        Some(_) => Journal::resume(path),
        None => Journal::create(n, path),
    }
    .map_err(|message| progress_error(path, message))?;
    Ok((Some(journal), resumed))
}

/// The seed of the random choices of the realisation: the one of the
/// journal when it has it (`options.seed` has to be that one, or `None`);
/// else the option's, or the system's, written to the journal.
fn seed_of(journal: Option<&Journal>, resumed: Option<&Progress>, options: &ProveOptions) -> Result<u64, ProveError> {
    match resumed.and_then(|progress| progress.seed) {
        Some(seed) => {
            if options.seed.is_some_and(|given| given != seed) {
                return Err(progress_error(options.progress.as_deref().unwrap_or(Path::new("")), format!("its seed is {seed}")));
            }
            Ok(seed)
        }
        None => {
            let seed = options.seed.unwrap_or_else(|| Rng::from_entropy().next_u64());
            if let Some(journal) = journal {
                journal.seed(seed);
            }
            Ok(seed)
        }
    }
}

/// The first try for the pool of a proof gone on with: the one its journal
/// is in.
fn first_attempt(options: &ProveOptions, resumed: Option<&Progress>, tuned: u64) -> (u32, u64) {
    match resumed {
        Some(progress) => (progress.attempt, (options.params.pmax.unwrap_or(tuned)) << progress.attempt),
        None => (0, options.params.pmax.unwrap_or(tuned)),
    }
}

/// Proves that n is prime.
///
/// n is a probable prime: a composite is usually recognised by the first
/// test and never returns a certificate.  Below 2^64 the certificate is
/// empty.  The proof runs in two phases ([`crate::Descent`], then the
/// realisation of all the steps in parallel) and the certificate is verified
/// before it is returned.  With a progress file
/// ([`ProveOptions::progress`]) the proof goes on with what an earlier run
/// of the same number wrote there; if a write to the file fails, the proof
/// is carried through and the journal given up on (the warning is in the
/// report of a verbose proof).
pub fn prove(n: &UBig, options: &ProveOptions) -> Result<Certificate, ProveError> {
    // below 2^64 the test is deterministic and the certificate is empty
    if n.bit_len() <= 64 {
        return if dashu_ntheory::is_probable_prime(n) { Ok(Certificate::empty(n)) } else { Err(ProveError::Composite(None)) };
    }
    check(n, options)?;
    let start = Instant::now();
    let (threads, engine) = (options.threads(), engine(&options.engine)?);
    let (journal, mut resumed) = open_journal(n, options)?;
    let seed = seed_of(journal.as_ref(), resumed.as_ref(), options)?;
    let bits = n.bit_len();
    let (tuned, _, _) = cst::tune(bits);
    let (mut attempt, mut pmax) = first_attempt(options, resumed.as_ref(), tuned);
    // when the pool is exhausted somewhere in the chain, a larger one
    loop {
        if pmax > PMAX_MAX {
            return Err(ProveError::GaveUp);
        }
        let (pool, tdivexp) = pool_for(bits, attempt, &options.params, options.cache_dir.as_deref());
        // the journal says which try it is in, unless the proof is gone on with it
        if let (Some(journal), false) = (&journal, resumed.is_some()) {
            journal.attempt(attempt, tdivexp, options.params.pmax, options.params.max_tries);
        }
        let run = Run { n, options, threads, seed, engine: engine.as_ref(), journal: journal.as_ref() };
        if let Some(result) = attempt_proof(run, &pool, tdivexp, resumed.take()) {
            if options.verbose {
                let certificate = result.as_ref().map(|certificate| certificate.steps.len()).unwrap_or(0);
                eprintln!("ecpp: {} bits, {certificate} steps, attempt {attempt}, {threads} threads: {:.2?}", bits, start.elapsed());
                if let Some(failure) = journal.as_ref().and_then(Journal::failure) {
                    eprintln!("ecpp: the progress file was given up on: {failure}");
                }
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

/// Phase 1 of the proof of n alone ([`prove`]): the descent, kept in the
/// progress file of the options ([`ProveOptions::progress`]), which
/// [`prove`] then goes on with.  Returns what the journal says when the
/// descent is through; a descent that is through already is returned at
/// once.  A number below 2^64 needs no proof: that is an error here.
pub fn descend(n: &UBig, options: &ProveOptions) -> Result<Progress, ProveError> {
    let path = options.progress.as_deref().ok_or_else(|| ProveError::Progress("phase 1 alone needs a progress file".into()))?;
    if n.bit_len() <= 64 {
        return Err(progress_error(path, "a number below 2^64 needs no proof"));
    }
    check(n, options)?;
    let start = Instant::now();
    let threads = options.threads();
    let (journal, resumed) = open_journal(n, options)?;
    let journal = journal.expect("a progress file");
    let bits = n.bit_len();
    let (tuned, _, _) = cst::tune(bits);
    let (mut attempt, mut pmax) = first_attempt(options, resumed.as_ref(), tuned);
    // the try of the journal is not written again
    let (mut carried, mut resumed) = (resumed.is_some(), resumed);
    loop {
        if pmax > PMAX_MAX {
            return Err(ProveError::GaveUp);
        }
        let (pool, tdivexp) = pool_for(bits, attempt, &options.params, options.cache_dir.as_deref());
        if !carried {
            journal.attempt(attempt, tdivexp, options.params.pmax, options.params.max_tries);
        }
        carried = false;
        match descend_with(n, options, threads, Some(&journal), &pool, tdivexp, resumed.take()) {
            Err(error) => return Err(error),
            Ok(None) => (),
            Ok(Some(Through { descent, .. })) => {
                let progress = Progress::load(path, n).map_err(|message| progress_error(path, message))?.expect("the journal of the descent");
                if options.verbose {
                    eprintln!("ecpp: {} bits, {} levels, attempt {attempt}, {threads} threads: {:.2?}", bits, descent.levels.len(), start.elapsed());
                    if let Some(failure) = journal.failure() {
                        eprintln!("ecpp: the progress file was given up on: {failure}");
                    }
                }
                return Ok(progress);
            }
        }
        if options.verbose {
            eprintln!("ecpp: the pool of attempt {attempt} is exhausted");
        }
        pmax *= 2;
        attempt += 1;
    }
}

/// What a proof of a number above 2^64 needs to begin with: a composite is
/// recognised when the test does, and the cache directory must take files
/// from the start (what cannot be kept later is only missed).
fn check(n: &UBig, options: &ProveOptions) -> Result<(), ProveError> {
    // the composites that pass are caught by the realisation, or at the latest
    // by the verification before a certificate is returned
    if !dashu_ntheory::is_probable_prime(n) {
        return Err(ProveError::Composite(None));
    }
    if let Some(dir) = &options.cache_dir {
        if let Err(error) = crate::classpoly::prepare_cache(dir) {
            return Err(ProveError::Cache(format!("{}: {error}", dir.display())));
        }
    }
    Ok(())
}

/// What one try with one pool runs with.
#[derive(Clone, Copy)]
struct Run<'a> {
    n: &'a UBig,
    options: &'a ProveOptions,
    threads: usize,
    seed: u64,
    engine: &'a dyn crate::engine::Engine,
    journal: Option<&'a Journal>,
}

/// A descent through a pool, ready for the realisation of its chain.
struct Through<'a, 'j> {
    descent: Descent<'a, 'j>,
    /// Whether the chain is complete: its last number is a prime below 2^64.
    complete: bool,
    /// The steps a journal already has, by level.
    done: HashMap<usize, Step>,
}

/// The descent of a try, through `pool`: from what the journal of an earlier
/// run says when there is one (`resumed`).  `Ok(None)` when the pool is
/// exhausted.
fn descend_with<'a>(
    n: &UBig,
    options: &'a ProveOptions,
    threads: usize,
    journal: Option<&'a Journal>,
    pool: &'a Pool,
    tdivexp: u32,
    resumed: Option<Progress>,
) -> Result<Option<Through<'a, 'a>>, ProveError> {
    let mut descent = Descent::new(n, pool, tdivexp, threads, options.params.max_tries);
    descent.journal(journal);
    let (mut complete, mut done) = (false, HashMap::new());
    if let Some(progress) = resumed {
        descent.resume(&progress.levels).map_err(|message| progress_error(options.progress.as_deref().expect("the journal of a resumed descent"), message))?;
        done = progress.steps;
        complete = progress.complete || (progress.open && descent.open_below());
    }
    // Phase 1: the chain from the last level on.  A level without a
    // candidate left is popped, and the level above tries its next one; the
    // first level popped, the pool is exhausted.
    while !complete {
        match descent.continue_from_last() {
            Ok(()) => complete = true,
            Err(GaveUp) if descent.levels.is_empty() => return Ok(None),
            Err(GaveUp) => (),
        }
    }
    Ok(Some(Through { descent, complete, done }))
}

/// One proof through `pool`: `None` when the pool is exhausted somewhere in
/// the chain.
fn attempt_proof(run: Run<'_>, pool: &Pool, tdivexp: u32, resumed: Option<Progress>) -> Option<Result<Certificate, ProveError>> {
    let Run { n, options, threads, seed, engine, journal } = run;
    let start = Instant::now();
    let Through { mut descent, mut complete, mut done } = match descend_with(n, options, threads, journal, pool, tdivexp, resumed) {
        Ok(Some(found)) => found,
        Ok(None) => return None,
        Err(error) => return Some(Err(error)),
    };
    loop {
        if !complete {
            match descent.continue_from_last() {
                Ok(()) => (),
                Err(GaveUp) if descent.levels.is_empty() => return None,
                Err(GaveUp) => continue,
            }
        }
        // realised below; a failure has the chain completed again
        complete = false;
        let descended = start.elapsed();
        // phase 2: the steps, in parallel, those of the journal excepted
        let done_levels: Vec<bool> = (0..descent.levels.len()).map(|level| done.contains_key(&level)).collect();
        let realised = realise_chain(&descent, pool.class(), engine, seed, threads, &done_levels, journal);
        let results: Vec<Result<Realised, RealiseError>> = realised
            .into_iter()
            .enumerate()
            .map(|(level, result)| match result {
                Some(result) => result,
                None => Ok(Realised {
                    step: done.remove(&level).expect("a step of the journal"),
                    discriminant: pool.discs[descent.levels[level].candidate.as_ref().expect("a settled level").disc].d,
                    time: std::time::Duration::ZERO,
                }),
            })
            .collect();
        if options.verbose {
            report(pool, &descent, &results, descended, start.elapsed());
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
        // the steps a journal has below the level at fault are worth
        // nothing any more
        match error {
            // the number of the level is composite, so the q of the level above is not prime
            RealiseError::Composite(factor) => {
                if level == 0 {
                    return Some(Err(ProveError::Composite(factor.clone())));
                }
                descent.retry_above(level);
                done.retain(|&below, _| below < level);
            }
            // the candidate did not work out: the next one
            RealiseError::Failed => {
                descent.retry_at(level);
                done.retain(|&below, _| below <= level);
            }
            RealiseError::Engine(error) => return Some(Err(ProveError::Engine(error.clone()))),
        }
    }
}

/// The steps of the chain, how their realisation went, and the time of the
/// two phases.
fn report(pool: &Pool, descent: &Descent<'_, '_>, results: &[Result<crate::realise::Realised, RealiseError>], descended: std::time::Duration, total: std::time::Duration) {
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
    eprintln!(
        "ecpp: descent {descended:.2?}, realisation {:.2?}, {} levels by Kummer descent",
        total - descended,
        pool.class().kummer_descents()
    );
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
    fn the_class_data_cache() {
        // the proofs keep their class data in the directory, and take them
        // from there; a directory that cannot be used is an error
        let dir = std::env::temp_dir().join(format!("dashu-ecpp-cache-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut rng = Rng::from_seed(45);
        let n = crate::scan::tests::random_prime(&mut rng, 600);
        let cached = ProveOptions { cache_dir: Some(dir.clone()), ..options(1) };
        check(&n, &cached);
        let files = |dir: &std::path::Path| -> Vec<std::path::PathBuf> {
            let mut files: Vec<_> = std::fs::read_dir(dir).unwrap().map(|entry| entry.unwrap().path()).collect();
            files.sort();
            files
        };
        let kept = files(&dir);
        assert!(!kept.is_empty() && kept.iter().all(|path| path.extension().is_some_and(|e| e == "ecpp")));
        // the next proof finds them, and may take another chain: it prefers
        // the discriminants whose data are there
        check(&n, &cached);
        assert!(kept.iter().all(|path| path.exists()));
        let file = dir.with_extension("file");
        std::fs::write(&file, b"").unwrap();
        let options = ProveOptions { cache_dir: Some(file.clone()), ..options(1) };
        assert!(matches!(prove(&n, &options), Err(ProveError::Cache(_))));
        std::fs::remove_dir_all(&dir).unwrap();
        std::fs::remove_file(file).unwrap();
    }

    #[test]
    fn a_proof_is_gone_on_with() {
        // What a journal has is not done again: the descent of a proof in
        // one go, cut after the descent or after a few steps, gives the
        // same certificate when gone on with; cut in the descent, a proof
        // that verifies.  (The first phases are those of `descend`.)
        let dir = std::env::temp_dir().join(format!("dashu-ecpp-progress-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("progress");
        let mut rng = Rng::from_seed(47);
        let n = crate::scan::tests::random_prime(&mut rng, 500);
        let with = ProveOptions { progress: Some(path.clone()), ..options(2) };
        // the descent alone; through already, it is returned at once
        let descent = descend(&n, &with).unwrap();
        assert!(descent.complete && descent.steps.is_empty());
        assert_eq!(descend(&n, &with).unwrap(), descent);
        assert_eq!(Progress::load(&path, &n).unwrap(), Some(descent.clone()));
        // the proof of its chain is the proof in one go (the same seed)
        let whole = prove(&n, &with).unwrap();
        assert_eq!(descent.levels.len(), whole.steps.len());
        assert_eq!(prove(&n, &with).unwrap(), whole);
        let journal = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = journal.lines().collect();
        let end = lines.iter().position(|line| line.starts_with("end ")).expect("the chain ends");
        assert_eq!(lines[end + 1..].iter().filter(|line| line.starts_with("step ")).count(), whole.steps.len());
        // gone on with after a few steps, or none: the seed is the journal's
        for steps in [0, 3] {
            let kept = lines[..=end].iter().chain(lines[end + 1..].iter().filter(|line| line.starts_with("step ")).take(steps)).map(|line| format!("{line}\n")).collect::<String>();
            std::fs::write(&path, kept).unwrap();
            let gone = Progress::load(&path, &n).unwrap().unwrap();
            assert!(gone.complete && gone.levels.len() == whole.steps.len() && gone.steps.len() == steps);
            assert_eq!(prove(&n, &with).unwrap(), whole, "{steps} steps kept");
        }
        // gone on with in the descent: another chain may come of it, a proof all the same
        let cut = lines.iter().position(|line| line.starts_with("down 7 ")).expect("seven levels");
        std::fs::write(&path, lines[..cut].iter().map(|line| format!("{line}\n")).collect::<String>()).unwrap();
        let gone = Progress::load(&path, &n).unwrap().unwrap();
        assert!(!gone.complete && gone.open && gone.levels.len() == 7);
        let other = prove(&n, &with).unwrap();
        crate::verify::verify(&n, &other).unwrap();
        // a last line that is not whole is nothing
        let cut = lines.iter().position(|line| line.starts_with("down 9 ")).expect("nine levels");
        let whole_lines = lines[..cut].iter().map(|line| format!("{line}\n")).collect::<String>();
        std::fs::write(&path, format!("{whole_lines}{}", &lines[cut][..lines[cut].len() / 2])).unwrap();
        assert_eq!(Progress::load(&path, &n).unwrap(), Some(Progress::read(&whole_lines, &n).unwrap()));
        // Not used: the journal of another number, another tuning, another
        // seed than the file's (the first proof writes it), or a damaged
        // line.
        std::fs::write(&path, &journal).unwrap();
        let other_n = crate::scan::tests::random_prime(&mut rng, 500);
        assert!(matches!(prove(&other_n, &with), Err(ProveError::Progress(_))));
        assert!(matches!(descend(&other_n, &with), Err(ProveError::Progress(_))));
        let mut other_options = with.clone();
        other_options.params.tdivexp = Some(options_tdivexp(&n) + 1);
        assert!(matches!(prove(&n, &other_options), Err(ProveError::Progress(_))));
        let mut other_options = with.clone();
        other_options.seed = Some(if whole.steps.is_empty() { 1 } else { 2 });
        assert!(matches!(prove(&n, &other_options), Err(ProveError::Progress(_))));
        std::fs::write(&path, format!("{journal}down of another kind\n")).unwrap();
        assert!(matches!(prove(&n, &with), Err(ProveError::Progress(_))));
        assert!(matches!(descend(&n, &options(2)), Err(ProveError::Progress(_))));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The trial division exponent the options of the tests run with.
    fn options_tdivexp(n: &UBig) -> u32 {
        crate::params::tune(n.bit_len()).2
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
