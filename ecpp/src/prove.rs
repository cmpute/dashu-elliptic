//! `prove` and `is_prime`: the options, the discriminant pool, and the phases
//! of a proof; `descend`, the first phase alone.  With a progress file, a
//! proof writes what it settles to it and, started again, is gone on with
//! where the file ends ([`crate::Progress`]).
//!
//! A proof runs in two phases: the descent, which settles the chain level by
//! level, and the realisation of its steps.  Either the second begins when
//! the first is through, on all the threads ([`Schedule::TwoPhase`]), or each
//! level is realised as soon as the descent settles it, on the threads the
//! descent leaves ([`Schedule::Alternating`]).  The certificate is the same;
//! what a proof reports of itself, to the terminal and to a log file, is
//! [`ProveOptions::progress_bar`] and [`ProveOptions::log`].

use std::collections::HashMap;
use std::path::Path;
use std::time::{Duration, Instant};

use dashu_base::BitTest as _;

use crate::cert::{Certificate, Step};
use crate::downrun::{Descent, DescentObserver, Followers, GaveUp};
use crate::engine::{engine, EngineChoice};
use crate::error::ProveError;
use crate::params::{self as cst};
use crate::progress::{Journal, Progress};
use crate::realise::{realise_chain, Realised, RealiseError};
use crate::report::{Phase, Reporter};
use crate::rng::Rng;
use crate::scan::{self, Pool};
use crate::schedule::Scheduler;
use crate::verify::verify_timed_in;
use crate::UBig;

/// What [`prove`] may change of FLINT's tuning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Params {
    /// The largest prime of the set at the first size of the pool; `None`
    /// for FLINT's table.  A level of the descent that finds no candidate
    /// has the pool enlarged, from there ([`scan::shape`]).
    pub pmax: Option<u64>,
    /// The trial division exponent, fixed for the whole chain; `None` for FLINT's table.
    pub tdivexp: Option<u32>,
    /// Candidates realised for one number before the pool is given up on.
    pub max_tries: usize,
    /// How many levels of the descent are given up on, one after the other,
    /// before a level with nothing left has its scan see a larger size of
    /// the pool ([`crate::downrun::BACKTRACKS`] by default).  With 0 none
    /// is: the pool has every size from the start ([`Pool::whole`]), made
    /// once, and a level with nothing left sees the next size at once rather
    /// than going back, up to the largest, where it takes what it parked (a
    /// dear step, or one of a discriminant of a large class number) rather
    /// than going back, as CM's `ecpp` does.
    pub backtracks: usize,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            pmax: None,
            tdivexp: None,
            max_tries: cst::MAX_TRIES,
            backtracks: crate::downrun::BACKTRACKS,
        }
    }
}

/// The discriminant pool at its `attempt`-th size for an input of `bits`
/// bits, and the trial division exponent of the chain.
///
/// Attempt 0 is FLINT's tuning: there a proof starts.  The sizes are
/// [`scan::shape`]; a proof gone on with has the pool made up to the size
/// its journal is in, so that it has every discriminant the journal names.
/// A proof that does not go back ([`Params::backtracks`] 0) has the pool
/// with every size made from the start, whatever size is asked for.
pub(crate) fn pool_for(bits: usize, attempt: u32, params: &Params, cache_dir: Option<&Path>) -> (Pool, u32) {
    let tdivexp = params.tdivexp.unwrap_or(cst::tune(bits).2);
    let pool = if params.backtracks == 0 { Pool::whole(bits, params, cache_dir) } else { Pool::new(bits, attempt, params, cache_dir) };
    (pool, tdivexp)
}

/// When the steps of a chain are realised.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Schedule {
    /// [`Schedule::Alternating`] for a number of [`ALTERNATE_BITS`] bits or
    /// more on two threads at least, [`Schedule::TwoPhase`] otherwise.
    #[default]
    Auto,
    /// Two phases: the descent settles the whole chain, then the steps are
    /// realised, all of them in parallel, the largest first.
    TwoPhase,
    /// The realisation of a level begins while the descent goes on, on the
    /// threads the descent leaves (half of them at most): its Lucas test,
    /// its curves, and for an engine that takes the checks one by one its
    /// order checks.  For an engine that takes many checks at once (a GPU)
    /// the checks of the whole chain are asked for when the descent is
    /// through, in one call.  The certificate is the one of
    /// [`Schedule::TwoPhase`].
    Alternating,
}

/// From this many bits on, [`Schedule::Auto`] is [`Schedule::Alternating`]:
/// below, the realisation of a proof is over in a moment, and having it wait
/// for the descent costs less than the threads it would take from it (at
/// 2048 bits it already takes a quarter off, on 4 threads as on 24).
pub const ALTERNATE_BITS: usize = 2048;

impl std::fmt::Display for Schedule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Schedule::Auto => "auto",
            Schedule::TwoPhase => "two-phase",
            Schedule::Alternating => "alternating",
        })
    }
}

impl Schedule {
    /// The schedule named on the command line: `auto`, `two-phase` or
    /// `alternating`.
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "auto" => Some(Schedule::Auto),
            "two-phase" => Some(Schedule::TwoPhase),
            "alternating" => Some(Schedule::Alternating),
            _ => None,
        }
    }

    /// Which of the two schedules a proof of a number of `bits` bits on
    /// `threads` threads runs with this choice.
    pub fn picked(self, bits: usize, threads: usize) -> Self {
        match self {
            Schedule::Auto if threads >= 2 && bits >= ALTERNATE_BITS => Schedule::Alternating,
            Schedule::Auto => Schedule::TwoPhase,
            other => other,
        }
    }
}

/// The options of a proof.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProveOptions {
    /// The threads of the proof; all the cores when `None`.
    pub threads: Option<usize>,
    /// The seed of the random choices (the abscissas of the points, and the
    /// splittings of the class polynomials); from the system when `None`.
    /// The same n, seed and number of threads give the same certificate,
    /// whatever the cache directory holds and whatever the schedule.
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
    /// When the steps of the chain are realised ([`Schedule`]).
    pub schedule: Schedule,
    /// The file in which the proof writes what it did, for reading it again
    /// afterwards: a record a line, the time since the proof began and
    /// `key=value` fields, for every level of the descent (what its scan did)
    /// and of the realisation (the Lucas test, the preparation, the order
    /// checks), and the totals.  `None` writes nothing; a file that cannot
    /// be written is warned of once, and the proof goes on.
    pub log: Option<std::path::PathBuf>,
    /// Whether the progress of the proof is drawn on the standard error while
    /// it runs, when that is a terminal: one line, the descent by the bits it
    /// took off and the realisation by the levels through, and a summary at
    /// the end.  Nothing is drawn with `verbose`.
    pub progress_bar: bool,
    /// Whether the progress is reported on the standard error, line by line:
    /// every step, and the time of the phases.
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
            schedule: Schedule::Auto,
            log: None,
            progress_bar: true,
            verbose: false,
        }
    }
}

impl ProveOptions {
    pub(crate) fn threads(&self) -> usize {
        self.threads.unwrap_or_else(crate::par::default_threads).max(1)
    }
}

/// What a proof did besides its certificate ([`prove_with_stats`]): the
/// times of its phases, and the engine and the threads it ran on — the
/// making of the running times of a certificate ([`crate::PrimoTimes`])
/// and of the hardware line in its comments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProofStats {
    /// The wall-clock of the whole proof: the call of [`prove_with_stats`]
    /// to its return.
    pub total: Duration,
    /// The descent, the first phase.
    pub descent: Duration,
    /// The realisation of the steps, the second phase.
    pub realisation: Duration,
    /// The verification of the certificate before it was returned.
    pub verification: Duration,
    /// The engine that multiplied the points: `cpu`, or `gpu0` — the one
    /// that was taken, where [`ProveOptions::engine`] says `auto`.
    pub engine: String,
    /// The name of the GPU, as the driver says it, when the engine is one.
    pub device: Option<String>,
    /// The threads the proof ran on.
    pub threads: usize,
}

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
        if (progress.tdivexp, progress.pmax, progress.max_tries, progress.backtracks) != (tdivexp, options.params.pmax, options.params.max_tries, options.params.backtracks) {
            return Err(progress_error(path, "it was written for other parameters (--tdivexp, --pmax, --max-tries, --backtracks); remove it to start over"));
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

/// The size of the pool a proof starts from: the one its journal is in,
/// when the proof is gone on with.
fn first_attempt(resumed: Option<&Progress>, bits: usize, params: &Params) -> u32 {
    // every size of the pool is made from the start: it is at its largest one to begin with
    if params.backtracks == 0 {
        return scan::largest_attempt(bits, params.pmax);
    }
    resumed.map_or(0, |progress| progress.attempt)
}

/// Says in the journal how many levels the descent gives up on, when that is
/// not the default: a proof gone on with has to give up on as many, or on
/// none and have every size of the pool from the start
/// ([`Params::backtracks`]).  Written before
/// the size of the pool is: cut in between, the journal says nothing and
/// the proof starts over, not with the other policy.
fn journal_backtracks(journal: &Journal, params: &Params) {
    if params.backtracks != crate::downrun::BACKTRACKS {
        journal.backtracks(params.backtracks);
    }
}

/// A proof over before its descent: the error is the reporter's too.
fn early<T>(reporter: &Reporter, result: Result<T, ProveError>) -> Result<T, ProveError> {
    if let Err(error) = &result {
        reporter.abandoned(error);
    }
    result
}

/// What a proof is to say of a progress file it could not keep.
fn journal_failure(reporter: &Reporter, journal: Option<&Journal>) {
    if let Some(failure) = journal.and_then(Journal::failure) {
        reporter.journal(&failure);
        if reporter.verbose() {
            eprintln!("ecpp: the progress file was given up on: {failure}");
        }
    }
}

/// Proves that n is prime.
///
/// [`prove_with_stats`] without the [`ProofStats`]: the same proof, of
/// which only the certificate is returned.
pub fn prove(n: &UBig, options: &ProveOptions) -> Result<Certificate, ProveError> {
    prove_with_stats(n, options).map(|(certificate, _)| certificate)
}

/// Proves that n is prime, and says what the proof did besides its
/// certificate ([`ProofStats`]): the times of the phases, the engine that
/// multiplied the points and its GPU, the threads.
///
/// n is a probable prime: a composite is usually recognised by the first
/// test and never returns a certificate.  Below 2^64 the certificate is
/// empty.  The proof runs in two phases ([`crate::Descent`], then the
/// realisation of all the steps in parallel, or each step as soon as its
/// level is settled: [`ProveOptions::schedule`]) and the certificate is
/// verified before it is returned.  The discriminant pool has sizes
/// ([`scan::shape`]), made as the scans need them: a level of the descent
/// that has no candidate in the size its scan sees goes back, and then has
/// the scan see the next size and goes on; past the largest size no
/// certificate is found ([`ProveError::GaveUp`]).  No level goes back, and
/// every size of the pool is made from the start, when
/// [`Params::backtracks`] is 0.  With a progress
/// file ([`ProveOptions::progress`]) the proof goes on with what an earlier
/// run of the same number wrote there; if a write to the file fails, the
/// proof is carried through and the journal given up on (the warning is in
/// the report of a verbose proof, and in the log).
pub fn prove_with_stats(n: &UBig, options: &ProveOptions) -> Result<(Certificate, ProofStats), ProveError> {
    // below 2^64 the test is deterministic and the certificate is empty
    if n.bit_len() <= 64 {
        return if dashu_ntheory::is_probable_prime(n) {
            let stats = ProofStats {
                total: Duration::ZERO,
                descent: Duration::ZERO,
                realisation: Duration::ZERO,
                verification: Duration::ZERO,
                engine: options.engine.to_string(),
                device: None,
                threads: options.threads(),
            };
            Ok((Certificate::empty(n), stats))
        } else {
            Err(ProveError::Composite(None))
        };
    }
    let start = Instant::now();
    let bits = n.bit_len();
    let threads = options.threads();
    let reporter = Reporter::new(options, bits, options.schedule.picked(bits, threads));
    let checked = Instant::now();
    early(&reporter, check(n, options))?;
    reporter.checked(checked.elapsed());
    let engine = early(&reporter, engine(&options.engine, bits).map_err(ProveError::Engine))?;
    reporter.engine(engine.as_ref());
    let (journal, mut resumed) = early(&reporter, open_journal(n, options))?;
    let seed = early(&reporter, seed_of(journal.as_ref(), resumed.as_ref(), options))?;
    let attempt = first_attempt(resumed.as_ref(), bits, &options.params);
    // no pool of that size: the primes would pass their largest bound
    if scan::shape(bits, attempt, options.params.pmax).is_none() {
        return early(&reporter, Err(ProveError::GaveUp));
    }
    let tdivexp = options.params.tdivexp.unwrap_or(cst::tune(bits).2);
    // the journal says which size the pool is in, unless the proof is gone
    // with it; before anything else is done, so that a proof stopped at once
    // goes on with that size
    if let (Some(journal), false) = (&journal, resumed.is_some()) {
        journal_backtracks(journal, &options.params);
        journal.attempt(attempt, tdivexp, options.params.pmax, options.params.max_tries);
    }
    let (pool, _) = pool_for(bits, attempt, &options.params, options.cache_dir.as_deref());
    let (primes, discs) = pool.data().sizes[0];
    reporter.pool(pool.built.0, pool.built.1, primes, discs);
    let run = Run { n, options, threads, seed, engine: engine.as_ref(), journal: journal.as_ref() };
    let result = proof(run, &pool, tdivexp, resumed.take(), &reporter);
    match &result {
        Ok(certificate) => reporter.done(&format!("{} steps", certificate.steps.len()), true),
        Err(error) => reporter.abandoned(error),
    }
    // the phases are closed on their clocks: what they took, and the proof
    let (descent, realisation, verification) = reporter.times();
    let stats = ProofStats { total: start.elapsed(), descent, realisation, verification, engine: engine.as_ref().describe(), device: engine.as_ref().device_name(), threads };
    if options.verbose {
        let certificate = result.as_ref().map(|certificate| certificate.steps.len()).unwrap_or(0);
        eprintln!("ecpp: {} bits, {certificate} steps, attempt {}, {threads} threads: {:.2?}", bits, pool.attempt(), start.elapsed());
    }
    journal_failure(&reporter, journal.as_ref());
    result.map(|certificate| (certificate, stats))
}

/// Phase 1 of the proof of n alone ([`prove`]): the descent, kept in the
/// progress file of the options ([`ProveOptions::progress`]), which
/// [`prove`] then goes on with.  Returns what the journal says when the
/// descent is through; a descent that is through already is returned at
/// once.  A number below 2^64 needs no proof: that is an error here, as is
/// a pool at its largest size in which no chain can be built.
pub fn descend(n: &UBig, options: &ProveOptions) -> Result<Progress, ProveError> {
    let path = options.progress.as_deref().ok_or_else(|| ProveError::Progress("phase 1 alone needs a progress file".into()))?;
    if n.bit_len() <= 64 {
        return Err(progress_error(path, "a number below 2^64 needs no proof"));
    }
    let start = Instant::now();
    let bits = n.bit_len();
    let reporter = Reporter::new(options, bits, Schedule::TwoPhase);
    let checked = Instant::now();
    early(&reporter, check(n, options))?;
    reporter.checked(checked.elapsed());
    let threads = options.threads();
    // the descent has powers too: they go where the proof's engine puts them
    let engine = early(&reporter, engine(&options.engine, bits).map_err(ProveError::Engine))?;
    reporter.alone();
    reporter.engine(engine.as_ref());
    let (journal, resumed) = early(&reporter, open_journal(n, options))?;
    let journal = journal.expect("a progress file");
    let engine = engine.as_ref();
    let attempt = first_attempt(resumed.as_ref(), bits, &options.params);
    if scan::shape(bits, attempt, options.params.pmax).is_none() {
        return early(&reporter, Err(ProveError::GaveUp));
    }
    let tdivexp = options.params.tdivexp.unwrap_or(cst::tune(bits).2);
    // the size the journal is in is not written again; the line comes before
    // anything else is done
    if resumed.is_none() {
        journal_backtracks(&journal, &options.params);
        journal.attempt(attempt, tdivexp, options.params.pmax, options.params.max_tries);
    }
    let (pool, _) = pool_for(bits, attempt, &options.params, options.cache_dir.as_deref());
    let (primes, discs) = pool.data().sizes[0];
    reporter.pool(pool.built.0, pool.built.1, primes, discs);
    let run = Run { n, options, threads, seed: 0, engine, journal: Some(&journal) };
    let followers: [&dyn DescentObserver; 2] = [&journal, &reporter];
    let follower = Followers(&followers);
    reporter.phase(Phase::Descent);
    let mut through = match descend_with(run, &pool, tdivexp, resumed, &follower, None) {
        Err(error) => {
            reporter.abandoned(&error);
            return Err(error);
        }
        Ok(through) => through,
    };
    // the chain from the last level on: a level without a candidate left is
    // popped, and the level above tries its next one; the first level popped,
    // the pool is exhausted
    if let Some(found) = through.as_mut() {
        resumed_levels(&reporter, &found.descent, &pool);
        while !found.complete {
            match found.descent.continue_from_last() {
                Ok(()) => found.complete = true,
                Err(GaveUp) if found.descent.levels.is_empty() => {
                    through = None;
                    break;
                }
                Err(GaveUp) => (),
            }
        }
    }
    if options.verbose {
        if let Some(Through { descent, .. }) = &through {
            eprintln!("ecpp: {} bits, {} levels, attempt {}, {threads} threads: {:.2?}", bits, descent.levels.len(), pool.attempt(), start.elapsed());
        }
        journal_failure(&reporter, Some(&journal));
    }
    match through {
        // the pool is at its largest size, and its first level has nothing left
        None => {
            reporter.abandoned(&ProveError::GaveUp);
            Err(ProveError::GaveUp)
        }
        Some(Through { descent, .. }) => {
            let progress = Progress::load(path, n).map_err(|message| progress_error(path, message))?.expect("the journal of the descent");
            reporter.done(&format!("{} levels", descent.levels.len()), false);
            Ok(progress)
        }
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

/// The descent through `pool`, told to `follower` as it settles its levels:
/// from what the journal of an earlier run says when there is one
/// (`resumed`).  `Ok(None)` when the pool is exhausted, at its largest size.
/// With a `scheduler` ([`Schedule::Alternating`]) the chain is not completed
/// here: the levels it has are handed to it, and it is gone on with below.
fn descend_with<'a, 'f>(
    run: Run<'a>,
    pool: &'a Pool,
    tdivexp: u32,
    resumed: Option<Progress>,
    follower: &'f dyn DescentObserver,
    scheduler: Option<&Scheduler<'_>>,
) -> Result<Option<Through<'a, 'f>>, ProveError> {
    let Run { n, options, threads, engine, .. } = run;
    let mut descent = Descent::new(n, pool, tdivexp, threads, options.params.max_tries, engine);
    descent.backtracks(options.params.backtracks);
    descent.observe(Some(follower));
    // the realisation running beside the descent computes class data at times that vary: the scans are not to see them
    descent.freeze_costs(scheduler.is_some());
    let (mut complete, mut done) = (false, HashMap::new());
    if let Some(progress) = resumed {
        descent.resume(&progress.levels).map_err(|message| progress_error(options.progress.as_deref().expect("the journal of a resumed descent"), message))?;
        done = progress.steps;
        // a journal that has no level yet: the descent starts from the first one
        complete = progress.complete || (!progress.levels.is_empty() && progress.open && descent.open_below());
    }
    if let Some(scheduler) = scheduler {
        let kept: Vec<bool> = (0..descent.levels.len()).map(|level| done.contains_key(&level)).collect();
        scheduler.resumed(&descent, &kept);
    }
    Ok(Some(Through { descent, complete, done }))
}

/// A proof gone on with has levels settled already: the estimate of the time
/// left ([`crate::eta`]) starts from the last of them.
fn resumed_levels(reporter: &Reporter, descent: &Descent<'_, '_>, pool: &Pool) {
    // the last level is being settled: it has no candidate yet
    let levels = descent.levels.iter().enumerate().filter_map(|(level, entry)| {
        let candidate = entry.candidate.as_ref()?;
        Some((level, entry.n.bit_len(), candidate.q.bit_len(), pool.data().discs[candidate.disc].d))
    });
    reporter.resumed(levels.collect::<Vec<_>>());
}

/// The proof through `pool`.
fn proof(run: Run<'_>, pool: &Pool, tdivexp: u32, resumed: Option<Progress>, reporter: &Reporter) -> Result<Certificate, ProveError> {
    let (bits, threads) = (run.n.bit_len(), run.threads);
    if run.options.schedule.picked(bits, threads) != Schedule::Alternating {
        return proof_within(run, pool, tdivexp, resumed, reporter, None);
    }
    // the jobs of the levels run on background threads while the descent
    // goes on; they end with the proof, and are waited for here
    let scheduler = Scheduler::new(pool, run.engine, run.seed, threads, run.journal, reporter);
    std::thread::scope(|scope| {
        for _ in 0..scheduler.limit() {
            scope.spawn(|| scheduler.worker());
        }
        // the bursts of this thread leave their threads to the jobs
        let _sharing = scheduler.sharing();
        let _open = scheduler.open();
        proof_within(run, pool, tdivexp, resumed, reporter, Some(&scheduler))
    })
}

/// The proof through `pool`: the descent, then the realisation of the chain,
/// again from the level that failed until a certificate is verified.  With a
/// `scheduler`, the realisation of a level began when the descent settled it.
fn proof_within(
    run: Run<'_>,
    pool: &Pool,
    tdivexp: u32,
    resumed: Option<Progress>,
    reporter: &Reporter,
    scheduler: Option<&Scheduler<'_>>,
) -> Result<Certificate, ProveError> {
    let Run { n, options, threads, seed, engine, journal } = run;
    let start = Instant::now();
    // the scheduler first: a level is given up before anything is said of it
    let mut followers: Vec<&dyn DescentObserver> = Vec::with_capacity(3);
    followers.extend(scheduler.map(|scheduler| scheduler as &dyn DescentObserver));
    followers.extend(journal.map(|journal| journal as &dyn DescentObserver));
    followers.push(reporter);
    let follower = Followers(&followers);
    let Through { mut descent, mut complete, mut done } = match descend_with(run, pool, tdivexp, resumed, &follower, scheduler) {
        Ok(Some(found)) => found,
        // the pool is at its largest size, and its first level has nothing left
        Ok(None) => return Err(ProveError::GaveUp),
        Err(error) => return Err(error),
    };
    resumed_levels(reporter, &descent, pool);
    reporter.phase(Phase::Descent);
    loop {
        // Phase 1: the chain from the last level on.  A level without a
        // candidate left has the pool enlarged while it can be; then it is
        // popped, and the level above tries its next one; the first level
        // popped, the pool is exhausted.
        if !complete {
            reporter.phase(Phase::Descent);
            match descent.continue_from_last() {
                Ok(()) => (),
                Err(GaveUp) if descent.levels.is_empty() => return Err(ProveError::GaveUp),
                Err(GaveUp) => continue,
            }
        }
        // realised below; a failure has the chain completed again
        complete = false;
        let descended = start.elapsed();
        // phase 2: the steps, in parallel, those of the journal excepted
        reporter.phase(Phase::Realise);
        let done_levels: Vec<bool> = (0..descent.levels.len()).map(|level| done.contains_key(&level)).collect();
        for (level, &kept) in done_levels.iter().enumerate() {
            if kept {
                reporter.kept(level);
            }
        }
        let realised = match scheduler {
            Some(scheduler) => scheduler.join_chain(&descent, &done_levels),
            None => realise_chain(&descent, engine, seed, threads, &done_levels, journal, reporter),
        };
        let results: Vec<Result<Realised, RealiseError>> = realised
            .into_iter()
            .enumerate()
            .map(|(level, result)| match result {
                Some(result) => result,
                None => Ok(Realised {
                    step: done.remove(&level).expect("a step of the journal"),
                    discriminant: pool.data().discs[descent.levels[level].candidate.as_ref().expect("a settled level").disc].d,
                    time: Duration::ZERO,
                    checks: Duration::ZERO,
                    lucas: Duration::ZERO,
                    prepare: Duration::ZERO,
                    queued: Duration::ZERO,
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
                descent.levels.iter().map(|level| pool.data().discs[level.candidate.as_ref().expect("a settled level").disc].d).collect();
            let certificate = Certificate { n: n.clone(), steps, discriminants };
            // never return a certificate that does not verify
            reporter.phase(Phase::Verify);
            reporter.verify_begin(certificate.steps.len());
            let verifying = Instant::now();
            let verified = verify_timed_in(n, &certificate, threads, Some(engine), &|timing, done, total| {
                reporter.verify_step(timing, done, total);
            })
            .0;
            reporter.verified(certificate.steps.len(), verifying.elapsed());
            return verified.map(|()| certificate).map_err(ProveError::VerificationFailed);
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
                    return Err(ProveError::Composite(factor.clone()));
                }
                descent.retry_above(level);
                done.retain(|&below, _| below < level);
            }
            // the candidate did not work out: the next one
            RealiseError::Failed => {
                descent.retry_at(level);
                done.retain(|&below, _| below <= level);
            }
            RealiseError::Engine(error) => return Err(ProveError::Engine(error.clone())),
        }
    }
}

/// The steps of the chain, how their realisation went, and the time of the
/// two phases.
fn report(pool: &Pool, descent: &Descent<'_, '_>, results: &[Result<crate::realise::Realised, RealiseError>], descended: std::time::Duration, total: std::time::Duration) {
    for (level, result) in results.iter().enumerate() {
        let current = &descent.levels[level];
        let candidate = current.candidate.as_ref().expect("a settled level");
        let disc = &pool.data().discs[candidate.disc];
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
    // what the order checks cost: at the largest level
    if let Some((level, realised)) = results
        .iter()
        .enumerate()
        .filter_map(|(level, result)| result.as_ref().ok().map(|realised| (level, realised)))
        .max_by_key(|(level, _)| descent.levels[*level].n.bit_len())
    {
        eprintln!(
            "ecpp: the order checks of the largest level ({} bits) took {:.2?} of its {:.2?}",
            descent.levels[level].n.bit_len(),
            realised.checks,
            realised.time
        );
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

    /// The options with the schedule forced.
    fn scheduled(options: &ProveOptions, schedule: Schedule) -> ProveOptions {
        ProveOptions { schedule, ..options.clone() }
    }

    /// A directory of the tests, new and empty.
    fn scratch(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("dashu-ecpp-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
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

    /// With a GPU to test on (`DASHU_ECPP_TEST_GPU=1`), the GPU engine
    /// gives the certificate of the CPU engine: the same choices, checked
    /// another way.
    #[cfg(feature = "gpu")]
    #[test]
    fn the_gpu_engine_gives_the_cpu_certificate() {
        if std::env::var_os("DASHU_ECPP_TEST_GPU").is_none() {
            eprintln!("GPU engine test skipped: set DASHU_ECPP_TEST_GPU=1 to run it");
            return;
        }
        let ordinal: usize = std::env::var("DASHU_ECPP_TEST_DEVICE").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        let mut rng = Rng::from_seed(43);
        for bits in [300usize, 600, 1040] {
            let n = crate::scan::tests::random_prime(&mut rng, bits);
            for threads in [1usize, 2] {
                let cpu = prove(&n, &options(threads)).expect("the CPU engine");
                let gpu = ProveOptions { engine: EngineChoice::Gpu { ordinal }, ..options(threads) };
                let gpu = prove(&n, &gpu).unwrap_or_else(|error| panic!("{bits} bits on {threads} thread(s): {error}"));
                assert_eq!(gpu, cpu, "{bits} bits on {threads} thread(s)");
                // the same with the levels prepared while the descent goes
                // on: the checks of the chain are asked for together at its end
                let gpu = ProveOptions { engine: EngineChoice::Gpu { ordinal }, schedule: Schedule::Alternating, ..options(threads) };
                let gpu = prove(&n, &gpu).unwrap_or_else(|error| panic!("{bits} bits on {threads} thread(s), alternating: {error}"));
                assert_eq!(gpu, cpu, "{bits} bits on {threads} thread(s), alternating");
                // the auto choice is the CPU's at these sizes
                let auto = prove(&n, &ProveOptions { engine: EngineChoice::Auto, ..options(threads) }).expect("auto");
                assert_eq!(auto, cpu, "{bits} bits on {threads} thread(s), auto");
            }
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
    fn the_alternating_schedule_gives_the_two_phase_certificate() {
        // The same n, seed and number of threads give the same certificate
        // whatever the schedule, and the alternating one is no less certain:
        // with the CPU engine, whose checks the jobs ask for themselves.
        // `auto` is the two phases below ALTERNATE_BITS, and on one thread.
        assert_eq!((Schedule::Auto.picked(1000, 24), Schedule::Auto.picked(ALTERNATE_BITS - 1, 24)), (Schedule::TwoPhase, Schedule::TwoPhase));
        assert_eq!((Schedule::Auto.picked(ALTERNATE_BITS, 2), Schedule::Auto.picked(8192, 1)), (Schedule::Alternating, Schedule::TwoPhase));
        assert_eq!(Schedule::TwoPhase.picked(8192, 24), Schedule::TwoPhase);
        assert_eq!((Schedule::Auto.to_string(), Schedule::parse("alternating"), Schedule::parse("two-phase")), ("auto".to_string(), Some(Schedule::Alternating), Some(Schedule::TwoPhase)));
        let mut rng = Rng::from_seed(53);
        let n = crate::scan::tests::random_prime(&mut rng, 1000);
        let centennial = UBig::from(10u8).pow(100) + UBig::from(267u32);
        let mersenne = UBig::from(2u8).pow(521) - UBig::ONE;
        for (n, threads) in [(&n, 1usize), (&n, 2), (&n, 4), (&n, 24), (&centennial, 4), (&mersenne, 2)] {
            let two_phase = prove(n, &scheduled(&options(threads), Schedule::TwoPhase)).unwrap();
            let alternating = scheduled(&options(threads), Schedule::Alternating);
            let first = prove(n, &alternating).unwrap();
            assert_eq!(first, two_phase, "{} bits on {threads} thread(s)", n.bit_len());
            assert_eq!(prove(n, &alternating).unwrap(), two_phase, "{} bits on {threads} thread(s), again", n.bit_len());
        }
    }

    #[test]
    fn the_log_says_what_ran_when() {
        // The log is a record a line: the time since the proof began, then
        // `key=value` fields; the totals add up to the whole.  Alternating,
        // the levels are prepared while the descent goes on, and told of
        // before its end; in two phases only after.
        let mut rng = Rng::from_seed(59);
        let n = crate::scan::tests::random_prime(&mut rng, 2000);
        let dir = scratch("log");
        let log = dir.join("ecpp.log");
        for (schedule, before) in [(Schedule::TwoPhase, false), (Schedule::Alternating, true)] {
            let with = ProveOptions { log: Some(log.clone()), schedule, ..options(4) };
            let certificate = prove(&n, &with).unwrap();
            let text = std::fs::read_to_string(&log).unwrap();
            let lines: Vec<&str> = text.lines().collect();
            for line in &lines {
                if line.starts_with('#') {
                    continue;
                }
                let mut words = line.split(' ');
                let time = words.next().unwrap();
                assert!(time.strip_prefix("t=").and_then(|t| t.strip_suffix("ms")).is_some_and(|t| t.parse::<u64>().is_ok()), "{schedule}: {line}");
                assert!(words.next().is_some_and(|word| word.contains('=')), "{schedule}: {line}");
            }
            // the first field names the record
            let record = |line: &str, kind: &str| line.split(' ').nth(1).is_some_and(|field| field.split('=').next() == Some(kind));
            let count = |kind| lines.iter().filter(|line| record(line, kind)).count();
            let at = |needle: &str| lines.iter().position(|line| line.contains(needle)).unwrap_or_else(|| panic!("{schedule}: no {needle}"));
            let value = |key: &str| -> f64 {
                let word = lines.iter().flat_map(|line| line.split(' ')).find(|word| word.starts_with(&format!("{key}="))).unwrap_or_else(|| panic!("{schedule}: no {key}"));
                word[key.len() + 1..].parse().unwrap_or_else(|_| panic!("{schedule}: {word}"))
            };
            // a level the descent gave up on has a record too, with the candidate that took its place, and its job
            assert!(count("level") >= certificate.steps.len() && count("job") >= certificate.steps.len(), "{schedule}");
            assert_eq!(count("step"), certificate.steps.len(), "{schedule}");
            if !before {
                assert_eq!(count("job"), certificate.steps.len(), "{schedule}");
            }
            assert_eq!((count("pool_ms"), count("bpsw_ms"), count("end"), count("verify")), (1, 1, 1, 1), "{schedule}");
            assert!(count("order_checks") >= 1, "{schedule}: no order checks told of");
            assert!(lines.contains(&"# summary"), "{schedule}");
            assert!(lines.iter().any(|line| line.starts_with("# dashu-ecpp")), "{schedule}");
            assert!(lines.iter().any(|line| line.contains(&format!(" schedule={schedule} "))), "{schedule}");
            let end = at(" end=");
            let jobs: Vec<usize> = lines.iter().enumerate().filter(|(_, line)| record(line, "job")).map(|(at, _)| at).collect();
            if before {
                assert!(jobs[0] < end, "{schedule}: no level prepared before the descent was through");
            } else {
                assert!(jobs.iter().all(|&at| at > end), "{schedule}");
            }
            let (descent, realise, verify, outside, total) = (value("descent_ms"), value("realise_ms"), value("verify_ms"), value("outside_ms"), value("total_ms"));
            assert!((descent + realise + verify + outside - total).abs() < 10.0, "{schedule}: {descent} + {realise} + {verify} + {outside} != {total}");
            // alternating, the realisation can be over with the descent
            assert!(descent > 0.0 && verify > 0.0, "{schedule}");
        }
        // a file that cannot be written is warned of once, and the proof goes on
        let with = ProveOptions { log: Some(dir.join("missing").join("ecpp.log")), ..options(1) };
        assert_eq!(prove(&n, &with).unwrap(), prove(&n, &options(1)).unwrap());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_proof_that_does_not_go_back() {
        // Every size of the pool made from the start and no level given up
        // on: the journal says how many levels the descent gives up on, a proof gone
        // with it does the same, and the default does not go on with it.
        let mut rng = Rng::from_seed(29);
        let dir = scratch("noback");
        let path = dir.join("progress");
        let mut proved = 0;
        let mut compared = false;
        while proved < 2 {
            let n = crate::scan::tests::random_prime(&mut rng, 300);
            let _ = std::fs::remove_file(&path);
            let whole = Params { backtracks: 0, ..Default::default() };
            let with = ProveOptions { progress: Some(path.clone()), params: whole.clone(), ..options(2) };
            let certificate = match prove(&n, &with) {
                Ok(certificate) => certificate,
                Err(_) => continue,
            };
            crate::verify::verify(&n, &certificate).unwrap();
            let text = std::fs::read_to_string(&path).unwrap();
            let progress = Progress::load(&path, &n).unwrap().unwrap_or_else(|| panic!("{text}"));
            assert_eq!((progress.backtracks, progress.attempt), (0, crate::scan::largest_attempt(n.bit_len(), None)));
            assert!(text.lines().any(|line| line == "backtracks 0"), "{text}");
            assert!(!text.lines().any(|line| line.starts_with("drop ")), "{text}");
            assert!(matches!(prove(&n, &ProveOptions { progress: Some(path.clone()), ..options(2) }), Err(ProveError::Progress(_))));
            assert!(matches!(descend(&n, &ProveOptions { progress: Some(path.clone()), ..options(2) }), Err(ProveError::Progress(_))));
            // gone on with: the journal is used, and nothing is written twice
            let _ = std::fs::remove_file(&path);
            let progress = descend(&n, &with).unwrap();
            let text = std::fs::read_to_string(&path).unwrap();
            assert_eq!(text.lines().filter(|line| *line == "backtracks 0").count(), 1);
            let certificate = prove(&n, &with).unwrap();
            crate::verify::verify(&n, &certificate).unwrap();
            let again = Progress::load(&path, &n).unwrap().expect("the journal of the proof");
            assert_eq!((again.levels, again.steps.len()), (progress.levels, certificate.steps.len()));
            if !compared {
                // the certificate of the default is another chain, as valid
                let default = prove(&n, &ProveOptions { ..options(2) }).unwrap();
                crate::verify::verify(&n, &default).unwrap();
                compared = true;
            }
            proved += 1;
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_jobs_of_the_levels_given_up_count_for_nothing() {
        // A pool of one odd prime has descents that go back: a level the
        // descent pops had a job.  Its result is dropped: no step of it is
        // written, the journal reads back as the descent left it, and the
        // certificate is the one of the two phases.
        let mut rng = Rng::from_seed(61);
        let params = Params { pmax: Some(3), ..Default::default() };
        let dir = scratch("void");
        let path = dir.join("progress");
        let mut tried = 0;
        let (n, two_phase) = loop {
            tried += 1;
            assert!(tried < 40, "no descent that goes back");
            let n = crate::scan::tests::random_prime(&mut rng, 300);
            let _ = std::fs::remove_file(&path);
            let with = ProveOptions { progress: Some(path.clone()), params: params.clone(), ..options(2) };
            let certificate = match prove(&n, &with) {
                Ok(certificate) => certificate,
                Err(_) => continue,
            };
            let text = std::fs::read_to_string(&path).unwrap();
            if text.lines().any(|line| line.starts_with("drop ")) {
                break (n, certificate);
            }
        };
        let _ = std::fs::remove_file(&path);
        let with = ProveOptions { progress: Some(path.clone()), params, schedule: Schedule::Alternating, ..options(2) };
        let alternating = prove(&n, &with).unwrap();
        assert_eq!(alternating, two_phase);
        let progress = Progress::load(&path, &n).unwrap().unwrap();
        assert!(progress.complete && progress.levels.len() == alternating.steps.len());
        let text = std::fs::read_to_string(&path).unwrap();
        assert_eq!(text.lines().filter(|line| line.starts_with("step ")).count(), alternating.steps.len());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_proof_is_gone_on_with_the_realisation_alternating() {
        // What a journal has is not done again, whichever the schedule: the
        // descent alone and then the proof, a few steps kept, or cut in the
        // descent, give the certificate of the proof in one go.
        let dir = scratch("progress-alternating");
        let path = dir.join("progress");
        let mut rng = Rng::from_seed(47);
        let n = crate::scan::tests::random_prime(&mut rng, 500);
        let alternating = ProveOptions { progress: Some(path.clone()), schedule: Schedule::Alternating, ..options(2) };
        let whole = prove(&n, &scheduled(&alternating, Schedule::TwoPhase)).unwrap();
        let journal = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = journal.lines().collect();
        let end = lines.iter().position(|line| line.starts_with("end ")).expect("the chain ends");
        // the descent is through already: the levels are realised at once
        for steps in [0usize, 3] {
            let kept: String = lines[..=end].iter().chain(lines[end + 1..].iter().filter(|line| line.starts_with("step ")).take(steps)).map(|line| format!("{line}\n")).collect();
            std::fs::write(&path, kept).unwrap();
            let gone = Progress::load(&path, &n).unwrap().unwrap();
            assert!(gone.complete && gone.levels.len() == whole.steps.len() && gone.steps.len() == steps);
            assert_eq!(prove(&n, &alternating).unwrap(), whole, "{steps} steps kept");
        }
        // cut in the descent: gone on with, a proof all the same
        let cut = lines.iter().position(|line| line.starts_with("down 7 ")).expect("seven levels");
        std::fs::write(&path, lines[..cut].iter().map(|line| format!("{line}\n")).collect::<String>()).unwrap();
        let other = prove(&n, &alternating).unwrap();
        crate::verify::verify(&n, &other).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_descent_that_gives_up_at_once_ends_its_threads() {
        // No candidate allowed: the pool is exhausted at the first level, and
        // the proof is over at once, with the background threads of the
        // alternating schedule too.
        let mut rng = Rng::from_seed(67);
        let n = crate::scan::tests::random_prime(&mut rng, 300);
        let with = ProveOptions { schedule: Schedule::Alternating, params: Params { max_tries: 0, ..Default::default() }, ..options(4) };
        assert_eq!(prove(&n, &with), Err(ProveError::GaveUp));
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
        // Gone on with before any level was settled: with the head of the
        // journal alone, or with what it says of the pool too.  The descent
        // starts from the first level; the proof is a proof all the same.
        let sized = lines.iter().position(|line| line.starts_with("attempt ")).expect("the size of the pool");
        for kept in [sized, sized + 1] {
            std::fs::write(&path, lines[..kept].iter().map(|line| format!("{line}\n")).collect::<String>()).unwrap();
            let certificate = prove(&n, &with).unwrap();
            crate::verify::verify(&n, &certificate).unwrap();
            assert_eq!(Progress::load(&path, &n).unwrap().unwrap().levels.len(), certificate.steps.len());
        }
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
        other_options.params.backtracks = 0;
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
        // the pool is enlarged where the first level is stuck, twice: the one
        // cofactor of the second size is dear and waits for the third; no
        // level is given up on the way, and the descent does not start over
        let dir = std::env::temp_dir().join(format!("dashu-ecpp-regression-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("progress");
        let with = ProveOptions { progress: Some(path.clone()), ..options(4) };
        let two_phase = prove(&n, &with).unwrap();
        let steps = two_phase.steps.len();
        // the same chain with the realisation alternating with the descent
        let alternating = prove(&n, &ProveOptions { schedule: Schedule::Alternating, progress: Some(path.with_extension("alternating")), ..with.clone() }).unwrap();
        assert_eq!(alternating, two_phase);
        let journal = std::fs::read_to_string(&path).unwrap();
        let sizes: Vec<String> = journal.lines().filter_map(|line| line.strip_prefix("attempt ")).map(|rest| rest.split(' ').next().unwrap().to_string()).collect();
        assert_eq!(sizes, ["0", "1", "2"]);
        let progress = Progress::load(&path, &n).unwrap().unwrap();
        assert!(progress.complete && progress.attempt == 2 && progress.levels.len() == steps);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_proof_is_gone_on_with_in_a_larger_pool() {
        // A pool of one odd prime for a 300-bit prime: the first level is
        // stuck and the pool grows there, before the first candidate is
        // taken.  A proof stopped right after that is gone on with from the
        // first level, with the pool of that size.
        let mut rng = Rng::from_seed(17);
        let params = Params { pmax: Some(3), ..Default::default() };
        let dir = std::env::temp_dir().join(format!("dashu-ecpp-progress-larger-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("progress");
        let with = ProveOptions { progress: Some(path.clone()), params: params.clone(), ..options(2) };
        // a number for which it is the first level that is stuck (the first
        // few are not all like that)
        let mut tried = 0;
        let (n, descent, text) = loop {
            tried += 1;
            assert!(tried < 50, "no number whose first level is stuck");
            let n = crate::scan::tests::random_prime(&mut rng, 300);
            // the journal is of one number: a new file for the next
            let _ = std::fs::remove_file(&path);
            let descent = descend(&n, &with).unwrap();
            let text = std::fs::read_to_string(&path).unwrap();
            let lines: Vec<&str> = text.lines().collect();
            if lines.iter().position(|line| line.starts_with("attempt 1 ")).is_some_and(|grown| lines[..grown].iter().all(|line| !line.starts_with("down "))) {
                break (n, descent, text);
            }
        };
        let lines: Vec<&str> = text.lines().collect();
        // stopped right after the pool grew
        let grown = lines.iter().position(|line| line.starts_with("attempt 1 ")).unwrap();
        std::fs::write(&path, lines[..=grown].iter().map(|line| format!("{line}\n")).collect::<String>()).unwrap();
        let stopped = Progress::load(&path, &n).unwrap().unwrap();
        assert!(stopped.levels.is_empty() && stopped.attempt == 1 && stopped.open && !stopped.complete);
        let gone = prove(&n, &with).unwrap();
        crate::verify::verify(&n, &gone).unwrap();
        assert_eq!(Progress::load(&path, &n).unwrap().unwrap().attempt, descent.attempt);
        // the descent alone, then its realisation: the certificate of the descent that was through
        assert!(descent.complete && descent.attempt >= 1);
        let end = lines.iter().position(|line| line.starts_with("end ")).expect("through");
        std::fs::write(&path, lines[..=end].iter().map(|line| format!("{line}\n")).collect::<String>()).unwrap();
        assert_eq!(prove(&n, &with).unwrap().steps.len(), descent.levels.len());
        assert_eq!(prove(&n, &with).unwrap(), gone, "{lines:?}");
        std::fs::remove_dir_all(&dir).unwrap();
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
