//! The alternating schedule ([`crate::Schedule::Alternating`]): the
//! realisation of a level begins as soon as the descent settles the level, on
//! a background thread, and the order checks of the whole chain are asked of
//! the engine when the descent is through.  The certificate is the one of the
//! two phases ([`crate::realise::realise_chain`]): the same Lucas test, the
//! same curves, the same checks; when they run is all that differs.
//!
//! One [`Scheduler`] per proof, on the thread that calls [`crate::prove`].  It
//! follows the descent ([`DescentObserver`]): every settled level gets a job,
//! every level given up takes its job away, and a job's result counts only
//! for the candidate it was given (`generation`).  A level's job waits for
//! the level below to be settled: until the scan below found a candidate,
//! the number of the level may still be ruled out, and its job would be
//! stale.  The jobs run on at most
//! [`Scheduler::limit`] background threads, which a proof starts around its
//! descent ([`Scheduler::worker`]) and which wait for work.
//!
//! The engine stays on the thread of the proof.  A job does the Lucas test of
//! its cofactor and prepares its curves ([`crate::realise::prepare`]), and
//! calls the engine only when the engine does not batch the checks (the CPU:
//! a level's curves are checked one by one there, as the two phases do); for
//! an engine that batches, the curves wait for the descent and go to the
//! engine in one call ([`Scheduler::join_chain`]).
//!
//! The background threads take what the descent leaves.  A job starts only
//! while the descent is not on the threads (not in a burst of
//! [`crate::par::map`]: in a call of the engine, or in its serial parts), at
//! most `limit` at a time, and the bursts of the descent run on fewer threads
//! by as many as are kept.  Not a priority: a job that runs is not
//! interrupted.

use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

use dashu_int::UBig;

use crate::cert::Step;
use crate::downrun::{Descent, DescentObserver};
use crate::engine::{Engine, PointJob, PointOutcome};
use crate::error::EngineError;
use crate::nt::bpsw::strong_lucas_probable_prime;
use crate::par;
use crate::progress::{Choice, Journal};
use crate::realise::{level_rng, prepare, step_of, Curves, Realised, RealiseError};
use crate::report::{Job, Reporter};
use crate::rng::Rng;
use crate::scan::{Candidate, Pool, ScanTiming};

/// What the job of a level came to: what its two parts took, and the curves
/// with what the checks said so far, or why there are none.
struct Tried {
    lucas: Duration,
    prepare: Duration,
    result: Result<Ready, RealiseError>,
}

/// A level's realisation before its step is taken out.
struct Ready {
    /// The base curves of the level, in the order to try them; none when the
    /// class polynomial gave no root.
    curves: Vec<Curves>,
    lucas: Duration,
    prepare: Duration,
    /// When the curves were prepared: the wait for the checks begins.
    ready_at: Instant,
    /// What the order checks took, and what they said of each curve tried,
    /// in order ([`Scheduler::check`], [`Scheduler::join_chain`]).
    checks: Duration,
    outcomes: Result<Vec<PointOutcome>, EngineError>,
}

/// A level the descent settled: what its job needs, and where the job is.
struct Work {
    /// Which candidate of the level: one more for every candidate the descent
    /// takes there.  A result is kept only for the one the level still has.
    generation: u64,
    n: UBig,
    candidate: Candidate,
    submitted: Instant,
    state: State,
}

/// Where a settled level is.
enum State {
    /// Settled, but its number may still be ruled out: the scan of the level
    /// below it has not found a candidate yet ([`Scheduler::down`]).  Its job
    /// would be stale if that scan found nothing, as it does for a number in
    /// five at the sizes measured; so it waits for the level below.
    Held,
    /// Waiting for a thread the descent leaves.
    Queued,
    /// On a thread.
    Running,
    /// Through before the proof began: the step is a journal's.
    Kept,
    Done(Result<Ready, RealiseError>),
    /// The thread that ran it panicked: the panic is raised again on the
    /// thread of the proof.
    Poisoned(Box<dyn Any + Send>),
}

/// What the thread of the proof and the background threads share, under one lock.
struct Shared {
    /// By level; the end is cut off by `dropped`.
    work: Vec<Work>,
    /// Counts the candidates of all the levels: the generations.
    generations: u64,
    /// The descent is through: the jobs start whatever the bursts, and the
    /// background threads end once nothing is queued.
    closed: bool,
}

/// The alternating schedule of a proof.
pub(crate) struct Scheduler<'a> {
    pool: &'a Pool,
    engine: &'a dyn Engine,
    seed: u64,
    journal: Option<&'a Journal>,
    reporter: &'a Reporter,
    /// Whether the engine takes the checks of many levels in one call: then
    /// no job calls it, and [`Self::join_chain`] does, once.
    at_once: bool,
    /// The background threads.
    limit: usize,
    shared: Arc<Mutex<Shared>>,
    changed: Arc<Condvar>,
    /// How many jobs are on a thread: the bursts of the proof's thread are
    /// narrower by as many.
    running: Arc<AtomicUsize>,
    /// Whether the proof's thread is in a burst: no job starts then.
    busy: Arc<AtomicBool>,
}

/// While this lives the background threads wait for the descent; dropped,
/// they end, whatever became of the proof.  (The [`Scheduler`] outlives the
/// threads that borrow it, so it cannot do this itself.)
pub(crate) struct Open<'a>(&'a Scheduler<'a>);

impl Drop for Open<'_> {
    fn drop(&mut self) {
        self.0.close();
    }
}

/// What the checks of the curves tried so far say of a level ([`step_of`]).
fn decided(n: &UBig, candidate: &Candidate, curves: &[Curves], outcomes: &Result<Vec<PointOutcome>, EngineError>) -> Result<Step, RealiseError> {
    match outcomes {
        Err(error) => Err(RealiseError::Engine(error.clone())),
        Ok(outcomes) => step_of(n, &candidate.m, &candidate.q, &curves[..outcomes.len()], outcomes),
    }
}

impl<'a> Scheduler<'a> {
    /// The scheduler of a proof through `pool` on `threads` threads.
    pub(crate) fn new(
        pool: &'a Pool,
        engine: &'a dyn Engine,
        seed: u64,
        threads: usize,
        journal: Option<&'a Journal>,
        reporter: &'a Reporter,
    ) -> Self {
        Self {
            pool,
            engine,
            seed,
            journal,
            reporter,
            at_once: engine.batches(),
            limit: Self::limit_of(threads),
            shared: Arc::new(Mutex::new(Shared { work: Vec::new(), generations: 0, closed: false })),
            changed: Arc::new(Condvar::new()),
            running: Arc::new(AtomicUsize::new(0)),
            busy: Arc::new(AtomicBool::new(false)),
        }
    }

    /// How many background threads a proof on `threads` threads runs jobs on
    /// at most: half of them, so that the bursts of the descent keep the rest
    /// when the jobs are all at work, and one at least.
    pub(crate) fn limit_of(threads: usize) -> usize {
        (threads / 2).max(1)
    }

    /// The background threads of the proof.
    pub(crate) fn limit(&self) -> usize {
        self.limit
    }

    /// What the bursts of the proof's thread leave to the jobs ([`par::share`]).
    pub(crate) fn sharing(&self) -> par::Sharing {
        let calm = {
            let (shared, changed, busy) = (self.shared.clone(), self.changed.clone(), self.busy.clone());
            Arc::new(move || {
                // under the lock the jobs wait on, so that none of them misses the end of the burst
                let _guard = shared.lock().unwrap_or_else(PoisonError::into_inner);
                busy.store(false, Ordering::Release);
                changed.notify_all();
            }) as Arc<dyn Fn() + Send + Sync>
        };
        par::share(self.running.clone(), self.limit, self.busy.clone(), calm)
    }

    /// [`Open`]: the background threads wait for the descent until it drops.
    pub(crate) fn open(&self) -> Open<'_> {
        Open(self)
    }

    /// The levels of a descent resumed from a journal, by level: those whose
    /// step the journal has (`done`) are through, the others get their jobs
    /// as the descent would have given them.  A level without a candidate
    /// (the one the descent is at) and those below have no entry: the descent
    /// gives them theirs.
    pub(crate) fn resumed(&self, descent: &Descent<'_, '_>, done: &[bool]) {
        let now = Instant::now();
        let mut shared = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
        shared.work.clear();
        for level in 0..descent.levels.len() {
            let Some(candidate) = &descent.levels[level].candidate else { break };
            shared.generations += 1;
            let generation = shared.generations;
            let state = if done[level] { State::Kept } else { State::Queued };
            shared.work.push(Work { generation, n: descent.levels[level].n.clone(), candidate: candidate.clone(), submitted: now, state });
        }
        drop(shared);
        self.changed.notify_all();
    }

    /// The next job when the descent leaves a thread: the first queued one,
    /// taken once the proof's thread is not in a burst (or the descent is
    /// through).  `None` when the descent is through and nothing is queued.
    fn take(&self) -> Option<usize> {
        let mut shared = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            // through with the descent, a held level is one more to do: nothing below it will settle
            let ready = |state: &State| matches!(state, State::Queued) || (shared.closed && matches!(state, State::Held));
            let queued = shared.work.iter().position(|work| ready(&work.state));
            if shared.closed && queued.is_none() {
                return None;
            }
            if shared.closed || !self.busy.load(Ordering::Acquire) {
                if let Some(level) = queued {
                    shared.work[level].state = State::Running;
                    self.running.fetch_add(1, Ordering::Relaxed);
                    return Some(level);
                }
            }
            shared = self.changed.wait(shared).unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// The body of a background thread: jobs until the descent is through
    /// and none is left.
    pub(crate) fn worker(&self) {
        while let Some(level) = self.take() {
            self.run(level);
        }
    }

    /// The job of the level `level` on the calling thread, its result kept
    /// when the level still has the candidate it was given.
    fn run(&self, level: usize) {
        let (n, candidate, generation) = {
            let shared = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
            let work = &shared.work[level];
            (work.n.clone(), work.candidate.clone(), work.generation)
        };
        // one job fewer on a thread when this is gone, the others woken
        struct Running<'s> {
            changed: &'s Condvar,
            running: &'s AtomicUsize,
        }
        impl Drop for Running<'_> {
            fn drop(&mut self) {
                self.running.fetch_sub(1, Ordering::Relaxed);
                self.changed.notify_all();
            }
        }
        let _running = Running { changed: &self.changed, running: &self.running };
        let tried = match catch_unwind(AssertUnwindSafe(|| self.realise(level, &n, &candidate))) {
            Ok(tried) => tried,
            Err(payload) => {
                let mut shared = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
                if shared.work.get(level).is_some_and(|work| work.generation == generation) {
                    shared.work[level].state = State::Poisoned(payload);
                }
                drop(shared);
                self.changed.notify_all();
                return;
            }
        };
        let prepared = tried.result.is_ok();
        // what the checks took, for an engine that does not batch
        let nothing = (Duration::ZERO, 0);
        let (checks, instances) = match &tried.result {
            Ok(ready) if !self.at_once => (ready.checks, ready.outcomes.as_ref().map_or(0, Vec::len)),
            _ => nothing,
        };
        let mut shared = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
        // a level that took another candidate meanwhile has a job that counts for nothing
        let current = shared.work.get(level).is_some_and(|work| work.generation == generation);
        if current {
            shared.work[level].state = State::Done(tried.result);
        }
        drop(shared);
        self.changed.notify_all();
        self.reporter.job(level, tried.lucas, tried.prepare, match (current, prepared) {
            (true, true) => Job::Ready,
            (true, false) => Job::Failed,
            _ => Job::Stale,
        });
        if !self.at_once {
            self.reporter.checks(instances, checks);
        }
    }

    /// The job of a level: the Lucas test of its cofactor, its curves, and
    /// (for an engine that does not batch) its order checks.  A cofactor
    /// that fails the Lucas test is composite, and so is the number of the
    /// level below; that is the candidate's fault: the level says `Failed`,
    /// and the proof has the level take its next candidate, as the two phases
    /// do through the level below (the last level says so itself).
    fn realise(&self, level: usize, n: &UBig, candidate: &Candidate) -> Tried {
        let start = Instant::now();
        let passed = strong_lucas_probable_prime(&candidate.q);
        let lucas = start.elapsed();
        if !passed {
            return Tried { lucas, prepare: Duration::ZERO, result: Err(RealiseError::Failed) };
        }
        let start = Instant::now();
        let disc = &self.pool.data().discs[candidate.disc];
        let curves = match prepare(n, disc, candidate, self.pool.class(), &mut level_rng(self.seed, level)) {
            Ok(curves) => curves,
            Err(RealiseError::Failed) => Vec::new(),
            Err(error) => return Tried { lucas, prepare: start.elapsed(), result: Err(error) },
        };
        let mut ready = Ready {
            curves,
            lucas,
            prepare: start.elapsed(),
            ready_at: Instant::now(),
            checks: Duration::ZERO,
            outcomes: Ok(Vec::new()),
        };
        if !self.at_once {
            let Ready { curves, outcomes, .. } = &mut ready;
            let start = Instant::now();
            self.check(level, n, candidate, curves, outcomes);
            ready.checks = start.elapsed();
        }
        Tried { lucas, prepare: ready.prepare, result: Ok(ready) }
    }

    /// The order checks of a level's curves by an engine that does not batch
    /// them: curve by curve, until one gives the step, a check finds the
    /// number composite, or the engine fails.
    fn check(&self, level: usize, n: &UBig, candidate: &Candidate, curves: &[Curves], outcomes: &mut Result<Vec<PointOutcome>, EngineError>) {
        for curve in curves {
            let job = PointJob { modulus: n, twists: curve.twists.clone(), m: &candidate.m, q: &candidate.q };
            match self.engine.check_order(&job, &mut level_rng(self.seed, level)) {
                Err(error) => *outcomes = Err(error),
                Ok(outcome) => {
                    if let Ok(tried) = outcomes {
                        tried.push(outcome);
                    }
                    // none of the curves tried has the order m: the next one
                    if decided(n, candidate, curves, outcomes) == Err(RealiseError::Failed) {
                        continue;
                    }
                }
            }
            return;
        }
    }

    /// After the descent ([`DescentObserver::end`], or a failure that has it
    /// go on again): the realisation of every level of the chain, the result
    /// for each; `None` for the levels whose step a journal has (`done`).
    /// The jobs left are run here, the largest levels first, while the others
    /// end on their threads; then the curves of all the levels go to an
    /// engine that batches, in one call; the steps realised are written to
    /// the journal.
    pub(crate) fn join_chain(&self, descent: &Descent<'_, '_>, done: &[bool]) -> Vec<Option<Result<Realised, RealiseError>>> {
        let count = descent.levels.len();
        let mut results: Vec<Option<Result<Realised, RealiseError>>> = vec![None; count];
        {
            let mut shared = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
            shared.work.truncate(count);
            shared.closed = true;
        }
        self.changed.notify_all();
        while let Some(level) = self.take() {
            self.run(level);
        }
        // those on the background threads end there; the line goes on meanwhile
        let ended = |shared: &Shared| shared.work.iter().all(|work| !matches!(work.state, State::Queued | State::Held | State::Running));
        while !ended(&self.shared.lock().unwrap_or_else(PoisonError::into_inner)) {
            let shared = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
            let _ = self.changed.wait_timeout(shared, Duration::from_millis(100)).unwrap_or_else(PoisonError::into_inner);
            self.reporter.tick();
        }
        // a background thread panicked: the proof panics, with its payload
        let poisoned = self.shared.lock().unwrap_or_else(PoisonError::into_inner).work.iter_mut().find_map(|work| match &mut work.state {
            State::Poisoned(payload) => Some(std::mem::replace(payload, Box::new(()))),
            _ => None,
        });
        if let Some(payload) = poisoned {
            resume_unwind(payload);
        }
        // the checks, all at once for an engine that batches: the predicted
        // twist of every level first, alone — the engine multiplies every
        // twist it is given, and the fallbacks are wasted work once the
        // prediction holds; the levels it leaves go on with their other
        // curves, in one call more
        let settled_by = |jobs: &[(usize, PointJob<'_>)], took: Duration, outcomes: Result<Vec<PointOutcome>, EngineError>| {
            self.reporter.checks(jobs.len(), took);
            let outcomes: Vec<Result<PointOutcome, EngineError>> = match outcomes {
                Ok(outcomes) => outcomes.into_iter().map(Ok).collect(),
                Err(error) => vec![Err(error); jobs.len()],
            };
            let mut tried: Vec<Vec<Result<PointOutcome, EngineError>>> = vec![Vec::new(); count];
            for (&level, outcome) in jobs.iter().map(|(level, _)| level).zip(outcomes) {
                tried[level].push(outcome);
            }
            let mut shared = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
            for (level, tried) in tried.into_iter().enumerate() {
                if tried.is_empty() {
                    continue;
                }
                let State::Done(Ok(ready)) = &mut shared.work[level].state else { continue };
                ready.checks += took;
                let appended = match tried.iter().find_map(|outcome| outcome.as_ref().err()) {
                    // the engine failed in this batch: its error decides
                    Some(error) => Err(error.clone()),
                    None => match std::mem::replace(&mut ready.outcomes, Err(EngineError("the checks never ran".to_string()))) {
                        Ok(mut kept) => {
                            for outcome in tried.into_iter().flatten() {
                                kept.push(outcome);
                            }
                            Ok(kept)
                        }
                        Err(error) => Err(error),
                    },
                };
                ready.outcomes = appended;
            }
        };
        let mut jobs: Vec<(usize, PointJob<'_>)> = Vec::new();
        if self.at_once {
            let shared = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
            for level in 0..count {
                if done[level] {
                    continue;
                }
                if let State::Done(Ok(ready)) = &shared.work[level].state {
                    if ready.curves.is_empty() {
                        continue;
                    }
                    let candidate = descent.levels[level].candidate.as_ref().expect("a settled level");
                    let curve = &ready.curves[0];
                    let job = PointJob { modulus: &descent.levels[level].n, twists: curve.twists.clone(), m: &candidate.m, q: &candidate.q };
                    jobs.push((level, job));
                }
            }
        }
        if !jobs.is_empty() {
            let (levels, point_jobs): (Vec<usize>, Vec<PointJob<'_>>) = jobs.into_iter().unzip();
            let mut rngs: Vec<Rng> = levels.iter().map(|&level| level_rng(self.seed, level)).collect();
            let start = Instant::now();
            let outcomes = self.engine.check_orders(&point_jobs, &mut rngs);
            let took = start.elapsed();
            settled_by(
                &levels.iter().zip(point_jobs).map(|(&level, job)| (level, job)).collect::<Vec<_>>(),
                took,
                outcomes,
            );
            // the levels the prediction did not settle: their other curves
            let mut jobs: Vec<(usize, PointJob<'_>)> = Vec::new();
            {
                let shared = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
                for level in 0..count {
                    if done[level] {
                        continue;
                    }
                    if let State::Done(Ok(ready)) = &shared.work[level].state {
                        let candidate = descent.levels[level].candidate.as_ref().expect("a settled level");
                        if matches!(decided(&descent.levels[level].n, candidate, &ready.curves, &ready.outcomes), Err(RealiseError::Failed)) && ready.outcomes.as_ref().map_or(true, |outcomes| outcomes.len() < ready.curves.len()) {
                            for curve in &ready.curves[ready.outcomes.as_ref().map_or(0, |outcomes| outcomes.len())..] {
                                let job = PointJob { modulus: &descent.levels[level].n, twists: curve.twists.clone(), m: &candidate.m, q: &candidate.q };
                                jobs.push((level, job));
                            }
                        }
                    }
                }
            }
            if !jobs.is_empty() {
                let (levels, point_jobs): (Vec<usize>, Vec<PointJob<'_>>) = jobs.into_iter().unzip();
                let mut rngs: Vec<Rng> = levels.iter().map(|&level| level_rng(self.seed, level)).collect();
                let start = Instant::now();
                let outcomes = self.engine.check_orders(&point_jobs, &mut rngs);
                let took = start.elapsed();
                settled_by(
                    &levels.iter().zip(point_jobs).map(|(&level, job)| (level, job)).collect::<Vec<_>>(),
                    took,
                    outcomes,
                );
            }
        }
        // the results, by level; the steps realised go to the journal
        let mut shared = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
        for level in 0..count {
            if done[level] {
                continue;
            }
            let work = &shared.work[level];
            let discriminant = self.pool.data().discs[work.candidate.disc].d;
            let settled = match &work.state {
                State::Done(Err(error)) => Err(error.clone()),
                State::Done(Ok(ready)) => decided(&work.n, &work.candidate, &ready.curves, &ready.outcomes),
                _ => unreachable!("every job ended"),
            };
            results[level] = Some(match settled {
                Ok(step) => {
                    let State::Done(Ok(ready)) = &work.state else { unreachable!("a step comes of curves") };
                    let realised = Realised {
                        step,
                        discriminant,
                        time: work.submitted.elapsed(),
                        checks: ready.checks,
                        lucas: ready.lucas,
                        prepare: ready.prepare,
                        queued: ready.ready_at.elapsed().saturating_sub(ready.checks),
                    };
                    if let Some(journal) = self.journal {
                        journal.step(level, &realised.step);
                    }
                    self.reporter.step(level);
                    Ok(realised)
                }
                Err(error) => {
                    self.reporter.failure(level, &error);
                    Err(error)
                }
            });
        }
        // a failure has the descent go on: its levels are taken again
        shared.closed = false;
        results
    }

    /// The descent is over for good: the background threads end once the jobs
    /// on a thread are done.
    fn close(&self) {
        self.shared.lock().unwrap_or_else(PoisonError::into_inner).closed = true;
        self.changed.notify_all();
    }
}

impl DescentObserver for Scheduler<'_> {
    fn down(&self, level: usize, n: &UBig, _: &Choice, candidate: &Candidate, _: &ScanTiming) {
        let mut shared = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
        // the level had another candidate: its job is not counted any more
        shared.work.truncate(level);
        shared.generations += 1;
        let generation = shared.generations;
        // held until the level below has a candidate: until then its job could be stale
        shared.work.push(Work { generation, n: n.clone(), candidate: candidate.clone(), submitted: Instant::now(), state: State::Held });
        // the level above is told that its number has a step below it: its job may start
        if let Some(above) = level.checked_sub(1).and_then(|above| shared.work.get_mut(above)) {
            if matches!(above.state, State::Held) {
                above.state = State::Queued;
            }
        }
        drop(shared);
        self.changed.notify_all();
    }

    fn dropped(&self, from: usize, _: &UBig, _: Option<&ScanTiming>, _: usize) {
        // the results coming for these levels are dropped: their generations are gone with them
        let mut shared = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
        shared.work.truncate(from);
        shared.closed = false;
        drop(shared);
        self.changed.notify_all();
    }

    fn end(&self, _: usize) {
        // the jobs start as they please from here on
        self.close();
    }

    fn attempt(&self, _: u32, _: u32, _: Option<u64>, _: usize) {}

    fn enlarged(&self, _: usize, _: u32, _: Duration) {}
}

#[cfg(test)]
mod tests {
    use dashu_base::BitTest as _;

    use super::*;
    use crate::engine::CpuEngine;
    use crate::params::MAX_TRIES;
    use crate::prove::pool_for;
    use crate::realise::tests::AllAtOnce;
    use crate::realise::realise_chain;

    /// The two phases of the tests' chain: the centennial number, its pool,
    /// and its descent.
    fn chain() -> (UBig, Descent<'static, 'static>) {
        let n = UBig::from(10u8).pow(100) + UBig::from(267u32);
        let (pool, tdivexp) = pool_for(n.bit_len(), 0, &crate::ProveOptions::default().params, None);
        let pool: &'static Pool = Box::leak(Box::new(pool));
        let mut descent = Descent::new(&n, pool, tdivexp, 2, MAX_TRIES, &CpuEngine);
        descent.continue_from_last().unwrap();
        (n, descent)
    }

    /// The chain realised by the scheduler on `threads` threads: the jobs of
    /// the levels, as many as the descent would have given.
    fn alternate(descent: &Descent<'_, '_>, engine: &dyn Engine, threads: usize) -> Vec<Option<Result<Realised, RealiseError>>> {
        let done = vec![false; descent.levels.len()];
        let reporter = Reporter::silent();
        let scheduler = Scheduler::new(descent.pool, engine, 5, threads, None, &reporter);
        std::thread::scope(|scope| {
            for _ in 0..scheduler.limit() {
                scope.spawn(|| scheduler.worker());
            }
            let _open = scheduler.open();
            scheduler.resumed(descent, &done);
            scheduler.join_chain(descent, &done)
        })
    }

    /// The chain realised in two phases.
    fn phases(descent: &Descent<'_, '_>, engine: &dyn Engine) -> Vec<Option<Result<Realised, RealiseError>>> {
        realise_chain(descent, engine, 5, 2, &vec![false; descent.levels.len()], None, &Reporter::silent())
    }

    /// The steps a realisation came to, for comparing schedules by what they
    /// say of the chain.
    fn said(results: &[Option<Result<Realised, RealiseError>>]) -> Vec<Option<Result<Step, RealiseError>>> {
        results
            .iter()
            .map(|result| {
                result.as_ref().map(|result| result.as_ref().map(|realised| realised.step.clone()).map_err(Clone::clone))
            })
            .collect()
    }

    /// What a realisation says of each level, in a word, for the messages.
    fn heard(results: &[Option<Result<Realised, RealiseError>>]) -> Vec<String> {
        results
            .iter()
            .map(|result| match result {
                Some(Ok(_)) => "step".to_string(),
                Some(Err(error)) => format!("{error:?}"),
                None => "nothing".to_string(),
            })
            .collect()
    }

    #[test]
    fn the_scheduler_gives_the_two_phases_results() {
        // Whatever the threads, and for an engine that takes the checks one
        // by one as for one that takes them together, the results are those
        // of the two phases, step for step.
        let (_, descent) = chain();
        assert!(descent.levels.len() >= 4);
        let at_once = AllAtOnce(CpuEngine);
        let engines: [&dyn Engine; 2] = [&CpuEngine, &at_once];
        for engine in engines {
            let two_phase = phases(&descent, engine);
            for threads in [1usize, 2, 5, 24] {
                let alternating = alternate(&descent, engine, threads);
                assert_eq!(said(&alternating), said(&two_phase), "batches {}, {threads} threads", engine.batches());
            }
        }
    }

    #[test]
    fn a_job_waits_for_the_level_below() {
        // The job of a settled level is held until the level below is settled:
        // the scan there may find nothing, and the level above takes another
        // candidate.  Released, the job is queued; what is held when the
        // descent is through starts with the rest.
        let (_, descent) = chain();
        let reporter = Reporter::silent();
        let scheduler = Scheduler::new(descent.pool, &CpuEngine, 5, 4, None, &reporter);
        let settled = |level: usize| {
            let candidate = descent.levels[level].candidate.clone().expect("a settled level");
            let choice = Choice { d: 0, m: candidate.m.clone(), q: candidate.q.clone(), veven: candidate.veven };
            (descent.levels[level].n.clone(), choice, candidate)
        };
        let (n, choice, candidate) = settled(0);
        scheduler.down(0, &n, &choice, &candidate, &ScanTiming::default());
        {
            let shared = scheduler.shared.lock().unwrap();
            assert!(matches!(shared.work[0].state, State::Held), "nothing below the level is settled");
            assert!(shared.work.iter().all(|work| !matches!(work.state, State::Queued)));
        }
        let (n, choice, candidate) = settled(1);
        scheduler.down(1, &n, &choice, &candidate, &ScanTiming::default());
        {
            let shared = scheduler.shared.lock().unwrap();
            assert!(matches!(shared.work[0].state, State::Queued), "released by the level below");
            assert!(matches!(shared.work[1].state, State::Held));
        }
        // the level below has nothing: the level takes another candidate, and its job is held again
        scheduler.dropped(1, &descent.levels[1].n, None, 0);
        let (n, choice, candidate) = settled(0);
        scheduler.down(0, &n, &choice, &candidate, &ScanTiming::default());
        {
            let shared = scheduler.shared.lock().unwrap();
            assert_eq!(shared.work.len(), 1);
            assert!(matches!(shared.work[0].state, State::Held));
        }
        // the descent is through: the held job is one to run
        scheduler.close();
        assert_eq!(scheduler.take(), Some(0));
    }

    #[test]
    fn a_cofactor_that_fails_the_strong_lucas_test() {
        // The chain of `realise::tests`, with 2^67 - 1 for the cofactor of
        // the second level: in two phases the level below says composite;
        // the job says the level whose candidate it is failed.  The proof
        // retries at that level either way (the one above the composite
        // number), and the first level is realised all the same.
        let (_, mut descent) = chain();
        let count = descent.levels.len();
        assert!(count >= 4);
        let pseudoprime = (UBig::from(1u8) << 67) - UBig::from(1u8);
        descent.levels[1].candidate.as_mut().unwrap().q = pseudoprime.clone();
        descent.levels[2].n = pseudoprime;
        let two_phase = phases(&descent, &CpuEngine);
        assert_eq!(two_phase[2], Some(Err(RealiseError::Composite(None))));
        assert!(matches!(two_phase[1], Some(Ok(_)) | Some(Err(RealiseError::Failed))));
        for threads in [1usize, 4] {
            let alternating = alternate(&descent, &CpuEngine, threads);
            assert_eq!(said(&alternating)[0], said(&two_phase)[0], "{threads} threads");
            assert_eq!(alternating[1], Some(Err(RealiseError::Failed)), "{threads} threads");
            assert_eq!(said(&alternating).last(), said(&two_phase).last(), "{threads} threads");
        }
    }

    /// What a test engine answers of every curve over one number.
    #[derive(Clone, Copy, Debug)]
    enum Answer {
        Composite,
        WrongOrder,
        Fails,
    }

    /// The CPU engine, with its mind made up about the number `of`: every
    /// check of a curve over it answers `answer`.
    struct Perverse<'a> {
        of: &'a UBig,
        answer: Answer,
        at_once: bool,
    }

    impl Engine for Perverse<'_> {
        fn check_order(&self, job: &PointJob<'_>, rng: &mut Rng) -> Result<PointOutcome, EngineError> {
            if job.modulus != self.of {
                return CpuEngine.check_order(job, rng);
            }
            match self.answer {
                Answer::Composite => Ok(PointOutcome::Composite(None)),
                Answer::WrongOrder => Ok(PointOutcome::WrongOrder),
                Answer::Fails => Err(EngineError("the engine of the test fails".to_string())),
            }
        }

        fn batches(&self) -> bool {
            self.at_once
        }
    }

    #[test]
    fn what_the_engine_says_of_a_level_is_what_the_proof_hears() {
        // A check that finds the number composite, a level none of whose
        // curves has the order, an engine that fails: the level says so, as
        // in the two phases, and the levels above are through.
        let (_, descent) = chain();
        let of = &descent.levels[2].n;
        for at_once in [false, true] {
            for (answer, expected) in [
                (Answer::Composite, RealiseError::Composite(None)),
                (Answer::WrongOrder, RealiseError::Failed),
                (Answer::Fails, RealiseError::Engine(EngineError("the engine of the test fails".to_string()))),
            ] {
                let engine = Perverse { of, answer, at_once };
                let two_phase = phases(&descent, &engine);
                assert_eq!(said(&two_phase)[2], Some(Err(expected.clone())), "{answer:?}, at once {at_once}");
                // an engine that fails while taking every check together fails them all
                if !(at_once && matches!(answer, Answer::Fails)) {
                    assert!(matches!(two_phase[0], Some(Ok(_))) && matches!(two_phase[1], Some(Ok(_))), "{answer:?}, at once {at_once}");
                }
                let alternating = alternate(&descent, &engine, 4);
                let (heard, expected) = (heard(&alternating), heard(&two_phase));
                assert_eq!(said(&alternating), said(&two_phase), "{answer:?}, at once {at_once}: {heard:?} against {expected:?}");
            }
        }
    }

    /// The CPU engine saying it takes many checks together, and writing down
    /// the thread of every check.
    struct Watched(Mutex<Vec<std::thread::ThreadId>>);

    impl Engine for Watched {
        fn check_order(&self, job: &PointJob<'_>, rng: &mut Rng) -> Result<PointOutcome, EngineError> {
            self.0.lock().unwrap().push(std::thread::current().id());
            CpuEngine.check_order(job, rng)
        }

        fn batches(&self) -> bool {
            true
        }
    }

    #[test]
    fn the_engine_is_asked_on_the_thread_of_the_proof_only() {
        // For an engine that takes many checks together no job calls it: the
        // checks are asked for when the descent is through, on the thread of
        // the proof.
        let watched = Watched(Mutex::new(Vec::new()));
        let n = UBig::from(2u8).pow(521) - UBig::ONE;
        let (pool, tdivexp) = pool_for(n.bit_len(), 0, &crate::ProveOptions::default().params, None);
        let mut descent = Descent::new(&n, &pool, tdivexp, 2, MAX_TRIES, &watched);
        descent.continue_from_last().unwrap();
        let results = alternate(&descent, &watched, 6);
        assert!(results.iter().all(|result| matches!(result, Some(Ok(_)))));
        let threads = watched.0.lock().unwrap();
        assert!(!threads.is_empty() && threads.iter().all(|thread| *thread == std::thread::current().id()));
    }
}
