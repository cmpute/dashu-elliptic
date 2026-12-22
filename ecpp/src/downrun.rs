//! Phase 1 of the proof: the descent.
//!
//! Starting from n_0 = n, the scan of every n_i picks a candidate (D_i, m_i, q_i)
//! and the next number is n_{i+1} = q_i, until the number is below 2^64.  Only
//! the search runs here, no scalar multiplication; the levels are independent
//! of the realisation, which is phase 2.  This is CM's two-phase scheme; FLINT
//! instead starts the realisation of a candidate while searching below it.
//!
//! A descent runs on one thread, its scans cutting their work up over the
//! threads; the powers of the scans (the square roots, the Miller–Rabin
//! rounds) are the engine's, the proof's ([`crate::engine::Engine`]): the CPU
//! threads, or the GPU.
//!
//! Every level keeps its scan, so that when the realisation of a step fails
//! the descent can be resumed from that level with the next candidate.  A
//! level whose scan has no candidate left goes back first; when that does
//! not do, the scan sees the next size of the pool ([`Scan::enlarge`]) and
//! is asked again: it goes on where it is, with the primes and the
//! discriminants that the size adds, instead of the descent starting over
//! with a larger pool.
//!
//! Given a journal ([`Journal`]), the descent writes what it settles to it;
//! [`Descent::resume`] takes a descent up from what a journal says, for a
//! proof that was interrupted ([`crate::Progress`]).  What it settles is told
//! to whoever follows it (a `DescentObserver`): the journal, or the journal
//! and the realisation of the levels, started while the descent goes on.

use std::sync::Arc;

use dashu_base::BitTest as _;
use dashu_int::UBig;

use crate::engine::Engine;
use crate::progress::{Choice, Journal, ProgressLevel};
use crate::scan::{Candidate, Pool, Primorial, Scan, ScanTiming};

/// What follows the descent: told, on the thread of the descent and as it
/// happens, of every candidate a level takes, of every level given up, of the
/// end of the chain and of the sizes of the pool.  A [`Journal`] is one.  The
/// order is part of it: a level is given up before the candidate that takes
/// its place is told of.
pub(crate) trait DescentObserver: Sync {
    /// The level `level`, of the number `n`, takes the candidate: `choice`
    /// says of it what a journal keeps, `candidate` all of it; `timing` is
    /// what its scan did since the level was last told of.  The descent goes
    /// on with the number q of the candidate.
    fn down(&self, level: usize, n: &UBig, choice: &Choice, candidate: &Candidate, timing: &ScanTiming);
    /// The levels from `from` on do not count any more: the number `n` of the
    /// level `from` is ruled out at the level above.  When the level is given
    /// up because its scan found nothing, `scan` is what that scan did and
    /// `primes` how many primes of the set are squares modulo `n`; when a
    /// realisation failed below it, `None`.
    fn dropped(&self, from: usize, n: &UBig, scan: Option<&ScanTiming>, primes: usize);
    /// The chain is complete: the number of the level `level` is a prime
    /// below 2^64.
    fn end(&self, level: usize);
    /// The pool is at its `attempt`-th size from now on, 0 to begin with,
    /// with the trial division exponent of the chain, the largest prime asked
    /// for at the first size (`None` for the tuning's) and the bound on the
    /// candidates tried for one number.
    fn attempt(&self, attempt: u32, tdivexp: u32, pmax: Option<u64>, max_tries: usize);
    /// The scan of the level `level` sees the next size of the pool, the
    /// `attempt`-th, which took `took` to make.
    fn enlarged(&self, level: usize, attempt: u32, took: std::time::Duration);
}

impl DescentObserver for Journal {
    fn down(&self, level: usize, n: &UBig, choice: &Choice, _: &Candidate, _: &ScanTiming) {
        self.down(level, n, choice);
    }

    fn dropped(&self, from: usize, n: &UBig, _: Option<&ScanTiming>, _: usize) {
        self.drop(from, n);
    }

    fn end(&self, level: usize) {
        Journal::end(self, level);
    }

    fn attempt(&self, attempt: u32, tdivexp: u32, pmax: Option<u64>, max_tries: usize) {
        self.attempt(attempt, tdivexp, pmax, max_tries);
    }

    fn enlarged(&self, _: usize, _: u32, _: std::time::Duration) {}
}

/// What the descent is told to, when anything: all the followers, in order.
pub(crate) struct Followers<'a>(pub(crate) &'a [&'a dyn DescentObserver]);

impl DescentObserver for Followers<'_> {
    fn down(&self, level: usize, n: &UBig, choice: &Choice, candidate: &Candidate, timing: &ScanTiming) {
        for follower in self.0 {
            follower.down(level, n, choice, candidate, timing);
        }
    }

    fn dropped(&self, from: usize, n: &UBig, scan: Option<&ScanTiming>, primes: usize) {
        for follower in self.0 {
            follower.dropped(from, n, scan, primes);
        }
    }

    fn end(&self, level: usize) {
        for follower in self.0 {
            follower.end(level);
        }
    }

    fn attempt(&self, attempt: u32, tdivexp: u32, pmax: Option<u64>, max_tries: usize) {
        for follower in self.0 {
            follower.attempt(attempt, tdivexp, pmax, max_tries);
        }
    }

    fn enlarged(&self, level: usize, attempt: u32, took: std::time::Duration) {
        for follower in self.0 {
            follower.enlarged(level, attempt, took);
        }
    }
}

/// The primorials of a proof, by exponent: computed once and shared.
#[derive(Default)]
pub struct Primorials {
    cache: Vec<Option<Arc<Primorial>>>,
    /// Whether the primorials are cut into pieces for a parallel reduction
    /// ([`crate::params::primorial_pieces`]): on more than one thread.
    pieces: bool,
}

impl Primorials {
    /// New and empty; on more than one thread the primorials are cut into
    /// pieces for a parallel reduction.
    pub fn new(threads: usize) -> Self {
        Self {
            cache: Vec::new(),
            pieces: threads > 1,
        }
    }

    /// The product of the primes below 2^e.
    pub fn get(&mut self, e: u32) -> Arc<Primorial> {
        let e = e as usize;
        if self.cache.len() <= e {
            self.cache.resize(e + 1, None);
        }
        self.cache[e]
            .get_or_insert_with(|| Arc::new(Primorial::new(e as u32, if self.pieces { crate::params::primorial_pieces(e as u32) } else { 1 })))
            .clone()
    }
}

/// One level of the descent.
pub struct Level<'a> {
    /// The number this level proves.
    pub n: UBig,
    /// The search for its candidates.
    pub scan: Scan<'a>,
    /// The candidate in use, if any.
    pub candidate: Option<Candidate>,
    tries: usize,
}

impl<'a> Level<'a> {
    fn new(n: UBig, pool: &'a Pool, tdivexp: u32, threads: usize, engine: &'a dyn Engine, frozen: bool) -> Self {
        let mut scan = Scan::new(&n, pool, tdivexp, threads, engine);
        scan.freeze_costs(frozen);
        Self { scan, n, candidate: None, tries: 0 }
    }
}

/// How many levels are given up on, one after the other, before the level
/// that has nothing left has its scan see a larger size of the pool, rather
/// than going back again.  Going back once is cheap as a rule: the level
/// above has other candidates, and the number one of them leads to may have
/// plenty.  Going back again and again is what had the proofs start over
/// with a larger pool; and having the scan see a larger pool at once is
/// dearer still: measured on ten 4096-bit primes on 24 threads, 27.0 s on
/// the average with one, 27.7 with two, 54.0 with none (a stuck level then
/// takes, in the end, the candidates the larger sizes keep for when nothing
/// else is left).  Nor on larger primes, where the levels given up cost more
/// (17 per cent of the descent at 12288 bits, 35 at 16384): without going
/// back, the pool having every size from the start
/// ([`crate::prove::Params::backtracks`] 0), one prime of 12288 bits takes
/// 857 s against 588 and one of 16384 bits 2132 against 1636, both with
/// another proof on the other GPU; the descent is a little faster, and the
/// steps of a large class number it takes are dear to realise.
pub(crate) const BACKTRACKS: usize = 1;

/// The pool is exhausted: no chain could be built.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GaveUp;

/// The descent through the discriminant pool.
pub struct Descent<'a, 'j> {
    /// The pool.
    pub pool: &'a Pool,
    tdivexp: u32,
    threads: usize,
    max_tries: usize,
    /// Where the powers of the scans go.
    engine: &'a dyn Engine,
    /// The primorials, shared by all the levels.
    pub primorials: Primorials,
    /// The levels, from n downwards; the last one is being settled.
    pub levels: Vec<Level<'a>>,
    /// The levels at which a scan had to see a larger size of the pool, in
    /// order ([`Scan::enlarge`]).
    pub enlarged_at: Vec<usize>,
    /// How deep the descent has been, in levels, and how many levels have
    /// been given up since it last went deeper than that: once that is
    /// [`backtracks`](Self::backtracks), a level with nothing left has its
    /// scan see a larger pool instead of being given up too.
    deepest: usize,
    given_up: usize,
    /// How many levels are given up on, one after the other, before a level
    /// with nothing left has its scan see a larger size of the pool
    /// ([`BACKTRACKS`] to begin with, [`Self::backtracks`]).
    backtracks: usize,
    /// Who is told of what the descent settles ([`Self::journal`],
    /// [`Self::observe`]); nobody by default.
    observer: Option<&'j dyn DescentObserver>,
    /// Whether the scans cost their candidates as if no class data had been
    /// computed ([`Self::freeze_costs`]).
    frozen: bool,
}

impl<'a> Descent<'a, 'static> {
    /// A descent for `n` (a probable prime above 2^64) through `pool`, the
    /// scans on `threads` threads with their powers on `engine`.
    pub fn new(n: &UBig, pool: &'a Pool, tdivexp: u32, threads: usize, max_tries: usize, engine: &'a dyn Engine) -> Self {
        Self {
            pool,
            tdivexp,
            threads,
            max_tries,
            engine,
            primorials: Primorials::new(threads),
            levels: vec![Level::new(n.clone(), pool, tdivexp, threads, engine, false)],
            enlarged_at: Vec::new(),
            deepest: 1,
            given_up: 0,
            backtracks: BACKTRACKS,
            observer: None,
            frozen: false,
        }
    }
}

impl<'a, 'j> Descent<'a, 'j> {
    /// Writes what the descent settles to the journal from now on: every
    /// candidate a level takes, every level given up, the end of the chain,
    /// and every enlarging of the pool.
    pub fn journal(&mut self, journal: Option<&'j Journal>) {
        self.observer = journal.map(|journal| journal as &'j dyn DescentObserver);
    }

    /// Tells what the descent settles to `observer` from now on, instead of
    /// a journal alone: whoever follows it.
    pub(crate) fn observe(&mut self, observer: Option<&'j dyn DescentObserver>) {
        self.observer = observer;
    }

    /// How many levels are given up on, one after the other, before a level
    /// with nothing left has its scan see a larger size of the pool, from
    /// now on: [`BACKTRACKS`] to begin with.  With none, a level goes on
    /// with what it parked (a dear step, or one of a discriminant only a
    /// larger size admits) instead of going back.
    pub fn backtracks(&mut self, backtracks: usize) {
        self.backtracks = backtracks;
    }

    /// Has every scan cost its candidates as if no class data had been
    /// computed yet ([`Scan::freeze_costs`]), the levels to come too.
    pub(crate) fn freeze_costs(&mut self, frozen: bool) {
        self.frozen = frozen;
        for level in &mut self.levels {
            level.scan.freeze_costs(frozen);
        }
    }

    /// Completes the chain from the last level on ([`Self::advance`] until
    /// it is complete).  [`Err`] means that no level of the stack could.
    pub fn continue_from_last(&mut self) -> Result<(), GaveUp> {
        while !self.advance()? {}
        Ok(())
    }

    /// Takes the chain one level on from the last: candidates are taken there
    /// until one is found.  A level whose scan has no candidate left is
    /// popped, and the level above tries its next candidate; but no more than
    /// its `backtracks` times in a row: then the scan has the level see the next
    /// size of the pool, if there is one, and is asked again.  The first level
    /// is never popped while there is one.  Whether the chain is complete:
    /// the candidate taken has a prime below 2^64 for q.  [`Err`] means that
    /// no level of the stack could.
    pub fn advance(&mut self) -> Result<bool, GaveUp> {
        loop {
            // (the engine reference is copied out first: the destructure
            // would tie it to the borrow)
            let engine: &'a dyn Engine = self.engine;
            let Self {
                levels,
                primorials,
                pool,
                tdivexp,
                threads,
                max_tries,
                enlarged_at,
                deepest,
                given_up,
                backtracks,
                frozen,
                observer,
                ..
            } = self;
            let index = levels.len() - 1;
            let level = levels.last_mut().expect("an empty descent");
            let candidate: Option<Candidate> = if level.tries >= *max_tries {
                // at most max_tries candidates are realised for one number
                *given_up += 1;
                if let Some(observer) = observer {
                    observer.dropped(index, &level.n, Some(&level.scan.timing), level.scan.active_primes());
                }
                None
            } else {
                let mut primorial = |e: u32| primorials.get(e);
                loop {
                    match level.scan.next_candidate(&mut primorial) {
                        Some(candidate) => break Some(candidate),
                        // Nothing left in the pool as this scan sees it: go back,
                        // as long as that was not done too often since the descent
                        // last went deeper.  The first level cannot go back.
                        None if index > 0 && *given_up < *backtracks => {
                            *given_up += 1;
                            if let Some(observer) = observer {
                                observer.dropped(index, &level.n, Some(&level.scan.timing), level.scan.active_primes());
                            }
                            break None;
                        }
                        // The scan sees the next size of the pool, made now if
                        // no scan needed it yet: it keeps its square roots and
                        // the cofactors it tested, and goes on with the primes
                        // and the discriminants that were added.  Nothing is
                        // given up on for the moment.
                        None => {
                            *given_up = 0;
                            let start = std::time::Instant::now();
                            let made = pool.attempt();
                            if !level.scan.enlarge() {
                                if let Some(observer) = observer {
                                    observer.dropped(index, &level.n, Some(&level.scan.timing), level.scan.active_primes());
                                }
                                break None;
                            }
                            enlarged_at.push(index);
                            // the pool has a size more: the journal says so, as a
                            // proof gone on with has to have that size too
                            if pool.attempt() != made {
                                if let Some(observer) = observer {
                                    observer.attempt(pool.attempt(), *tdivexp, pool.pmax_asked(), *max_tries);
                                    observer.enlarged(index, pool.attempt(), start.elapsed());
                                }
                            }
                        }
                    }
                }
            };
            let Some(candidate) = candidate else {
                levels.pop();
                if levels.is_empty() {
                    return Err(GaveUp);
                }
                continue;
            };
            level.tries += 1;
            let q = candidate.q.clone();
            let d = pool.data().discs[candidate.disc].d;
            if let Some(observer) = observer {
                let choice = Choice { d, m: candidate.m.clone(), q: q.clone(), veven: candidate.veven };
                observer.down(index, &level.n, &choice, &candidate, &level.scan.timing);
            }
            level.scan.timing = ScanTiming::default();
            level.candidate = Some(candidate);
            // the end of the chain: q is below 2^64 and must be prime
            // (the scan tests for probable primality, which decides below 2^64)
            if q.bit_len() <= 64 {
                return if dashu_ntheory::is_probable_prime(&q) {
                    if let Some(observer) = observer {
                        observer.end(index);
                    }
                    Ok(true)
                } else {
                    continue;
                };
            }
            levels.push(Level::new(q, pool, *tdivexp, *threads, engine, *frozen));
            // deeper than the descent ever was: what was given up on is forgotten
            if levels.len() > *deepest {
                *deepest = levels.len();
                *given_up = 0;
            }
            return Ok(false);
        }
    }

    /// The number of the first level.
    pub fn n0(&self) -> &UBig {
        &self.levels[0].n
    }

    /// The candidates of the chain, from n downwards: the number of each
    /// level and its candidate, whose q is the number of the next level
    /// (after [`Self::continue_from_last`] succeeded; the q of the last one
    /// is below 2^64).
    pub fn chain(&self) -> impl Iterator<Item = (&UBig, &Candidate)> {
        self.levels.iter().map(|level| (&level.n, level.candidate.as_ref().expect("a settled level")))
    }

    /// Drops the levels below `level`, and marks the q of `level` as tried
    /// there: its realisation did not work out.  The chain has to be
    /// completed again from that level.
    pub fn retry_at(&mut self, level: usize) {
        assert!(level < self.levels.len());
        let q = self.levels[level].candidate.as_ref().expect("a candidate").q.clone();
        if let Some(observer) = self.observer {
            observer.dropped(level + 1, &q, None, 0);
        }
        self.levels.truncate(level + 1);
        self.levels[level].scan.exclude(&q);
    }

    /// Drops the levels from `level` on and marks the q of the level above
    /// as tried there: the number of `level` turned out composite, so the
    /// step above, whose q it is, is wrong.
    pub fn retry_above(&mut self, level: usize) {
        assert!(level > 0);
        self.retry_at(level - 1);
    }

    /// The levels as a journal left them ([`crate::Progress::levels`]): the
    /// first level proves [`Self::n0`], each next one the q of the candidate
    /// above it, as the descent would have reached them.  The scans start
    /// over, from the numbers the levels rule out; a journal without any
    /// level leaves the first one, new.  `Err` when the levels are not such
    /// a chain of this pool.
    pub fn resume(&mut self, levels: &[ProgressLevel]) -> Result<(), String> {
        // the journal has no level yet: the descent starts from the first
        if levels.is_empty() {
            return Ok(());
        }
        let mut restored = Vec::with_capacity(levels.len());
        let mut above: Option<UBig> = None;
        for saved in levels {
            let expected = above.unwrap_or_else(|| self.n0().clone());
            if saved.n != expected {
                return Err(format!("level {} is of another number than the level above leads to", restored.len()));
            }
            let mut level = Level::new(saved.n.clone(), self.pool, self.tdivexp, self.threads, self.engine, self.frozen);
            for q in &saved.excluded {
                level.scan.exclude(q);
            }
            if let Some(choice) = &saved.choice {
                level.candidate = Some(crate::scan::candidate_again(self.pool, &saved.n, choice).ok_or_else(|| format!("D = {} is not in the pool", choice.d))?);
            }
            level.tries = saved.tries;
            above = level.candidate.as_ref().map(|candidate| candidate.q.clone());
            restored.push(level);
        }
        self.levels = restored;
        self.deepest = self.levels.len().max(1);
        self.given_up = 0;
        Ok(())
    }

    /// For a descent resumed with its last level open ([`crate::Progress::open`]):
    /// the descent was going on below that level, and does again.
    /// Whether the chain is complete instead: the candidate of the level has
    /// a prime below 2^64 for q.
    pub fn open_below(&mut self) -> bool {
        let last = self.levels.last().expect("a level");
        let q = last.candidate.as_ref().expect("the level is open: it has a candidate").q.clone();
        if q.bit_len() > 64 {
            self.levels.push(Level::new(q, self.pool, self.tdivexp, self.threads, self.engine, self.frozen));
            if self.levels.len() > self.deepest {
                self.deepest = self.levels.len();
                self.given_up = 0;
            }
            return false;
        }
        // below 2^64 the scan cannot say prime: the descent checks, and a
        // composite has the level take its next candidate ([`Self::continue_from_last`])
        if !dashu_ntheory::is_probable_prime(&q) {
            return false;
        }
        if let Some(observer) = self.observer {
            observer.end(self.levels.len() - 1);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::CpuEngine;
    use crate::params::MAX_TRIES;
    use crate::prove::pool_for;

    #[test]
    fn descent_of_known_primes() {
        let mersenne = UBig::from(2u8).pow(521) - UBig::ONE;
        let centennial = UBig::from(10u8).pow(100) + UBig::from(267u32);
        for n in [centennial, mersenne] {
            let mut found = None;
            for attempt in 0..=4 {
                let (pool, tdivexp) = pool_for(n.bit_len(), attempt, &crate::prove::Params::default(), None);
                let mut descent = Descent::new(&n, &pool, tdivexp, 4, MAX_TRIES, &CpuEngine);
                if descent.continue_from_last().is_ok() {
                    let levels = descent.levels.len();
                    found = Some((
                        levels,
                        std::iter::once(descent.n0().clone())
                            .chain(descent.chain().map(|(_, candidate)| candidate.q.clone()))
                            .collect::<Vec<_>>(),
                    ));
                    break;
                }
            }
            let (levels, chain) = found.unwrap_or_else(|| panic!("no descent for a {}-bit prime", n.bit_len()));
            // consecutive, strictly decreasing, down to a prime below 2^64
            assert_eq!(chain[0], n);
            for pair in chain.windows(2) {
                assert!(pair[1] < pair[0]);
                assert!(pair[1].bit_len() <= 64 || pair[1].bit_len() + 8 <= pair[0].bit_len(), "{:?}", pair.iter().map(|x| x.bit_len()).collect::<Vec<_>>());
            }
            assert!(chain.last().unwrap().bit_len() <= 64);
            assert!(dashu_ntheory::is_probable_prime(chain.last().unwrap()));
            eprintln!("{} bits: {levels} levels", n.bit_len());
        }
    }

    #[test]
    fn the_pool_is_enlarged_where_a_level_is_stuck() {
        // A pool of one odd prime does not get a descent down.  Where a level
        // is stuck the pool is enlarged, and the level goes on with it: the
        // levels above keep their candidates, and the chain is a chain.
        let mut rng = crate::Rng::from_seed(17);
        let n = crate::scan::tests::random_prime(&mut rng, 300);
        let params = crate::prove::Params { pmax: Some(3), ..Default::default() };
        let (pool, tdivexp) = pool_for(n.bit_len(), 0, &params, None);
        assert_eq!(pool.data().primes, [3]);
        let dir = std::env::temp_dir().join(format!("dashu-ecpp-descent-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("progress");
        let journal = Journal::create(&n, &path).unwrap();
        journal.attempt(0, tdivexp, params.pmax, MAX_TRIES);
        let mut descent = Descent::new(&n, &pool, tdivexp, 2, MAX_TRIES, &CpuEngine);
        descent.journal(Some(&journal));
        descent.continue_from_last().expect("a chain");
        // at levels that exist, at least once per size of the pool that was
        // made, which no scan sees from the start
        let attempt = pool.attempt();
        assert!(attempt >= 2, "{attempt} sizes");
        assert!(descent.enlarged_at.len() >= attempt as usize, "{:?}", descent.enlarged_at);
        assert!(descent.enlarged_at.iter().all(|&level| level < descent.levels.len()), "{:?}", descent.enlarged_at);
        assert!(descent.levels.iter().all(|level| level.scan.size() == 0 || pool.attempt() >= level.scan.size()));
        for (n, candidate) in descent.chain() {
            crate::scan::tests::check_candidate(n, &pool, candidate, tdivexp);
        }
        // the journal says so, and reads back as the descent left it
        let progress = crate::progress::Progress::load(&path, &n).unwrap().unwrap();
        assert!(progress.complete && progress.attempt == attempt && progress.levels.len() == descent.levels.len());
        let text = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.iter().filter(|line| line.starts_with("attempt ")).count(), attempt as usize + 1);
        // A level that has nothing left goes back first, and what it gives
        // up is ruled out at the level above, as the journal says; but not
        // more than BACKTRACKS times in a row before a scan sees a larger
        // size (the pool here does not get to its largest size, where the
        // levels are given up on for good).
        let drops = lines.iter().filter(|line| line.starts_with("drop ")).count();
        assert!(crate::scan::shape(n.bit_len(), pool.attempt() + 1, params.pmax).is_some());
        assert!(drops <= BACKTRACKS * (descent.enlarged_at.len() + 1), "{drops} drops for {:?} enlargings", descent.enlarged_at);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_descent_that_does_not_go_back() {
        // With no backtracking the pool has every size from the start, and a
        // level with nothing cheap left sees the next one and goes on with
        // what it parked: no level is given up on, and no size is made on
        // the way.  With the default, a pool of one odd prime has descents
        // that go back.
        let mut rng = crate::Rng::from_seed(23);
        let params = crate::prove::Params { pmax: Some(3), ..Default::default() };
        let mut went_back = 0;
        let dir = std::env::temp_dir().join(format!("dashu-ecpp-whole-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("progress");
        for seed in 0..3 {
            let n = crate::scan::tests::random_prime(&mut rng, 300);
            let _ = std::fs::remove_file(&path);
            let whole = crate::prove::Params { backtracks: 0, ..params.clone() };
            let (pool, tdivexp) = pool_for(n.bit_len(), 0, &whole, None);
            let sizes = crate::scan::largest_attempt(n.bit_len(), params.pmax);
            assert_eq!((pool.attempt(), pool.data().sizes.len()), (sizes, sizes as usize + 1));
            let journal = Journal::create(&n, &path).unwrap();
            let mut descent = Descent::new(&n, &pool, tdivexp, 2, MAX_TRIES, &CpuEngine);
            descent.backtracks(0);
            descent.journal(Some(&journal));
            descent.continue_from_last().expect("a chain");
            let text = std::fs::read_to_string(&path).unwrap();
            assert!(!text.lines().any(|line| line.starts_with("drop ")), "seed {seed}: {text}");
            assert!(pool.attempt() == sizes && descent.levels.iter().all(|level| level.scan.size() <= sizes));
            for (n, candidate) in descent.chain() {
                crate::scan::tests::check_candidate(n, &pool, candidate, tdivexp);
            }
            // the same number, the default: the levels are given up on and
            // the pool is enlarged, made again
            let (pool, _) = pool_for(n.bit_len(), 0, &params, None);
            let mut descent = Descent::new(&n, &pool, tdivexp, 2, MAX_TRIES, &CpuEngine);
            descent.continue_from_last().expect("a chain");
            went_back += descent.enlarged_at.len();
        }
        assert!(went_back > 0);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn retrying_a_level() {
        let n = UBig::from(2u8).pow(521) - UBig::ONE;
        let (pool, tdivexp) = pool_for(n.bit_len(), 0, &crate::prove::Params::default(), None);
        let mut descent = Descent::new(&n, &pool, tdivexp, 2, MAX_TRIES, &CpuEngine);
        descent.continue_from_last().unwrap();
        let depth = descent.levels.len();
        assert!(depth >= 2);
        // the q of the last level is not returned again at the level above
        let q = descent.levels[depth - 1].n.clone();
        descent.retry_at(depth - 2);
        assert_eq!(descent.levels.len(), depth - 1);
        assert_eq!(descent.chain().count(), depth - 1);
        descent.continue_from_last().unwrap();
        assert_ne!(descent.levels[depth - 1].n, q);
        // from the first level: the whole chain is built again, without the first q
        let first_q = descent.levels[1].n.clone();
        descent.retry_at(0);
        assert_eq!(descent.levels.len(), 1);
        descent.continue_from_last().unwrap();
        assert_ne!(descent.levels[1].n, first_q);
    }
}
