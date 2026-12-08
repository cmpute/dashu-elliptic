//! Phase 1 of the proof: the descent.
//!
//! Starting from n_0 = n, the scan of every n_i picks a candidate (D_i, m_i, q_i)
//! and the next number is n_{i+1} = q_i, until the number is below 2^64.  Only
//! the search runs here, no scalar multiplication; the levels are independent
//! of the realisation, which is phase 2.  This is CM's two-phase scheme; FLINT
//! instead starts the realisation of a candidate while searching below it.
//!
//! Every level keeps its scan, so that when the realisation of a step fails
//! the descent can be resumed from that level with the next candidate.
//!
//! Given a journal ([`Journal`]), the descent writes what it settles to it;
//! [`Descent::resume`] takes a descent up from what a journal says, for a
//! proof that was interrupted ([`crate::Progress`]).

use std::sync::Arc;

use dashu_base::BitTest as _;
use dashu_int::UBig;

use crate::disc;
use crate::progress::{Choice, Journal, ProgressLevel};
use crate::scan::{scan_cost, Candidate, Pool, Primorial, Scan};

/// The primorials of a proof, by exponent: computed once and shared.
#[derive(Default)]
pub struct Primorials {
    cache: Vec<Option<Arc<Primorial>>>,
    pieces: usize,
}

impl Primorials {
    /// New and empty; the primorials are cut into `pieces` pieces for a parallel reduction.
    pub fn new(pieces: usize) -> Self {
        Self {
            cache: Vec::new(),
            pieces,
        }
    }

    /// The product of the primes below 2^e.
    pub fn get(&mut self, e: u32) -> Arc<Primorial> {
        let e = e as usize;
        if self.cache.len() <= e {
            self.cache.resize(e + 1, None);
        }
        self.cache[e]
            .get_or_insert_with(|| Arc::new(Primorial::new(e as u32, self.pieces)))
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
    fn new(n: UBig, pool: &'a Pool, tdivexp: u32, threads: usize) -> Self {
        Self {
            scan: Scan::new(&n, pool, tdivexp, threads),
            n,
            candidate: None,
            tries: 0,
        }
    }
}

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
    /// The primorials, shared by all the levels.
    pub primorials: Primorials,
    /// The levels, from n downwards; the last one is being settled.
    pub levels: Vec<Level<'a>>,
    /// What the proof has cost so far, in scalar multiplications at the size
    /// of its input: the scans compare a dear candidate with starting over.
    /// `None` when the pool has them take one whatever it costs.
    spent: Option<f64>,
    /// Where what the descent settles is written ([`Self::journal`]).
    journal: Option<&'j Journal>,
}

impl<'a> Descent<'a, 'static> {
    /// A descent for `n` (a probable prime above 2^64) through `pool`.
    pub fn new(n: &UBig, pool: &'a Pool, tdivexp: u32, threads: usize, max_tries: usize) -> Self {
        // building the pool takes 0.95 s at Dmax = 2^22, as Dmax^1.5
        let built = 0.95 * (pool.dmax() as f64 / (1u64 << 22) as f64).powf(1.5) / disc::scalar_multiplication(n.bit_len());
        Self {
            spent: (!pool.takes_dear()).then_some(built),
            pool,
            tdivexp,
            threads,
            max_tries,
            primorials: Primorials::new(if threads > 1 { crate::params::PRIMORIAL_CHUNKS } else { 1 }),
            levels: vec![Level::new(n.clone(), pool, tdivexp, threads)],
            journal: None,
        }
    }
}

impl<'a, 'j> Descent<'a, 'j> {
    /// Writes what the descent settles to the journal from now on: every
    /// candidate a level takes, every level given up, the end of the chain.
    pub fn journal(&mut self, journal: Option<&'j Journal>) {
        self.journal = journal;
    }

    /// Completes the chain from the last level on: candidates are taken
    /// there until one leads down to a number below 2^64.  A level that has
    /// no candidate left is popped, and the error is returned to the level
    /// above, which then tries its next candidate; [`Err`] means that no
    /// level of the stack could.
    pub fn continue_from_last(&mut self) -> Result<(), GaveUp> {
        loop {
            let Self {
                levels,
                primorials,
                pool,
                tdivexp,
                threads,
                max_tries,
                spent,
                journal,
            } = self;
            let index = levels.len() - 1;
            let level = levels.last_mut().expect("an empty descent");
            // at most max_tries candidates are realised for one number
            if level.tries >= *max_tries {
                if let Some(journal) = journal {
                    journal.drop(index, &level.n);
                }
                levels.pop();
                return Err(GaveUp);
            }
            level.tries += 1;
            // the scan is being paid for: a dear candidate is worth what the
            // proof has cost so far, this scan included
            if let Some(spent) = spent {
                *spent += scan_cost(level.n.bit_len(), *threads);
                level.scan.set_spent(*spent);
            }
            let mut primorial = |e: u32| primorials.get(e);
            let Some(candidate) = level.scan.next_candidate(&mut primorial) else {
                if let Some(journal) = journal {
                    journal.drop(index, &level.n);
                }
                levels.pop();
                return Err(GaveUp);
            };
            let q = candidate.q.clone();
            if let Some(journal) = journal {
                journal.down(
                    index,
                    &level.n,
                    &Choice { d: pool.discs[candidate.disc].d, m: candidate.m.clone(), q: q.clone(), veven: candidate.veven },
                );
            }
            level.candidate = Some(candidate);
            // the end of the chain: q is below 2^64 and must be prime
            // (the scan tests for probable primality, which decides below 2^64)
            if q.bit_len() <= 64 {
                return if dashu_ntheory::is_probable_prime(&q) {
                    if let Some(journal) = journal {
                        journal.end(index);
                    }
                    Ok(())
                } else {
                    continue;
                };
            }
            levels.push(Level::new(q, pool, *tdivexp, *threads));
            // (the recursion is at most as deep as the chain)
            match self.continue_from_last() {
                Ok(()) => return Ok(()),
                Err(GaveUp) => continue,
            }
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
        if let Some(journal) = self.journal {
            journal.drop(level + 1, &q);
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
    /// over, from the numbers the levels rule out.  `Err` when the levels
    /// are not such a chain of this pool.
    pub fn resume(&mut self, levels: &[ProgressLevel]) -> Result<(), String> {
        let mut restored = Vec::with_capacity(levels.len());
        let mut above: Option<UBig> = None;
        for saved in levels {
            let expected = above.unwrap_or_else(|| self.n0().clone());
            if saved.n != expected {
                return Err(format!("level {} is of another number than the level above leads to", restored.len()));
            }
            let mut level = Level::new(saved.n.clone(), self.pool, self.tdivexp, self.threads);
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
            self.levels.push(Level::new(q, self.pool, self.tdivexp, self.threads));
            return false;
        }
        // below 2^64 the scan cannot say prime: the descent checks, and a
        // composite has the level take its next candidate ([`Self::continue_from_last`])
        if !dashu_ntheory::is_probable_prime(&q) {
            return false;
        }
        if let Some(journal) = self.journal {
            journal.end(self.levels.len() - 1);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
                let mut descent = Descent::new(&n, &pool, tdivexp, 4, MAX_TRIES);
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
    fn retrying_a_level() {
        let n = UBig::from(2u8).pow(521) - UBig::ONE;
        let (pool, tdivexp) = pool_for(n.bit_len(), 0, &crate::prove::Params::default(), None);
        let mut descent = Descent::new(&n, &pool, tdivexp, 2, MAX_TRIES);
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
