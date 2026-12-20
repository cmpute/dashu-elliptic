//! The little parallelism the prover needs: `std::thread::scope` around a
//! queue of indices.  No rayon.
//!
//! A thread can let its bursts leave threads to the background jobs of a
//! proof ([`share`]): [`map`] then runs on fewer threads, as many as the jobs
//! keep, and says while it runs that the thread is busy, so that no job
//! starts then ([`crate::schedule`]).

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;

thread_local! {
    /// The background jobs of a proof as the bursts of this thread are to
    /// treat them ([`share`]), and how many bursts of the thread are on;
    /// nothing on the other threads.
    static JOBS: RefCell<Option<(Jobs, usize)>> = const { RefCell::new(None) };
}

/// Number of threads to use when the caller leaves the choice open.
pub fn default_threads() -> usize {
    thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

/// The background jobs of a proof, as a thread that runs bursts sees them.
#[derive(Clone)]
struct Jobs {
    /// How many of the jobs are on a thread.
    running: Arc<AtomicUsize>,
    /// The most that are waited for.
    limit: usize,
    /// Set while the thread is in a burst: no job starts then.
    busy: Arc<AtomicBool>,
    /// Called when a burst is over: clears `busy` for the jobs, under the
    /// lock they wait on, and wakes them.
    calm: Arc<dyn Fn() + Send + Sync>,
}

/// While this lives, the bursts of the thread ([`map`]) leave their threads
/// to the background jobs of a proof: a burst runs on
/// `threads - min(running, limit)` threads, and sets `busy` while it runs;
/// `calm` is called when it is over.  The thread's own bursts only: a burst
/// of another thread sees nothing of the jobs.
pub(crate) struct Sharing(Option<(Jobs, usize)>);

impl Drop for Sharing {
    fn drop(&mut self) {
        JOBS.with(|jobs| *jobs.borrow_mut() = self.0.take());
    }
}

/// [`Sharing`] for the jobs of a proof: `running` of them are on a thread, at
/// most `limit` are waited for, and they wait on `busy` to clear.
pub(crate) fn share(running: Arc<AtomicUsize>, limit: usize, busy: Arc<AtomicBool>, calm: Arc<dyn Fn() + Send + Sync>) -> Sharing {
    let jobs = Jobs { running, limit, busy, calm };
    Sharing(JOBS.with(|slot| slot.borrow_mut().replace((jobs, 0))))
}

/// The outermost burst being over is `calm`'s to tell.
struct Burst;

impl Drop for Burst {
    fn drop(&mut self) {
        let calm = JOBS.with(|slot| {
            slot.borrow_mut().as_mut().and_then(|(jobs, depth)| {
                *depth -= 1;
                // the outermost burst being over is `calm`'s to tell
                (*depth == 0).then(|| jobs.calm.clone())
            })
        });
        if let Some(calm) = calm {
            calm();
        }
    }
}

/// The threads a burst of this thread ([`map`]) runs on: `threads`, less what
/// the background jobs of a proof keep ([`share`]), at most their limit; one
/// at least.
fn width(threads: usize) -> usize {
    match JOBS.with(|slot| slot.borrow().clone()) {
        Some((jobs, _)) => threads.saturating_sub(jobs.running.load(Ordering::Relaxed).min(jobs.limit)).max(1),
        None => threads,
    }
}

/// `f(i)` for every `i` in `0..len`, on `threads` threads (the calling thread
/// included), the results in the order of the indices.
///
/// Each index is handled once, by whichever thread takes it first.  The
/// burst leaves threads to the background jobs of a proof when the calling
/// thread shares with them ([`share`]).
pub fn map<T: Send>(len: usize, threads: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let _burst = JOBS.with(|slot| {
        slot.borrow_mut().as_mut().map(|(jobs, depth)| {
            jobs.busy.store(true, Ordering::Release);
            *depth += 1;
        })
    }).map(|()| Burst);
    let threads = width(threads).min(len).max(1);
    let next = AtomicUsize::new(0);
    let work = || {
        let mut out = Vec::new();
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= len {
                break;
            }
            out.push((i, f(i)));
        }
        out
    };
    let mut all: Vec<(usize, T)> = thread::scope(|scope| {
        let handles: Vec<_> = (1..threads).map(|_| scope.spawn(work)).collect();
        let mut mine = work();
        for handle in handles {
            mine.extend(handle.join().expect("a worker thread panicked"));
        }
        mine
    });
    all.sort_unstable_by_key(|&(i, _)| i);
    all.into_iter().map(|(_, value)| value).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Condvar, Mutex};
    use std::time::Duration;

    #[test]
    fn every_index_once_in_order() {
        for &threads in &[1usize, 2, 8, 300] {
            for &len in &[0usize, 1, 2, 7, 1000] {
                let doubled = map(len, threads, |i| 2 * i);
                assert_eq!(doubled, (0..len).map(|i| 2 * i).collect::<Vec<_>>());
            }
        }
    }

    #[test]
    fn a_burst_leaves_threads_to_the_jobs() {
        // The bursts of the sharing thread run on the threads the jobs
        // leave, no more than the limit waiting for; the flag is up while
        // one runs, and the jobs are woken when it is over.  Another
        // thread's bursts see nothing of the jobs.
        let (running, busy, gate) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicBool::new(false)), Arc::new(Mutex::new(())));
        let (changed, woken) = (Arc::new(Condvar::new()), Arc::new(AtomicBool::new(false)));
        let calm = {
            let (busy, gate, changed, woken) = (busy.clone(), gate.clone(), changed.clone(), woken.clone());
            Arc::new(move || {
                let _guard = gate.lock().unwrap();
                busy.store(false, Ordering::Release);
                woken.store(true, Ordering::Release);
                changed.notify_all();
            }) as Arc<dyn Fn() + Send + Sync>
        };
        assert_eq!(width(8), 8);
        let sharing = share(running.clone(), 4, busy.clone(), calm);
        assert_eq!((width(8), width(1)), (8, 1));
        running.store(2, Ordering::Relaxed);
        assert_eq!((width(8), width(2)), (6, 1));
        // no more than the limit is waited for
        running.store(9, Ordering::Relaxed);
        assert_eq!(width(8), 4);
        // a waiter on the jobs' lock, as a job that waits for the burst to end
        let waiter = {
            let (gate, changed, woken) = (gate.clone(), changed.clone(), woken.clone());
            std::thread::spawn(move || {
                let guard = gate.lock().unwrap();
                let (guard, _) = changed.wait_timeout_while(guard, Duration::from_secs(30), |_| !woken.load(Ordering::Acquire)).unwrap();
                drop(guard);
            })
        };
        while Arc::strong_count(&gate) < 3 {}
        let seen = AtomicBool::new(false);
        for _ in 0..20 {
            map(16, 8, |i| {
                if i == 0 && busy.load(Ordering::Acquire) {
                    seen.store(true, Ordering::Release);
                }
            });
            assert!(!busy.load(Ordering::Acquire));
        }
        assert!(seen.load(Ordering::Acquire));
        waiter.join().unwrap();
        assert!(woken.load(Ordering::Acquire));
        drop(sharing);
        assert_eq!((width(8), running.load(Ordering::Relaxed)), (8, 9));
    }
}
