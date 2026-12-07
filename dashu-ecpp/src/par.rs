//! The little parallelism the prover needs: `std::thread::scope` around a
//! queue of indices.  No rayon.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

/// Number of threads to use when the caller leaves the choice open.
pub fn default_threads() -> usize {
    thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

/// `f(i)` for every `i` in `0..len`, on `threads` threads (the calling thread
/// included), the results in the order of the indices.
///
/// Each index is handled once, by whichever thread takes it first.
pub fn map<T: Send>(len: usize, threads: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let threads = threads.min(len).max(1);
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

    #[test]
    fn every_index_once_in_order() {
        for &threads in &[1usize, 2, 8, 300] {
            for &len in &[0usize, 1, 2, 7, 1000] {
                let doubled = map(len, threads, |i| 2 * i);
                assert_eq!(doubled, (0..len).map(|i| 2 * i).collect::<Vec<_>>());
            }
        }
    }
}
