//! The time a proof has left, estimated while it runs: the `eta` of the
//! terminal line ([`crate::ProveOptions::progress_bar`]) and the `eta_ms` of
//! the levels in the log ([`crate::report`]).
//!
//! The descent is estimated at the proof's own rate.  Every level settled
//! adds the weight a model gives its size to one sum, and the time its scan
//! took to another; the levels to come are those between the number the
//! descent is at and 64 bits, walked down by the bits a level takes off on
//! the average, and they take the rate of the levels done.  Three things
//! are the proof's own, each from what it did so far beside a prior: the
//! rate, the bits a level takes off, and the share of the descent that goes
//! into the scans that find nothing (a level is dropped, and the one above
//! takes another candidate).
//!
//! The tables are measured on one machine (an L20 and the cores about it,
//! 24 threads): what a level costs there, and what the pool, the checks and
//! the verification cost.  The priors are that machine's, and light: the
//! rate of the levels settled counts for as much as three levels of the top
//! ([`PRIOR_LEVELS`]), so that on another machine the estimate is the
//! machine's own after a few levels, and the number shown while the first
//! level runs is the only one that is not.
//!
//! What follows the descent is the realisation of the levels, then the
//! verification.  A level's job (its Lucas test, its class data and its
//! root, its order checks on the CPU engine) is predicted by what the scan
//! priced the candidate at ([`crate::scan::Candidate::cost`], scalar
//! multiplications at the size of the number), corrected by the jobs that
//! are over; the checks of the GPU engine are one call at the end, and the
//! verification is on the threads: both by the size, from tables.

use std::time::{Duration, Instant};

use crate::disc::scalar_multiplication;
use crate::report::Phase;

/// Where the powers of the descent and the order checks run: what says how
/// the time of a level grows with its size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Profile {
    Cpu,
    Gpu,
}

impl Profile {
    /// The time of a level of the top tenth of a proof of `bits` bits, in
    /// milliseconds.
    fn top_ms(self, bits: usize) -> f64 {
        let table: &[(usize, f64)] = match self {
            Profile::Cpu => &TOP_CPU,
            Profile::Gpu => &TOP_GPU,
        };
        between(table, bits as f64)
    }

    /// The time of a level of the descent whose number has `bits` bits, in
    /// a proof of `of` bits, in milliseconds.
    fn level_ms(self, of: usize, bits: usize) -> f64 {
        let shape = match self {
            Profile::Cpu => SHAPE_CPU,
            Profile::Gpu => SHAPE_GPU,
        };
        self.top_ms(of) * between(&shape[..], bits as f64 / of.max(1) as f64)
    }

    /// The order checks of the whole chain in one call, in milliseconds,
    /// when the engine takes them together.
    fn checks_ms(self, bits: usize) -> f64 {
        match self {
            Profile::Cpu => 0.0,
            Profile::Gpu => between(&CHECKS[..], bits as f64),
        }
    }
}

/// The time of a level at the fraction of the bits of the proof its number
/// has, relative to a level of its top tenth.  Within a proof the fraction
/// is what matters: the tuning follows the input, so a proof of 8000 bits
/// divides by a larger primorial at every level than one of 3000, and its
/// levels of 1000 bits cost three times theirs.  Measured, the medians by
/// range of the fraction, on the proofs of two random primes of 1000 to
/// 8192 bits and one of 10000 bits (GPU), and of 1000 to 5000 bits and one
/// of 6646 and one of 8192 bits (CPU).  The shape is the proof's, whatever
/// the machine; the scale, [`TOP_GPU`] and [`TOP_CPU`], is this machine's,
/// and the rate of the levels settled corrects it ([`PRIOR_LEVELS`]).
const SHAPE_GPU: [(f64, f64); 21] = [
    (0.021, 0.0109),
    (0.038, 0.0200),
    (0.061, 0.0209),
    (0.086, 0.0275),
    (0.124, 0.0680),
    (0.173, 0.0880),
    (0.222, 0.1232),
    (0.275, 0.1412),
    (0.328, 0.1966),
    (0.377, 0.2384),
    (0.427, 0.2682),
    (0.477, 0.3226),
    (0.526, 0.3997),
    (0.575, 0.4563),
    (0.624, 0.5502),
    (0.675, 0.6060),
    (0.725, 0.6855),
    (0.781, 0.7513),
    (0.824, 0.8095),
    (0.872, 0.9152),
    (0.922, 0.9756),
];
const SHAPE_CPU: [(f64, f64); 21] = [
    (0.021, 0.0067),
    (0.038, 0.0117),
    (0.061, 0.0165),
    (0.087, 0.0186),
    (0.127, 0.0314),
    (0.173, 0.0408),
    (0.222, 0.0479),
    (0.275, 0.0621),
    (0.328, 0.0866),
    (0.377, 0.1064),
    (0.428, 0.1300),
    (0.476, 0.1765),
    (0.525, 0.2070),
    (0.575, 0.2725),
    (0.624, 0.3309),
    (0.673, 0.4098),
    (0.725, 0.4458),
    (0.775, 0.5471),
    (0.827, 0.6766),
    (0.870, 0.7278),
    (0.924, 0.8407),
];

/// The time of a level of the top tenth of a proof, in milliseconds, by the
/// bits of the proof (the same proofs; the first level is left out: its
/// remainder tree takes the primorial whole, [`FIRST`]; the 41007-bit point
/// is the overnight run of 2026-12-23, 44.5 s a level of 30164 bits on the
/// average).
const TOP_GPU: [(usize, f64); 9] = [(1000, 9.0), (2000, 30.0), (3000, 67.0), (4096, 103.0), (5000, 164.0), (6646, 315.0), (8192, 748.0), (10000, 1176.0), (41007, 44504.1)];
const TOP_CPU: [(usize, f64); 7] = [(1000, 9.0), (2000, 30.0), (3000, 80.0), (4096, 178.0), (5000, 388.0), (6646, 964.0), (8192, 2219.0)];

/// What the first level takes beside a level of its size, in milliseconds, by
/// the bits of the proof: its remainder tree takes the primorial whole, at
/// the size of the number, once (the next levels reduce what is reduced
/// already).  Small to 4096 bits, then steep: the primorial is the larger,
/// the more bits a proof has (41007 bits: 72.9 s, the overnight run of
/// 2026-12-23).
const FIRST: [(usize, f64); 9] = [(1000, 70.0), (2000, 92.0), (3000, 84.0), (4096, 60.0), (5000, 140.0), (6646, 390.0), (8192, 1750.0), (10000, 4060.0), (41007, 72946.0)];

/// The pool of the proof (the class data of its discriminants), built before
/// the descent on every thread there are ([`crate::disc::class_data`]), in
/// milliseconds, by the bits of the proof: the sieve of the class numbers up
/// to the bound of the discriminants, which grows with it as its 3/2 power
/// ([`crate::params::dmax_bits`]), then the table (41007 bits: 425.3 s, the
/// overnight run of 2026-12-23).
const POOL: [(usize, f64); 8] = [(1000, 9.5), (2000, 15.3), (3000, 306.0), (4096, 311.0), (8192, 1765.0), (12288, 11900.0), (22551, 32800.0), (41007, 425340.8)];

/// The bits a level takes off the number, on the average, by the bits of
/// the number: the same proofs (41007 bits: 42.8, the overnight run of
/// 2026-12-23).
const GAIN: [(usize, f64); 9] = [(64, 17.0), (128, 19.5), (256, 20.5), (512, 27.0), (1024, 30.5), (2048, 31.0), (4096, 34.0), (8192, 38.0), (41007, 42.8)];

/// The order checks of the whole chain in one call of the GPU engine, in
/// milliseconds, by the bits of the proof (41007 bits: 712.7 s, the
/// overnight run of 2026-12-23, one twist a level).
const CHECKS: [(usize, f64); 9] = [(1000, 33.0), (2000, 100.0), (3000, 206.0), (4096, 485.0), (5000, 605.0), (6646, 1293.0), (8192, 2584.0), (10000, 4461.0), (41007, 712658.0)];

/// The verification of the certificate on 24 threads, in milliseconds, by
/// the bits of the proof.  Steeper than a scalar multiplication: the
/// verifier builds the class data of the discriminants of the chain, and a
/// large number's chain has the large ones (16384 bits: 121.7 s, and
/// 41007 bits: 2053.5 s — the overnight run of 2026-12-23; the growth
/// flattens from 5.2 to 4.65 to the power of the bits).
const VERIFY: [(usize, f64); 10] = [(1000, 6.0), (2000, 39.0), (3000, 135.0), (4096, 367.0), (5000, 774.0), (6646, 2194.0), (8192, 4232.0), (10000, 9500.0), (16384, 121650.0), (41007, 2051812.0)];

/// The levels of the top that the model's rate counts for beside those the
/// proof settled: light, so that the proof's own rate is the estimate's
/// after a few levels, on a machine the tables do not know.
const PRIOR_LEVELS: f64 = 3.0;
/// The share of the descent's time in the scans that find nothing, before
/// the proof says its own: 12 to 23 per cent, measured.
const LOST: f64 = 0.15;
/// What the prior of [`LOST`] counts for, of the descent's time as the model
/// rates it.
const LOST_PRIOR: f64 = 0.3;
/// The levels the average of [`GAIN`] counts for beside those settled.
const PRIOR_GAINS: f64 = 5.0;
/// The scalar multiplications at the size of the proof that the prior rate
/// of the jobs counts for.
const PRIOR_JOBS: f64 = 5.0;
/// What the job of a level a proof gone on with has was priced at, in scalar
/// multiplications: its scan did not say ([`Eta::resumed`]).
const RESUMED_JOB: f64 = 4.0;
/// What a job still has to run, at least, once it is past what was predicted
/// of it: the dear ones are the ones the model knows least (a level of
/// degree 3 or 4 whose roots are in an extension of F_n).
const AGE_LEFT: f64 = 0.2;

/// The first column of a table of [`between`]: bits, or a fraction of them.
trait Abscissa: Copy {
    fn as_f64(self) -> f64;
}

impl Abscissa for usize {
    fn as_f64(self) -> f64 {
        self as f64
    }
}

impl Abscissa for f64 {
    fn as_f64(self) -> f64 {
        self
    }
}

/// The value of `table` at `x`, in a logarithmic interpolation, and on the
/// last slope beyond it.
fn between<X: Abscissa>(table: &[(X, f64)], x: f64) -> f64 {
    let x = x.max(1e-9);
    if x <= table[0].0.as_f64() {
        return table[0].1;
    }
    let at = |i: usize| (table[i].0.as_f64(), table[i].1);
    for i in 0..table.len() - 1 {
        let ((x0, y0), (x1, y1)) = (at(i), at(i + 1));
        if x <= x1 {
            return (y0.ln() + (y1.ln() - y0.ln()) * (x.ln() - x0.ln()) / (x1.ln() - x0.ln())).exp();
        }
    }
    let ((x0, y0), (x1, y1)) = (at(table.len() - 2), at(table.len() - 1));
    (y1.ln() + (y1.ln() - y0.ln()) * (x.ln() - x1.ln()) / (x1.ln() - x0.ln())).exp()
}

/// The bits a level of the number of `bits` bits takes off.
fn gain(bits: f64) -> f64 {
    between(&GAIN[..], bits)
}

/// The scalar multiplications of the order checks of a step with the
/// discriminant `d`, as [`crate::disc::cost`] counts them.
fn twists(d: i64) -> f64 {
    match d {
        -3 => 4.5,
        -4 => 3.5,
        _ => 1.5,
    }
}

/// Milliseconds of a duration.
fn ms(took: Duration) -> f64 {
    took.as_secs_f64() * 1e3
}

/// The job of a level the descent settled.
#[derive(Clone)]
struct Job {
    /// When the level was settled.
    at: Instant,
    /// What the job was predicted to take, in milliseconds.
    ms: f64,
}

/// The estimate of the time a proof has left.
pub(crate) struct Eta {
    /// The bits of the number proved.
    bits: usize,
    profile: Profile,
    threads: usize,
    /// Whether the levels are realised while the descent goes on; else in a
    /// second phase.
    alternating: bool,
    /// Whether nothing follows the descent (the descent alone,
    /// [`crate::descend`]).
    alone: bool,
    /// The bits of the number the descent is at.
    now: usize,
    /// The weight of the levels settled, and the time their scans took.
    work: f64,
    scanned: Duration,
    /// The time of the scans that found nothing.
    lost: Duration,
    /// Whether the pool is still to be built, and whether the first level is
    /// still to be scanned.
    pool: bool,
    first: bool,
    /// What the levels settled took off the numbers, and what [`GAIN`] said.
    gains: f64,
    expected: f64,
    /// By level: the job of a level settled whose job is not over, and the
    /// order checks of its twists on the CPU engine (the realisation's last
    /// part in a proof of two phases).
    jobs: Vec<Option<Job>>,
    twists: Vec<f64>,
    /// The jobs over: what they were predicted to take, and what they took.
    predicted: f64,
    observed: f64,
}

impl Eta {
    pub(crate) fn new(bits: usize, profile: Profile, threads: usize, alternating: bool, alone: bool) -> Self {
        Self {
            bits,
            profile,
            threads: threads.max(1),
            alternating,
            alone,
            now: bits,
            work: 0.0,
            scanned: Duration::ZERO,
            lost: Duration::ZERO,
            pool: true,
            first: true,
            gains: 0.0,
            expected: 0.0,
            jobs: Vec::new(),
            twists: Vec::new(),
            predicted: 0.0,
            observed: 0.0,
        }
    }

    /// The level `level` is settled: its number has `bits` bits, the next
    /// one `q_bits`, and its scan took `scanned` (`None` for a candidate
    /// that was parked, which cost nothing); the candidate of the
    /// discriminant `d` was priced at `cost` scalar multiplications.  `at`
    /// is now.
    pub(crate) fn settled(&mut self, level: usize, bits: usize, q_bits: usize, scanned: Option<Duration>, cost: f64, d: i64, at: Instant) {
        if let Some(scanned) = scanned {
            // the first level's remainder tree takes the primorial whole
            let first = if std::mem::take(&mut self.first) { between(&FIRST[..], bits as f64) } else { 0.0 };
            self.work += self.profile.level_ms(self.bits, bits) + first;
            self.scanned += scanned;
        }
        self.gains += bits.saturating_sub(q_bits) as f64;
        self.expected += gain(bits as f64);
        self.now = q_bits;
        // the checks of the twists are the job's on the CPU engine in an
        // alternating proof; else they are a part of their own
        let multiplication = scalar_multiplication(bits) * 1e3;
        let twist_ms = twists(d) * multiplication;
        let in_job = twist_ms * (self.profile == Profile::Cpu && self.alternating) as usize as f64;
        let job = Job { at, ms: (cost * multiplication - in_job).max(0.0) };
        self.jobs.resize(level + 1, None);
        self.jobs[level] = Some(job);
        self.twists.resize(level + 1, 0.0);
        self.twists[level] = twist_ms;
    }

    /// The pool is built.
    pub(crate) fn pooled(&mut self) {
        self.pool = false;
    }

    /// The bits of the number the descent is at.
    pub(crate) fn now(&self) -> usize {
        self.now
    }

    /// The levels a proof gone on with has ([`crate::ProveOptions::progress`]):
    /// `level` is settled, its number has `bits` bits and the next one
    /// `q_bits`, its discriminant is `d`; their jobs begin now.
    pub(crate) fn resumed(&mut self, levels: impl IntoIterator<Item = (usize, usize, usize, i64)>, now: Instant) {
        for (level, bits, q_bits, d) in levels {
            let multiplication = scalar_multiplication(bits) * 1e3;
            self.jobs.resize(level + 1, None);
            self.jobs[level] = Some(Job { at: now, ms: RESUMED_JOB * multiplication });
            self.twists.resize(level + 1, 0.0);
            self.twists[level] = twists(d) * multiplication;
            self.now = q_bits;
        }
    }

    /// The levels from `from` on do not count: a scan that found nothing,
    /// and took `lost`, has the level above take another candidate; the
    /// descent goes on with the number of `bits` bits.
    pub(crate) fn dropped(&mut self, from: usize, bits: usize, lost: Duration) {
        self.jobs.truncate(from);
        self.twists.truncate(from);
        self.lost += lost;
        self.now = bits;
    }

    /// The job of the level `level` is over (`at` is now).
    pub(crate) fn job_over(&mut self, level: usize, at: Instant) {
        if let Some(job) = self.jobs.get_mut(level).and_then(|job| job.take()) {
            self.predicted += job.ms;
            self.observed += ms(at - job.at);
        }
    }

    /// The levels from the number of `bits` bits down to 64: their weight,
    /// walked down by the bits a level takes off, the proof's own beside the
    /// average.
    fn walk(&self, bits: usize) -> f64 {
        let average = gain(self.bits as f64);
        let ratio = (self.gains + PRIOR_GAINS * average) / (self.expected + PRIOR_GAINS * average);
        let (mut at, mut weight) = (bits.max(64) as f64, 0.0);
        // from the top, the first level's remainder tree is in
        if bits >= self.bits {
            weight += between(&FIRST[..], bits as f64);
        }
        while at > 64.0 {
            weight += self.profile.level_ms(self.bits, at as usize);
            at = (at - ratio * gain(at)).max(64.0);
        }
        weight
    }

    /// The time the descent has left, in milliseconds: the rate of the
    /// levels settled, the scans that found nothing included, over the
    /// weight of the levels to come.
    fn descent_left(&self) -> f64 {
        let top = self.profile.top_ms(self.bits);
        let rate = (ms(self.scanned) + PRIOR_LEVELS * top) / (self.work + PRIOR_LEVELS * top);
        // the share of the lost scans, of the scans' time; the prior counts
        // for a part of the descent as the model rates it
        let prior = LOST_PRIOR * top * self.walk(self.bits);
        let lost = (ms(self.lost) + LOST * prior) / (ms(self.scanned) + prior);
        rate * (1.0 + lost) * self.walk(self.now)
    }

    /// What a job takes beside what was predicted of it: the proof's jobs
    /// over say, beside the model's.
    fn job_rate(&self) -> f64 {
        let prior = PRIOR_JOBS * scalar_multiplication(self.bits) * 1e3;
        (self.observed + prior) / (self.predicted + prior)
    }

    /// What the job has left at `now`: what was predicted less its age, and
    /// at least a share of its age once it is past that.
    fn job_left(job: &Job, rate: f64, now: Instant) -> f64 {
        let age = ms(now - job.at);
        (rate * job.ms - age).max(AGE_LEFT * age)
    }

    /// What follows the descent, in milliseconds: `from` is when it is
    /// through (now, or now and what is left of it), `now` is now.
    fn after(&self, from: Instant, now: Instant) -> f64 {
        let rate = self.job_rate();
        let jobs = self.jobs.iter().flatten();
        if self.alternating {
            // the jobs still running when the descent is through, and the
            // checks of the GPU engine in one call
            let tail = jobs
                .map(|job| Self::job_left(job, rate, now))
                .map(|left| ms((now + Duration::from_secs_f64(left * 1e-3)).saturating_duration_since(from)))
                .fold(0.0, f64::max);
            return tail + self.profile.checks_ms(self.bits);
        }
        // the jobs on the threads, the largest first; then the checks: the
        // twists of the chain on the threads of the CPU engine, in one call
        // on the GPU engine
        let (longest, whole) = jobs.fold((0.0f64, 0.0f64), |(longest, whole), job| (longest.max(rate * job.ms), whole + rate * job.ms));
        let threads = self.threads as f64;
        let checks = match self.profile {
            Profile::Cpu => self.twists.iter().sum::<f64>() / threads,
            Profile::Gpu => self.profile.checks_ms(self.bits),
        };
        longest.max(whole / threads) + checks
    }

    /// The time the proof has left, in milliseconds: in the phase `phase`,
    /// which began `in_phase` ago; `now` is now.
    pub(crate) fn left(&self, phase: Phase, in_phase: Duration, now: Instant) -> f64 {
        // the pool, while it is to be built
        let pool = if self.pool { between(&POOL[..], self.bits as f64) } else { 0.0 };
        if self.alone {
            return match phase {
                Phase::Descent => pool + self.descent_left(),
                _ => 0.0,
            };
        }
        match phase {
            Phase::Descent => {
                let descent = self.descent_left();
                pool + descent + self.after(now + Duration::from_secs_f64(descent * 1e-3), now)
            }
            Phase::Realise => self.after(now, now),
            // the verifier's time by the size, less what it has run
            Phase::Verify => (between(&VERIFY[..], self.bits as f64) - ms(in_phase)).max(0.0),
        }
    }
}

/// The time left as the terminal line says it: seconds below a minute, then
/// minutes and seconds, then hours and minutes.
pub(crate) fn text(ms: f64) -> String {
    let secs = (ms * 1e-3).max(0.0);
    if secs < 60.0 {
        return format!("{secs:.1}s");
    }
    let secs = secs.round() as u64;
    if secs < 3600 {
        return format!("{}m{:02}s", secs / 60, secs % 60);
    }
    format!("{}h{:02}m", secs / 3600, secs / 60 % 60)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seconds(secs: f64) -> Duration {
        Duration::from_secs_f64(secs)
    }

    #[test]
    fn the_tables_are_monotone() {
        for table in [&SHAPE_GPU[..], &SHAPE_CPU[..], &GAIN.map(|(bits, gain)| (bits as f64, gain))] {
            assert!(table.windows(2).all(|pair| pair[0].0 < pair[1].0 && pair[0].1 < pair[1].1), "{table:?}");
        }
        for table in [&TOP_GPU[..], &TOP_CPU[..], &CHECKS[..], &VERIFY[..]] {
            assert!(table.windows(2).all(|pair| pair[0].0 < pair[1].0 && pair[0].1 < pair[1].1 && pair[0].1 > 0.0), "{table:?}");
        }
        assert!(POOL.windows(2).all(|pair| pair[0].1 < pair[1].1) && FIRST.first().is_some_and(|&(_, ms)| ms > 0.0) && FIRST.last().is_some_and(|&(_, ms)| ms > POOL[0].1));
        for (of, engine) in [(1000usize, Profile::Gpu), (2000, Profile::Cpu), (4096, Profile::Gpu), (8000, Profile::Cpu)] {
            let level = |bits| engine.level_ms(of, bits);
            assert!(level(1) < level(of / 4) && level(of / 4) < level(of / 2) && level(of / 2) < level(of));
        }
    }

    #[test]
    fn the_time_left_as_text() {
        assert_eq!(text(9_460.0), "9.5s");
        assert_eq!(text(59_940.0), "59.9s");
        assert_eq!(text(65_000.0), "1m05s");
        assert_eq!(text(7_385_000.0), "2h03m");
    }
}
