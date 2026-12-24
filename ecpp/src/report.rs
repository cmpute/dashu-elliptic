//! What a proof reports of itself, from one stream of events: a line on the
//! terminal while the proof runs, a file in which every phase is timed, and
//! the lines of a verbose proof.  Whoever runs the proof calls the
//! [`Reporter`] at the moments worth a record, and the Reporter follows the
//! descent itself ([`crate::downrun::DescentObserver`]); what is made of the
//! events is the options' business ([`crate::ProveOptions`]).
//!
//! The terminal line is one, drawn again at most every tenth of a second: the
//! descent by the bits it took off, the realisation by the levels through, and
//! the time left as [`crate::eta`] estimates it.  It is drawn only when the
//! standard error is a terminal and the verbose report is not asked for; a
//! proof through in a second draws its summary only.  A thread of its own
//! draws the line again while nothing happens (a long level, the last job,
//! the verification), so that its seconds and its time left go on.
//!
//! The file ([`ProveOptions::log`]) is plain text, a record a line: the time
//! since the proof began, then `key=value` fields, the first of which names
//! the record, for `grep` and `awk` — what every level's scan and realisation
//! did, and the totals; comments start with `#`.  A file that cannot be
//! written is warned of once and given up on; the proof goes on.

use std::io::{BufWriter, IsTerminal, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use dashu_base::BitTest as _;

use crate::downrun::DescentObserver;
use crate::engine::Engine;
use crate::error::ProveError;
use crate::eta::{Eta, Profile};
use crate::progress::Choice;
use crate::prove::{ProveOptions, Schedule};
use crate::realise::RealiseError;
use crate::scan::{Candidate, ScanTiming};
use crate::UBig;

/// The width of the two bars of the terminal line.
const BAR: usize = 16;
/// The terminal line is drawn again at most this often.
const REDRAW: Duration = Duration::from_millis(100);
/// A proof through in less than this draws no live line, only its summary.
const BRIEF: Duration = Duration::from_secs(1);

/// What the job of a level came to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Job {
    /// The curves are prepared: the level waits for its order checks.
    Ready,
    /// The cofactor failed the Lucas test, or the curves could not be prepared.
    Failed,
    /// The level took another candidate meanwhile, or was given up: what the job found is dropped.
    Stale,
}

/// What the proof is doing; the second bar counts what the phase gets through.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Phase {
    /// The chain is settled, level by level.
    Descent,
    /// The levels of the chain are realised.
    Realise,
    /// The certificate is verified.
    Verify,
}

/// The listener: one per proof, told by every thread that works for it.
pub(crate) struct Reporter {
    shared: Arc<Shared>,
}

/// What the reporter and the thread that draws its line again share.
struct Shared {
    start: Instant,
    state: Mutex<State>,
    /// Set when the proof is over, or the reporter gone: the thread ends.
    over: AtomicBool,
}

struct State {
    /// The bits of the number proved.
    bits: usize,
    phase: Phase,
    /// The bits of the number the descent is at.
    now: usize,
    /// By level: whether the descent settled the level, and whether its
    /// realisation is through (prepared, or its step taken from a journal).
    through: Vec<bool>,
    /// When the current level began: the one above settled, or the descent.
    since: Instant,
    /// When the terminal line was drawn last.
    drawn: Option<Instant>,
    /// Whether the terminal line is drawn.
    terminal: bool,
    /// Whether the verbose lines are printed.
    verbose: bool,
    /// The log file; `None` when none is wanted or a write failed.
    log: Option<LogFile>,
    /// How long each phase took, over the passes of the proof.
    took: [Duration; 3],
    /// When the current phase began.
    phase_since: Instant,
    /// Whether the descent began: before that (the test of n, the pool) is
    /// no phase's time.
    begun: bool,
    /// What the scans of all the levels did.
    scan: ScanTiming,
    /// What the scans that found nothing did ([`Reporter::dropped`]), and
    /// how many they were: their time is none of `scan`'s.
    lost: ScanTiming,
    drops: usize,
    /// The Lucas tests and the preparations of all the levels, in milliseconds.
    work: [f64; 2],
    /// The order checks: their instances and their time in milliseconds.
    checks: (usize, f64),
    /// The verified steps by kind: the elliptic curves, the N-1 and the N+1
    /// steps ([`crate::verify`]).
    vsteps: [usize; 3],
    /// The slowest verified step: its wall time in milliseconds and the bits
    /// of the number it checked.
    vstep_max: (f64, usize),
    /// The levels whose realisation failed.
    failures: usize,
    /// The levels the pool was enlarged at.
    enlarged: usize,
    /// The time of the pool's enlargings since the last event of the descent:
    /// not the time of a scan that found nothing.
    enlarged_since: Duration,
    /// Whether the levels are realised while the descent goes on.
    alternating: bool,
    /// Whether the descent runs alone ([`crate::descend`]).
    alone: bool,
    /// The threads of the proof.
    threads: usize,
    /// The estimate of the time left, from the engine on ([`Reporter::engine`]).
    eta: Option<Eta>,
    /// What the line said of the time left, and when: the line moves a part
    /// of the way to each new estimate, from the last one less the time since.
    shown: Option<(Instant, f64)>,
}

/// The log file, with its path for the day a write fails.
struct LogFile {
    path: PathBuf,
    file: BufWriter<std::fs::File>,
}

/// Milliseconds of a duration.
fn ms(took: Duration) -> f64 {
    took.as_secs_f64() * 1e3
}

/// The state of a reporter that listens to nothing.
fn deaf() -> State {
    let now = Instant::now();
    State {
        bits: 0,
        phase: Phase::Descent,
        now: 0,
        through: Vec::new(),
        since: now,
        drawn: None,
        terminal: false,
        verbose: false,
        log: None,
        took: [Duration::ZERO; 3],
        phase_since: now,
        begun: false,
        scan: ScanTiming::default(),
        lost: ScanTiming::default(),
        drops: 0,
        work: [0.0; 2],
        checks: (0, 0.0),
        vsteps: [0; 3],
        vstep_max: (0.0, 0),
        failures: 0,
        enlarged: 0,
        enlarged_since: Duration::ZERO,
        alternating: false,
        alone: false,
        threads: 1,
        eta: None,
        shown: None,
    }
}

impl Reporter {
    /// The reporter of a proof of a number of `bits` bits: the listeners the
    /// options ask for, told which schedule `picked` runs.
    pub(crate) fn new(options: &ProveOptions, bits: usize, picked: Schedule) -> Self {
        let terminal = options.progress_bar && !options.verbose && std::io::stderr().is_terminal();
        let log = options.log.as_ref().and_then(|path| match std::fs::File::create(path) {
            Ok(file) => Some(LogFile { path: path.clone(), file: BufWriter::new(file) }),
            Err(error) => {
                eprintln!("ecpp: {}: {error}; nothing is logged", path.display());
                None
            }
        });
        let mut state = deaf();
        (state.bits, state.now, state.terminal, state.verbose, state.log) = (bits, bits, terminal, options.verbose, log);
        (state.alternating, state.threads) = (picked == Schedule::Alternating, options.threads());
        let reporter = Self { shared: Arc::new(Shared { start: Instant::now(), state: Mutex::new(state), over: AtomicBool::new(false) }) };
        // the seconds and the time left go on through a long level
        if terminal {
            let shared = Arc::clone(&reporter.shared);
            std::thread::spawn(move || shared.ticker());
        }
        if reporter.told() {
            let unix = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |since| since.as_secs());
            let seed = options.seed.map_or_else(|| "system".to_string(), |seed| seed.to_string());
            let table = |value: Option<u32>| value.map_or_else(|| "table".to_string(), |value| value.to_string());
            let pmax = options.params.pmax.map_or_else(|| "table".to_string(), |pmax| pmax.to_string());
            reporter.log(&format!("# dashu-ecpp {} commit={} unix_time={unix}", crate::VERSION, crate::COMMIT));
            reporter.log(&format!(
                "bits={bits} threads={} seed={seed} engine={} schedule={} tdivexp={} pmax={pmax} max_tries={} backtracks={}",
                options.threads.unwrap_or(0),
                options.engine,
                picked,
                table(options.params.tdivexp),
                options.params.max_tries,
                options.params.backtracks
            ));
        }
        reporter
    }

    /// A reporter nobody listens to: the proofs of the tests.
    #[cfg(test)]
    pub(crate) fn silent() -> Self {
        Self { shared: Arc::new(Shared { start: Instant::now(), state: Mutex::new(deaf()), over: AtomicBool::new(false) }) }
    }

    /// Whether the verbose lines are printed.
    pub(crate) fn verbose(&self) -> bool {
        self.shared.state.lock().expect("not poisoned").verbose
    }

    /// Whether a log file is written to.
    fn told(&self) -> bool {
        self.shared.state.lock().expect("not poisoned").log.is_some()
    }

    /// The state of the proof, locked.
    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.shared.state.lock().expect("not poisoned")
    }

    /// The engine of the proof: the log says which it is, and from here the
    /// time left is estimated ([`crate::eta`]).
    pub(crate) fn engine(&self, engine: &dyn Engine) {
        let mut state = self.state();
        let device = engine.device().map_or_else(String::new, |device| format!(" device={device}"));
        let name = engine.describe();
        Self::write(&mut state, self.shared.start, &format!("engine_taken={name}{device}"));
        let State { bits, threads, alternating, alone, eta, .. } = &mut *state;
        // the engine that takes the checks together is the one whose powers run on a device
        let profile = if engine.batches() { Profile::Gpu } else { Profile::Cpu };
        *eta = Some(Eta::new(*bits, profile, *threads, *alternating, *alone));
    }

    /// The descent runs alone ([`crate::descend`]): nothing follows it.
    pub(crate) fn alone(&self) {
        self.state().alone = true;
    }

    /// The wall-clock of the three phases so far (descent, realisation,
    /// verification), the one running closed on its clock: what a
    /// certificate's running times are made of ([`crate::ProofStats`]).
    pub(crate) fn times(&self) -> (Duration, Duration, Duration) {
        let state = self.state();
        let mut took = state.took;
        took[state.phase as usize] += Instant::now() - state.phase_since;
        (took[0], took[1], took[2])
    }

    /// A proof gone on with: the levels it has are settled (`level`, the
    /// bits of its number and of the next one, its discriminant), and the
    /// time left is estimated from there.
    pub(crate) fn resumed(&self, levels: impl IntoIterator<Item = (usize, usize, usize, i64)>) {
        let mut state = self.state();
        let now = Instant::now();
        state.now = 0;
        if let Some(eta) = &mut state.eta {
            eta.resumed(levels, now);
            state.now = eta.now();
        }
    }

    /// Writes the record to the log file of the locked `state`, the time
    /// since `since` in front unless the record is a comment (`#`); a write
    /// that fails is the last.
    fn write(state: &mut State, since: Instant, record: &str) {
        let t = since.elapsed().as_millis();
        let Some(log) = &mut state.log else { return };
        let line = if record.starts_with('#') { format!("{record}\n") } else { format!("t={t}ms {record}\n") };
        if let Err(error) = log.file.write_all(line.as_bytes()).and_then(|()| log.file.flush()) {
            eprintln!("ecpp: {}: {error}; the log is given up on", log.path.display());
            state.log = None;
        }
    }

    /// Draws the terminal line, unless it was drawn a moment ago (`force`).
    fn draw(&self, state: &mut State, force: bool) {
        Shared::draw(&self.shared, state, force)
    }

    /// Draws the terminal line when its moment came: for a phase that waits
    /// without an event of its own.
    pub(crate) fn tick(&self) {
        let mut state = self.state();
        self.draw(&mut state, false);
    }

    /// Closes the current phase on its clock.
    fn turn(state: &mut State, now: Instant) {
        state.took[state.phase as usize] += now - state.phase_since;
        state.phase_since = now;
    }

    /// The pool is made: its class data, then its table of discriminants.
    pub(crate) fn pool(&self, classes: Duration, table: Duration, primes: usize, discs: usize) {
        if let Some(eta) = self.state().eta.as_mut() {
            eta.pooled();
        }
        self.log(&format!(
            "pool_ms={:.1} classes_ms={:.1} table_ms={:.1} primes={primes} discs={discs}",
            ms(classes + table),
            ms(classes),
            ms(table)
        ));
    }

    /// The number is tested for being a probable prime.
    pub(crate) fn checked(&self, took: Duration) {
        self.log(&format!("bpsw_ms={:.1}", ms(took)));
    }

    /// The proof enters a phase; the one before is timed up to now.  The
    /// descent's first beginning is where the phases begin: what came before
    /// is outside them.
    pub(crate) fn phase(&self, phase: Phase) {
        let mut state = self.state();
        let now = Instant::now();
        if std::mem::replace(&mut state.begun, true) {
            Self::turn(&mut state, now);
        } else {
            state.phase_since = now;
        }
        // what passes between two phases is no scan that found nothing
        state.since = now;
        state.enlarged_since = Duration::ZERO;
        state.phase = phase;
        self.draw(&mut state, true);
    }

    /// The pool is made `attempt` sizes larger at the level `level`: what
    /// the descent's scans see from now on.
    pub(crate) fn enlarged(&self, level: usize, attempt: u32, took: Duration) {
        let mut state = self.state();
        if state.verbose {
            eprintln!("ecpp: the pool is enlarged to its size {attempt} at level {}: {took:.2?}", level + 1);
        }
        state.enlarged += 1;
        state.enlarged_since += took;
        Self::write(&mut state, self.shared.start, &format!("enlarge={level} attempt={attempt} enlarge_ms={:.1}", ms(took)));
    }

    /// The level `level` keeps the step a journal has.
    pub(crate) fn kept(&self, level: usize) {
        let mut state = self.state();
        if let Some(through) = state.through.get_mut(level) {
            *through = true;
        }
        Self::write(&mut state, self.shared.start, &format!("kept={level}"));
    }

    /// The job of the level `level` is over: what its Lucas test and its
    /// preparation took, and what it came to.
    pub(crate) fn job(&self, level: usize, lucas: Duration, prepare: Duration, job: Job) {
        let mut state = self.state();
        state.work[0] += ms(lucas);
        state.work[1] += ms(prepare);
        if let Some(eta) = &mut state.eta {
            eta.job_over(level, Instant::now());
        }
        if let Some(through) = state.through.get_mut(level) {
            *through = job == Job::Ready;
        }
        Self::write(&mut state, self.shared.start, &format!("job={level} lucas_ms={:.1} prepare_ms={:.1} outcome={job:?}", ms(lucas), ms(prepare)));
        self.draw(&mut state, false);
    }

    /// The order checks of `instances` curves were asked of the engine, in `took`.
    pub(crate) fn checks(&self, instances: usize, took: Duration) {
        let mut state = self.state();
        state.checks.0 += instances;
        state.checks.1 += ms(took);
        Self::write(&mut state, self.shared.start, &format!("order_checks={instances} order_check_ms={:.1}", ms(took)));
    }

    /// The step of the level `level` is realised.
    pub(crate) fn step(&self, level: usize) {
        let mut state = self.state();
        if let Some(through) = state.through.get_mut(level) {
            *through = true;
        }
        Self::write(&mut state, self.shared.start, &format!("step={level}"));
        self.draw(&mut state, false);
    }

    /// The realisation of the level `level` did not work out.
    pub(crate) fn failure(&self, level: usize, error: &RealiseError) {
        let mut state = self.state();
        state.failures += 1;
        Self::write(&mut state, self.shared.start, &format!("failure={level} error={error:?}"));
    }

    /// The certificate of `steps` steps is verified, which took `took` (the
    /// phase is [`Phase::Verify`] meanwhile).
    pub(crate) fn verified(&self, steps: usize, took: Duration) {
        let mut state = self.state();
        Self::turn(&mut state, Instant::now());
        Self::write(&mut state, self.shared.start, &format!("verify={steps} verify_ms={:.1}", ms(took)));
    self.draw(&mut state, true);
    }

    /// The verification is starting: `total` steps to check, the first ones
    /// of which are the largest of the certificate and take minutes to
    /// return.
    pub(crate) fn verify_begin(&self, total: usize) {
        let mut state = self.state();
        Self::write(&mut state, self.shared.start, &format!("vbegin={total}"));
    }

    /// A step's check has returned: its timing goes into the log as it
    /// happens (the verification of a long certificate takes minutes, and
    /// the line is its progress), with the splits the summary line keeps.
    /// The steps run in parallel: the lines come in no order, `index` has
    /// the step's place in the certificate.  A step the engine checked in a
    /// batch carries the batch's wall time, the batch being the unit the
    /// engine's checks are timed in.
    pub(crate) fn verify_step(&self, timing: &crate::verify::StepTiming, done: usize, total: usize) {
        let mut state = self.state();
        let kind = match timing.kind {
            "ec" => 0usize,
            "n-1" => 1,
            _ => 2,
        };
        state.vsteps[kind] += 1;
        if timing.ms as f64 > state.vstep_max.0 {
            state.vstep_max = (timing.ms as f64, timing.bits);
        }
        Self::write(
            &mut state,
            self.shared.start,
            &format!("vstep={} kind={} bits={} ms={} done={done} total={total}", timing.index, timing.kind, timing.bits, timing.ms),
        );
    }

    /// The proof is over: the terminal line becomes its summary (with the
    /// time of the phases when `phases`), the log its totals.
    pub(crate) fn done(&self, outcome: &str, phases: bool) {
        let mut state = self.state();
        Self::turn(&mut state, Instant::now());
        let total = self.shared.start.elapsed();
        if state.terminal {
            let (descent, realise, verify) = (state.took[0].as_secs_f64(), state.took[1].as_secs_f64(), state.took[2].as_secs_f64());
            let parts = if phases { format!(" (descent {descent:.1}s, realisation {realise:.1}s, verify {verify:.1}s)") } else { String::new() };
            let _ = write!(std::io::stderr(), "\r\x1b[Kecpp {}b done: {outcome} in {:.1}s{parts}\n", state.bits, total.as_secs_f64());
        }
        state.terminal = false;
        let outside = total.checked_sub(state.took.iter().sum::<Duration>()).unwrap_or(Duration::ZERO);
        let ScanTiming {
            batches,
            roots,
            roots_ms,
            cornacchia,
            cornacchia_ms,
            orders: _,
            cofactors: _,
            trees_ms,
            rest_ms,
            rounds,
            tests,
            rounds_ms,
            ..
        } = state.scan;
        let ScanTiming { batches: lost_batches, roots: lost_roots, roots_ms: lost_roots_ms, cornacchia_ms: lost_cornacchia_ms, trees_ms: lost_trees_ms, rest_ms: lost_rest_ms, tests: lost_tests, rounds_ms: lost_rounds_ms, .. } = state.lost;
        let descent = format!(
            "descent_ms={:.0} levels={} scan_batches={batches} roots={roots} roots_ms={roots_ms:.0} cornacchia={cornacchia} cornacchia_ms={cornacchia_ms:.0} trees_ms={trees_ms:.0} rest_ms={rest_ms:.0} rounds={rounds} tests={tests} rounds_ms={rounds_ms:.0} enlarged={}",
            ms(state.took[0]),
            state.through.len(),
            state.enlarged
        );
        let lost = format!(
            "lost_scans={} lost_batches={lost_batches} lost_roots={lost_roots} lost_roots_ms={lost_roots_ms:.0} lost_cornacchia_ms={lost_cornacchia_ms:.0} lost_trees_ms={lost_trees_ms:.0} lost_rest_ms={lost_rest_ms:.0} lost_tests={lost_tests} lost_rounds_ms={lost_rounds_ms:.0}",
            state.drops
        );
        let realise = format!(
            "realise_ms={:.0} lucas_ms_sum={:.0} prepare_ms_sum={:.0} check_instances={} checks_ms_sum={:.0} failures={}",
            ms(state.took[1]),
            state.work[0],
            state.work[1],
            state.checks.0,
            state.checks.1,
            state.failures
        );
        let verify = format!(
            "verify_ms={:.0} outside_ms={:.0} total_ms={:.0} outcome={outcome} vsteps_ec={} vsteps_n1={} vsteps_np1={} vstep_ms_max={:.0} vstep_bits_max={}",
            ms(state.took[2]),
            ms(outside),
            ms(total),
            state.vsteps[0],
            state.vsteps[1],
            state.vsteps[2],
            state.vstep_max.0,
            state.vstep_max.1
        );
        Self::write(&mut state, self.shared.start, "# summary");
        Self::write(&mut state, self.shared.start, &descent);
        Self::write(&mut state, self.shared.start, &lost);
        Self::write(&mut state, self.shared.start, &realise);
        Self::write(&mut state, self.shared.start, &verify);
    }

    /// The proof is given up: the error goes to the log, the terminal line
    /// makes room for it.
    pub(crate) fn abandoned(&self, error: &ProveError) {
        let mut state = self.state();
        if state.terminal {
            let _ = write!(std::io::stderr(), "\r\x1b[K");
        }
        state.terminal = false;
        Self::write(&mut state, self.shared.start, &format!("# failed error={error}"));
    }

    /// What the proof could not keep in its progress file.
    pub(crate) fn journal(&self, failure: &str) {
        self.log(&format!("journal_given_up={failure}"));
    }

    /// Writes the record to the log file.
    fn log(&self, record: &str) {
        let mut state = self.state();
        Self::write(&mut state, self.shared.start, record);
    }
}

/// The line is not drawn again once nobody listens.
impl Drop for Reporter {
    fn drop(&mut self) {
        self.shared.over.store(true, Ordering::Release);
    }
}

impl DescentObserver for Reporter {
    fn down(&self, level: usize, n: &UBig, choice: &Choice, candidate: &Candidate, timing: &ScanTiming) {
        let mut state = self.state();
        let now = Instant::now();
        let took = now - state.since;
        state.scan.add(timing);
        state.through.resize(level + 1, false);
        state.through[level] = false;
        state.now = choice.q.bit_len().max(64);
        state.since = now;
        // a candidate that was parked was not scanned for
        let (bits, q_bits) = (n.bit_len(), choice.q.bit_len());
        if let Some(eta) = &mut state.eta {
            eta.settled(level, bits, q_bits, (timing.batches > 0).then_some(took), candidate.cost, choice.d, now);
        }
        let left = state.left(now);
        let mut record = format!(
            "level={level} bits={bits} d={} h={} q_bits={q_bits} level_ms={:.1} batches={} roots={} roots_ms={:.1} cornacchia={} cornacchia_ms={:.1} orders={} cofactors={} trees_ms={:.1} rest_ms={:.1} rounds={} tests={} rounds_ms={:.1}",
            choice.d,
            dashu_quadratic::reduced_forms(choice.d).len(),
            ms(took),
            timing.batches, timing.roots, timing.roots_ms, timing.cornacchia, timing.cornacchia_ms, timing.orders, timing.cofactors, timing.trees_ms, timing.rest_ms, timing.rounds, timing.tests, timing.rounds_ms
        );
        if let Some(left) = left {
            record.push_str(&format!(" cost={:.1} eta_ms={:.0}", candidate.cost, left));
        }
        Self::write(&mut state, self.shared.start, &record);
        self.draw(&mut state, false);
    }

    fn dropped(&self, from: usize, n: &UBig, scan: Option<&ScanTiming>, primes: usize) {
        let mut state = self.state();
        let now = Instant::now();
        // the level's scan found nothing: its time is told apart from the time of the scans that settled a level
        let lost = now.saturating_duration_since(state.since).saturating_sub(state.enlarged_since);
        state.enlarged_since = Duration::ZERO;
        // the level above takes another candidate: what its job did is void
        state.through.truncate(from);
        if let Some(through) = state.through.last_mut() {
            *through = false;
        }
        state.now = n.bit_len().max(64);
        state.since = now;
        if let Some(eta) = &mut state.eta {
            eta.dropped(from, n.bit_len(), lost);
        }
        let mut record = format!("drop={from} lost_ms={:.1}", ms(lost));
        // what the scan of the level did that found nothing: the primes of the set that
        // were squares modulo its number, what it tried, and where its time went
        if let Some(scan) = scan {
            state.lost.add(scan);
            state.drops += 1;
            record.push_str(&format!(
                " scan_primes={primes} scan_batches={} scan_orders={} scan_cofactors={} scan_cornacchia={} scan_roots={} scan_parked={} scan_parked_cost={:.1} scan_parked_gain={} scan_any_gain={} scan_tests={} scan_roots_ms={:.1} scan_cornacchia_ms={:.1} scan_trees_ms={:.1} scan_rest_ms={:.1} scan_rounds_ms={:.1}",
                scan.batches, scan.orders, scan.cofactors, scan.cornacchia, scan.roots, scan.parked, scan.parked_cost, scan.parked_gain, scan.any_gain, scan.tests, scan.roots_ms, scan.cornacchia_ms, scan.trees_ms, scan.rest_ms, scan.rounds_ms
            ));
        }
        Self::write(&mut state, self.shared.start, &record);
    }

    fn end(&self, level: usize) {
        let mut state = self.state();
        state.now = 64;
        let end = format!("end={level} levels={}", state.through.len());
        Self::write(&mut state, self.shared.start, &end);
        self.draw(&mut state, true);
    }

    fn attempt(&self, _: u32, _: u32, _: Option<u64>, _: usize) {}

    fn enlarged(&self, level: usize, attempt: u32, took: Duration) {
        Reporter::enlarged(self, level, attempt, took);
    }
}

impl Shared {
    /// Draws the terminal line, unless it was drawn a moment ago (`force`).
    fn draw(&self, state: &mut State, force: bool) {
        if !state.terminal {
            return;
        }
        let now = Instant::now();
        let elapsed = self.start.elapsed();
        if !force && (elapsed < BRIEF || state.drawn.is_some_and(|drawn| drawn.elapsed() < REDRAW)) {
            return;
        }
        let line = state.line(elapsed, now);
        let _ = write!(std::io::stderr(), "\r{line}\x1b[K");
        state.drawn = Some(now);
    }

    /// The body of the thread of the line: it draws the line again while the
    /// proof runs and nothing else does, tenth of a second by tenth of a
    /// second, and ends with the proof or the reporter.
    fn ticker(self: Arc<Self>) {
        while !self.over.load(Ordering::Acquire) {
            std::thread::sleep(REDRAW);
            let mut state = self.state.lock().expect("not poisoned");
            if !state.terminal {
                return;
            }
            self.draw(&mut state, false);
        }
    }
}

impl State {
    /// The time the proof has left, in milliseconds, as [`crate::eta`]
    /// estimates it; `None` before the engine.
    fn left(&self, now: Instant) -> Option<f64> {
        let in_phase = now.saturating_duration_since(self.phase_since);
        self.eta.as_ref().map(|eta| eta.left(self.phase, in_phase, now))
    }

    /// What the line says of the time left.
    fn eta_text(&mut self, now: Instant) -> Option<String> {
        let raw = self.left(now)?;
        let last = self.shown.map_or(raw, |(at, shown)| (shown - ms(now - at)).max(0.0));
        let shown = last + (raw - last) * 0.4;
        self.shown = Some((now, shown));
        Some(crate::eta::text(shown))
    }

    /// The terminal line.
    fn line(&mut self, elapsed: Duration, now: Instant) -> String {
        let bits = self.bits;
        let secs = elapsed.as_secs_f64();
        let eta = self.eta_text(now).map_or_else(String::new, |eta| format!(" eta {eta}"));
        let bar = |part: f64| {
            let filled = (part.clamp(0.0, 1.0) * BAR as f64).round() as usize;
            format!("[{}{}]", "█".repeat(filled), "░".repeat(BAR - filled))
        };
        let through = self.through.iter().filter(|&&through| through).count();
        let up = through as f64 / self.through.len().max(1) as f64;
        let levels = self.through.len();
        match self.phase {
            Phase::Descent => {
                let down = (bits - self.now) as f64 / (bits - 64) as f64;
                format!("ecpp {bits}b ↓{} {:3.0}% L{levels}·{}b {secs:.1}s{eta} ↑{} {:3.0}% {through}/{levels}", bar(down), 100.0 * down, self.now, bar(up), 100.0 * up)
            }
            Phase::Realise => format!("ecpp {bits}b ↓{} 100% {secs:.1}s{eta} ↑{} {:3.0}% {through}/{levels}", bar(1.0), bar(up), 100.0 * up),
            Phase::Verify => format!("ecpp {bits}b {secs:.1}s verifying {levels} steps{eta}"),
        }
    }
}
