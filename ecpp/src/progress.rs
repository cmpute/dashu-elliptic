//! The progress of a proof, kept in a file between two runs.
//!
//! A proof with a progress file ([`crate::ProveOptions::progress`]) writes a
//! line to it for everything it settles: the candidate each level of the
//! descent takes, the cofactors it rules out, and each step it realises.
//! Started again on the same file, it goes on where the file ends: with the
//! descent from the last level that has a candidate, with the realisation
//! from the first step the file does not have.  What an interrupted proof
//! loses is what it was doing, not what it had done.
//!
//! The file is a journal, a line per event in order, written and flushed at
//! once.  The wide numbers (the level numbers, the cofactors, the orders,
//! the steps' witnesses and curve fields) are in radix 36, which keeps the
//! file a third smaller than decimal; the small counts (the levels, the
//! seed, the pool's parameters, the discriminants) are decimal, as they are
//! in the files of version 2, which the reader still takes:
//!
//! ```text
//! dashu-ecpp-progress 3
//! n <the number>
//! seed <the seed of the realisation>
//! attempt <the size of the pool> <trial division exponent> <largest prime of the set at the first size, 0 for the tuning's> <candidates tried for one number>
//! backtracks <how many levels are given up on in a row before a scan sees a larger pool> (only when that is not 1)
//! down <level> <its number> <D> <m> <q> <even or odd: the v of the step>
//! drop <level> <its number>
//! end <level>
//! step <level> <s> <w> <j J, or a A and b B> <t>
//! ```
//!
//! The `attempt` line comes before anything else is done: a file that has
//! none yet was cut at once, and says nothing ([`Progress::load`]).  The
//! `backtracks` line, when there is one, comes right before it.
//!
//! `down` is the candidate a level takes; `drop` gives a level up and rules
//! its number out at the level above (a level that took no candidate has no
//! `down`, only its `drop`); `end` says that the chain is complete,
//! the number of the level being a prime below 2^64; `step` is the step
//! that proves a level.  A new `attempt` says that the pool was enlarged,
//! where a level of the descent had nothing left: the descent goes on with
//! it, the levels stay.
//!
//! A resumed descent is not the uninterrupted one.  The scans start over,
//! from the numbers the file rules out, so below the level they resume at
//! they may take other candidates than they would have; the steps that are
//! realised are those of the uninterrupted proof, as they depend on the
//! seed and the level only.

use std::collections::HashMap;
use std::fs::OpenOptions;
use std::io::{self, BufWriter, Read as _, Write as _};
use std::path::Path;
use std::sync::Mutex;

use dashu_int::{IBig, UBig};

use crate::cert::{Curve, Step};

/// The journal's version: 3 writes the wide numbers in radix 36, 2 wrote
/// everything in decimal, and both are read (the numbers are unambiguous
/// once the version has said the radix).
const MAGIC: &str = "dashu-ecpp-progress 3";
const MAGIC_DECIMAL: &str = "dashu-ecpp-progress 2";

/// The candidate a level of the descent took, as a journal keeps it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Choice {
    /// The discriminant.
    pub d: i64,
    /// The order of the curve.
    pub m: UBig,
    /// The probable prime: the number of the next level.
    pub q: UBig,
    /// Whether the v of 4n = t^2 + |D| v^2 is even.
    pub veven: bool,
}

/// A level of the descent as a journal leaves it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgressLevel {
    /// The number of the level.
    pub n: UBig,
    /// The candidate in use, when one was taken.
    pub choice: Option<Choice>,
    /// The candidates taken so far.
    pub tries: usize,
    /// The cofactors that did not work out: the scan does not return them
    /// again.
    pub excluded: Vec<UBig>,
}

/// What a journal says, read to its end ([`Progress::read`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Progress {
    /// The number proved.
    pub n: UBig,
    /// The size of the pool the descent is on: 0 is the tuning's, and each
    /// enlarging adds one.
    pub attempt: u32,
    /// The trial division exponent of the chain.
    pub tdivexp: u32,
    /// The largest prime asked for at the first size of the set; `None` for
    /// the tuning's.
    pub pmax: Option<u64>,
    /// The candidates realised for one number before the pool is given up on.
    pub max_tries: usize,
    /// How many levels are given up on, one after the other, before a scan
    /// sees a larger pool ([`crate::downrun::BACKTRACKS`] when the journal
    /// does not say).
    pub backtracks: usize,
    /// The seed of the random choices of the realisation; `None` until the
    /// journal has it.
    pub seed: Option<u64>,
    /// The levels of the descent, from n downwards.
    pub levels: Vec<ProgressLevel>,
    /// Whether the descent was going on below the last level: the journal's
    /// last event is a candidate taken there.
    pub open: bool,
    /// Whether the chain is complete: the number of the last level is a
    /// prime below 2^64.
    pub complete: bool,
    /// The steps realised, by level.
    pub steps: HashMap<usize, Step>,
    /// Whether the journal says the size of the pool and the parameters of
    /// the descent, which a proof writes before it does anything else.
    sized: bool,
}

/// The radix of the wide numbers of a journal of version 3; the files of
/// version 2 have everything in decimal.
const RADIX: u32 = 36;

/// The next word of a line.
fn word<'s>(words: &mut std::str::SplitWhitespace<'s>) -> Result<&'s str, String> {
    words.next().ok_or_else(|| "a field is missing".to_string())
}

/// The next word of a line: a number in the journal's radix.
fn number(words: &mut std::str::SplitWhitespace<'_>, radix: u32) -> Result<UBig, String> {
    let word = word(words)?;
    UBig::from_str_radix(word, radix).map_err(|_| format!("a malformed number: {word}"))
}

/// The next word of a line: a number in the journal's radix, that may be
/// negative.
fn signed(words: &mut std::str::SplitWhitespace<'_>, radix: u32) -> Result<IBig, String> {
    let word = word(words)?;
    IBig::from_str_radix(word, radix).map_err(|_| format!("a malformed number: {word}"))
}

/// The next word of a line: a small decimal number.
fn unsigned(words: &mut std::str::SplitWhitespace<'_>) -> Result<u64, String> {
    let word = word(words)?;
    word.parse().map_err(|_| format!("a malformed number: {word}"))
}

/// The rest of a line: nothing.
fn no_more(words: &mut std::str::SplitWhitespace<'_>) -> Result<(), String> {
    words.next().map_or(Ok(()), |word| Err(format!("a number too many: {word}")))
}

impl Progress {
    fn is_sized(&self) -> bool {
        self.sized
    }

    fn new(n: UBig) -> Self {
        Self {
            n,
            attempt: 0,
            tdivexp: 0,
            pmax: None,
            max_tries: 0,
            backtracks: crate::downrun::BACKTRACKS,
            seed: None,
            levels: Vec::new(),
            open: true,
            complete: false,
            steps: HashMap::new(),
            sized: false,
        }
    }

    /// The journal of the number `n` in the file `path`; `Ok(None)` when
    /// there is none, or when it does not say the size of the pool yet: such
    /// a file was cut before the proof wrote that line, which it does before
    /// anything else, so nothing was settled and a proof starts over as if
    /// there were none.
    pub fn load(path: &Path, n: &UBig) -> io::Result<Option<Progress>> {
        match std::fs::read_to_string(path) {
            Ok(text) => Progress::read(&text, n).map(|progress| Some(progress).filter(Progress::is_sized)).map_err(io::Error::other),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// The journal `text` of the number `n`.  A last line that is not whole
    /// (the proof was stopped as it wrote it) is ignored.
    pub fn read(text: &str, n: &UBig) -> Result<Progress, String> {
        let whole = text.lines().count();
        let mut lines = text.lines();
        let radix = match lines.next() {
            Some(MAGIC) => RADIX,
            Some(MAGIC_DECIMAL) => 10,
            _ => return Err("not the progress file of a dashu-ecpp proof".into()),
        };
        let mut progress = Progress::new(n.clone());
        for (i, line) in lines.enumerate() {
            if let Err(message) = progress.record(line, radix) {
                if i + 2 == whole && !text.ends_with('\n') {
                    break;
                }
                return Err(format!("line {}: {message}", i + 2));
            }
        }
        Ok(progress)
    }

    /// Takes the next line of the journal.
    fn record(&mut self, line: &str, radix: u32) -> Result<(), String> {
        let mut words = line.split_whitespace();
        match word(&mut words)? {
            "n" => {
                let n = number(&mut words, radix)?;
                if n != self.n {
                    return Err(format!("the journal is of another number: {n}"));
                }
                no_more(&mut words)
            }
            "seed" => {
                self.seed = Some(unsigned(&mut words)?);
                no_more(&mut words)
            }
            "attempt" => {
                self.attempt = unsigned(&mut words)? as u32;
                self.tdivexp = unsigned(&mut words)? as u32;
                self.pmax = Some(unsigned(&mut words)?).filter(|&pmax| pmax > 0);
                self.max_tries = unsigned(&mut words)? as usize;
                // the pool is larger: the descent goes on where it is
                self.sized = true;
                no_more(&mut words)
            }
            "backtracks" => {
                self.backtracks = unsigned(&mut words)? as usize;
                no_more(&mut words)
            }
            "down" => {
                let level = unsigned(&mut words)? as usize;
                let n = number(&mut words, radix)?;
                let d = word(&mut words)?.parse::<i64>().map_err(|_| "a malformed discriminant".to_string())?;
                let m = number(&mut words, radix)?;
                let q = number(&mut words, radix)?;
                let veven = match word(&mut words)? {
                    "even" => true,
                    "odd" => false,
                    _ => return Err("a malformed down line: the v is neither even nor odd".to_string()),
                };
                no_more(&mut words)?;
                if level > self.levels.len() {
                    return Err(format!("level {level} has no level above"));
                }
                // the level takes another candidate: what was below is gone
                self.levels.truncate(level + 1);
                self.steps.retain(|&below, _| below < level);
                let above = match level.checked_sub(1) {
                    Some(above) => self.levels[above].choice.as_ref().map(|choice| choice.q.clone()),
                    None => Some(self.n.clone()),
                };
                match above {
                    Some(expected) if n == expected => {}
                    Some(_) => return Err(format!("level {level} is of another number than the level above leads to")),
                    None => return Err(format!("level {level} has no candidate above")),
                }
                // the level keeps count of its candidates and of the numbers ruled out at it
                let (tries, excluded) = match level < self.levels.len() {
                    true => {
                        let old = self.levels.pop().expect("the level replaced");
                        (old.tries + 1, old.excluded)
                    }
                    false => (1, Vec::new()),
                };
                self.levels.push(ProgressLevel { n, choice: Some(Choice { d, m, q, veven }), tries, excluded });
                self.open = true;
                self.complete = false;
                Ok(())
            }
            "drop" => {
                let level = unsigned(&mut words)? as usize;
                let n = number(&mut words, radix)?;
                no_more(&mut words)?;
                // a level that took no candidate has no line of its own: its number is the q above
                let reached = match self.levels.get(level) {
                    Some(current) => current.n == n,
                    None => level == self.levels.len(),
                };
                let above = match level.checked_sub(1) {
                    Some(above) => self.levels.get(above).and_then(|level| level.choice.as_ref()).map(|choice| &choice.q),
                    None => Some(&self.n),
                };
                if !reached || above != Some(&n) {
                    return Err(format!("level {level} is of another number than the one dropped"));
                }
                self.levels.truncate(level);
                self.steps.retain(|&below, _| below < level);
                // ruled out at the level above, which keeps its ruled out numbers
                if let Some(above) = self.levels.last_mut() {
                    above.excluded.push(n);
                }
                self.open = false;
                self.complete = false;
                Ok(())
            }
            "end" => {
                let level = unsigned(&mut words)? as usize;
                no_more(&mut words)?;
                if level + 1 != self.levels.len() || self.levels[level].choice.is_none() {
                    return Err(format!("level {level} is not the last one with a candidate"));
                }
                self.open = false;
                self.complete = true;
                Ok(())
            }
            "step" => {
                let level = unsigned(&mut words)? as usize;
                let s = number(&mut words, radix)?;
                let w = signed(&mut words, radix)?;
                let curve = match word(&mut words)? {
                    "j" => Curve::J(signed(&mut words, radix)?),
                    "a" => {
                        let a = signed(&mut words, radix)?;
                        let b = signed(&mut words, radix)?;
                        Curve::Ab { a, b }
                    }
                    _ => return Err("a malformed step: the curve is neither j nor a, b".to_string()),
                };
                let t = number(&mut words, radix)?;
                no_more(&mut words)?;
                if self.levels.get(level).is_none_or(|current| current.choice.is_none()) {
                    return Err(format!("level {level} has no candidate"));
                }
                self.steps.insert(level, Step::Ec { s, w, curve, t });
                Ok(())
            }
            other => Err(format!("an unknown line: {other}")),
        }
    }
}

/// The progress file of a running proof ([`Progress`]).
#[derive(Debug)]
pub struct Journal {
    state: Mutex<JournalState>,
}

#[derive(Debug)]
struct JournalState {
    /// The file, open for appending; `None` once a write failed.
    file: Option<BufWriter<std::fs::File>>,
    /// The first error, after which nothing is written any more.
    failure: Option<String>,
    /// The radix of the numbers the file takes: 36 in the journals of
    /// version 3, 10 in those of version 2, which a journal gone on with
    /// keeps (a file of one version with the lines of the other does not
    /// read).
    radix: u8,
}

impl Journal {
    /// The journal of a proof of `n` in a new file: what was in `path` is
    /// replaced.
    pub fn create(n: &UBig, path: &Path) -> io::Result<Self> {
        let mut file = BufWriter::new(std::fs::File::create(path)?);
        writeln!(file, "{MAGIC}")?;
        writeln!(file, "n {}", n.in_radix(36))?;
        file.flush()?;
        Ok(Self::with(file, 36))
    }

    /// The journal of `path`, gone on with (it is the journal of the
    /// number, says [`Progress::read`]).  A last line that is not whole is
    /// cut.  A journal of version 2 goes on in decimal, as it was.
    pub fn resume(path: &Path) -> io::Result<Self> {
        let mut file = OpenOptions::new().read(true).write(true).open(path)?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;
        if !bytes.ends_with(b"\n") {
            let whole = bytes.iter().rposition(|&byte| byte == b'\n').map_or(0, |at| at + 1);
            file.set_len(whole as u64)?;
        }
        let radix = if bytes.starts_with(MAGIC.as_bytes()) { 36 } else { 10 };
        Ok(Self::with(BufWriter::new(file), radix))
    }

    fn with(file: BufWriter<std::fs::File>, radix: u8) -> Self {
        Self { state: Mutex::new(JournalState { file: Some(file), failure: None, radix }) }
    }

    /// The radix the journal's file takes its numbers in.
    fn radix(&self) -> u8 {
        self.state.lock().expect("not poisoned").radix
    }

    /// Writes the line, and nothing more after a failure.
    fn line(&self, line: std::fmt::Arguments<'_>) {
        let mut state = self.state.lock().expect("not poisoned");
        let Some(file) = &mut state.file else { return };
        if let Err(error) = writeln!(file, "{line}").and_then(|()| file.flush()) {
            state.failure = Some(error.to_string());
            state.file = None;
        }
    }

    /// The seed of the random choices of the realisation.
    pub fn seed(&self, seed: u64) {
        self.line(format_args!("seed {seed}"));
    }

    /// The pool is at its `attempt`-th size (0 to begin with, one more at
    /// each enlarging), with the trial division exponent of the chain, the
    /// largest prime asked for at the first size (`None` for the tuning's)
    /// and the bound on the candidates tried for one number.
    pub fn attempt(&self, attempt: u32, tdivexp: u32, pmax: Option<u64>, max_tries: usize) {
        self.line(format_args!("attempt {attempt} {tdivexp} {} {max_tries}", pmax.unwrap_or(0)));
    }

    /// How many levels the descent gives up on, one after the other, before
    /// a scan sees a larger pool ([`crate::downrun::BACKTRACKS`] when the
    /// journal has no such line).
    pub fn backtracks(&self, backtracks: usize) {
        self.line(format_args!("backtracks {backtracks}"));
    }

    /// The level `level`, of the number `n`, takes the candidate.
    pub fn down(&self, level: usize, n: &UBig, choice: &Choice) {
        let Choice { d, m, q, veven } = choice;
        let radix = self.radix();
        self.line(format_args!(
            "down {level} {} {d} {} {} {}",
            n.in_radix(radix),
            m.in_radix(radix),
            q.in_radix(radix),
            if *veven { "even" } else { "odd" }
        ));
    }

    /// The level `level`, of the number `n`, is given up: the number is
    /// ruled out at the level above.
    pub fn drop(&self, level: usize, n: &UBig) {
        self.line(format_args!("drop {level} {}", n.in_radix(self.radix())));
    }

    /// The chain is complete: the number of the level is a prime below 2^64.
    pub fn end(&self, level: usize) {
        self.line(format_args!("end {level}"));
    }

    /// The step that proves the level was realised.
    pub fn step(&self, level: usize, step: &Step) {
        let Step::Ec { s, w, curve, t } = step else { return };
        let radix = self.radix();
        let curve = match curve {
            Curve::J(j) => format!("j {}", j.in_radix(radix)),
            Curve::Ab { a, b } => format!("a {} {}", a.in_radix(radix), b.in_radix(radix)),
        };
        self.line(format_args!(
            "step {level} {} {} {curve} {}",
            s.in_radix(radix),
            w.in_radix(radix),
            t.in_radix(radix)
        ));
    }

    /// Why the journal stopped, when a write failed.
    pub fn failure(&self) -> Option<String> {
        self.state.lock().expect("not poisoned").failure.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn big(bytes: &[u8]) -> UBig {
        UBig::from_be_bytes(bytes)
    }

    /// A number as the journal of version 3 writes it.
    fn r(n: &UBig) -> String {
        format!("{}", n.in_radix(36))
    }

    /// A journal as a proof of 10^30 + 7 would write it.
    fn text() -> String {
        let n = UBig::from(10u8).pow(30) + UBig::from(7u8);
        let (a, b, c) = (big(&[1, 2, 3]), big(&[4, 5]), UBig::from(991u32));
        let mut journal = String::new();
        let mut write = |line: String| {
            journal.push_str(&line);
            journal.push('\n');
        };
        write(MAGIC.to_string());
        write(format!("n {}", r(&n)));
        write("seed 11".into());
        write("attempt 0 21 0 16".into());
        write(format!("down 0 {} -23 {} {} odd", r(&n), r(&a), r(&b)));
        write(format!("down 1 {} -47 {} {} even", r(&b), r(&b), r(&c)));
        write(format!("down 2 {} -3 {} {} even", r(&c), r(&a), r(&a)));
        // the step of level 1 did not work out: another candidate at level 1
        write(format!("drop 2 {}", r(&c)));
        write(format!("down 1 {} -71 {} {} even", r(&b), r(&a), r(&a)));
        write(format!("step 1 {} -5 j {} {}", r(&a), r(&b), r(&c)));
        write(format!("step 0 {} 7 a {} {} {}", r(&b), r(&a), r(&c), r(&c)));
        write("end 1".into());
        journal
    }

    #[test]
    fn a_journal_reads_back() {
        let (a, b, c) = (big(&[1, 2, 3]), big(&[4, 5]), UBig::from(991u32));
        let n = UBig::from(10u8).pow(30) + UBig::from(7u8);
        let progress = Progress::read(&text(), &n).unwrap();
        assert_eq!(progress.n, n);
        assert_eq!((progress.attempt, progress.tdivexp, progress.pmax, progress.max_tries, progress.seed), (0, 21, None, 16, Some(11)));
        // the levels given up on: the default when the journal does not say
        assert_eq!(progress.backtracks, crate::downrun::BACKTRACKS);
        let whole = Progress::read(&format!("{}backtracks 0\n", text()), &n).unwrap();
        assert_eq!((whole.backtracks, whole.attempt, whole.levels.len(), whole.steps.len()), (0, 0, 2, 2));
        assert!(Progress::read(&format!("{}backtracks 2 3\n", text()), &n).unwrap_err().ends_with("a number too many: 3"));
        assert!(progress.complete && !progress.open);
        let choice = |d: i64, m: &UBig, q: &UBig, veven| Some(Choice { d, m: m.clone(), q: q.clone(), veven });
        assert_eq!(
            progress.levels,
            [
                ProgressLevel { n: n.clone(), choice: choice(-23, &a, &b, false), tries: 1, excluded: Vec::new() },
                ProgressLevel { n: b.clone(), choice: choice(-71, &a, &a, true), tries: 2, excluded: vec![c.clone()] }
            ]
        );
        let step = |s: &UBig, w: i64, curve: Curve, t: &UBig| Step::Ec { s: s.clone(), w: IBig::from(w), curve, t: t.clone() };
        assert_eq!(
            progress.steps,
            [
                (0, step(&b, 7, Curve::Ab { a: a.as_ibig().clone(), b: c.as_ibig().clone() }, &c)),
                (1, step(&a, -5, Curve::J(b.as_ibig().clone()), &c))
            ].into_iter().collect()
        );
        // written by the journal, the same is read
        let dir = std::env::temp_dir().join(format!("dashu-ecpp-journal-{}", std::process::id()));
        let path = &dir.join("proof");
        std::fs::create_dir_all(&dir).unwrap();
        let journal = Journal::create(&n, path).unwrap();
        journal.seed(11);
        journal.attempt(0, 21, None, 16);
        journal.down(0, &n, &Choice { d: -23, m: a.clone(), q: b.clone(), veven: false });
        journal.down(1, &b, &Choice { d: -47, m: b.clone(), q: c.clone(), veven: true });
        journal.down(2, &c, &Choice { d: -3, m: a.clone(), q: a.clone(), veven: true });
        journal.drop(2, &c);
        journal.down(1, &b, &Choice { d: -71, m: a.clone(), q: a.clone(), veven: true });
        journal.step(1, &step(&a, -5, Curve::J(b.as_ibig().clone()), &c));
        journal.step(0, &step(&b, 7, Curve::Ab { a: a.as_ibig().clone(), b: c.as_ibig().clone() }, &c));
        journal.end(1);
        assert_eq!(journal.failure(), None);
        let read = std::fs::read_to_string(path).unwrap();
        assert_eq!(read, text());
        assert_eq!(Progress::load(path, &n).unwrap(), Some(progress.clone()));
        // the files of the first version, whose `attempt` started the descent over, are not read
        assert!(Progress::read(&text().replace("progress 3", "progress 1"), &n).is_err());
        // gone on with: a step of another curve, and the end of the chain taken back
        let journal = Journal::resume(path).unwrap();
        journal.drop(1, &b);
        assert_eq!(journal.failure(), None);
        let progress = Progress::load(path, &n).unwrap().unwrap();
        assert_eq!(progress.levels.len(), 1);
        assert_eq!(progress.levels[0].excluded.as_slice(), std::slice::from_ref(&b));
        // the step of the first level is worth as much as before
        assert!(progress.steps.contains_key(&0) && progress.steps.len() == 1 && !progress.complete && !progress.open);
        assert_eq!(Progress::load(path, &(n.clone() + UBig::from(2u8))).unwrap_err().to_string(), "line 2: the journal is of another number: 1000000000000000000000000000007");
        // a partial line that says a wider number is cut all the same
        let whole = std::fs::read(path).unwrap();
        std::fs::write(path, [&whole[..], &format!("down 1 {}", r(&b)).into_bytes()].concat()).unwrap();
        assert_eq!(Progress::load(path, &n).unwrap(), Some(progress));
        let _ = Journal::resume(path).unwrap();
        assert_eq!(std::fs::read(path).unwrap(), whole);
        // damaged: a line that makes no sense is refused
        for damaged in [
            format!("{MAGIC}\nn {}\ndown 1 {} -23 1 2 even\n", r(&n), r(&n)),
            format!("{MAGIC}\nn {}\ndown 0 {} -23 4 5 odd\nend 1\n", r(&n), r(&n)),
            format!("{MAGIC}\nn {}\n", r(&(n.clone() + UBig::ONE))),
            format!("{MAGIC}\nn {}\nstep 0 1 2 j 3 4\n", r(&n)),
            format!("{MAGIC}\nn {}\ndown 0 {} -23 4 5 odd\nstep 0 1 2 q 3 4\n", r(&n), r(&n)),
        ] {
            assert!(Progress::read(&damaged, &n).is_err(), "{damaged}");
        }
        // a level that took no candidate is dropped all the same: the descent
        // went on below the last level and found nothing there
        let progress = Progress::read(&format!("{}down 2 {} -3 {} {} even\nend 2\n", text(), r(&a), r(&a), r(&c)), &n).unwrap();
        assert!(progress.complete && progress.levels.len() == 3);
        let progress = Progress::read(&format!("{}drop 2 {}\n", text(), r(&a)), &n).unwrap();
        assert!(!progress.complete && !progress.open && progress.levels.len() == 2);
        assert_eq!(progress.levels[1].excluded, [c.clone(), a.clone()]);
        // of another number than the level above leads to
        assert!(Progress::read(&format!("{}drop 2 {}\n", text(), r(&big(&[4, 5]))), &n).is_err());
        assert!(Progress::read(&format!("{MAGIC}\nn {}\ndrop 0 {}\n", r(&n), r(&n)), &n).is_ok());
        // cut before its line about the pool: it says nothing, and is as if there were none
        for cut in [format!("{MAGIC}\nn {}\n", r(&n)), format!("{MAGIC}\nn {}\nseed 11\n", r(&n))] {
            std::fs::write(path, &cut).unwrap();
            assert_eq!(Progress::load(path, &n).unwrap(), None, "{cut}");
            let progress = Progress::read(&cut, &n).unwrap();
            assert!(progress.levels.is_empty() && progress.steps.is_empty() && !progress.complete);
        }
        // a larger pool: the descent goes on where it is, the levels and the steps stay
        let progress = Progress::read(&format!("{}attempt 2 21 0 16\n", text()), &n).unwrap();
        assert_eq!((progress.attempt, progress.tdivexp, progress.pmax, progress.max_tries), (2, 21, None, 16));
        assert!(progress.complete && !progress.open);
        assert_eq!(progress.levels, Progress::read(&text(), &n).unwrap().levels);
        assert_eq!(progress.steps.len(), 2);
        // written by the journal, as a descent that enlarges the pool at its fourth level does
        let journal = Journal::create(&n, path).unwrap();
        journal.attempt(0, 21, None, 16);
        journal.down(0, &n, &Choice { d: -23, m: a.clone(), q: b.clone(), veven: false });
        journal.attempt(1, 21, None, 16);
        journal.down(1, &b, &Choice { d: -47, m: b.clone(), q: c.clone(), veven: true });
        assert_eq!(journal.failure(), None);
        let progress = Progress::load(path, &n).unwrap().unwrap();
        assert_eq!((progress.attempt, progress.levels.len()), (1, 2));
        assert!(progress.open && !progress.complete && progress.levels.iter().all(|level| level.tries == 1));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The journals of version 2, everything in decimal, are still read.
    #[test]
    fn a_decimal_journal_reads_back() {
        let n = UBig::from(10u8).pow(30) + UBig::from(7u8);
        let (a, b, c) = (big(&[1, 2, 3]), big(&[4, 5]), UBig::from(991u32));
        let mut journal = String::new();
        let mut write = |line: String| {
            journal.push_str(&line);
            journal.push('\n');
        };
        write(MAGIC_DECIMAL.to_string());
        write(format!("n {n}"));
        write("seed 11".into());
        write("attempt 0 21 0 16".into());
        write(format!("down 0 {n} -23 {a} {b} odd"));
        write(format!("down 1 {b} -47 {b} {c} even"));
        write(format!("step 0 {b} 7 a {a} {c} {c}"));
        write("end 1".into());
        let progress = Progress::read(&journal, &n).unwrap();
        assert_eq!(progress.levels.len(), 2);
        assert_eq!(progress.steps.len(), 1);
        assert!(progress.complete && !progress.open);
        // radix 36 digits in a file of version 2 are refused: there they are decimal
        assert!(Progress::read(&journal.replace("progress 2", "progress 3"), &n).is_err());
        // gone on with, a journal of version 2 stays decimal
        let dir = std::env::temp_dir().join(format!("dashu-ecpp-journal-2-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = &dir.join("proof");
        std::fs::write(path, &journal).unwrap();
        let journal = Journal::resume(path).unwrap();
        journal.drop(1, &b);
        assert_eq!(journal.failure(), None);
        let text = std::fs::read_to_string(path).unwrap();
        assert!(text.ends_with(&format!("drop 1 {b}\n")));
        assert_eq!(Progress::read(&text, &n).unwrap().levels.len(), 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
