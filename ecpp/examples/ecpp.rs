//! Prove and verify on the command line.
//!
//! ```text
//! cargo run --release --example ecpp -- prove [--threads N] [--engine auto|cpu|gpu[N]] [--schedule auto|two-phase|alternating] [--seed S] [--tdivexp E] [--backtracks N] [--cache-dir DIR] [--progress FILE] [--log FILE] [--verbose] [--no-progress] [--out FILE] NUMBER
//! cargo run --release --example ecpp -- descend [--threads N] [--engine auto|cpu|gpu[N]] [--tdivexp E] [--backtracks N] [--cache-dir DIR] [--progress FILE] [--log FILE] [--verbose] [--no-progress] NUMBER
//! cargo run --release --example ecpp -- verify [--threads N] [--engine auto|cpu|gpu[N]] [--log FILE] FILE
//! cargo run --release --example ecpp -- is-prime [--threads N] [--engine auto|cpu|gpu[N]] [--seed S] [--tdivexp E] [--backtracks N] [--cache-dir DIR] NUMBER
//! ```
//!
//! A number is decimal, or hexadecimal with a `0x` prefix.  `prove` writes
//! the certificate in Primo's `Format=4` to `FILE` (`-` for the standard
//! output, the default), then reads it back and parses it: the format has
//! to stand and the file has to say what the proof said, or the files are
//! taken back and the exit is 1.  The mathematics itself the proof verified
//! already; how far that is to be trusted is what the third parties are
//! for — `verify` here, Primo (`Menu > Verify`), and the `primecertisvalid`
//! of PARI/GP and the `ecpp-check` of CM on the gp file.
//! The certificate says what the proof was and what it ran on: the running
//! times in the `[Running Times (Wall-Clock)]` section, the engine with its
//! GPU, the processor and the threads in `[Comments]`.
//! The same certificate goes to `FILE` with the extension `gp` instead, as
//! the vector of a `primecert` of PARI/GP: `primecertisvalid` of PARI/GP
//! and the `ecpp-check` of CM take it.
//! With `--cache-dir DIR` the class polynomial data are kept in `DIR`
//! between the proofs, where the next ones find them.
//!
//! `--engine` picks what multiplies the points of the steps: `cpu`;
//! `gpu` or `gpuN`, the GPU number N, with a build that has the `gpu`
//! feature; `auto` (the default), the first GPU for a number of 3000 bits
//! or more when the build has the feature and there is a GPU, and the CPU
//! otherwise (the log says which was taken).  `--schedule` says when the steps are realised: in a second
//! phase after the descent (`two-phase`), or each one as soon as the descent
//! settles its level, on the threads the descent leaves (`alternating`);
//! `auto` (the default) alternates from 2048 bits on, on two threads at
//! least.
//!
//! While a proof runs, a line on the terminal says where it is, when the
//! standard error is a terminal; `--no-progress` does without it.
//! `--log FILE` writes what the proof did to `FILE`, a record a line with
//! the time of every level and phase, under a header that says the version
//! and the commit of the build; by default the log of `prove` goes
//! beside the file of `--out`, with the extension `log`, and `--log` names
//! another file.  `log FILE` reads a log back, the run, the phases and the
//! levels of the descent in a table.  `--version` says the version and the
//! commit of the binary.  `--verbose` reports on the standard
//! error line by line instead (every step, the times of the phases).
//!
//! With `--progress FILE` a proof keeps its progress in `FILE`: started
//! again on the same number, it goes on with the descent and with the steps
//! the file does not have yet.  `descend` runs the first phase alone, the
//! search for the chain, and prints the chain; `prove --progress FILE`
//! then realises it.  The descent does not depend on the seed: `--seed`
//! fixes the seed of the realisation the first time a proof goes on with
//! the file, and the runs after that take it from the file.
//! The file has to be removed for a proof from scratch.
//! The exit code is 0 for a prime, 1 for a composite or an invalid
//! certificate, and 2 for a wrong command line.

use std::fmt::Write as _;
use std::time::Instant;

use dashu_base::BitTest as _;
use dashu_ecpp::{descend, open_engine, prove, prove_with_stats, verify_timed_in, Certificate, EngineChoice, Params, PrimoInfo, PrimoTimes, ProveOptions, ProofStats, Schedule, COMMIT, VERSION};
use dashu_int::UBig;

const USAGE: &str = "usage:
  ecpp prove [--threads N] [--engine auto|cpu|gpu[N]] [--schedule auto|two-phase|alternating] [--seed S] [--tdivexp E] [--backtracks N] [--cache-dir DIR] [--progress FILE] [--log FILE] [--verbose] [--no-progress] [--out FILE] NUMBER
  ecpp descend [--threads N] [--engine auto|cpu|gpu[N]] [--tdivexp E] [--backtracks N] [--cache-dir DIR] [--progress FILE] [--log FILE] [--verbose] [--no-progress] NUMBER
  ecpp verify [--threads N] [--log FILE] FILE
  ecpp is-prime [--threads N] [--engine auto|cpu|gpu[N]] [--seed S] [--tdivexp E] [--backtracks N] [--cache-dir DIR] NUMBER
  ecpp log FILE
  ecpp --version
numbers are decimal, or hexadecimal with a 0x prefix";

/// What the command line says besides the command.
#[derive(Default)]
struct Options {
    threads: Option<usize>,
    engine: EngineChoice,
    seed: Option<u64>,
    tdivexp: Option<u32>,
    backtracks: Option<usize>,
    cache_dir: Option<std::path::PathBuf>,
    progress: Option<std::path::PathBuf>,
    log: Option<std::path::PathBuf>,
    schedule: Schedule,
    verbose: bool,
    no_progress: bool,
    out: Option<String>,
    positional: Vec<String>,
}

impl Options {
    fn threads(&self) -> usize {
        self.threads.unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
    }
}

fn parse(args: &[String]) -> Result<Options, String> {
    let mut options = Options::default();
    let mut i = 0;
    while i < args.len() {
        // the value of an option: the next argument, unless that is one too
        let value = || args.get(i + 1).filter(|value| !value.starts_with("--")).map(String::as_str).ok_or_else(|| format!("{} needs a value", args[i]));
        match args[i].as_str() {
            "--threads" => {
                options.threads = Some(value()?.parse().ok().filter(|&n| n > 0).ok_or("--threads needs a positive number")?);
                i += 2;
            }
            "--engine" => {
                options.engine = EngineChoice::parse(value()?).ok_or("--engine needs auto, cpu, gpu or gpuN")?;
                i += 2;
            }
            "--schedule" => {
                options.schedule = Schedule::parse(value()?).ok_or("--schedule needs auto, two-phase or alternating")?;
                i += 2;
            }
            "--log" => {
                options.log = Some(value()?.into());
                i += 2;
            }
            "--verbose" => {
                options.verbose = true;
                i += 1;
            }
            "--no-progress" => {
                options.no_progress = true;
                i += 1;
            }
            "--seed" => {
                options.seed = Some(value()?.parse().map_err(|_| "--seed needs a number")?);
                i += 2;
            }
            "--tdivexp" => {
                options.tdivexp = Some(value()?.parse().map_err(|_| "--tdivexp needs a number")?);
                i += 2;
            }
            "--backtracks" => {
                options.backtracks = Some(value()?.parse().map_err(|_| "--backtracks needs a number")?);
                i += 2;
            }
            "--cache-dir" => {
                options.cache_dir = Some(value()?.into());
                i += 2;
            }
            "--progress" => {
                options.progress = Some(value()?.into());
                i += 2;
            }
            "--out" => {
                options.out = Some(value()?.to_string());
                i += 2;
            }
            other if other.starts_with("--") => return Err(format!("unknown option {other}")),
            other => {
                options.positional.push(other.to_string());
                i += 1;
            }
        }
    }
    Ok(options)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().is_some_and(|first| first == "--version") {
        println!("dashu-ecpp {VERSION} commit {COMMIT}");
        return;
    }
    let Some(command) = args.first().cloned() else {
        usage("no command");
    };
    let options = parse(&args[1..]).unwrap_or_else(|message| usage(&message));
    let one = |what: &str| -> String {
        match options.positional.as_slice() {
            [only] => only.clone(),
            _ => usage(&format!("{what} needs one argument")),
        }
    };
    match command.as_str() {
        "prove" => {
            let n = number(&one("prove"));
            let start = Instant::now();
            // the log goes beside the certificate, unless --log names a file
            let log = options.log.clone().or_else(|| {
                options.out.as_deref().filter(|out| *out != "-").map(|out| std::path::Path::new(out).with_extension("log"))
            });
            let prove_options = ProveOptions {
                threads: options.threads,
                engine: options.engine.clone(),
                schedule: options.schedule,
                seed: options.seed,
                log,
                verbose: options.verbose,
                progress_bar: !options.no_progress,
                params: Params { tdivexp: options.tdivexp, backtracks: options.backtracks.unwrap_or_else(|| Params::default().backtracks), ..Default::default() },
                cache_dir: options.cache_dir.clone(),
                progress: options.progress.clone(),
            };
            let (certificate, stats) = match prove_with_stats(&n, &prove_options) {
                Ok(proved) => proved,
                Err(error) => {
                    eprintln!("ecpp: {error}");
                    std::process::exit(1);
                }
            };
            let proved = start.elapsed();
            // the certificate goes out before it is checked again: the proof
            // verified it already, and the second check, which almost never
            // fails, takes the files back when it does
            let pari = certificate.to_pari();
            // what the proof was and what it ran on, as Primo has it
            let info = PrimoInfo {
                comments: vec![hardware_comment(&stats, cpu_model().as_deref())],
                times: Some(PrimoTimes { first_phase: stats.descent, second_phase: stats.realisation, total: stats.total }),
                ..Default::default()
            };
            let mut primo = String::new();
            certificate.write_primo(&mut primo, &info);
            match options.out.as_deref().filter(|out| *out != "-") {
                Some(path) => {
                    if let Err(error) = std::fs::write(path, &primo) {
                        usage(&format!("{path}: {error}"));
                    }
                    match pari.as_ref() {
                        // the same certificate with the extension gp, for the
                        // verification of PARI/GP and of CM's ecpp-check
                        Some(pari) => {
                            let pari_path = std::path::Path::new(path).with_extension("gp");
                            if let Err(error) = std::fs::write(&pari_path, pari) {
                                eprintln!("ecpp: {}: {error}", pari_path.display());
                            } else {
                                eprintln!("ecpp: the primecert vector of PARI/GP: {}", pari_path.display());
                            }
                        }
                        None => eprintln!("ecpp: no primecert vector for a certificate with an N-1 or an N+1 step"),
                    }
                }
                None => print!("{primo}"),
            }
            let start = Instant::now();
            // the file is read back and parsed: the format has to stand, and
            // it has to say what the proof said.  The mathematics itself the
            // proof verified already; how far that is to be trusted is what
            // the third parties are for — `verify` here, Primo, PARI/GP and
            // CM's ecpp-check, which the gp file is written for.
            let mut failure = None;
            match options.out.as_deref().filter(|out| *out != "-") {
                Some(path) => match std::fs::read_to_string(path) {
                    Ok(text) => match Certificate::from_primo(&text) {
                        // the file has to be, byte for byte, what was written,
                        // and to parse to the number proved
                        Ok(read) if text == primo && read.n == n => {}
                        Ok(_) => failure = Some(format!("{path}: it does not read back as what was proved")),
                        Err(error) => failure = Some(format!("{path}: {error}")),
                    },
                    Err(error) => failure = Some(format!("{path}: {error}")),
                },
                None => {
                    if let Err(error) = Certificate::from_primo(&primo) {
                        failure = Some(format!("the certificate printed does not parse: {error}"));
                    }
                }
            }
            if let Some(message) = failure {
                // a certificate that does not read back is not left behind
                if let Some(path) = options.out.as_deref().filter(|out| *out != "-") {
                    let _ = std::fs::remove_file(path);
                    if let Some(gp) = pari.as_ref().map(|_| std::path::Path::new(path).with_extension("gp")) {
                        let _ = std::fs::remove_file(&gp);
                        eprintln!("ecpp: {message}; {path} and {} are taken back", gp.display());
                    } else {
                        eprintln!("ecpp: {message}; {path} is taken back");
                    }
                } else {
                    eprintln!("ecpp: {message}");
                }
                std::process::exit(1);
            }
            eprintln!("ecpp: {} bits, {} steps, proved in {proved:.2?} with the {} engine, the file read back in {:.2?}", n.bit_len(), certificate.steps.len(), stats.engine, start.elapsed());
        }
        "descend" => {
            let n = number(&one("descend"));
            let Some(file) = options.progress.as_deref() else {
                usage("descend needs --progress FILE, where the descent is kept for prove");
            };
            let start = Instant::now();
            let prove_options = ProveOptions {
                threads: options.threads,
                engine: options.engine.clone(),
                params: Params { tdivexp: options.tdivexp, backtracks: options.backtracks.unwrap_or_else(|| Params::default().backtracks), ..Default::default() },
                cache_dir: options.cache_dir.clone(),
                progress: Some(file.to_path_buf()),
                log: options.log.clone(),
                verbose: options.verbose,
                progress_bar: !options.no_progress,
                ..Default::default()
            };
            let progress = match descend(&n, &prove_options) {
                Ok(progress) => progress,
                Err(error) => {
                    eprintln!("ecpp: {error}");
                    std::process::exit(1);
                }
            };
            // the chain, number by number
            let mut number = n.clone();
            for (level, saved) in progress.levels.iter().enumerate() {
                if let Some(choice) = &saved.choice {
                    let classes = dashu_quadratic::reduced_forms(choice.d).len();
                    eprintln!(
                        "ecpp: {}: {} bits -> {} bits, D = {} (h = {classes}), v {}",
                        level + 1,
                        number.bit_len(),
                        choice.q.bit_len(),
                        choice.d,
                        if choice.veven { "even" } else { "odd" }
                    );
                    number = choice.q.clone();
                }
            }
            let Some(last) = progress.levels.last().filter(|_| progress.complete) else {
                eprintln!("ecpp: the descent is not through");
                std::process::exit(1);
            };
            eprintln!(
                "ecpp: {} bits: {} levels, down to {} bits; {:.2?}; {} in {}",
                n.bit_len(),
                progress.levels.len(),
                last.choice.as_ref().map_or(0, |choice| choice.q.bit_len()),
                start.elapsed(),
                progress.steps.len(),
                file.display()
            );
        }
        "verify" => {
            let file = one("verify");
            let text = std::fs::read_to_string(&file).unwrap_or_else(|error| usage(&format!("{file}: {error}")));
            let certificate = Certificate::from_primo(&text).unwrap_or_else(|error| {
                eprintln!("ecpp: {file}: {error}");
                std::process::exit(1);
            });
            let start = Instant::now();
            // the elliptic-curve steps of a long certificate ride the
            // engine's batches of order checks (`--engine`, auto by default)
            let engine = match &options.engine {
                EngineChoice::Cpu => None,
                choice => Some(open_engine(choice, certificate.n.bit_len())),
            };
            let (result, timings) = verify_timed_in(
                &certificate.n,
                &certificate,
                options.threads(),
                engine.as_deref(),
                &|_, _, _| {},
            );
            // the per-step timings go to the file of --log, the lines the
            // proof's log keeps; the terminal has the summary only
            if let Some(log) = &options.log {
                let written = std::fs::File::create(log)
                    .map(|file| {
                        use std::io::Write as _;
                        let mut out = std::io::BufWriter::new(file);
                        for timing in &timings {
                            writeln!(out, "vstep={} kind={} bits={} ms={}", timing.index, timing.kind, timing.bits, timing.ms).ok();
                        }
                        writeln!(out, "steps={} ms={:.1}", timings.len(), start.elapsed().as_secs_f64() * 1e3).ok();
                    })
                    .unwrap_or_else(|error| usage(&format!("{log:?}: {error}")));
                written
            }
            match result {
                Ok(()) => {
                    eprintln!("ecpp: {} bits certified prime in {:.2?}", certificate.n.bit_len(), start.elapsed());
                    let ec = timings.iter().filter(|t| t.kind == "ec").count();
                    let n1 = timings.iter().filter(|t| t.kind == "n-1").count();
                    let np1 = timings.iter().filter(|t| t.kind == "n+1").count();
                    if let Some(slowest) = timings.iter().max_by_key(|t| t.ms) {
                        eprintln!(
                            "ecpp: the steps: ec={ec} n-1={n1} n+1={np1}; the slowest: step {} of {} bits in {} ms",
                            slowest.index, slowest.bits, slowest.ms
                        );
                    }
                }
                Err(error) => {
                    eprintln!("ecpp: {error}");
                    std::process::exit(1);
                }
            }
        }
        "is-prime" => {
            let n = number(&one("is-prime"));
            let start = Instant::now();
            let prove_options = ProveOptions {
                threads: options.threads,
                engine: options.engine.clone(),
                seed: options.seed,
                params: Params { tdivexp: options.tdivexp, backtracks: options.backtracks.unwrap_or_else(|| Params::default().backtracks), ..Default::default() },
                cache_dir: options.cache_dir,
                ..Default::default()
            };
            match prove(&n, &prove_options) {
                Ok(_) => eprintln!("prime ({:.2?})", start.elapsed()),
                Err(error) => {
                    eprintln!("{error} ({:.2?})", start.elapsed());
                    std::process::exit(1);
                }
            }
        }
        "log" => log_view(&one("log")),
        other => usage(&format!("unknown command {other}")),
    }
}

/// A number of the command line: decimal, or hexadecimal with a `0x` prefix.
fn number(text: &str) -> UBig {
    let (radix, digits) = match text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
        Some(digits) => (16, digits),
        None => (10, text),
    };
    UBig::from_str_radix(digits, radix).unwrap_or_else(|_| usage(&format!("not a number: {text}")))
}

/// The line the `[Comments]` of a certificate says the hardware with: the
/// engine that was taken, its GPU, the processor, the threads.
fn hardware_comment(stats: &ProofStats, cpu: Option<&str>) -> String {
    let mut line = format!("Engine={}", stats.engine);
    if let Some(device) = &stats.device {
        let _ = write!(line, " ({device})");
    }
    if let Some(cpu) = cpu {
        let _ = write!(line, ", {cpu}");
    }
    let _ = write!(line, ", {} threads", stats.threads);
    line
}

/// The model name of the processor (`/proc/cpuinfo`, Linux); `None`
/// elsewhere, or when the file cannot be read.
fn cpu_model() -> Option<String> {
    if !cfg!(target_os = "linux") {
        return None;
    }
    let text = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    text.lines()
        .find_map(|line| line.split_once(':').filter(|(key, _)| key.trim() == "model name").map(|(_, value)| value.trim().to_string()))
}

/// The value of `key` in a record of the log, the fields of which are
/// `key=value` pairs.
fn field<'a>(fields: &'a [(String, String)], key: &str) -> Option<&'a str> {
    fields.iter().find(|(name, _)| name == key).map(|(_, value)| value.as_str())
}

/// A log of a proof, read again: the run, the times of the phases and of the
/// jobs, and the descent level by level, in a table.
fn log_view(path: &str) {
    let text = std::fs::read_to_string(path).unwrap_or_else(|error| usage(&format!("{path}: {error}")));
    let mut version = String::new();
    let mut commit = String::new();
    let mut unix_time = String::new();
    // the first record, what the proof ran with
    let mut run: Vec<(String, String)> = Vec::new();
    // a record a level of the descent
    let mut levels: Vec<Vec<(String, String)>> = Vec::new();
    let (mut drops, mut kept, mut enlarges) = (0usize, 0usize, 0usize);
    let (mut jobs, mut ready, mut failed, mut stale) = (0usize, 0usize, 0usize, 0usize);
    let mut jobs_ms = 0.0f64;
    let (mut checks, mut check_lines) = (0usize, 0usize);
    let mut checks_ms = 0.0f64;
    let mut steps = 0usize;
    let mut bpsw_ms = String::new();
    let mut taken = String::new();
    let (mut lost_ms, mut estimates) = (0.0f64, Vec::<(f64, f64)>::new());
    let mut pool = [const { String::new() }; 3]; // pool_ms, classes_ms, table_ms
    // the records under the `# summary` comment
    let mut summary: Vec<(String, String)> = Vec::new();
    let mut in_summary = false;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix('#') {
            if rest.contains("summary") {
                in_summary = true;
            } else if let Some(rest) = rest.trim_start().strip_prefix("dashu-ecpp") {
                let mut words = rest.split_whitespace();
                version = words.next().unwrap_or_default().to_string();
                for word in words {
                    if let Some(hash) = word.strip_prefix("commit=") {
                        commit = hash.to_string();
                    } else if let Some(time) = word.strip_prefix("unix_time=") {
                        unix_time = time.to_string();
                    }
                }
            }
            continue;
        }
        // a word without an = continues the value before it (`outcome=4 steps`)
        let mut fields: Vec<(String, String)> = Vec::new();
        for word in line.split_whitespace() {
            match word.split_once('=') {
                Some((key, value)) => fields.push((key.to_string(), value.to_string())),
                None => {
                    if let Some(last) = fields.last_mut() {
                        last.1.push(' ');
                        last.1.push_str(word);
                    }
                }
            }
        }
        if in_summary {
            summary.extend(fields.into_iter().filter(|(key, _)| key != "t"));
            continue;
        }
        let kind = fields.iter().find(|(key, _)| key != "t").map(|(key, _)| key.as_str());
        match kind {
            Some("level") => {
                // the estimate of the time left, and when it was made
                if let (Some(t), Some(eta)) = (field(&fields, "t"), field(&fields, "eta_ms").and_then(|eta| eta.parse().ok())) {
                    estimates.push((t.trim_end_matches("ms").parse().unwrap_or(0.0), eta));
                }
                levels.push(fields.into_iter().filter(|(key, _)| key != "t").collect());
            }
            Some("job") => {
                jobs += 1;
                match field(&fields, "outcome") {
                    Some("Ready") => ready += 1,
                    Some("Failed") => failed += 1,
                    Some("Stale") => stale += 1,
                    _ => {}
                }
                jobs_ms += field(&fields, "lucas_ms").and_then(|ms| ms.parse().ok()).unwrap_or(0.0);
                jobs_ms += field(&fields, "prepare_ms").and_then(|ms| ms.parse().ok()).unwrap_or(0.0);
            }
            Some("order_checks") => {
                checks += field(&fields, "order_checks").and_then(|n| n.parse().ok()).unwrap_or(0);
                checks_ms += field(&fields, "order_check_ms").and_then(|ms| ms.parse().ok()).unwrap_or(0.0);
                check_lines += 1;
            }
            Some("step") => steps += 1,
            Some("drop") => {
                drops += 1;
                lost_ms += field(&fields, "lost_ms").and_then(|ms| ms.parse().ok()).unwrap_or(0.0);
            }
            Some("engine_taken") => taken = field(&fields, "engine_taken").unwrap_or_default().to_string(),
            Some("kept") => kept += 1,
            Some("enlarge") => enlarges += 1,
            Some("pool_ms") => {
                pool = ["pool_ms", "classes_ms", "table_ms"].map(|key| field(&fields, key).unwrap_or_default().to_string())
            }
            Some("bpsw_ms") => bpsw_ms = field(&fields, "bpsw_ms").unwrap_or_default().to_string(),
            _ => {
                if run.is_empty() && field(&fields, "bits").is_some() {
                    run = fields.into_iter().filter(|(key, _)| key != "t").collect();
                }
            }
        }
    }

    let of = |key: &str| field(&run, key).unwrap_or("-");
    let sum = |key: &str| field(&summary, key).unwrap_or("-");
    let steps = steps.to_string();
    let level_count = levels.len().to_string();
    let commit_note = if commit.is_empty() { String::new() } else { format!("commit {commit}, ") };
    println!("dashu-ecpp {version}, {commit_note}unix time {unix_time}");
    let taken = if taken.is_empty() { String::new() } else { format!(" (taken: {taken})") };
    println!(
        "{} bits, {} threads, engine {}{}, schedule {}, seed {}, tdiv {}, pmax {}, max tries {}, backtracks {}",
        of("bits"), of("threads"), of("engine"), taken, of("schedule"), of("seed"), of("tdivexp"), of("pmax"), of("max_tries"), of("backtracks")
    );
    println!();
    let lost = if lost_ms > 0.0 { format!(" ({lost_ms:.0}ms lost)") } else { String::new() };
    println!(
        "descent {}ms: {} levels, {} dropped{}, {} enlarged, {} kept from a file",
        sum("descent_ms"), field(&summary, "levels").unwrap_or(&level_count), drops, lost, enlarges, kept
    );
    // what the scans that found nothing did (logs since the drop lines say so)
    if sum("lost_scans") != "-" {
        println!(
            "  their scans: {} tests, {} roots; rounds {}ms, roots {}ms, trees {}ms, cornacchia {}ms",
            sum("lost_tests"), sum("lost_roots"), sum("lost_rounds_ms"), sum("lost_roots_ms"), sum("lost_trees_ms"), sum("lost_cornacchia_ms")
        );
    }
    println!(
        "realise {}ms: {} jobs ({} ready, {} failed, {} stale), {} order checks in {:.1}ms, lucas and prepare {:.1}ms",
        sum("realise_ms"), jobs, ready, failed, stale, checks, checks_ms, jobs_ms
    );
    println!("verify {}ms: {} steps", sum("verify_ms"), field(&summary, "verify").unwrap_or(&steps));
    println!(
        "outside {}ms: bpsw {}ms, class pool {}ms (classes {}ms, tables {}ms)",
        sum("outside_ms"), bpsw_ms, pool[0], pool[1], pool[2]
    );
    println!("total {}ms: {}", sum("total_ms"), sum("outcome"));
    // what the estimate said of the time left, against what there was left
    if let Ok(total) = sum("total_ms").parse::<f64>() {
        let points: Vec<String> = [10, 25, 50, 75, 90]
            .into_iter()
            .filter_map(|part| {
                let (t, eta) = estimates.iter().find(|(t, _)| *t >= total * f64::from(part) / 100.0)?;
                Some(format!("{part}%: {:+.0}%", 100.0 * (eta - (total - t)) / (total - t)))
            })
            .collect();
        if !points.is_empty() {
            println!("eta against the time left, at {} of the proof: {}", points.len().checked_sub(1).map_or("", |_| "10, 25, 50, 75, 90 per cent"), points.join(", "));
        }
    }

    if levels.is_empty() {
        return;
    }
    println!();
    let columns = ["level", "bits", "d", "h", "q_bits", "level_ms", "batches", "roots", "cornacchia", "trees_ms", "rounds", "cost", "eta_ms"];
    let header: Vec<String> = columns.iter().map(|column| column.to_string()).collect();
    let rows: Vec<Vec<String>> = levels
        .iter()
        .map(|fields| columns.iter().map(|column| field(fields, column).unwrap_or("-").to_string()).collect())
        .collect();
    let widths: Vec<usize> = columns
        .iter()
        .enumerate()
        .map(|(index, column)| rows.iter().map(|row| row[index].len()).chain(std::iter::once(column.len())).max().expect("a column"))
        .collect();
    let line = |row: &[String]| (0..columns.len()).map(|index| format!("{:>width$}", row[index], width = widths[index])).collect::<Vec<_>>().join(" ");
    println!("{}", line(&header));
    for row in &rows {
        println!("{}", line(row));
    }
    if check_lines > 1 {
        println!("(order checks on {} lines, a call of the engine a line)", check_lines);
    }
}

fn usage(message: &str) -> ! {
    eprintln!("ecpp: {message}\n\n{USAGE}");
    std::process::exit(2);
}
