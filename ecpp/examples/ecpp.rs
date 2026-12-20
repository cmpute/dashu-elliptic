//! Prove and verify on the command line.
//!
//! ```text
//! cargo run --release --example ecpp -- prove [--threads N] [--engine auto|cpu|gpu[N]] [--schedule auto|two-phase|alternating] [--seed S] [--tdivexp E] [--cache-dir DIR] [--progress FILE] [--log FILE] [--verbose] [--no-progress] [--out FILE] NUMBER
//! cargo run --release --example ecpp -- descend [--threads N] [--engine auto|cpu|gpu[N]] [--tdivexp E] [--cache-dir DIR] [--progress FILE] [--log FILE] [--verbose] [--no-progress] NUMBER
//! cargo run --release --example ecpp -- verify [--threads N] FILE
//! cargo run --release --example ecpp -- is-prime [--threads N] [--engine auto|cpu|gpu[N]] [--seed S] [--tdivexp E] [--cache-dir DIR] NUMBER
//! ```
//!
//! A number is decimal, or hexadecimal with a `0x` prefix.  `prove` writes
//! the certificate in Primo's `Format=4` to `FILE` (`-` for the standard
//! output, the default) after checking it with this crate's verifier; the
//! file can be verified again with `verify`, or in Primo (`Menu > Verify`).
//! The same certificate goes to `FILE` with the extension `gp` instead, as
//! the vector of a `primecert` of PARI/GP: `primecertisvalid` of PARI/GP
//! and the `ecpp-check` of CM take it.
//! With `--cache-dir DIR` the class polynomial data are kept in `DIR`
//! between the proofs, where the next ones find them.
//!
//! `--engine` picks what multiplies the points of the steps: `cpu`;
//! `gpu` or `gpuN`, the GPU number N, with a build that has the `gpu`
//! feature; `auto` (the default), the first GPU for a number of 8192 bits
//! or more when the build has the feature and there is a GPU, and the CPU
//! otherwise.  `--schedule` says when the steps are realised: in a second
//! phase after the descent (`two-phase`), or each one as soon as the descent
//! settles its level, on the threads the descent leaves (`alternating`);
//! `auto` (the default) alternates from 2048 bits on, on two threads at
//! least.
//!
//! While a proof runs, a line on the terminal says where it is, when the
//! standard error is a terminal; `--no-progress` does without it.
//! `--log FILE` writes what the proof did to `FILE`, a record a line with
//! the time of every level and phase.  `--verbose` reports on the standard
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

use std::time::Instant;

use dashu_base::BitTest as _;
use dashu_ecpp::{descend, prove, verify_with_threads, Certificate, EngineChoice, Params, ProveOptions, Schedule};
use dashu_int::UBig;

const USAGE: &str = "usage:
  ecpp prove [--threads N] [--engine auto|cpu|gpu[N]] [--schedule auto|two-phase|alternating] [--seed S] [--tdivexp E] [--cache-dir DIR] [--progress FILE] [--log FILE] [--verbose] [--no-progress] [--out FILE] NUMBER
  ecpp descend [--threads N] [--engine auto|cpu|gpu[N]] [--tdivexp E] [--cache-dir DIR] [--progress FILE] [--log FILE] [--verbose] [--no-progress] NUMBER
  ecpp verify [--threads N] FILE
  ecpp is-prime [--threads N] [--engine auto|cpu|gpu[N]] [--seed S] [--tdivexp E] [--cache-dir DIR] NUMBER
numbers are decimal, or hexadecimal with a 0x prefix";

/// What the command line says besides the command.
#[derive(Default)]
struct Options {
    threads: Option<usize>,
    engine: EngineChoice,
    seed: Option<u64>,
    tdivexp: Option<u32>,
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
            let prove_options = ProveOptions {
                threads: options.threads,
                engine: options.engine.clone(),
                schedule: options.schedule,
                seed: options.seed,
                log: options.log.clone(),
                verbose: options.verbose,
                progress_bar: !options.no_progress,
                params: Params { tdivexp: options.tdivexp, ..Default::default() },
                cache_dir: options.cache_dir.clone(),
                progress: options.progress.clone(),
            };
            let certificate = match prove(&n, &prove_options) {
                Ok(certificate) => certificate,
                Err(error) => {
                    eprintln!("ecpp: {error}");
                    std::process::exit(1);
                }
            };
            let proved = start.elapsed();
            let start = Instant::now();
            if let Err(error) = verify_with_threads(&n, &certificate, options.threads()) {
                eprintln!("ecpp: the certificate does not verify: {error}");
                std::process::exit(1);
            }
            eprintln!("ecpp: {} bits, {} steps, proved in {proved:.2?} with the {} engine, verified in {:.2?}", n.bit_len(), certificate.steps.len(), options.engine, start.elapsed());
            let pari = certificate.to_pari();
            let certificate = certificate.to_primo();
            match options.out.as_deref().filter(|out| *out != "-") {
                Some(path) => {
                    if let Err(error) = std::fs::write(path, &certificate) {
                        usage(&format!("{path}: {error}"));
                    }
                    match pari {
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
                None => print!("{certificate}"),
            }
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
                params: Params { tdivexp: options.tdivexp, ..Default::default() },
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
            match verify_with_threads(&certificate.n, &certificate, options.threads()) {
                Ok(()) => eprintln!("ecpp: {} bits certified prime in {:.2?}", certificate.n.bit_len(), start.elapsed()),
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
                params: Params { tdivexp: options.tdivexp, ..Default::default() },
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

fn usage(message: &str) -> ! {
    eprintln!("ecpp: {message}\n\n{USAGE}");
    std::process::exit(2);
}
