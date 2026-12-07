//! Prove and verify on the command line.
//!
//! ```text
//! cargo run --release --example ecpp -- prove [--threads N] [--seed S] [--tdivexp E] [--out FILE] NUMBER
//! cargo run --release --example ecpp -- verify [--threads N] FILE
//! cargo run --release --example ecpp -- is-prime NUMBER
//! ```
//!
//! A number is decimal, or hexadecimal with a `0x` prefix.  `prove` writes
//! the certificate in Primo's `Format=4` to `FILE` (`-` for the standard
//! output, the default) after checking it with this crate's verifier; the
//! file can be verified again with `verify`, or in Primo (`Menu > Verify`).
//! The exit code is 0 for a prime, 1 for a composite or an invalid
//! certificate, and 2 for a wrong command line.

use std::time::Instant;

use dashu_base::BitTest as _;
use dashu_ecpp::{prove, verify_with_threads, Certificate, Params, ProveOptions};
use dashu_int::UBig;

const USAGE: &str = "usage:
  ecpp prove [--threads N] [--seed S] [--tdivexp E] [--out FILE] NUMBER
  ecpp verify [--threads N] FILE
  ecpp is-prime NUMBER
numbers are decimal, or hexadecimal with a 0x prefix";

/// What the command line says besides the command.
#[derive(Default)]
struct Options {
    threads: Option<usize>,
    seed: Option<u64>,
    tdivexp: Option<u32>,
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
            "--seed" => {
                options.seed = Some(value()?.parse().map_err(|_| "--seed needs a number")?);
                i += 2;
            }
            "--tdivexp" => {
                options.tdivexp = Some(value()?.parse().map_err(|_| "--tdivexp needs a number")?);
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
            let prove_options = ProveOptions { threads: options.threads, seed: options.seed, verbose: true, params: Params { tdivexp: options.tdivexp, ..Default::default() }, ..Default::default() };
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
            eprintln!("ecpp: {} bits, {} steps, proved in {proved:.2?}, verified in {:.2?}", n.bit_len(), certificate.steps.len(), start.elapsed());
            let certificate = certificate.to_primo();
            match options.out.as_deref().filter(|out| *out != "-") {
                Some(path) => {
                    if let Err(error) = std::fs::write(path, &certificate) {
                        usage(&format!("{path}: {error}"));
                    }
                }
                None => print!("{certificate}"),
            }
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
            match prove(&n, &ProveOptions { threads: options.threads, seed: options.seed, ..Default::default() }) {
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
