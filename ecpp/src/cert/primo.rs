//! Primo's certificate format, `Format=4`.
//!
//! A plain-text file with LF line endings: `Key=Value` lines, one value per
//! line however long, sections in brackets, and a blank line at the end.
//! Numbers are `0`, or `$` followed by uppercase hexadecimal digits, with a
//! `-` in front of the `$` for negative values.
//!
//! The layout is the one of Primo 4.3.3:
//!
//! ```text
//! [PRIMO - Primality Certificate]
//! Version=4.3.3 - LX64
//! WebSite=https://www.ellipsa.eu/
//! Format=4
//! ID=B393E04065B9D
//! Created=Dec-3-2026 11:25:19 PM
//! TestCount=363
//! Status=Candidate certified prime
//!
//! [Comments]
//! ...
//!
//! [Running Times (Wall-Clock)]
//! [Running Times (Processes)]
//!
//! [Candidate]
//! File=
//! N=$...
//! HexadecimalSize=...
//! DecimalSize=...
//! BinarySize=...
//!
//! [1]
//! S=$...
//! W=$...
//! J=$...          (or A= and B=)
//! T=$...
//!
//! ...
//!
//! [Signature]
//! 1=$...
//! 2=$...
//! ```
//!
//! Every step only carries its own parameters; the number it applies to is
//! the next number of the step above, and its `J`, `A` and `B` are written
//! as the representative of the smallest absolute value, in `(-n/2, n/2]`,
//! with the negative values as `-$hex` (the residue of one sign is as
//! good as the other, but factordb takes the small one only).  This crate
//! writes no `[Signature]`: Primo signs with its own private key.  There is
//! no published description of the format; the meaning of the fields is
//! taken from the ecpp-verifier of tomato42 and from certificates written
//! by Primo.
//!
//! Of the sections this crate writes beside the steps, `[Comments]` takes
//! the lines of [`PrimoInfo::comments`] (free text, Primo writes its own
//! remarks there), and `[Running Times (Wall-Clock)]` the times of
//! [`PrimoInfo::times`] (the one of the two running-time sections that
//! Primo fills with the wall-clock of the proof; the reader of this crate
//! takes neither, as it takes `[Running Times (Processes)]`, which this
//! crate never writes).

use std::fmt::Write as _;

use dashu_base::{BitTest as _, RemEuclid as _, UnsignedAbs as _};
use dashu_int::{IBig, Sign, UBig};

use super::{Certificate, Curve, Step};
use crate::error::ParseError;

const HEADER: &str = "PRIMO - Primality Certificate";

/// What the file says about its maker; [`PrimoInfo::default`] is this crate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrimoInfo {
    /// The `Version` line.
    pub version: String,
    /// The `ID`: 13 hexadecimal digits.  When empty, one is derived from the number.
    pub id: String,
    /// The `Created` line, in Primo's format `Mon-D-YYYY H:MM:SS AM`.  When
    /// empty, the current time is written.
    pub created: String,
    /// The lines of the `[Comments]` section.
    pub comments: Vec<String>,
    /// The `File` line.
    pub file: String,
    /// The running times of the proof.  When `None` (the default), the
    /// `[Running Times (Wall-Clock)]` section is not written.
    pub times: Option<PrimoTimes>,
}

impl Default for PrimoInfo {
    fn default() -> Self {
        Self {
            version: format!("dashu-ecpp {}", env!("CARGO_PKG_VERSION")),
            id: String::new(),
            created: String::new(),
            comments: Vec::new(),
            file: String::new(),
            times: None,
        }
    }
}

/// The running times of a proof, as the `[Running Times (Wall-Clock)]`
/// section has them: the wall-clock of the descent (the first phase), of
/// the realisation of the steps (the second phase), and of the whole proof
/// (which takes the class pool and the verification besides the two
/// phases, as `Total` minus the two phases says).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrimoTimes {
    /// The `1stPhase` line.
    pub first_phase: std::time::Duration,
    /// The `2ndPhase` line.
    pub second_phase: std::time::Duration,
    /// The `Total` line.
    pub total: std::time::Duration,
}

/// A number as Primo writes it.
pub(crate) fn format_number(x: &IBig) -> String {
    if x.is_zero() {
        return "0".to_string();
    }
    let mut out = String::new();
    if x.sign() == Sign::Negative {
        out.push('-');
    }
    let _ = write!(out, "${:X}", x.unsigned_abs());
    out
}

/// `n` in decimal digits.
fn decimal(x: &UBig) -> usize {
    x.to_string().len()
}

/// `x` as the representative of the smallest absolute value, in
/// `(-n/2, n/2]`, as Primo and the verifiers that take its certificates
/// have it: `r = x mod n` kept when `r <= n/2`, `r - n` when it is larger.
fn symmetric(x: &IBig, n: &UBig) -> IBig {
    let modulus = n.as_ibig();
    let r = x.rem_euclid(modulus.clone());
    if r.clone() << 1usize > *n {
        -(n - r).as_ibig()
    } else {
        r.as_ibig().clone()
    }
}

/// The `Created` line for a Unix time (seconds), in UTC, as Primo writes it:
/// `Dec-3-2026 11:25:19 PM`.
pub(crate) fn format_created(unix_seconds: u64) -> String {
    const MONTHS: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    let days = (unix_seconds / 86_400) as i64;
    let seconds_of_day = unix_seconds % 86_400;
    // civil from days (Howard Hinnant's algorithm)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe.div_euclid(1460) + doe.div_euclid(36_524) - doe.div_euclid(146_096)) / 365;
    let doy = doe - (365 * yoe + yoe.div_euclid(4) - yoe.div_euclid(100));
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    let (hour, minute, second) = (seconds_of_day / 3600, seconds_of_day % 3600 / 60, seconds_of_day % 60);
    format!(
        "{}-{}-{} {}:{:02}:{:02} {}",
        MONTHS[(month - 1) as usize],
        day,
        year,
        match hour % 12 {
            0 => 12,
            h => h,
        },
        minute,
        second,
        if hour < 12 { "AM" } else { "PM" }
    )
}

/// A 13-digit hexadecimal identifier of the number.
fn derive_id(n: &UBig) -> String {
    // FNV-1a over the bytes of the number, folded to 52 bits
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in n.to_be_bytes() {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash ^= hash >> 52;
    format!("{:013X}", hash & ((1 << 52) - 1))
}

fn unix_time() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Seconds as Primo writes them in the running times: two decimals below
/// ten (`0.08s`), whole seconds from there on (`21322s`).
fn seconds(took: std::time::Duration) -> String {
    let secs = took.as_secs_f64();
    if secs < 10.0 {
        format!("{secs:.2}s")
    } else {
        format!("{}s", secs as u64)
    }
}

/// Writes the certificate in Primo's `Format=4`.
pub(crate) fn write(cert: &Certificate, out: &mut String, info: &PrimoInfo) {
    let n = cert.n.as_ibig();
    let steps = cert.steps.len();
    writeln!(out, "[{HEADER}]").unwrap();
    writeln!(out, "Version={}", info.version).unwrap();
    writeln!(out, "Format=4").unwrap();
    if info.id.is_empty() {
        writeln!(out, "ID={}", derive_id(&cert.n)).unwrap();
    } else {
        writeln!(out, "ID={}", info.id).unwrap();
    }
    let created = if info.created.is_empty() { format_created(unix_time()) } else { info.created.clone() };
    writeln!(out, "Created={created}").unwrap();
    writeln!(out, "TestCount={steps}").unwrap();
    writeln!(out, "Status=Candidate certified prime").unwrap();

    writeln!(out).unwrap();
    writeln!(out, "[Comments]").unwrap();
    for line in &info.comments {
        writeln!(out, "{line}").unwrap();
    }

    if let Some(times) = &info.times {
        writeln!(out).unwrap();
        writeln!(out, "[Running Times (Wall-Clock)]").unwrap();
        writeln!(out, "1stPhase={}", seconds(times.first_phase)).unwrap();
        writeln!(out, "2ndPhase={}", seconds(times.second_phase)).unwrap();
        writeln!(out, "Total={}", seconds(times.total)).unwrap();
    }

    writeln!(out).unwrap();
    writeln!(out, "[Candidate]").unwrap();
    writeln!(out, "File={}", info.file).unwrap();
    writeln!(out, "N={}", format_number(n)).unwrap();
    writeln!(out, "HexadecimalSize={}", cert.n.bit_len().div_ceil(4)).unwrap();
    writeln!(out, "DecimalSize={}", decimal(&cert.n)).unwrap();
    writeln!(out, "BinarySize={}", cert.n.bit_len()).unwrap();

    // the number of every step: the first proves the candidate, every other
    // one the number the step above yields; the chain of a certificate that
    // was verified is exact, so a step whose division fails has the steps
    // below written as they are
    let mut numbers = Vec::with_capacity(cert.steps.len());
    let mut number = cert.n.clone();
    for step in &cert.steps {
        numbers.push(number.clone());
        match step.next(&number) {
            Some(next) => number = next,
            None => break,
        }
    }

    for (index, step) in cert.steps.iter().enumerate() {
        writeln!(out).unwrap();
        writeln!(out, "[{}]", index + 1).unwrap();
        // J, A and B, into (-n/2, n/2]
        let reduced = |x: &IBig| numbers.get(index).map_or_else(|| x.clone(), |n| symmetric(x, n));
        match step {
            Step::Ec { s, w, curve, t } => {
                writeln!(out, "S={}", format_number(s.as_ibig())).unwrap();
                writeln!(out, "W={}", format_number(w)).unwrap();
                match curve {
                    Curve::J(j) => writeln!(out, "J={}", format_number(&reduced(j))).unwrap(),
                    Curve::Ab { a, b } => {
                        writeln!(out, "A={}", format_number(&reduced(a))).unwrap();
                        writeln!(out, "B={}", format_number(&reduced(b))).unwrap();
                    }
                }
                writeln!(out, "T={}", format_number(t.as_ibig())).unwrap();
            }
            Step::N1 { s, b } => {
                writeln!(out, "S={}", format_number(s.as_ibig())).unwrap();
                writeln!(out, "B={}", format_number(b.as_ibig())).unwrap();
            }
            Step::NPlus1 { s, q } => {
                writeln!(out, "S={}", format_number(s.as_ibig())).unwrap();
                writeln!(out, "Q={}", format_number(q.as_ibig())).unwrap();
            }
        }
    }
    writeln!(out).unwrap();
}

/// One section of the file.
struct Section<'t> {
    name: &'t str,
    line: usize,
    entries: Vec<(&'t str, &'t str, usize)>,
}

impl Section<'_> {
    /// The value of a key, of which there must be exactly one.
    fn get(&self, key: &str) -> Result<Option<(&str, usize)>, ParseError> {
        let mut found = self.entries.iter().filter(|(k, _, _)| k.eq_ignore_ascii_case(key));
        let first = found.next();
        if let Some(second) = found.next() {
            return Err(ParseError::new(Some(second.2), format!("the key {key} appears twice in [{}]", self.name)));
        }
        Ok(first.map(|(_, value, line)| (*value, *line)))
    }
}

fn parse_sections(text: &str) -> Result<Vec<Section<'_>>, ParseError> {
    let mut sections: Vec<Section<'_>> = Vec::new();
    for (index, raw) in text.lines().enumerate() {
        let line = index + 1;
        let raw = raw.strip_suffix('\r').unwrap_or(raw);
        if raw.is_empty() {
            continue;
        }
        if raw.starts_with('[') {
            let name = raw
                .strip_prefix('[')
                .and_then(|rest| rest.strip_suffix(']'))
                .ok_or_else(|| ParseError::new(Some(line), "a section starts with [name] on a line of its own"))?;
            sections.push(Section { name, line, entries: Vec::new() });
            continue;
        }
        let section = sections
            .last_mut()
            .ok_or_else(|| ParseError::new(Some(line), "text before the first section"))?;
        if section.name.trim().eq_ignore_ascii_case("Comments") {
            // free text
            continue;
        }
        let (key, value) = raw
            .split_once('=')
            .ok_or_else(|| ParseError::new(Some(line), format!("a line without '=' in [{}]", section.name)))?;
        section.entries.push((key, value, line));
    }
    Ok(sections)
}

/// A number as Primo writes it: `0`, `$` and hexadecimal digits, or `-$` and
/// hexadecimal digits (the digits may be in lower case).
fn parse_number(text: &str, line: usize, what: &str) -> Result<IBig, ParseError> {
    let invalid = || ParseError::new(Some(line), format!("{what} is not a number as Primo writes it: {text:?}"));
    let (negative, rest) = match text.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, text),
    };
    if rest == "0" && !negative {
        return Ok(IBig::ZERO);
    }
    let digits = rest.strip_prefix('$').ok_or_else(invalid)?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(invalid());
    }
    let magnitude = UBig::from_str_radix(digits, 16).map_err(|_| invalid())?;
    Ok(if negative { -magnitude.as_ibig() } else { magnitude.as_ibig().clone() })
}

fn parse_unsigned(text: &str, line: usize, what: &str) -> Result<UBig, ParseError> {
    let value = parse_number(text, line, what)?;
    if value.sign() == Sign::Negative {
        return Err(ParseError::new(Some(line), format!("{what} is negative")));
    }
    Ok(value.unsigned_abs())
}

/// The single section with this name, which must be there exactly once.
fn take_section<'t>(sections: &mut Vec<Section<'t>>, name: &str) -> Result<Section<'t>, ParseError> {
    let mut positions = sections.iter().enumerate().filter(|(_, section)| section.name.eq_ignore_ascii_case(name)).map(|(i, _)| i);
    let first = positions
        .next()
        .ok_or_else(|| ParseError::new(None, format!("there is no [{name}] section")))?;
    if let Some(second) = positions.next() {
        return Err(ParseError::new(Some(sections[second].line), format!("two [{name}] sections")));
    }
    Ok(sections.remove(first))
}

/// Reads a Primo `Format=4` file.
pub(crate) fn read(text: &str) -> Result<Certificate, ParseError> {
    let mut sections = parse_sections(text)?;
    let header = sections
        .first()
        .ok_or_else(|| ParseError::new(None, "the file is empty"))?;
    if !header.name.trim().eq_ignore_ascii_case(HEADER) {
        return Err(ParseError::new(Some(header.line), format!("the file does not start with [{HEADER}]")));
    }
    let (format, format_line) = header
        .get("Format")?
        .ok_or_else(|| ParseError::new(Some(header.line), "the header has no Format"))?;
    let format = format.trim();
    if !format.eq_ignore_ascii_case("4") {
        let hint = if format == "3" { " (Primo 4.2.0 and later convert it)" } else { "" };
        return Err(ParseError::new(
            Some(format_line),
            format!("Format={format} is not supported: only Primo's Format=4 is read{hint}"),
        ));
    }

    // copied out of the header, which borrows the sections
    let test_count = header.get("TestCount")?.map(|(count, line)| (count.trim().to_string(), line));

    let candidate = take_section(&mut sections, "Candidate")?;
    let (value, line) = candidate
        .get("N")?
        .ok_or_else(|| ParseError::new(Some(candidate.line), "the [Candidate] section has no N"))?;
    let n = parse_unsigned(value, line, "N")?;
    for (key, expected) in [
        ("HexadecimalSize", n.bit_len().div_ceil(4).to_string()),
        ("DecimalSize", decimal(&n).to_string()),
        ("BinarySize", n.bit_len().to_string()),
    ] {
        if let Some((found, line)) = candidate.get(key)? {
            if found.trim() != expected {
                return Err(ParseError::new(Some(line), format!("{key} is {found}, but the number has {expected}")));
            }
        }
    }

    let mut steps: Vec<(usize, Step, usize)> = Vec::new();
    let mut signature: Option<usize> = None;
    for section in sections.iter().skip(1) {
        let name = section.name.trim();
        match name {
            "Comments" | "Running Times (Wall-Clock)" | "Running Times (Processes)" => {}
            "Signature" => {
                if signature.replace(section.line).is_some() {
                    return Err(ParseError::new(Some(section.line), "two [Signature] sections"));
                }
            }
            _ => {
                // a step: [1], [2], ...
                let index: usize = name
                    .parse()
                    .ok()
                    .filter(|&index: &usize| index.to_string() == name && index >= 1)
                    .ok_or_else(|| ParseError::new(Some(section.line), format!("unknown section [{name}]")))?;
                let mut keys: Vec<String> = section.entries.iter().map(|(key, _, _)| key.trim().to_ascii_uppercase()).collect();
                keys.sort_unstable();
                keys.dedup();
                if keys.len() != section.entries.len() {
                    return Err(ParseError::new(Some(section.line), format!("a key appears twice in section [{name}]")));
                }
                let value = |key: &str| -> Result<(&str, usize), ParseError> {
                    section
                        .get(key)?
                        .ok_or_else(|| ParseError::new(Some(section.line), format!("section [{name}] has no {key}")))
                };
                let unsigned = |key: &str| -> Result<UBig, ParseError> {
                    let (text, line) = value(key)?;
                    parse_unsigned(text, line, key)
                };
                let signed = |key: &str| -> Result<IBig, ParseError> {
                    let (text, line) = value(key)?;
                    parse_number(text, line, key)
                };
                // a step has one of four shapes (the keys are sorted)
                let step = match keys.join(" ").as_str() {
                    "J S T W" => Step::Ec {
                        s: unsigned("S")?,
                        w: signed("W")?,
                        curve: Curve::J(signed("J")?),
                        t: unsigned("T")?,
                    },
                    "A B S T W" => Step::Ec {
                        s: unsigned("S")?,
                        w: signed("W")?,
                        curve: Curve::Ab { a: signed("A")?, b: signed("B")? },
                        t: unsigned("T")?,
                    },
                    "B S" => Step::N1 { s: unsigned("S")?, b: unsigned("B")? },
                    "Q S" => Step::NPlus1 { s: unsigned("S")?, q: unsigned("Q")? },
                    _ => {
                        return Err(ParseError::new(
                            Some(section.line),
                            format!("section [{name}] is not one of the four shapes of a step (S W J T, S W A B T, S B, S Q)"),
                        ));
                    }
                };
                steps.push((index, step, section.line));
            }
        }
    }
    if let Some(line) = signature {
        // the signature follows the steps
        if let Some((_, _, last)) = steps.last() {
            if *last > line {
                return Err(ParseError::new(Some(*last), "a step comes after the [Signature]"));
            }
        }
    }
    let mut ordered = Vec::with_capacity(steps.len());
    for (position, (index, step, line)) in steps.into_iter().enumerate() {
        if index != position + 1 {
            return Err(ParseError::new(Some(line), format!("step {index} where step {} was expected", position + 1)));
        }
        ordered.push(step);
    }
    if let Some((count, line)) = test_count {
        let count: usize = count
            .trim()
            .parse()
            .map_err(|_| ParseError::new(Some(line), "TestCount is not a number"))?;
        if count != ordered.len() {
            return Err(ParseError::new(Some(line), format!("TestCount is {count}, but there are {} steps", ordered.len())));
        }
    }
    Ok(Certificate {
        n,
        steps: ordered,
        discriminants: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers() {
        assert_eq!(format_number(&IBig::ZERO), "0");
        assert_eq!(format_number(&IBig::from(255)), "$FF");
        assert_eq!(format_number(&IBig::from(-35)), "-$23");
        assert_eq!(format_number(&(IBig::from(2u8).pow(130))), format!("${:X}", UBig::from(2u8).pow(130)));
        for (text, expected) in [("0", IBig::ZERO), ("$0", IBig::ZERO), ("$23", IBig::from(35)), ("-$23", IBig::from(-35)), ("$ff", IBig::from(255))] {
            assert_eq!(parse_number(text, 1, "X").unwrap(), expected, "{text}");
        }
        for text in ["", "-", "$", "-0", "+$1", "$1 2", "$g", "23", "$-1"] {
            assert!(parse_number(text, 1, "X").is_err(), "{text}");
        }
    }

    #[test]
    fn the_curve_of_a_step_is_written_small() {
        // the residue of one sign is as good as the other: the written one is the small
        let n = UBig::from(101u8);
        for (x, written) in [(0, "0"), (1, "$1"), (50, "$32"), (51, "-$32"), (100, "-$1"), (101, "0"), (-1, "-$1"), (-51, "$32"), (202, "0"), (153, "-$31")] {
            assert_eq!(format_number(&symmetric(&IBig::from(x), &n)), written, "{x}");
        }
        // a j-invariant over half the number is written negative, and reads the same again
        let n = UBig::from(101u8);
        // 101 + 1 - 67 = 5 * 7: the next number is 7, a prime
        let step = Step::Ec { s: UBig::from(5u8), w: IBig::from(67), curve: Curve::J(IBig::from(60)), t: UBig::from(3u8) };
        let cert = Certificate { n, steps: vec![step], discriminants: Vec::new() };
        let written = cert.to_primo();
        assert!(written.contains("J=-$29\n"), "{written}");
        // the written form is the one it reads back to, and writes again
        let read = Certificate::from_primo(&written).unwrap();
        assert_eq!(read.to_primo(), written);
    }

    #[test]
    fn created_line() {
        assert_eq!(format_created(0), "Jan-1-1970 12:00:00 AM");
        assert_eq!(format_created(1_796_340_319), "Dec-3-2026 11:25:19 PM");
        assert_eq!(format_created(1_796_342_400), "Dec-4-2026 12:00:00 AM");
        assert_eq!(format_created(1_798_761_600), "Jan-1-2027 12:00:00 AM");
        assert_eq!(format_created(1_796_691_723), "Dec-8-2026 1:02:03 AM");
        // leap years
        assert_eq!(format_created(1_835_442_245), "Feb-29-2028 1:04:05 PM");
        assert_eq!(format_created(1_709_251_199), "Feb-29-2024 11:59:59 PM");
        assert_eq!(format_created(951_825_600), "Feb-29-2000 12:00:00 PM");
        // 2100 is not a leap year
        assert_eq!(format_created(4_107_542_400), "Mar-1-2100 12:00:00 AM");
        assert_eq!(format_created(1_772_366_400), "Mar-1-2026 12:00:00 PM");
    }

    #[test]
    fn running_times() {
        assert_eq!(seconds(std::time::Duration::from_millis(80)), "0.08s");
        assert_eq!(seconds(std::time::Duration::from_millis(9_950)), "9.95s");
        assert_eq!(seconds(std::time::Duration::from_secs(10)), "10s");
        assert_eq!(seconds(std::time::Duration::from_secs(22_460)), "22460s");
        // the section is written between the comments and the candidate, as Primo has it
        let n = UBig::from(101u8);
        let step = Step::Ec { s: UBig::from(5u8), w: IBig::from(67), curve: Curve::J(IBig::from(60)), t: UBig::from(3u8) };
        let cert = Certificate { n, steps: vec![step], discriminants: Vec::new() };
        let info = PrimoInfo {
            comments: vec!["Engine=gpu0 (NVIDIA L20), Intel Xeon, 24 threads".to_string()],
            times: Some(PrimoTimes {
                first_phase: std::time::Duration::from_millis(80),
                second_phase: std::time::Duration::from_secs(1_138),
                total: std::time::Duration::from_secs(22_460),
            }),
            ..PrimoInfo::default()
        };
        let mut written = String::new();
        cert.write_primo(&mut written, &info);
        assert!(
            written.contains(
                "[Comments]\nEngine=gpu0 (NVIDIA L20), Intel Xeon, 24 threads\n\n[Running Times (Wall-Clock)]\n1stPhase=0.08s\n2ndPhase=1138s\nTotal=22460s\n\n[Candidate]\n"
            ),
            "{written}"
        );
        // without times, no section; the reader takes neither the comments nor the
        // section, so what it reads is the certificate alone, and writes it again
        assert!(!cert.to_primo().contains("Running Times"));
        let read = Certificate::from_primo(&written).unwrap();
        assert_eq!(read.to_primo(), cert.to_primo());
    }

    #[test]
    fn identifier() {
        let id = derive_id(&UBig::from(1_100_000_006_274_958_911u64));
        assert_eq!(id.len(), 13);
        assert!(id.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_lowercase()));
        assert_ne!(id, derive_id(&UBig::from(1_100_000_006_274_958_913u64)));
    }
}
