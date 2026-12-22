# dashu-ecpp

Elliptic curve primality proving (ECPP) in Rust, on [dashu-int].

`prove` takes a probable prime and returns a certificate that `verify`
checks on the CPU.  The certificate is written and read in the text format
of [Primo](https://www.ellipsa.eu/) (`Format=4`), without the signature
Primo adds; certificates written by Primo are verified as they are, with
their N-1 and N+1 steps.

The algorithm is the `ecpp` module of FLINT (see [NOTICE](NOTICE)), with
the two-phase schedule of Enge's CM library: a serial descent fixes the
parameters of every step, then the steps are realised independently of each
other, in parallel.  From 2048 bits on each step is realised as soon as the
descent has settled its level, on the threads the descent leaves
([`Schedule::Alternating`](Schedule)); the certificate is the same.  Everything
the prover does is checked by the verifier before `prove` returns, so the
correctness of a certificate never depends on the numerics of the class
polynomials.

## Status

Done:

- the verifier: CPU only, strict for every n, one thread or many;
- the prover on the CPU: the discriminant pool, the scan, the descent, the
  realisation; Hilbert class polynomials, the factors over the genus field,
  and the class field towers with Weber's invariant, in ball arithmetic;
- the descent through the Kummer data of the levels of a tower of degree 5,
  7, 11 and 13 (one p-th root instead of the powers of a degree-p
  polynomial), built where the cost model says the numerics pay for
  themselves;
- the powers of the other levels by integer products (`poly/kron.rs`, from
  256 bits on): a root at the degree 11 takes 2.2 s at 4096 bits where
  dashu-poly's random splitting takes 9.7;
- a disk cache for the class polynomial data between the proofs
  (`cache_dir`), and proofs that can be resumed: a progress file
  (`progress`), and `descend` for the first phase alone;
- enlarging the discriminant pool in place when a level runs out of
  candidates, instead of restarting the descent from scratch;
- the scan of a step tests its cofactors with a Miller–Rabin round to base
  2 only, and the strong Lucas half of BPSW runs at the start of the
  realisation, once for the cofactor of each level (`src/nt/bpsw.rs`, on
  dashu-int's Lucas sequence);
- the engine carries the modular powers of the descent as well: the
  Miller–Rabin rounds of the scan and the square roots modulo the level's
  number.  On the CPU a thread a power; the GPU engine takes a level's
  round in one batch on the power kernel of
  [dashu-monty-cuda](../monty-cuda) (`--engine gpu` switches both it and
  the order checks; small batches stay on the threads, where the cost model
  says they are cheaper);
- the GPU engine (the `gpu` feature): the order checks of all the base
  curves of a step in one batch, on the Weierstrass ladders of
  [dashu-monty-cuda](../monty-cuda);
- the alternating schedule (`schedule`): the realisation of a level begins
  while the descent goes on, on half the threads at most, and the order
  checks of the chain are asked of the engine when the descent is through
  (`src/schedule.rs`);
- a proof reports itself: a progress line on the terminal, a log file with
  the time of every level and phase (`log`), and the verbose report
  (`src/report.rs`);
- `auto` shares the GPUs out between the proofs of a user, two to a card
  at most, by lock files;
- the command line.

Not done:

- a second GPU for one proof: it would have to run the later waves of a
  scan's batch speculatively, which is a change to the scan and to the
  engine (PLAN-SCHDULE.md, 5.5).  One proof leaves most of a card idle, so
  more cards are for more proofs;
- a j recovery that can be interrupted: it is one thread's work for seconds,
  so the bursts of the descent wait for the thread, and that is what keeps
  the alternating schedule from hiding the whole realisation.

Whether Primo itself accepts the certificates this crate writes has not
been tried (they carry no `[Signature]`): please try one with
`Menu > Verify` and report.

## Usage

The prover runs in release mode; the GPU engine is behind the `gpu`
feature, which needs nvcc when the crate is built and an NVIDIA driver at
run time (see the README of dashu-monty-cuda):

```text
cargo run --release --features gpu --example ecpp -- prove --engine gpu NUMBER
```

While it runs, a proof draws one line on the terminal (when the standard
error is a terminal), and replaces it with a summary at the end:

```text
ecpp 5000b ↓[████████████░░░░]  61% L74·3120b 12.3s eta 8.6s ↑[███████████████░░░]  78% 58/74
ecpp 5000b done: 161 steps in 20.2s (descent 19.1s, realisation 0.3s, verify 0.8s)
```

The first bar is the descent, by the bits it took off; the second the
realisation, by the levels through of those the descent settled.  The time
left is estimated ([`eta`](src/eta.rs)): the levels to come by the size of
the proof and the size of each (the descent is front-loaded: at 5000 bits
half its time is over when a fifth of the bits are off), at the rate of the
levels settled so far, with the share of the time that went into scans that
found nothing; then the last jobs of the realisation, the order checks and
the verification.  The tables are one machine's (an L20 and the cores about
it); the rate is the proof's own after a few levels, whatever the machine.
The log has the estimate of each level (`eta_ms`), and `ecpp log FILE` says
how it stood against the time there was left.

From Rust:

```rust
use dashu_ecpp::{prove, verify, ProveOptions};
use dashu_int::UBig;

let n: UBig = "10000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000267".parse().unwrap(); // 10^100 + 267
let options = ProveOptions { threads: Some(4), seed: Some(1), verbose: true, ..Default::default() };
let certificate = prove(&n, &options)?; // verified before it is returned
verify(&n, &certificate)?;
print!("{}", certificate.to_primo());
```

`to_primo()` writes the `Format=4` of Primo, the curve of a step as the
smallest representative in `(-n/2, n/2]`, which is what factordb takes; `to_pari()` gives the vector
of a `primecert` of PARI/GP instead, for `primecertisvalid` of PARI/GP and
for the `ecpp-check` of CM (`None` for an N-1 or an N+1 step, which the
vector has no place for).

`ProveOptions` has the number of threads (all the cores by default), a seed,
the engine, the schedule, three tuning parameters, and what the proof
reports of itself (`progress_bar`, `log`, `verbose`):

- the engine ([`EngineChoice`]) is what multiplies the points of the steps
  and does the modular powers of the descent: `Cpu`; `Gpu { ordinal }`, one
  GPU, with the `gpu` feature; or `Auto` (the default), which takes the
  first GPU for a number of [`AUTO_GPU_BITS`](engine::AUTO_GPU_BITS) bits
  (3000) or more when the feature is built in and there is a GPU, and the
  CPU otherwise; the log says which it took (`engine_taken`).  The GPU engine gives the certificate of the CPU engine: the
  curves and the checks are the same, only where they run differs.  With
  `Auto`, several proofs of the user (one to a process) share the GPUs: each
  takes the first card of which fewer than two are held, by a lock file in
  the temporary directory that goes with the process; a card asked for by
  name is not shared out.

- `schedule` ([`Schedule`]): `TwoPhase`, the descent of the whole chain and
  then the realisation of all the steps; `Alternating`, each level realised
  (its Lucas test, its curves, and for the CPU engine its order checks) as
  soon as the descent settles it, on background threads the descent leaves
  free — half the threads at most — and, for an engine that takes many
  checks together (the GPU), the order checks of the chain in one call when
  the descent is through; or `Auto` (the default), which alternates from
  [`ALTERNATE_BITS`] bits on when there are two threads at least.  The
  certificate does not depend on the schedule: the scans cost their
  candidates as if no class data had been computed, and the random choices
  depend on the seed and the level only.  `Alternating` on one thread is
  correct and slower: the one core is shared.

- `progress_bar` (on by default), `log` and `verbose`: see the command line
  below.
- `cache_dir`: the class polynomial data are kept there between the proofs,
  a file per discriminant and kind of data, and found there by the next
  proofs.  A missing or damaged file only costs time: the data are
  computed again, and the certificate is verified whatever the files say.
  The directory does not change the certificate: the scan picks the
  candidates without looking at it.  On this machine it saves nothing
  measurable at 3000 bits and more, where the numerics are a small part of
  a proof; it pays where they are dear (Hilbert class polynomials of large
  class number) and for proofs that are run again.
- `progress`: the file in which the proof keeps what it settles.  `prove`
  started again on the same number and file goes on with the descent where
  the file ends, and realises only the steps it does not have; a proof that
  is through returns its certificate at once.  [`descend`] runs the first
  phase alone and leaves such a file.

The same n, seed and number of threads give the same certificate, whatever
the cache directory holds and whatever the schedule.  The number of threads
matters because the scan
ranks the candidates by their cost per bit gained, and counts its own cost
as lower when there are more threads.

From the command line:

```text
cargo run --release --example ecpp -- prove [--threads N] [--engine auto|cpu|gpu[N]] [--schedule auto|two-phase|alternating] [--seed S] [--tdivexp E] [--backtracks N] [--cache-dir DIR] [--progress FILE] [--log FILE] [--verbose] [--no-progress] [--out FILE] NUMBER
cargo run --release --example ecpp -- descend [--threads N] [--engine auto|cpu|gpu[N]] [--tdivexp E] [--backtracks N] [--cache-dir DIR] [--progress FILE] [--log FILE] [--verbose] [--no-progress] NUMBER
cargo run --release --example ecpp -- verify [--threads N] FILE
cargo run --release --example ecpp -- is-prime [--threads N] [--engine auto|cpu|gpu[N]] [--seed S] [--tdivexp E] [--backtracks N] [--cache-dir DIR] NUMBER
cargo run --release --example ecpp -- log FILE
cargo run --release --example ecpp -- --version
```

Numbers are decimal, or hexadecimal with a `0x` prefix.  `prove` writes the
certificate to `FILE` (or the standard output) after checking it with this
crate's verifier, and to `FILE` with the extension `gp` instead as the
vector of a `primecert` of PARI/GP, which `primecertisvalid` of PARI/GP and
the `ecpp-check` of CM verify as well; its log goes to `FILE` with the
extension `log`.  The exit code is 0 for a prime, 1 for a composite or an
invalid certificate, 2 for a wrong command line.

With `--progress FILE`, a proof that is killed is gone on with by running
the same command again.  `descend` runs the first phase alone, the search
for the chain, and prints it; `prove --progress` on the same file then
realises it in a few seconds.  The descent does not depend on the seed:
`--seed` given to that `prove` fixes the seed of the realisation, and the
runs after it take the seed from the file.  The file has to be removed for
a proof from scratch.

`--log FILE` writes what the proof did, to read it again afterwards: a
record a line, the time since the proof began and `key=value` fields (the
first names the record), for every level of the descent (its discriminant
with its class number, what its scan did: batches, square roots, Cornacchia,
the remainder trees, the Miller–Rabin rounds), every job of the realisation
(the Lucas test, the preparation, the order checks) and the totals; a level
also says what its candidate was priced at (`cost`, scalar multiplications)
and the time the proof had left as then estimated (`eta_ms`); comments
start with `#`, and the header says the version and the commit of the
build.  Without `--log`,
`prove --out FILE` logs to `FILE` with the extension `log`, and a `prove`
without `--out` does not log at all.  `ecpp log FILE` reads a log back: the
run, the times of the phases, and the levels of the descent in a table.
`ecpp --version` says the version and the commit of the binary.
It also parses with
`awk`: `awk '$2 ~ /^job=/ && $5 == "outcome=Ready" { t += substr($4, 13) } END { print t }' FILE`
is the time the preparations of the levels the chain kept took in all, in
milliseconds.
`--verbose` reports on the standard error
instead, line by line (every step, the times of the phases), and draws no
progress line; `--no-progress` does without the line.

Several proofs at once (a machine with more cards, or a proof that leaves
cores idle): run one process to a number, each with `--engine auto` (or
`gpu0`, `gpu1`, …), and give them their share of the threads with
`--threads`: two fit on a card before the cores run out, at 5000 bits.

For timings: `cargo run --release --example timing -- [threads] [bits...]`,
`-- [threads] --engine cpu|gpu[N] [bits...]` to time an engine, or
`-- [threads] --schedule auto|two-phase|alternating [bits...]` to time a
schedule.

## Timings

Release build on a 2 x Xeon Gold 6462C (`available_parallelism` reports 24),
random primes with the three top bits set, three of each size (one for 3000 and 4096 bits on one thread): the range is the
shortest to the longest.

| bits | 1 thread | 24 threads |
|---|---|---|
| 1024 | 0.70 - 0.90 s | 0.35 - 0.45 s |
| 2048 | 7.5 - 9.5 s | 1.6 - 2.0 s |
| 3000 | 59.5 s | 6.4 - 7.2 s |
| 4096 | 286 s | 14.9 - 21.5 s |

When a level runs out of candidates in the default pool, the descent
backtracks once and then enlarges that level's scan in place rather than
restarting from scratch: all three 4096-bit primes finish in 14.9 to 21.5 s
(20.5 to 28.6 s before the Lucas test moved out of the scan, 18.0 to 43.4 s
when restarting).
`--backtracks N` is how many levels are given up on, one after the other,
before a level with nothing left has its scan see a larger pool (1 by
default).  `--backtracks 0` turns that off, as CM's `ecpp` goes on without
going back: the pool has every size from the start, made once, and a level
with nothing left sees the next size at once, up to the largest, where it
takes what it parked, a step of a large class number or a dear one, rather
than going back.  On one prime each that is the slower of the two: 857 s
against 588 s at 12288 bits (both with another proof on the other GPU), and
2132 s against 1636 s at 16384 bits.  The descent is a little faster, but
the steps of a large class number it takes cost up to a quarter of an hour
each to realise.  The descent is the longer phase from 3000 bits on: at
4096 bits, of one proof's 19.6 s on 24 threads, the descent is 10.6 s and
the realisation 5.7 s.  The scan tests the cofactors with a Miller–Rabin
round to base 2 only; the strong Lucas half of BPSW runs at the start of
the realisation, once for the cofactor of each level.  With 24 threads that
took 7 to 10 % off a 5000-bit proof; on one thread it changes nothing.  The
one-thread time at 4096 bits was 243 s at v0.6 (descent 170 s, realisation
60 s); the realisation is 95 s now, and which commit made it dearer was not
traced.

The two schedules, one random prime of each size (three at 5000 bits with
the GPU), `timing` with its default seed:

| bits | engine, threads | two phases | alternating |
|---|---|---|---|
| 2048 | CPU, 24 | 1.41 s | 0.98 s |
| 2048 | GPU, 24 | 1.54 s | 1.18 s |
| 3000 | CPU, 24 | 8.79 s | 5.66 s |
| 3000 | GPU, 24 | 8.62 s | 5.82 s |
| 4096 | GPU, 24 | 19.6 s | 15.5 s |
| 5000 | GPU, 24 | 24.1 / 28.0 / 29.9 s | 18.3 / 22.5 / 19.9 s |
| 5000 | CPU, 24 | 32.5 s | 31.1 s |
| 3000 | GPU, 4 | 11.2 s | 9.7 s |
| 3000 | CPU, 4 | 16.7 s | 16.9 s |

The verification (0.7 to 0.8 s at 5000 bits) is in these times.  With the
GPU engine the realisation is CPU work waiting to be hidden (the class
data and the j recovery of each level), and a fifth to a third of a
5000-bit proof goes; with the CPU engine the order checks want every
thread, and the alternating schedule takes little off and nothing on four
threads.  The two phases themselves are what they were: the same three
5000-bit primes took 24.2 / 28.1 / 29.8 s before the schedule existed, and
one thread is not affected (4.87 s and 69.8 s at 2048 and 4096 bits, then
as now).

One 8192-bit prime on 24 threads: 426 s, 229 steps, verified in 5.6 s
(descent 347 s, realisation 69 s, largest class number 392; 617 s before
in-place pool enlargement and the patience cap on unparking), measured
before the Lucas test moved out of the scan.  The tuning
table above 8000 bits is FLINT's estimate, and the size of the pool there is
the first thing to revisit.

The GPU engine (the `gpu` feature, one L20) was timed on three random
primes of 1000, 2000 and 5000 bits against the CPU backend, on 24 threads
both, next to the same primes on one thread and to CM 0.4.3 (its `ecpp`,
built here without FLINT, one thread).  The time is the shortest to the
longest of the three, the verification included (6 ms, 37 ms, 0.7 to 0.9 s):

| bits | CPU, 24 threads | GPU + 24 threads | CPU, 1 thread | GPU, 1 thread | CM 0.4.3, 1 thread |
|---|---|---|---|---|---|
| 1000 | 0.34 - 0.54 s | 0.42 - 0.61 s | 0.62 - 1.04 s | 0.64 - 0.98 s | 0.55 - 0.89 s |
| 2000 | 1.47 - 1.86 s | 1.44 - 1.86 s | 7.5 - 9.3 s | 4.7 - 5.7 s | 6.5 - 8.6 s |
| 5000 | 28.4 - 33.7 s | 23.4 - 24.5 s | 334 s | 128 - 162 s | 185 - 236 s |

(CPU, 24 threads: 0.37 - 0.53 s, 1.46 - 1.79 s and 27.9 - 32.7 s at the
previous step, and 0.34 - 0.54 s, 1.56 - 1.85 s and 31 - 37 s with the
whole of BPSW in the scan.  The GPU column then was 27.4 - 32.2 s: at
5000 bits the descent's modular powers are on the GPU now, see below.)

`--engine gpu` switches the descent's modular powers as well as the order
checks: the Miller–Rabin rounds of the scan and the square roots go to the
power kernel of dashu-monty-cuda, a level's round in one batch (192
instances a wave on one L20).  The engine takes the GPU only where the
threads would be slower, so small proofs are what they were; the CPU
engine is the old path, and the certificates of the two backends are
identical, byte for byte but for the `Created` line.  At 5000 bits on 24
threads this took 4 to 8 s off the descent (21.5/16.0/20.8 s down to
11.7/13.1/13.9 s for the three primes) and 4 to 9 s off the proof; at
2000 bits and below on 24 threads it changes nothing.  On one thread it is
worth asking for from 2000 bits on: the 5000-bit descent is 6 times
shorter (216 s down to 34 to 38 s), the whole proof 128 to 162 s against
334 s, which is ahead of CM's single-threaded 185 to 236 s.  The order
checks alone (the first GPU step, at 5000 bits on 24 threads) took 1 s off
the realisation, of which the largest level's are 0.44 to 0.93 s on the
CPU threads and 0.60 s on the GPU; at 1000 bits opening the GPU costs more
than all the checks, so `auto` stays on the CPU below `AUTO_GPU_BITS`.
Measured on 24 threads with an L20, the GPU engine is 15 to 18 per cent
slower than the CPU engine at 1000 bits and 3 to 18 per cent at 2000, and
ahead from 3000 bits on: by 5 to 27 per cent at 3000, 15 to 18 per cent at
4096, 1.8 times at 5000, 2.3 times at 6646 and 2.8 times at 8192, where the
remainder trees of the descent are most of the time and the GPU takes the
order checks in 2.6 s that the threads take 3 minutes over.  Thread for
thread this is on a par with CM at 1000 and 2000 bits, and 1.8 to 2.1
times slower at 5000 bits on the CPU threads.

For comparison, the single-core times FLINT's documentation gives for the
two small numbers: 10^100 + 267 in 17 ms (here 18 ms, 8 steps), 2^521 - 1 in
84 ms (here 102 ms, 18 steps).  FLINT was not run here: the module is not in
a release yet.

Verification: the 4096-bit certificates above in 0.3 to 0.4 s on 24 threads
(10 s on one); the 12190-bit, 363-step certificate written by Primo 4.3.3
(`tests/data/primo-4.3.3-12190bit-format4.out`) in 25 s on 24 threads.

## Tests

```text
cargo test --release    # about a minute
cargo clippy --all-targets
# the GPU engine's tests, with the feature and the GPU switched on (DASHU_ECPP_TEST_DEVICE picks it)
DASHU_ECPP_TEST_GPU=1 cargo test --release --features gpu
```

The vectors: class polynomials against PARI (`tests/data/hilbert-*.txt`,
the one with 500 classes is ignored by default), class numbers against
PARI, the towers and the genus factors against the Hilbert class
polynomials, the Kummer data against FLINT's test cases, certificates
written by Primo (256, 768 and 12190 bits, the last ignored by default),
tampering with every field of every kind of step, the cache (round trip,
damaged and foreign files), the progress file (read back, a proof gone on
with, resuming after the pool was enlarged), enlarging the pool in place
(equivalence with a prebuilt pool, parked dear candidates, backtracking and
per-scan sizes), and the prover on random primes from 40 to 300 digits, on the two
numbers above, on a 1040-bit prime with 1, 2 and 4 threads, on FLINT's
regression case (1950 bits, n = 7 mod 8, where the first two pools have no
candidate worth its cost), and on composites.  The alternating schedule
gives the certificate of the two phases on all of these and on a 1000-bit
prime with 1, 2, 4 and 24 threads (with the CPU engine, and with the GPU
engine at 300, 600 and 1040 bits); a descent that goes back drops the jobs
of the levels it gives up; a resume from a journal realises only the levels
without a step, whichever the schedule; the log parses and its totals add
up; the engine is asked on the thread of the proof only.

Two vectors are too large for git; the tests that use them (ignored by
default) skip themselves, with a note, while the files are missing.  The
first comes back with PARI (2.15), run in this directory:

```text
echo 'p = polclass(-509096); print(-509096, " ", poldegree(p), " ", strjoin(apply(t -> Str(t), vector(poldegree(p) + 1, i, polcoef(p, i - 1))), " "))' | gp -q -s 2G > tests/data/hilbert-509096.txt
```

The second, `tests/data/primo-4.3.3-12190bit-format4.out`, is the
12190-bit certificate written by Primo 4.3.3 (`factordb_1100000006274958911.out`).

## Layout

```text
src/
  cert/        the certificate and Primo's Format=4
  verify.rs    the verifier
  point.rs     scalar multiplication in Jacobian coordinates, the order check
  classpoly/   H_D, the genus factors, the class field towers; numeric.rs is all the ball arithmetic
               kummer.rs the Kummer data and the descents through them; store.rs the disk cache
  poly/        the bridge from the integer coefficients to the ring, and
               the root finding: dashu-poly's certified rings, and from
               256 bits on in a degree of 5 or more kron.rs, the random
               splitting with the powering carried by integer products
  disc.rs      the discriminant pool and the cost model
  scan.rs      one step of the descent: square roots, Cornacchia, batch trial division, tests
  downrun.rs   phase 1
  realise.rs   phase 2
  schedule.rs  the alternating schedule: the jobs of the levels on
               background threads, and the checks when the descent is through
  par.rs       std::thread::scope around a queue of indices; a thread can
               let its bursts leave threads to the jobs of a proof
  progress.rs  the progress file
  report.rs    the progress line, the log file and the verbose report
  engine/      the Engine trait, the CPU engine and (feature gpu) the GPU
               engine, which takes the order checks of a step and the
               modular powers of the descent
  prove.rs     prove, is_prime and descend; the options and the schedules
  nt/          the modular inverse (measured faster than the library
               paths), the two halves of BPSW apart, Lucas sequences, and
               the parallel tree drivers of the batch factoring
               (dashu-ntheory has the trees themselves)
examples/
  ecpp.rs      the command line
  timing.rs    the timings above
```

`PERF.md` lists the performance work that is still open, with the numbers
of the whole proofs that priced it (the design document, `PLAN.md`, is in
the git history: every milestone of it is done).

## License

GPL-3.0-or-later; see [COPYING](../COPYING) and [NOTICE](NOTICE) for the
origin of the parts translated from FLINT and from CM.
