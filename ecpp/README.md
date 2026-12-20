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
other, in parallel.  Everything the prover does is checked by the verifier
before `prove` returns, so the correctness of a certificate never depends
on the numerics of the class polynomials.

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
- the command line.

Not done:

- the overlap of the descent with the realisation, and a scheduling that
  gives some steps to the GPU and the others to the CPU threads (the
  timings below say what it would gain: little on this machine).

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

`ProveOptions` has the number of threads (all the cores by default), a seed,
the engine, three tuning parameters, `verbose`, and:

- the engine ([`EngineChoice`]) is what multiplies the points of the steps
  and does the modular powers of the descent: `Cpu`; `Gpu { ordinal }`, one
  GPU, with the `gpu` feature; or `Auto` (the default), which takes the
  first GPU for a number of [`AUTO_GPU_BITS`](engine::AUTO_GPU_BITS) bits
  or more when the feature is built in and there is a GPU, and the CPU
  otherwise.  The GPU engine gives the certificate of the CPU engine: the
  curves and the checks are the same, only where they run differs.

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
the cache directory holds.  The number of threads matters because the scan
ranks the candidates by their cost per bit gained, and counts its own cost
as lower when there are more threads.

From the command line:

```text
cargo run --release --example ecpp -- prove [--threads N] [--engine auto|cpu|gpu[N]] [--seed S] [--tdivexp E] [--cache-dir DIR] [--progress FILE] [--out FILE] NUMBER
cargo run --release --example ecpp -- descend [--threads N] [--tdivexp E] [--cache-dir DIR] --progress FILE NUMBER
cargo run --release --example ecpp -- verify [--threads N] FILE
cargo run --release --example ecpp -- is-prime [--threads N] [--engine auto|cpu|gpu[N]] [--seed S] [--tdivexp E] [--cache-dir DIR] NUMBER
```

Numbers are decimal, or hexadecimal with a `0x` prefix.  `prove` writes the
certificate to `FILE` (or the standard output) after checking it with this
crate's verifier; the exit code is 0 for a prime, 1 for a composite or an
invalid certificate, 2 for a wrong command line.

With `--progress FILE`, a proof that is killed is gone on with by running
the same command again.  `descend` runs the first phase alone, the search
for the chain, and prints it; `prove --progress` on the same file then
realises it in a few seconds.  The descent does not depend on the seed:
`--seed` given to that `prove` fixes the seed of the realisation, and the
runs after it take the seed from the file.  The file has to be removed for
a proof from scratch.

For timings: `cargo run --release --example timing -- [threads] [bits...]`,
or `-- [threads] --engine cpu|gpu[N] [bits...]` to time an engine.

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
when restarting).  The descent is the longer phase from 3000 bits on: at
4096 bits, of one proof's 19.6 s on 24 threads, the descent is 10.6 s and
the realisation 5.7 s.  The scan tests the cofactors with a Miller–Rabin
round to base 2 only; the strong Lucas half of BPSW runs at the start of
the realisation, once for the cofactor of each level.  With 24 threads that
took 7 to 10 % off a 5000-bit proof; on one thread it changes nothing.  The
one-thread time at 4096 bits was 243 s at v0.6 (descent 170 s, realisation
60 s); the realisation is 95 s now, and which commit made it dearer was not
traced.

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
than all the checks, so `auto` stays on the CPU below `AUTO_GPU_BITS`
(8192 bits, from where one ladder is shorter than on a core).  Thread for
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
candidate worth its cost), and on composites.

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
               the root finding through dashu-poly's certified rings
  disc.rs      the discriminant pool and the cost model
  scan.rs      one step of the descent: square roots, Cornacchia, batch trial division, tests
  downrun.rs   phase 1
  realise.rs   phase 2
  progress.rs  the progress file
  engine/      the Engine trait, the CPU engine and (feature gpu) the GPU
               engine, which takes the order checks of a step and the
               modular powers of the descent
  prove.rs     prove, is_prime and descend
  nt/          the modular inverse (measured faster than the library
               paths), the two halves of BPSW apart, Lucas sequences, and
               the parallel tree drivers of the batch factoring
               (dashu-ntheory has the trees themselves)
examples/
  ecpp.rs      the command line
  timing.rs    the timings above
```

`PLAN.md` is the design document (in Chinese), with the state of every
milestone, the measurements and the open points.

## License

GPL-3.0-or-later; see [COPYING](../COPYING) and [NOTICE](NOTICE) for the
origin of the parts translated from FLINT and from CM.
