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
- the command line.

Not done:

- the descent by Kummer theory of FLINT: here every level of a class field
  tower is descended by polynomial powers, 0.3 p^2 scalar multiplications for
  a level of degree p, so the discriminants of large class number are
  expensive and the scan avoids them;
- the GPU engine (`EngineChoice::Gpu` is an error), a disk cache for the
  class polynomial data, resumable descents;
- continuing a descent when the pool has no candidate left for a number: the
  proof starts over with a larger pool (20 s at 4096 bits; one of the three
  primes timed there needs it).

Whether Primo itself accepts the certificates this crate writes has not
been tried (they carry no `[Signature]`): please try one with
`Menu > Verify` and report.

## Usage

From Rust:

```rust
use dashu_ecpp::{prove, verify, ProveOptions};
use dashu_int::UBig;

let n: UBig = "10000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000267".parse().unwrap();
let options = ProveOptions { threads: Some(4), seed: Some(1), verbose: true, ..Default::default() };
let certificate = prove(&n, &options)?; // verified before it is returned
verify(&n, &certificate)?;
print!("{}", certificate.to_primo());
```

`ProveOptions` has the number of threads (all the cores by default), a seed
(the same n, seed and number of threads give the same certificate; the
number of threads matters because the scan tests more cofactors and counts
its own cost as lower when it has more), the engine, three tuning parameters
and `verbose`.

From the command line:

```text
cargo run --release --example ecpp -- prove [--threads N] [--seed S] [--tdivexp E] [--out FILE] NUMBER
cargo run --release --example ecpp -- verify [--threads N] FILE
cargo run --release --example ecpp -- is-prime NUMBER
```

Numbers are decimal, or hexadecimal with a `0x` prefix.  `prove` writes the
certificate to `FILE` (or the standard output) after checking it with this
crate's verifier; the exit code is 0 for a prime, 1 for a composite or an
invalid certificate, 2 for a wrong command line.

For timings: `cargo run --release --example timing -- [threads] [bits...]`.

## Timings

Release build on a 2 x Xeon Gold 6462C (`available_parallelism` reports 24),
random primes with the three top bits set, three of each size (two for the
slow cases): the range is the shortest to the longest.

| bits | 1 thread | 24 threads |
|---|---|---|
| 1024 | 0.9 - 1.1 s | 0.4 - 0.5 s |
| 2048 | 8.8 - 12.6 s | 2.3 - 3.5 s |
| 3000 | 64 - 74 s | 10 - 12 s |
| 4096 | 253 - 388 s | 27 - 54 s |

One of the 4096-bit primes needs a second pool: the default one has no
candidate for one number of its chain, and the descent starts over.

For comparison, the single-core times FLINT's documentation gives for the
two small numbers: 10^100 + 267 in 17 ms (here 18 ms, 8 steps), 2^521 - 1 in
84 ms (here 96 ms, 17 steps).  FLINT was not run here: the module is not in
a release yet.

Verification: the 4096-bit certificates above in 0.4 s on 24 threads (9 to
10 s on one); the 12190-bit, 363-step certificate written by Primo 4.3.3
(`tests/data/primo-4.3.3-12190bit-format4.out`) in 25 s on 24 threads.

## Tests

```text
cargo test              # debug: a minute and a half
cargo test --release    # 20 seconds
cargo clippy --all-targets
```

The vectors: class polynomials against PARI (`tests/data/hilbert-*.txt`,
the one with 500 classes is ignored by default), class numbers against
PARI, the towers and the genus factors against the Hilbert class
polynomials, certificates written by Primo (256, 768 and 12190 bits, the
last ignored by default),
tampering with every field of every kind of step, and the prover on random
primes from 40 to 300 digits, on the two numbers above, on a 1040-bit prime
with 1, 2 and 4 threads, on FLINT's regression case (1950 bits, n = 7 mod
8, where the first two pools have no candidate worth its cost), and on
composites.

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
  poly/        what dashu-poly lacks for the descent: evaluation, roots
  qfb.rs       binary quadratic forms, the composition series of the class group
  disc.rs      the discriminant pool and the cost model
  scan.rs      one step of the descent: square roots, Cornacchia, batch trial division, tests
  downrun.rs   phase 1
  realise.rs   phase 2
  engine/      the Engine trait and the CPU engine
  prove.rs     prove and is_prime
  nt/          sieves, product and remainder trees, Lucas sequences
examples/
  ecpp.rs      the command line
  timing.rs    the timings above
```

`PLAN.md` is the design document (in Chinese), with the state of every
milestone, the measurements and the open points.

## License

GPL-3.0-or-later; see [COPYING](COPYING) and [NOTICE](NOTICE) for the
origin of the parts translated from FLINT and from CM.
