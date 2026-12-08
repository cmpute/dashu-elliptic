# dashu-elliptic

Elliptic curve algorithms and GPU arithmetic backends built on [dashu-int](https://crates.io/crates/dashu-int).

## Workspace Crates

| Directory | Crate | Description |
|---|---|---|
| [`ecpp`](ecpp/) | `dashu-ecpp` | Elliptic curve primality proving (ECPP) and Primo `Format=4` certificate verification on the CPU |
| [`monty-cuda`](monty-cuda/) | `dashu-monty-cuda` | Batch Montgomery arithmetic and elliptic curve ladders on NVIDIA GPUs (CUDA) |

## Building & Testing

The default workspace member is `ecpp` (pure Rust, no CUDA required):

```text
cargo test              # tests dashu-ecpp
cargo test --release
cargo clippy --all-targets
```

Building `monty-cuda` requires the CUDA toolkit (`nvcc`); running its GPU tests requires an NVIDIA GPU and driver:

```text
cargo test -p dashu-monty-cuda
```

See each crate's README ([`ecpp/README.md`](ecpp/README.md), [`monty-cuda/README.md`](monty-cuda/README.md)) for details, CLI usage, and benchmarks.

## License

GPL-3.0-or-later; see [COPYING](COPYING) and the per-crate `NOTICE` files for third-party origins.
