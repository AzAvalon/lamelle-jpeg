# Contributing to lamelle-jpeg

Thank you for helping. Bug reports, JPEG files that the decoder reads wrongly, and fixes are
all welcome. For a security issue, do not open a public issue: see [SECURITY.md](SECURITY.md).

## What you need

- Rust: `rust-toolchain.toml` pins the stable version, and rustup installs it on the first build.
- [cargo-nextest](https://nexte.st) for the tests, [cargo-hack](https://github.com/taiki-e/cargo-hack)
  for `make hack`, and [cargo-deny](https://github.com/EmbarkStudios/cargo-deny) for `make audit`.
- For the benchmark and the parity tests: `cmake` and `nasm`, which build libjpeg-turbo for the
  `turbojpeg` crate. libjpeg-turbo is a dependency of the benchmark only: no C is built into the
  decoder.
- For fuzzing and the sanitizers: a nightly toolchain and cargo-fuzz.

## Build and test

Every task is a `make` target, in CI too. The comment above each target in the `Makefile` says
what it does, so `make <target>` on your machine reproduces a CI job.

```sh
make lint          # rustfmt, clippy on every feature set, rustdoc
make test          # the unit and integration tests, then the doc tests
make test-isa      # the tests with the vector kernels capped (LAMELLE_JPEG_SIMD)
make check-stack   # the AVX2 and AVX-512 kernels keep their vectors aligned on the stack (needs objdump)
make pre-commit    # the commit hooks on the whole tree
make lint-bench    # clippy on the benchmark crate (bench/)
make parity        # pixels against libjpeg-turbo on the synthetic files and your tiles
```

## Rules the code follows

- **Untrusted input.** Sizes, offsets and counts read from a file are checked before any
  arithmetic or allocation, and no input may make the decoder panic. `unsafe` is only in the
  `simd` module (the vector kernels, feature `simd`), where each block says why it is sound.
  Without the feature, the crate forbids it.
- **Output.** The decoder gives the pixels of its reference, libjpeg-turbo. A change of
  pixels is a bug, unless it is opt-in.
- **Dependencies.** Edition 2024, the MSRV of `Cargo.toml`, stable Rust. Requirements are at the
  major version (`"1"`, `"0.5"`), without default features. New features are opt-in.
- **Style.** One concept per file; a `mod.rs` holds modules and re-exports only. `use` imports
  rather than long paths. Comments and docs are written in plain sentences.

## Commits and pull requests

- Branch from `develop` and open the pull request against `develop`.
- Commit messages follow [Conventional Commits](https://www.conventionalcommits.org): they make
  the changelog and the version of each release.

## License

lamelle-jpeg is licensed under either of the [Apache License, Version 2.0](LICENSE-APACHE) or the
[MIT license](LICENSE-MIT), at your option. Unless you explicitly state otherwise, any
contribution intentionally submitted for inclusion by you, as defined in the Apache-2.0 license,
shall be dual licensed as above, without any additional terms or conditions.
