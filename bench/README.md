# `bench/`: lamelle-jpeg against other JPEG decoders

This is a crate of the workspace (`lamelle-jpeg-bench`) that is never published. It keeps the
libraries that lamelle-jpeg is compared with out of the decoder's dependencies. It holds:

- the benchmark (`lamelle-jpeg-bench run`, `wide` for more than 8 bits, and `crop` for crops);
- the pixel tests against libjpeg-turbo (`tests/parity.rs`, `make parity`);
- the list of the corpora with their SHA-256 (`corpus.tsv`);
- the benchmark site and the script that builds it (`pages/` and `ci/`);
- the reference runs of [BENCH.md](../BENCH.md), from dedicated machines (`results/`). They are kept
  apart from the results of GitHub's runners: the site never shows them, and the two are never
  compared.

## The decoders

| Id | What |
|---|---|
| `lamelle-jpeg` | this repository with its vector kernels: AVX2 on x86-64, NEON on arm64 |
| `lamelle-jpeg-avx512` | the same with the AVX-512 kernels (feature `avx512`), only on a processor that lamelle-jpeg uses them on; on another, a run that names it says that it is skipped |
| `lamelle-jpeg-scalar` | the same, capped at the scalar code (`LAMELLE_JPEG_SIMD=scalar`) |
| `libjpeg-turbo` | libjpeg-turbo through the `turbojpeg` crate, built as lamelle builds it (the reference of the pixels) |
| `zune-jpeg` | zune-jpeg, lamelle's pure-Rust decoder today, with lamelle's options |
| `petunia-jpeg` | petunia-jpeg (MPL-2.0; a dependency of this crate only) |

The competitors are at their latest release on crates.io.

Other builds join a run as external commands, with `--external <id>=<command>`: for example
libjpeg-turbo's C library through a small C program, Bun's decoder, or an earlier build of
lamelle-jpeg. A command takes `-reps <n> <files>` and prints `median_ms=<ms>` after two warm-up
passes, and optionally `level=<level>`, the instruction set it ran at. With `-fnv <files>` it prints the FNV-1a 64 of each file's RGB pixels, which the run
compares with libjpeg-turbo's. An external's id is `<lib>` or `<lib>@<variant>` (the row's `lib`
and `variant`). `lamelle-jpeg-bench external <decoder>` makes the bench binary itself such a
command: it runs at the best level of the processor, AVX-512 included, unless `LAMELLE_JPEG_SIMD` caps
it.

## How it measures

- Every decoder decodes each corpus to RGB, into a buffer that the caller owns, at full size.
- All the files of a corpus are in memory. A measurement is a child process: two warm-up passes
  over the corpus, then `--reps` timed passes. The child reports the median pass and its peak
  resident memory.
- A run makes `--rounds` rounds. In each round, every decoder is measured once, in turn. The result
  is the median of the rounds, and every round is kept in `rounds_ms`.
- Before timing, every decoder's pixels are compared with libjpeg-turbo's, tile by tile. A
  difference of lamelle-jpeg fails the run; the differences of the others are recorded (`pixels`).
- `make bench` pins the run to one core (`taskset`).
- A row's scenario names the processor family: `rgb x86_64`, `rgb aarch64` or `rgb wasm32`. Its `cpu`
  is the processor, and `level` the instruction set that lamelle-jpeg says it used. GitHub's
  processors change from run to run: some runs have rows of AVX-512, others do not.

Results go to `--out`: `summary.json` (the rows that the site reads: `lib`, `slide` (the corpus),
`scenario`, `variant`, and the metrics `ms_per_tile`, `mpx_per_s`, `x_vs_libjpeg_turbo` and
`rss_peak_mib`) and `results.jsonl`.

## The site

The history page and the page of one commit (`pages/`) show the runs that `ci/pages.py` stores.
Each run keeps what its runners recorded (processor, compiler and flags, rounds and passes) and
the versions of the other decoders from `Cargo.lock`. The pages show these in their section
"Measurement setup", and "not recorded" for a run without them. Both open on x86-64; the address
of a page keeps its filters.

## Pull requests

A pull request carrying the label `bench` runs `make bench-self` (and `make bench-self-wasm`)
instead of the comparison: lamelle-jpeg of the pull request against its base (`BASE`, the merge
commit's first parent), no other library, on a few corpora (`BENCH_SELF_CORPORA`). The kernels are
`simd` (AVX2 on x86-64) and `scalar`, and `avx512` if both builds have it on the runner. Both builds are
externals of one `run`; each round measures base, pr, pr, base (rows `base-<kernel>`,
`pr-<kernel>`, and `.2` for the second pass), on one runner. `bench/ci/ab.py` reports PR / base per
corpus and kernel and flags a cell only past a noise bound; the `report` job puts it in the job
summary and in one comment on the pull request, replaced on each run. A run by hand takes the
inputs `mode`, `base` and `reps`.

## WebAssembly

`make bench-wasm` builds the bench binary for wasm32-wasip1 three times (with simd128, with
simd128 and relaxed-simd, and with neither) and runs it under Node.js 24 or newer
(`tools/wasi-run.mjs`). Each build is an external decoder of the native harness: `lamelle-jpeg`
(variant `simd`, `relaxed` or `scalar`), `zune-jpeg` and `petunia-jpeg`, on the same corpora. Their
pixels are checked against libjpeg-turbo's hashes. The rows have the scenario `rgb wasm32`, and the
results go to `BENCH_WASM_OUT` (default `target/bench-wasm`).

## More than 8 bits

`lamelle-jpeg-bench wide --corpus <name>=<dir> ...` times 12-bit DCT images and lossless images of
9 to 16 bits: lamelle-jpeg's `decode_into_u16` against libjpeg-turbo's `tj3Decompress12` and
`tj3Decompress16`, the only other decoder of these images. Both decoders give RGB samples in one
process, each round timing each decoder in turn, and the samples are compared first. It prints one
JSON row per decoder and corpus.

## Crops

`lamelle-jpeg-bench crop [--reps 21]` times a 512-pixel-wide crop (`DecodeOptions::with_crop`)
against the whole image: of an NDPI-like strip of 3840 by 8 pixels (4:2:2 and 4:4:4) and of a 4096
by 4096 frame (4:2:0), without restart markers and with them. It needs no corpus: the images are
made on the spot with libjpeg-turbo's encoder, and the crop's pixels are checked against the whole
image first. It prints a Markdown table (median ms of `reps` passes, in one process).

## Corpora

`corpus.tsv` lists every file with its SHA-256, its size and the slide it was taken from. The
files are in lamelle's test-slide bucket under `codecs/jpeg/`, and `make pull-corpus` downloads
and checks them. The 8-bit corpora come from public test slides. The `dicom-*` corpora, for
`lamelle-jpeg-bench wide`, are the JPEG streams (frame 1) of four DICOM test files of
[pydicom/pylibjpeg-data](https://github.com/pydicom/pylibjpeg-data) (MIT).

| Corpus | Tiles | From |
|---|---|---|
| `svs` | 300 | Aperio CMU-2.svs, level 0, 256 x 256, 4:4:4 |
| `philips` | 100 | Philips-2.tiff, level 0, 512 x 512, 4:2:0 |
| `ndpi` | 30 | Hamamatsu OS-1.ndpi, 32 restart intervals stacked, 4096 x 256 |
| `bif` | 40 | Ventana bif0.bif, level 2, 1024 x 1360 |
| `rgb` | 400 | the svs and philips tiles with an Adobe marker of transform 0 (RGB-coded) |
| `gray` | 100 | the philips tiles, `jpegtran -grayscale` (lossless) |
| `progressive` | 100 | the philips tiles, `jpegtran -progressive` (lossless) |
| `dicom-dct12` | 1 | JPEGExtended_1s_1f_u_16_12: 12-bit DCT, gray, 256 x 1024 |
| `dicom-ll12` | 1 | JPEGLossless_1s_1f_u_16_12: lossless 12-bit, gray, 1024 x 1024 |
| `dicom-ll16` | 2 | JPEGLosslessP14SV1_1s_1f_u_16_16 (800 x 535) and 532_JPEGLossless_VOI (2021 x 2021): lossless 16-bit, gray |

## `make` targets

| Target | What |
|---|---|
| `make pull-corpus` | downloads the corpora to `CORPUS_DIR` (default `.corpus`) and checks them; needs `R2_BUCKET` and the `AWS_*` variables |
| `make bench` | the run (`BENCH_CORPORA`) on core `BENCH_CPU`, results in `BENCH_OUT` (default `target/bench`) |
| `make bench-wasm` | the WebAssembly run under Node.js 24, results in `BENCH_WASM_OUT` |
| `make bench-site` | the site of `BENCH_OUT` alone, in `target/site` |
| `make bench-preview` | serves `target/site` on `PORT` (default 18767) |
| `make parity` | the pixel tests, also on the directories of `LAMELLE_JPEG_CORPUS` |

`.github/workflows/bench.yml` runs `make bench` on GitHub's Arm and x86-64 runners and
`make bench-wasm` on the x86-64 runner, then publishes the three on the
[benchmark site](https://azavalon.github.io/lamelle-jpeg/).
