# Benchmarks

This page shows how fast lamelle-jpeg decodes the JPEG tiles of whole-slide images, compared with
libjpeg-turbo, zune-jpeg, petunia-jpeg and Bun's JPEG decoder. The numbers come from one run on
dedicated AWS EC2 machines, on the code of version 0.1.0 before its release (commit 1279e03, 13
December 2026). They are the reference that this page keeps.

The full tables, one line per measured cell, are in [bench/results/](bench/results):
`aws-native/cells.tsv` (x86-64 and arm64), `aws-wasm/cells.tsv` (WebAssembly) and
`aws-wide/cells.tsv` (more than 8 bits). The benchmark also runs on GitHub's runners on every push
to `develop` (see [How to run it](#how-to-run-it)). Those machines are shared and noisier, so their
results are never compared with the numbers on this page.

## How we measured

- **Machines:** an AWS EC2 m6a.2xlarge (AMD EPYC 7R13, 8 vCPUs) for x86-64 and an m7g.2xlarge
  (Graviton3, 8 vCPUs) for arm64, on Linux. Nothing else ran on a machine during a run.
  WebAssembly ran under Node.js 24.23.0 on the x86-64 machine.
- **Build:** the release profile (thin LTO), Rust 1.99.1, with the repository's flags
  (`.cargo/config.toml`): `target-cpu=x86-64-v3` on x86-64 and the Graviton2 features on arm64.
  WebAssembly is wasm32-wasip1, built with simd128, with simd128 and relaxed-simd, and with
  neither.
- **Decoders:** lamelle-jpeg, which picks its vector kernels at run time, and the same capped at
  its scalar code. libjpeg-turbo 3.1.0 through the turbojpeg crate 1.5.1 (which builds the copy
  that turbojpeg-sys 1.2.0 bundles), which is how lamelle uses it today, and libjpeg-turbo 3.2.1
  built as a C library (CMake Release) and called from a small C program. zune-jpeg 0.5.15 and
  petunia-jpeg 0.1.2. Bun's JPEG decoder at commit 95ba2136, a local build (Rust
  nightly-2026-11-14, fat LTO, `target-cpu=x86-64-v3` on x86-64).
- **Method:** every decoder decodes each corpus to RGB, into a buffer that the caller owns, with
  all the files in memory. The run is pinned to one core whose SMT sibling stays idle. Each
  measurement runs in its own process: two warm-up passes, then 5 timed passes, and the median
  pass counts. A run makes 7 rounds, and each round measures every decoder once, in turn. The
  result is the median of the rounds.
- **Corpora:** tiles taken from public test slides. [bench/README.md](bench/README.md#corpora)
  lists them, and [bench/corpus.tsv](bench/corpus.tsv) gives the SHA-256 of every file.
- **Pixels:** before a decoder is timed, its pixels are checked against libjpeg-turbo's.
  lamelle-jpeg (with and without its vector kernels, natively and in WebAssembly), the C build of
  libjpeg-turbo and Bun give the same pixels on every tile. zune-jpeg and petunia-jpeg differ on
  some tiles, by up to 4 levels.

## Results

Megapixels per second, higher is better. In brackets: the speed against libjpeg-turbo through
the crate on the same machine.

### x86-64 (AMD EPYC 7R13)

| Corpus | lamelle-jpeg | lamelle-jpeg, scalar | libjpeg-turbo (crate) | libjpeg-turbo (C) | zune-jpeg | petunia-jpeg | Bun |
|---|---:|---:|---:|---:|---:|---:|---:|
| svs | 654 (x1.96) | 172 (x0.52) | 334 (x1.00) | 333 (x1.00) | 308 (x0.92) | 407 (x1.22) | 630 (x1.89) |
| philips | 1299 (x1.63) | 246 (x0.31) | 798 (x1.00) | 803 (x1.01) | 787 (x0.99) | 886 (x1.11) | 1081 (x1.35) |
| ndpi | 717 (x2.11) | 187 (x0.55) | 339 (x1.00) | 341 (x1.00) | 311 (x0.92) | 378 (x1.11) | 622 (x1.83) |
| bif | 600 (x1.84) | 187 (x0.57) | 326 (x1.00) | 321 (x0.98) | 275 (x0.84) | 350 (x1.07) | 576 (x1.76) |
| rgb | 951 (x2.24) | 432 (x1.02) | 425 (x1.00) | 419 (x0.99) | 544 (x1.28) | 661 (x1.56) | 865 (x2.04) |
| gray | 2487 (x3.18) | 810 (x1.03) | 782 (x1.00) | 784 (x1.00) | 1521 (x1.95) | 2092 (x2.67) | 1642 (x2.10) |
| progressive | 966 (x3.31) | 232 (x0.79) | 292 (x1.00) | 278 (x0.95) | 383 (x1.31) | 454 (x1.55) | 851 (x2.91) |

Built without a target CPU (the x86-64 baseline), lamelle-jpeg still chooses its AVX2 kernels at
run time, and runs x1.62 to x3.13 as fast as libjpeg-turbo (run `x86-64-generic` in the raw
data).

### arm64 (Graviton3)

| Corpus | lamelle-jpeg | lamelle-jpeg, scalar | libjpeg-turbo (crate) | libjpeg-turbo (C) | zune-jpeg | petunia-jpeg | Bun |
|---|---:|---:|---:|---:|---:|---:|---:|
| svs | 463 (x1.95) | 150 (x0.63) | 238 (x1.00) | 236 (x0.99) | 236 (x0.99) | 336 (x1.41) | 406 (x1.71) |
| philips | 806 (x1.54) | 239 (x0.46) | 524 (x1.00) | 524 (x1.00) | 510 (x0.97) | 727 (x1.39) | 729 (x1.39) |
| ndpi | 503 (x2.02) | 131 (x0.52) | 249 (x1.00) | 246 (x0.99) | 216 (x0.87) | 313 (x1.26) | 388 (x1.55) |
| bif | 423 (x1.77) | 126 (x0.53) | 239 (x1.00) | 238 (x0.99) | 182 (x0.76) | 293 (x1.23) | 362 (x1.51) |
| rgb | 707 (x1.76) | 312 (x0.78) | 400 (x1.00) | 398 (x0.99) | 424 (x1.06) | 617 (x1.54) | 591 (x1.48) |
| gray | 1939 (x2.00) | 656 (x0.68) | 968 (x1.00) | 974 (x1.01) | 1329 (x1.37) | 1797 (x1.86) | 1389 (x1.44) |
| progressive | 662 (x2.75) | 226 (x0.94) | 240 (x1.00) | 240 (x1.00) | 280 (x1.17) | 365 (x1.52) | 622 (x2.59) |

### WebAssembly (Node.js 24 on the x86-64 machine)

libjpeg-turbo does not run here, so there is no ratio. The relaxed-simd build differs in one
instruction (the colour conversion's Q15 multiply), on inputs where every host gives the same
result, so its pixels are those of the other builds.

| Corpus | lamelle-jpeg, simd128 | lamelle-jpeg, relaxed-simd | lamelle-jpeg, scalar | zune-jpeg | petunia-jpeg |
|---|---:|---:|---:|---:|---:|
| svs | 297 | 302 | 89 | 163 | 216 |
| philips | 509 | 526 | 126 | 324 | 399 |
| ndpi | 317 | 326 | 75 | 163 | 189 |
| bif | 290 | 296 | 71 | 144 | 175 |
| rgb | 435 | 432 | 147 | 256 | 331 |
| gray | 975 | 974 | 400 | 642 | 802 |
| progressive | 411 | 424 | 120 | 145 | 214 |

## More than 8 bits

These are 12-bit DCT images and lossless images of 12 and 16 bits, measured on the same kinds of
machines, in the earlier run of the same code (`aws-wide`; `lamelle-jpeg-bench wide`, see
[bench/README.md](bench/README.md#more-than-8-bits)). The only other decoder of these images is libjpeg-turbo: `tj3Decompress12` and `tj3Decompress16` through
the turbojpeg crate (libjpeg-turbo 3.1.0), and libjpeg-turbo 3.2.1 built as a C library. The method
is the same as above: one pinned core, 7 rounds of 5 passes, the median. The samples are RGB for
images of three components and gray for one component. They are the same as libjpeg-turbo's on
every corpus.

`dct12` (4:2:0), `dct12-444`, `lossless12` and `lossless16` (RGB) are 100 synthetic images of
256 x 256 each, made with libjpeg-turbo's cjpeg as `tools/make-wide.sh` makes the test files.
`real-dct12`, `real-ll12` and `real-ll16` are gray DICOM images: the pydicom test files of the
`dicom-*` corpora, and with them images of the NEMA DICOM WG04 test set (RG2_JPLY, MG1_JPLL,
RG2_JPLL, RG1_JPLL). The terms of the WG04 images are not stated, so they are not shared.

Megapixels per second; in brackets, the speed against libjpeg-turbo through the crate.

### x86-64 (AMD EPYC 7R13), more than 8 bits

| Corpus | lamelle-jpeg | lamelle-jpeg, scalar | libjpeg-turbo (crate) | libjpeg-turbo (C) |
|---|---:|---:|---:|---:|
| dct12 | 283 (x2.15) | 209 (x1.58) | 132 (x1.00) | 122 (x0.92) |
| dct12-444 | 259 (x2.34) | 138 (x1.24) | 111 (x1.00) | 102 (x0.92) |
| lossless12 | 93 (x1.41) | 96 (x1.45) | 66 (x1.00) | 68 (x1.03) |
| lossless16 | 78 (x1.23) | 83 (x1.30) | 64 (x1.00) | 65 (x1.02) |
| real-dct12 | 1399 (x3.05) | 609 (x1.33) | 459 (x1.00) | 446 (x0.97) |
| real-ll12 | 263 (x1.60) | 269 (x1.64) | 164 (x1.00) | 166 (x1.01) |
| real-ll16 | 242 (x1.76) | 241 (x1.76) | 137 (x1.00) | 139 (x1.01) |

### arm64 (Graviton3), more than 8 bits

| Corpus | lamelle-jpeg | lamelle-jpeg, scalar | libjpeg-turbo (crate) | libjpeg-turbo (C) |
|---|---:|---:|---:|---:|
| dct12 | 207 (x1.80) | 105 (x0.91) | 115 (x1.00) | 111 (x0.97) |
| dct12-444 | 173 (x1.81) | 72 (x0.76) | 95 (x1.00) | 93 (x0.98) |
| lossless12 | 70 (x1.26) | 71 (x1.29) | 55 (x1.00) | 56 (x1.02) |
| lossless16 | 63 (x1.17) | 64 (x1.19) | 54 (x1.00) | 55 (x1.02) |
| real-dct12 | 899 (x2.21) | 335 (x0.82) | 407 (x1.00) | 409 (x1.00) |
| real-ll12 | 228 (x1.71) | 227 (x1.71) | 133 (x1.00) | 137 (x1.03) |
| real-ll16 | 202 (x1.72) | 201 (x1.72) | 117 (x1.00) | 117 (x1.00) |

Lossless 8-bit (100 synthetic images, RGB), in Mpx/s: on x86-64, lamelle-jpeg 102, libjpeg-turbo
69 (crate) and 70 (C), Bun 70; on arm64, lamelle-jpeg 77, libjpeg-turbo 58 (crate and C), Bun 78.

## How to run it

`make pull-corpus` downloads the corpora (it needs read access to the bucket, `R2_BUCKET` and the
`AWS_*` variables). `make bench` then runs the native benchmark and `make bench-wasm` the
WebAssembly one. [bench/README.md](bench/README.md) explains the options. On GitHub,
`.github/workflows/bench.yml` runs both on every push to `develop` and on every release, and
publishes the results on the [benchmark site](https://azavalon.github.io/lamelle-jpeg/).
