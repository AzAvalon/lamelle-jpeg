# Benchmarks

This page shows how fast lamelle-jpeg decodes the JPEG tiles of whole-slide images, compared with
libjpeg-turbo, zune-jpeg, petunia-jpeg and Bun's JPEG decoder. The numbers come from one run on
dedicated AWS EC2 machines, on the code of version 0.1.0 before its release. They are the
reference that this page keeps.

The full tables, one line per measured cell, are in [bench/results/](bench/results):
`aws-native/cells.tsv` (x86-64 and arm64), `aws-wasm/cells.tsv` (WebAssembly) and
`aws-wide/cells.tsv` (more than 8 bits). The benchmark also runs on GitHub's runners on every push
to `develop` (see [How to run it](#how-to-run-it)). Those machines are shared and noisier, so their
results are never compared with the numbers on this page.

## How we measured

- **Machines:** an AWS EC2 m6a.2xlarge (AMD EPYC 7R13, 8 vCPUs) for x86-64 and an m7g.2xlarge
  (Graviton3, 8 vCPUs) for arm64, on Linux. Nothing else ran on a machine during a run.
  WebAssembly ran under Node.js 24.23.0 on the x86-64 machine.
- **Build:** the release profile (thin LTO), Rust 1.99.0, with the repository's flags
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
| svs | 695 (x2.09) | 172 (x0.52) | 333 (x1.00) | 331 (x0.99) | 307 (x0.92) | 406 (x1.22) | 624 (x1.87) |
| philips | 1330 (x1.67) | 248 (x0.31) | 797 (x1.00) | 803 (x1.01) | 779 (x0.98) | 904 (x1.14) | 1086 (x1.36) |
| ndpi | 750 (x2.22) | 190 (x0.56) | 338 (x1.00) | 339 (x1.00) | 301 (x0.89) | 376 (x1.11) | 625 (x1.85) |
| bif | 631 (x1.94) | 191 (x0.59) | 325 (x1.00) | 320 (x0.98) | 264 (x0.81) | 349 (x1.07) | 572 (x1.76) |
| rgb | 993 (x2.34) | 443 (x1.04) | 424 (x1.00) | 424 (x1.00) | 526 (x1.24) | 659 (x1.55) | 854 (x2.01) |
| gray | 2554 (x3.29) | 812 (x1.04) | 778 (x1.00) | 784 (x1.01) | 1495 (x1.92) | 2096 (x2.70) | 1624 (x2.09) |
| progressive | 966 (x3.33) | 232 (x0.80) | 290 (x1.00) | 277 (x0.95) | 380 (x1.31) | 455 (x1.57) | 842 (x2.90) |

Built without a target CPU (the x86-64 baseline), lamelle-jpeg still chooses its AVX2 kernels at
run time, and runs x1.68 to x3.30 as fast as libjpeg-turbo (run `x86-64-generic` in the raw
data).

### arm64 (Graviton3)

| Corpus | lamelle-jpeg | lamelle-jpeg, scalar | libjpeg-turbo (crate) | libjpeg-turbo (C) | zune-jpeg | petunia-jpeg | Bun |
|---|---:|---:|---:|---:|---:|---:|---:|
| svs | 470 (x1.98) | 151 (x0.64) | 237 (x1.00) | 236 (x0.99) | 238 (x1.00) | 337 (x1.42) | 406 (x1.71) |
| philips | 810 (x1.54) | 240 (x0.46) | 524 (x1.00) | 523 (x1.00) | 510 (x0.97) | 735 (x1.40) | 728 (x1.39) |
| ndpi | 499 (x2.02) | 131 (x0.53) | 247 (x1.00) | 246 (x1.00) | 217 (x0.88) | 314 (x1.27) | 388 (x1.57) |
| bif | 426 (x1.79) | 126 (x0.53) | 238 (x1.00) | 237 (x1.00) | 183 (x0.77) | 294 (x1.23) | 362 (x1.52) |
| rgb | 716 (x1.79) | 312 (x0.78) | 399 (x1.00) | 398 (x1.00) | 426 (x1.07) | 619 (x1.55) | 590 (x1.48) |
| gray | 1932 (x2.01) | 652 (x0.68) | 963 (x1.00) | 975 (x1.01) | 1338 (x1.39) | 1805 (x1.87) | 1387 (x1.44) |
| progressive | 666 (x2.77) | 226 (x0.94) | 240 (x1.00) | 239 (x1.00) | 278 (x1.16) | 359 (x1.50) | 618 (x2.57) |

### WebAssembly (Node.js 24 on the x86-64 machine)

libjpeg-turbo does not run here, so there is no ratio. The relaxed-simd build differs in one
instruction (the colour conversion's Q15 multiply), on inputs where every host gives the same
result, so its pixels are those of the other builds.

| Corpus | lamelle-jpeg, simd128 | lamelle-jpeg, relaxed-simd | lamelle-jpeg, scalar | zune-jpeg | petunia-jpeg |
|---|---:|---:|---:|---:|---:|
| svs | 302 | 306 | 89 | 164 | 219 |
| philips | 504 | 517 | 126 | 323 | 400 |
| ndpi | 317 | 322 | 75 | 164 | 189 |
| bif | 285 | 292 | 71 | 144 | 175 |
| rgb | 434 | 438 | 147 | 256 | 330 |
| gray | 971 | 975 | 401 | 643 | 806 |
| progressive | 412 | 427 | 120 | 145 | 213 |

## More than 8 bits

These are 12-bit DCT images and lossless images of 12 and 16 bits, measured on the same machines
(`lamelle-jpeg-bench wide`, see [bench/README.md](bench/README.md#more-than-8-bits)). The only
other decoder of these images is libjpeg-turbo: `tj3Decompress12` and `tj3Decompress16` through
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

Lossless 8-bit (100 synthetic images, RGB), Mpx/s: on x86-64 lamelle-jpeg 102, libjpeg-turbo 69
(crate) and 70 (C), Bun 70; on arm64 lamelle-jpeg 77, libjpeg-turbo 58 (crate and C), Bun 78.

Lossless 8-bit (100 synthetic images, RGB), in Mpx/s: on x86-64, lamelle-jpeg 102, libjpeg-turbo
69 (crate) and 70 (C), Bun 70; on arm64, lamelle-jpeg 77, libjpeg-turbo 58 (crate and C), Bun 78.

## How to run it

`make pull-corpus` downloads the corpora (it needs read access to the bucket, `R2_BUCKET` and the
`AWS_*` variables). `make bench` then runs the native benchmark and `make bench-wasm` the
WebAssembly one. [bench/README.md](bench/README.md) explains the options. On GitHub,
`.github/workflows/bench.yml` runs both on every push to `develop` and on every release, and
publishes the results on the [benchmark site](https://azavalon.github.io/lamelle-jpeg/).
