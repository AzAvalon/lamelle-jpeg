# Notice

This file records where the code of lamelle-jpeg comes from, and the licences that come with it.

## Origin

lamelle-jpeg starts from the JPEG codec of Bun:

- Origin: [oven-sh/bun](https://github.com/oven-sh/bun), directory `src/jpeg`, at commit
  `95ba213631dd9d9eacc86daafbfc1c9c89872620` ("image: replace libjpeg-turbo with a JPEG codec in
  Rust (#49024)", 2026-11-15). Later fixes in Bun can be compared with this code and ported.
- Licence of Bun: MIT. Bun's repository states it in its `LICENSE.md`, which is kept unchanged in
  [licenses/bun-LICENSE.md](licenses/bun-LICENSE.md). The MIT licence text is in
  [licenses/bun-MIT.txt](licenses/bun-MIT.txt).
- Bun's codec derives from libjpeg-turbo 3.2.0
  ([libjpeg-turbo/libjpeg-turbo](https://github.com/libjpeg-turbo/libjpeg-turbo), commit
  `c85e6b905bf237038faa936dab160ebfc5da0344`, which the source comments refer to). It is therefore
  **based in part on the work of the Independent JPEG Group**. libjpeg-turbo is covered by the IJG
  licence, the Modified (3-clause) BSD licence and the zlib licence:
  [licenses/libjpeg-turbo.txt](licenses/libjpeg-turbo.txt). No libjpeg-turbo code is linked.
- Bun runs the codec's transforms and colour conversions in C++ kernels built on Google Highway
  (Apache-2.0). Those kernels are not part of the imported directory and are not used here:
  lamelle-jpeg has its own Rust versions of them.

## Changes from Bun's codec

- The encoder is removed (`encoder.rs`, `sequential_encoder.rs`, `progressive_encoder.rs`,
  `strips.rs`, `bit_writer.rs`, `segment_writer.rs`, and the encoder parts of `huffman.rs`).
- Bun's internal crates (`bun_alloc`, `bun_core`, `bun_highway`) and `thiserror` are not used.
- It builds on stable Rust: there is no `hint_prefetch` (the prefetches are dropped) and no
  `vec_fallible_shrink` (only the encoder used it).
- Blocks of coefficients are stored row by row, not in the interleaved order of the Highway
  kernels.
- The Highway kernels (inverse DCT, YCbCr to RGB) are replaced by Rust code with the same
  arithmetic, which is that of libjpeg-turbo: scalar code (the reference), and vector kernels
  written with `core::arch` (module `simd`, features `simd` and `avx512`).

## Ideas from other projects

The sparse inverse DCT (blocks whose coefficients are zero outside the top-left 4 by 4 take a
shorter transform) follows an idea of [petunia](https://github.com/ymvk/petunia) (by ymvk,
MPL-2.0) and of an experimental branch of libjpeg-turbo by the author of this repository. No
petunia code is copied: the kernel is our own, and its arithmetic is libjpeg-turbo's.
