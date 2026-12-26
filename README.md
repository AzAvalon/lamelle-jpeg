# lamelle-jpeg

[![CI](https://github.com/AzAvalon/lamelle-jpeg/actions/workflows/ci.yml/badge.svg?branch=develop)](https://github.com/AzAvalon/lamelle-jpeg/actions/workflows/ci.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

lamelle-jpeg is a JPEG decoder written in Rust. It gives the same pixels as libjpeg-turbo, byte
for byte. It is made for the tiles of whole-slide images, as [lamelle](https://github.com/AzAvalon/lamelle)
reads them: many small images, each decoded into a buffer that you own, by a decoder that keeps its
tables and its memory from one tile to the next. What it keeps is bounded: `Limits::max_retained`
(256 MiB by default) is the most it holds after an image, a decode that leaves more or fails frees
it, `Decoder::shrink` frees it on demand and `Decoder::retained_bytes` tells what is held.

```rust,no_run
use lamelle_jpeg::{DecodeOptions, Decoder, PixelFormat};

let tables = std::fs::read("jpegtables.bin")?; // TIFF tag 347, if the file has one
let tile = std::fs::read("tile.jpg")?;

let mut decoder = Decoder::new();
decoder.set_tables(&tables)?;
let header = decoder.read_header(&tile)?;
let (width, height) = header.scaled_size(8);
let stride = width as usize * 3;
let mut pixels = vec![0; stride * height as usize];
decoder.decode_into(&tile, &DecodeOptions::new(PixelFormat::Rgb), &mut pixels, stride)?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

## What it reads

It reads baseline, extended, progressive, arithmetic-coded and lossless JPEG, with any sampling
factors that libjpeg-turbo accepts. It writes RGB, RGBA, BGR, BGRA or gray pixels, at full size or
scaled by 1/8 to 7/8. Arithmetic-coded lossless images (SOF11) are refused with
`Error::Unsupported`, and so is a lossless YCbCr image decoded into pixels (its planes do decode).

- `read_header` reads the size, components, sampling, precision, coding, restart interval and
  colour markers without decoding the image.
- `set_tables` takes the tables that TIFF stores apart from its tiles (`JPEGTABLES`).
- The colour transform comes from the file's markers, as in libjpeg, or from you:
  `ColorTransform::None` takes three components as R, G and B, as Aperio's RGB tiles need.
- `decode_into_u16` writes `u16` samples of an image of any precision, in the image's own range
  (0 to `2^precision - 1`, not scaled to 16 bits). Images of more than 8 bits, as DICOM stores them
  (12-bit DCT, lossless of 9 to 16 bits), give the values of libjpeg-turbo's `tj3Decompress12` and
  `tj3Decompress16`, at full size. An 8-bit image gives `decode_into`'s samples widened to `u16`,
  in every format and at every scale that `decode_into` takes. `decode_into` refuses an image of
  more than 8 bits (`Error::WrongSampleType`).
- `decode_planes_into` gives the components as coded, without upsampling or colour conversion, as
  TurboJPEG's `tj3DecompressToYUVPlanes8`.
- `DecodeOptions::with_crop` decodes a rectangle of the image (scaled or not), as libjpeg-turbo's
  `jpeg_crop_scanline` and `jpeg_skip_scanlines` do: its left edge moves to a whole iMCU, which
  `Header::cropped_rect` tells. Only its blocks are transformed, upsampled and converted, and the
  decode stops after its last row; with restart markers, strict decoding passes over the
  intervals before it without decoding them. Its pixels are those of the whole image, byte for
  byte, at its edges too (where libjpeg-turbo's own crop differs).

A decoder that has decoded a tile allocates nothing for the next tile of the same layout.

## Untrusted input

Decoding is strict by default: scan data that ends early or is corrupt is an error, where
libjpeg-turbo warns and fills the rest with grey. `DecodeOptions::with_strict(false)` gives
libjpeg-turbo's image instead. Arithmetic-coded data that ends early is not an error, because
encoders leave out its last zero bytes; so a few hundred bytes can declare a frame of hundreds of
megapixels. `with_max_frame` refuses a frame larger than the tile you expect, and `Limits` bound
the pixels and the memory of a decode before anything is allocated. No input may make the decoder
panic, and fuzz targets check it.

## Features

| Feature | What it adds |
|---|---|
| `simd` (default) | The vector kernels: SSE2 and AVX2 on x86-64 (chosen at run time), NEON on aarch64, `simd128` on WebAssembly. `LAMELLE_JPEG_SIMD=scalar` (or `sse2`) caps them; a level that the processor lacks changes nothing. This is the only code with `unsafe`: without the feature, the crate forbids `unsafe` and gives the same pixels, more slowly. |
| `avx512` | AVX-512 kernels besides those of `simd`, for the x86-64 processors that have it (Ice Lake, Zen 4 and later). Off by default. It gives the same pixels, a little faster on some images, and the processor is still checked at run time: the others keep AVX2. `LAMELLE_JPEG_SIMD=avx2` caps it. |
| `fuzzing` | The entry points of the fuzz targets. They are not part of the API. |

On WebAssembly, `-C target-feature=+relaxed-simd` (with `+simd128`) is a few percent faster where
the runtime has it (Chrome, Node.js). The pixels stay the same on every host.

## Speed

On AWS x86-64 and Graviton3 machines, lamelle-jpeg decodes slide tiles 1.5 to 3.3 times as fast as
libjpeg-turbo. [BENCH.md](https://github.com/AzAvalon/lamelle-jpeg/blob/develop/BENCH.md) gives the
numbers and how they were measured.

## Support

lamelle-jpeg needs Rust 1.99 or later (edition 2024). CI tests it on Linux (x86-64 and aarch64)
and macOS (Apple silicon), on 32-bit x86, and on WebAssembly (`wasm32-wasip1`). Report a
vulnerability as [SECURITY.md](https://github.com/AzAvalon/lamelle-jpeg/blob/develop/SECURITY.md)
explains, and read [CONTRIBUTING.md](https://github.com/AzAvalon/lamelle-jpeg/blob/develop/CONTRIBUTING.md)
to build, test and send changes.

## License

lamelle-jpeg is licensed under the MIT license or the Apache License, Version 2.0, at your option.
It derives from Bun's JPEG codec, which derives from libjpeg-turbo, so it is based in part on the
work of the Independent JPEG Group. Its sparse inverse DCT follows an idea of
[petunia](https://github.com/ymvk/petunia) (MPL-2.0), without any of its code.
[NOTICE.md](https://github.com/AzAvalon/lamelle-jpeg/blob/develop/NOTICE.md) gives the origins and
the licences that come with them. Unless you state otherwise, a contribution you submit is
licensed the same way, without any other terms.
