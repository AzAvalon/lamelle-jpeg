# Fuzz targets of lamelle-jpeg

Coverage-guided fuzzing ([cargo-fuzz](https://github.com/rust-fuzz/cargo-fuzz), libFuzzer). A
target passes when every input ends in an image or an error. A panic, a hang, a crash, more
memory than the limit, or the error `Internal` (which the code rules out) is a bug.

| Target | Input | Checks |
|---|---|---|
| `decode` | a mode byte (format, scale, colour transform or planes, strict or lenient), then the stream | no panic, no `Internal`, the same result from a decoder that has decoded another image first |
| `reuse` | a mode byte, a cap byte, a 2-byte little-endian length, an image A of that length (any bytes), then an image B | a decoder that decoded A (or A and `shrink`) gives for B what a new one gives, and keeps no more than its cap |
| `tables` | a mode byte, a 2-byte little-endian length, a table-specification stream of that length, then an abbreviated stream | the same, and a second decode with the same decoder gives the same result |
| `differential` | a mode byte, then the stream | the same at every instruction set; where libjpeg-turbo decodes the stream with no error and no warning and every dequantized coefficient is in range (`IN_RANGE`), its bytes, strict or lenient; for 12-bit and lossless images of 9 to 16 bits, its samples (`tj3Decompress12`, `tj3Decompress16`) |
| `header` | a mode byte, then the stream | the headers alone: sizes that hold together, and no image decoded from headers that `read_header` refuses |
| `crop` | a mode byte, 4 bytes that pick a crop (a mode for the planes: one mostly outside the image), then the stream | at every instruction set, strict and lenient: the crop (`DecodeOptions::with_crop`) is decoded first and neither panics nor gives `Error::Internal`, whether the whole image decodes or not; where both decode, the crop is the rectangle of `Header::cropped_rect` in the whole image, byte for byte, and where the whole image decodes, so does the crop; a crop outside the image, or of a lossless image, is refused |

The entry points are in `lamelle_jpeg::fuzzing` (feature `fuzzing`). An image larger than 4
megapixels (as scaled) is not decoded: it must be refused by `with_max_frame`, by
`Limits::max_pixels` and for want of a buffer, each with its own error. Decodes take at most 64 MiB
(`Limits::max_memory`), which libjpeg-turbo does not limit: where that refuses an image that
libjpeg-turbo decodes, a decode with the default limits must give it. The rows, and those of the
planes, are a few bytes apart in the buffer, and a byte written between them is a bug. The `differential` target decodes each input at every instruction set of the processor; `decode` at the best one only.

## Running

Nightly Rust and cargo-fuzz; the differential target builds libjpeg-turbo (cmake, nasm). From
the repository root, or with `make fuzz FUZZ_TARGET=<target> FUZZ_SECONDS=<n>`:

```sh
cargo +nightly fuzz run -a decode fuzz/corpus/decode fuzz/seeds/decode -- \
  -max_total_time=600 -rss_limit_mb=2048 -max_len=65536 -timeout=30
```

`-a` keeps debug assertions and overflow checks in the optimised build. The seeds
(`fuzz/seeds/<target>/`; `differential` takes those of `decode`) are the synthetic and wide test
files in each target's layout (`tools/make-fuzz-seeds.py`). Inputs that once failed are in `fuzz/regressions/<target>/`. A
test (`fuzzing::tests`, feature `fuzzing`) replays the seeds and regressions.

## A failure

Make the input small (`cargo +nightly fuzz tmin -a <target> <file>`), fix the decoder where the
value enters (a bound or a checked operation), and keep the input in `fuzz/regressions/<target>/`.
