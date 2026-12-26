#![doc = include_str!("../README.md")]
// All `unsafe` is in the `simd` module; without the feature, there is none.
#![cfg_attr(not(feature = "simd"), forbid(unsafe_code))]
#![cfg_attr(feature = "simd", deny(unsafe_code))]
// Images come from anywhere: a panic must not be reachable from the input.
#![deny(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable
)]
#![warn(unused_must_use)]

// The C files and functions that comments name are in
// https://github.com/libjpeg-turbo/libjpeg-turbo/tree/c85e6b905bf237038faa936dab160ebfc5da0344/src
mod coefficients;
mod color;
mod decoder;
mod entropy;
mod error;
#[cfg(feature = "fuzzing")]
pub mod fuzzing;
mod header;
mod idct;
mod options;
mod output;
#[cfg(feature = "simd")]
#[allow(unsafe_code)]
mod simd;
mod slices;
mod syntax;

pub use decoder::Decoder;
pub use error::{Error, Result};
pub use header::{Coding, ColorCoding, Header};
pub use options::{ColorTransform, DecodeOptions, Limits, PixelFormat, Rect};

/// The instruction set of the kernels in this process: `scalar`, `sse2`, `avx2`, `avx512`, `neon`
/// or `simd128`. For the benchmarks: not part of the API.
#[doc(hidden)]
pub fn simd_level() -> &'static str {
    #[cfg(feature = "simd")]
    return simd::Isa::current().name();
    #[cfg(not(feature = "simd"))]
    "scalar"
}

/// In a frame, and in a scan.
const MAX_COMPONENTS: usize = 4;
