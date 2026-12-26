//! Vector kernels: the only code of the crate with `unsafe` (feature `simd`). They give the bytes
//! of the scalar code, which stays the reference and the fallback.
// On a target without vector kernels (32-bit x86 without SSE2, WebAssembly without `simd128`,
// others) the dispatch always picks the scalar code, and the kernels go unused.
#![cfg_attr(
    not(any(
        all(
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "sse2"
        ),
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128"),
    )),
    allow(dead_code, unused_variables, unused_imports)
)]

mod color;
mod dispatch;
#[cfg(not(target_arch = "aarch64"))]
mod fused;
#[cfg(all(feature = "avx512", any(target_arch = "x86", target_arch = "x86_64")))]
mod fused_avx512;
#[cfg(target_arch = "aarch64")]
mod fused_neon;
mod idct;
mod idct12;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod idct_avx2;
#[cfg(all(feature = "avx512", any(target_arch = "x86", target_arch = "x86_64")))]
mod idct_avx512;
mod idct_dispatch;
#[cfg(target_arch = "aarch64")]
mod idct_neon;
mod isa;
mod rows;
mod upsample;
mod vector;
mod wide;

pub(crate) use idct_dispatch::{Out, inverse_transform};
pub(crate) use idct12::inverse_transform_12;
pub(crate) use isa::Isa;
#[cfg(feature = "fuzzing")]
pub(crate) use isa::{available as available_isas, with as with_isa};
pub(crate) use rows::{
    rgb_row, rgba_row, upsample_h2v1, upsample_h2v2, ycc_bgr_row, ycc_bgra_row, ycc_h2v1_bgr_row,
    ycc_h2v1_bgra_row, ycc_h2v1_rgb_row, ycc_h2v1_rgba_row, ycc_h2v2_bgr_row, ycc_h2v2_bgra_row,
    ycc_h2v2_rgb_row, ycc_h2v2_rgba_row, ycc_rgb_row, ycc_rgba_row,
};
pub(crate) use wide::{
    rgb16_row, rgba16_row, upsample12_h2v1, upsample12_h2v2, ycc12_bgr_row, ycc12_bgra_row,
    ycc12_rgb_row, ycc12_rgba_row,
};

#[cfg(test)]
mod tests;
