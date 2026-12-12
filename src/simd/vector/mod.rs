//! A 128-bit vector of the instruction set at hand, or two side by side (AVX2), and the
//! operations the kernels need. Every operation works within each 128 bits, so the kernels are
//! written once: on AVX2 they process two blocks, or two groups of pixels, at a time.

// In the backends, one `unsafe` block is one vector operation: the precondition of every call in
// it is the same, that the processor has the instruction set, which the module's `cfg` (or the
// `Avx2` value) guarantees. Loads and stores, which also need their bounds, are blocks of their own.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[allow(clippy::multiple_unsafe_ops_per_block)]
mod avx2;
#[cfg(target_arch = "aarch64")]
#[allow(clippy::multiple_unsafe_ops_per_block)]
mod neon;
mod ops;
#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature = "sse2"
))]
#[allow(clippy::multiple_unsafe_ops_per_block)]
mod sse2;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(clippy::multiple_unsafe_ops_per_block)]
mod wasm;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) use avx2::Avx2;
#[cfg(target_arch = "aarch64")]
pub(crate) use neon::Neon;
pub(crate) use ops::Simd;
#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature = "sse2"
))]
pub(crate) use sse2::Sse2;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) use wasm::Wasm;
