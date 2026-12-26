//! Calls a kernel with the instruction set at hand.

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use core::{hint::black_box, mem::MaybeUninit};

/// Aligns the stack frame of the AVX2 or AVX-512 function that calls it to 64 bytes, a cache line.
/// The compiler keeps there the vectors it has no register for, and by itself aligns the frame to
/// 16 bytes only: such a vector may then cross a page, which costs many cycles at each access.
/// Where it lands depends on what the callers and the libraries put on the stack, so the same code
/// is fast in one program and slow in another. `make check-stack` checks the frames.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[inline(always)]
pub(super) fn align_frame() {
    #[repr(align(64))]
    struct Line(MaybeUninit<[u8; 64]>);
    // The compiler must give the place to `black_box`, so it aligns the frame.
    black_box(&Line(MaybeUninit::uninit()).0);
}

/// Defines `$name`, which calls the generic kernel `$kernel` with the vector type of the current
/// instruction set (an AVX2 kernel through a `target_feature` function), or returns `$none`.
/// `wide` is the call of the AVX-512 kernel (feature `avx512`), for rows of which `$first` holds a
/// whole vector.
macro_rules! dispatch {
    ($(#[$doc:meta])* $vis:vis fn $name:ident($($arg:ident: $ty:ty),* $(,)?) -> $ret:ty = $kernel:ident or $none:expr
        $(, wide($first:ident) = $wide:expr)?) => {
        $(#[$doc])*
        $vis fn $name($($arg: $ty),*) -> $ret {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            #[target_feature(enable = "avx2")]
            fn avx2(s: $crate::simd::vector::Avx2, $($arg: $ty),*) -> $ret {
                $crate::simd::dispatch::align_frame();
                $kernel(s, $($arg),*)
            }
            match $crate::simd::isa::Isa::current() {
                $(
                    #[cfg(all(feature = "avx512", any(target_arch = "x86", target_arch = "x86_64")))]
                    $crate::simd::isa::Isa::Avx512
                        if $first.len() >= $crate::simd::fused_avx512::STEP
                            && $crate::simd::isa::has_avx512() =>
                    {
                        // SAFETY: the processor has the AVX-512 extensions (`has_avx512`).
                        unsafe { $wide }
                    }
                )?
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                isa if isa >= $crate::simd::isa::Isa::Avx2 => match $crate::simd::vector::Avx2::detect() {
                    // SAFETY: the processor has AVX2 (`Avx2::detect`).
                    Some(s) => unsafe { avx2(s, $($arg),*) },
                    None => $none,
                },
                #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2"))]
                $crate::simd::isa::Isa::Sse2 => $kernel($crate::simd::vector::Sse2, $($arg),*),
                #[cfg(target_arch = "aarch64")]
                $crate::simd::isa::Isa::Neon => $kernel($crate::simd::vector::Neon, $($arg),*),
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                $crate::simd::isa::Isa::Simd128 => $kernel($crate::simd::vector::Wasm, $($arg),*),
                _ => $none,
            }
        }
    };
}

pub(crate) use dispatch;
