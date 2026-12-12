//! SSE2, the baseline of x86-64.

use super::Simd;
#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[derive(Clone, Copy)]
pub(crate) struct Sse2;

impl Simd<1> for Sse2 {
    type V = __m128i;

    #[inline(always)]
    fn zero(self) -> __m128i {
        // SAFETY: SSE2 is part of the target (`cfg(target_feature = "sse2")` on this module).
        unsafe { _mm_setzero_si128() }
    }
    #[inline(always)]
    fn splat_i16(self, value: i16) -> __m128i {
        // SAFETY: SSE2 is part of the target (`cfg(target_feature = "sse2")` on this module).
        unsafe { _mm_set1_epi16(value) }
    }
    #[inline(always)]
    fn splat_i32(self, value: i32) -> __m128i {
        // SAFETY: SSE2 is part of the target (`cfg(target_feature = "sse2")` on this module).
        unsafe { _mm_set1_epi32(value) }
    }
    #[inline(always)]
    fn i32x4(self, [a, b, c, d]: [i32; 4]) -> __m128i {
        // SAFETY: SSE2 is part of the target (`cfg(target_feature = "sse2")` on this module).
        unsafe { _mm_setr_epi32(a, b, c, d) }
    }
    #[inline(always)]
    fn add16(self, a: __m128i, b: __m128i) -> __m128i {
        // SAFETY: SSE2 is part of the target (`cfg(target_feature = "sse2")` on this module).
        unsafe { _mm_add_epi16(a, b) }
    }
    #[inline(always)]
    fn sub16(self, a: __m128i, b: __m128i) -> __m128i {
        // SAFETY: SSE2 is part of the target (`cfg(target_feature = "sse2")` on this module).
        unsafe { _mm_sub_epi16(a, b) }
    }
    #[inline(always)]
    fn mul16(self, a: __m128i, b: __m128i) -> __m128i {
        // SAFETY: SSE2 is part of the target (`cfg(target_feature = "sse2")` on this module).
        unsafe { _mm_mullo_epi16(a, b) }
    }
    #[inline(always)]
    fn add32(self, a: __m128i, b: __m128i) -> __m128i {
        // SAFETY: SSE2 is part of the target (`cfg(target_feature = "sse2")` on this module).
        unsafe { _mm_add_epi32(a, b) }
    }
    #[inline(always)]
    fn sub32(self, a: __m128i, b: __m128i) -> __m128i {
        // SAFETY: SSE2 is part of the target (`cfg(target_feature = "sse2")` on this module).
        unsafe { _mm_sub_epi32(a, b) }
    }
    #[inline(always)]
    fn mul32(self, a: __m128i, b: __m128i) -> __m128i {
        #[cfg(target_feature = "sse4.1")]
        // SAFETY: SSE4.1 is part of the target.
        let product = unsafe { _mm_mullo_epi32(a, b) };
        #[cfg(not(target_feature = "sse4.1"))]
        // SAFETY: SSE2 is part of the target (`cfg(target_feature = "sse2")` on this module).
        let product = unsafe {
            // the 64-bit products of the even lanes, then of the odd ones: their low halves
            let even = _mm_mul_epu32(a, b);
            let odd = _mm_mul_epu32(_mm_srli_epi64::<32>(a), _mm_srli_epi64::<32>(b));
            _mm_unpacklo_epi32(
                _mm_shuffle_epi32::<0b00_00_10_00>(even),
                _mm_shuffle_epi32::<0b00_00_10_00>(odd),
            )
        };
        product
    }
    #[inline(always)]
    fn shl32<const N: i32>(self, a: __m128i) -> __m128i {
        // SAFETY: SSE2 is part of the target (`cfg(target_feature = "sse2")` on this module).
        unsafe { _mm_slli_epi32::<N>(a) }
    }
    #[inline(always)]
    fn or(self, a: __m128i, b: __m128i) -> __m128i {
        // SAFETY: SSE2 is part of the target (`cfg(target_feature = "sse2")` on this module).
        unsafe { _mm_or_si128(a, b) }
    }
    #[inline(always)]
    fn max16(self, a: __m128i, b: __m128i) -> __m128i {
        // SAFETY: SSE2 is part of the target (`cfg(target_feature = "sse2")` on this module).
        unsafe { _mm_max_epi16(a, b) }
    }
    #[inline(always)]
    fn min16(self, a: __m128i, b: __m128i) -> __m128i {
        // SAFETY: SSE2 is part of the target (`cfg(target_feature = "sse2")` on this module).
        unsafe { _mm_min_epi16(a, b) }
    }
    #[inline(always)]
    fn shru16<const N: i32>(self, a: __m128i) -> __m128i {
        // SAFETY: SSE2 is part of the target (`cfg(target_feature = "sse2")` on this module).
        unsafe { _mm_srli_epi16::<N>(a) }
    }
    #[inline(always)]
    fn load_u16(self, [row]: [&[u16; 8]; 1]) -> __m128i {
        // SAFETY: reads the 16 bytes of `row`, unaligned.
        unsafe { _mm_loadu_si128(row.as_ptr().cast()) }
    }
    #[inline(always)]
    fn mul_wide16(self, a: __m128i, b: __m128i) -> [__m128i; 3] {
        // SAFETY: SSE2 is part of the target (`cfg(target_feature = "sse2")` on this module).
        unsafe {
            let (low, high) = (_mm_mullo_epi16(a, b), _mm_mulhi_epi16(a, b));
            [
                _mm_unpacklo_epi16(low, high),
                _mm_unpackhi_epi16(low, high),
                _mm_xor_si128(high, _mm_srai_epi16::<15>(low)),
            ]
        }
    }
    #[inline(always)]
    fn any(self, v: __m128i) -> bool {
        // SAFETY: SSE2 is part of the target (`cfg(target_feature = "sse2")` on this module).
        unsafe { _mm_movemask_epi8(_mm_cmpeq_epi8(v, _mm_setzero_si128())) != 0xffff }
    }
    #[inline(always)]
    fn store16(self, v: __m128i, [out]: [&mut [u16; 8]; 1]) {
        // SAFETY: writes the 16 bytes of `out`, unaligned.
        unsafe { _mm_storeu_si128(out.as_mut_ptr().cast(), v) }
    }
    #[inline(always)]
    fn madd(self, a: __m128i, b: __m128i) -> __m128i {
        // SAFETY: SSE2 is part of the target (`cfg(target_feature = "sse2")` on this module).
        unsafe { _mm_madd_epi16(a, b) }
    }
    #[inline(always)]
    fn shr16<const N: i32>(self, a: __m128i) -> __m128i {
        // SAFETY: SSE2 is part of the target (`cfg(target_feature = "sse2")` on this module).
        unsafe { _mm_srai_epi16::<N>(a) }
    }
    #[inline(always)]
    fn shr32<const N: i32>(self, a: __m128i) -> __m128i {
        // SAFETY: SSE2 is part of the target (`cfg(target_feature = "sse2")` on this module).
        unsafe { _mm_srai_epi32::<N>(a) }
    }
    #[inline(always)]
    fn pack32(self, a: __m128i, b: __m128i) -> __m128i {
        // SAFETY: SSE2 is part of the target (`cfg(target_feature = "sse2")` on this module).
        unsafe { _mm_packs_epi32(a, b) }
    }
    #[inline(always)]
    fn pack16(self, a: __m128i, b: __m128i) -> __m128i {
        // SAFETY: SSE2 is part of the target (`cfg(target_feature = "sse2")` on this module).
        unsafe { _mm_packus_epi16(a, b) }
    }
    #[inline(always)]
    fn zip_low8(self, a: __m128i, b: __m128i) -> __m128i {
        // SAFETY: SSE2 is part of the target (`cfg(target_feature = "sse2")` on this module).
        unsafe { _mm_unpacklo_epi8(a, b) }
    }
    #[inline(always)]
    fn zip_high8(self, a: __m128i, b: __m128i) -> __m128i {
        // SAFETY: SSE2 is part of the target (`cfg(target_feature = "sse2")` on this module).
        unsafe { _mm_unpackhi_epi8(a, b) }
    }
    #[inline(always)]
    fn zip_low16(self, a: __m128i, b: __m128i) -> __m128i {
        // SAFETY: SSE2 is part of the target (`cfg(target_feature = "sse2")` on this module).
        unsafe { _mm_unpacklo_epi16(a, b) }
    }
    #[inline(always)]
    fn zip_high16(self, a: __m128i, b: __m128i) -> __m128i {
        // SAFETY: SSE2 is part of the target (`cfg(target_feature = "sse2")` on this module).
        unsafe { _mm_unpackhi_epi16(a, b) }
    }
    #[inline(always)]
    fn zip_low32(self, a: __m128i, b: __m128i) -> __m128i {
        // SAFETY: SSE2 is part of the target (`cfg(target_feature = "sse2")` on this module).
        unsafe { _mm_unpacklo_epi32(a, b) }
    }
    #[inline(always)]
    fn zip_high32(self, a: __m128i, b: __m128i) -> __m128i {
        // SAFETY: SSE2 is part of the target (`cfg(target_feature = "sse2")` on this module).
        unsafe { _mm_unpackhi_epi32(a, b) }
    }
    #[inline(always)]
    fn zip_low64(self, a: __m128i, b: __m128i) -> __m128i {
        // SAFETY: SSE2 is part of the target (`cfg(target_feature = "sse2")` on this module).
        unsafe { _mm_unpacklo_epi64(a, b) }
    }
    #[inline(always)]
    fn zip_high64(self, a: __m128i, b: __m128i) -> __m128i {
        // SAFETY: SSE2 is part of the target (`cfg(target_feature = "sse2")` on this module).
        unsafe { _mm_unpackhi_epi64(a, b) }
    }

    #[inline(always)]
    fn load16(self, [row]: [&[i16; 8]; 1]) -> __m128i {
        // SAFETY: reads the 16 bytes of `row`, unaligned.
        unsafe { _mm_loadu_si128(row.as_ptr().cast()) }
    }
    #[inline(always)]
    fn load8(self, [row]: [&[u8; 16]; 1]) -> __m128i {
        // SAFETY: reads the 16 bytes of `row`, unaligned.
        unsafe { _mm_loadu_si128(row.as_ptr().cast()) }
    }
    #[inline(always)]
    fn store_low8(self, v: __m128i, [out]: [&mut [u8; 8]; 1]) {
        // SAFETY: writes the 8 bytes of `out`, unaligned.
        unsafe { _mm_storel_epi64(out.as_mut_ptr().cast(), v) }
    }
    #[inline(always)]
    fn store8(self, v: __m128i, [out]: [&mut [u8; 16]; 1]) {
        // SAFETY: writes the 16 bytes of `out`, unaligned.
        unsafe { _mm_storeu_si128(out.as_mut_ptr().cast(), v) }
    }
    #[inline(always)]
    fn store16_in32<const AT: usize>(self, v: __m128i, [out]: [&mut [u8; 32]; 1]) {
        const { assert!(AT <= 16) };
        let to = out.as_mut_ptr().wrapping_add(AT);
        // SAFETY: writes 16 bytes from `AT`, which is at most 16, of the 32 of `out`.
        unsafe { _mm_storeu_si128(to.cast(), v) }
    }
}
