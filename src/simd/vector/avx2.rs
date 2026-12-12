//! AVX2: two 128-bit parts per vector. Detected at run time: an [`Avx2`] value is the proof that
//! the processor has it, which makes its instructions sound to run.

use super::Simd;
#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[derive(Clone, Copy)]
pub(crate) struct Avx2(());

impl Avx2 {
    pub(crate) fn detect() -> Option<Self> {
        std::is_x86_feature_detected!("avx2").then_some(Self(()))
    }
}

/// The 128-bit parts of `v`.
#[inline(always)]
fn parts(v: __m256i) -> [__m128i; 2] {
    // SAFETY: AVX2 only (`Avx2::detect`); called by the methods below.
    unsafe { [_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v)] }
}

/// `low` and `high` side by side.
#[inline(always)]
fn join(low: __m128i, high: __m128i) -> __m256i {
    // SAFETY: AVX2 only (`Avx2::detect`); called by the methods below.
    unsafe { _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(low), high) }
}

impl Simd<2> for Avx2 {
    type V = __m256i;
    const BYTE_SHUFFLE: bool = true;

    #[inline(always)]
    fn zero(self) -> __m256i {
        // SAFETY: an `Avx2` exists only on a processor with AVX2 (`Avx2::detect`).
        unsafe { _mm256_setzero_si256() }
    }
    #[inline(always)]
    fn splat_i16(self, value: i16) -> __m256i {
        // SAFETY: an `Avx2` exists only on a processor with AVX2 (`Avx2::detect`).
        unsafe { _mm256_set1_epi16(value) }
    }
    #[inline(always)]
    fn splat_i32(self, value: i32) -> __m256i {
        // SAFETY: an `Avx2` exists only on a processor with AVX2 (`Avx2::detect`).
        unsafe { _mm256_set1_epi32(value) }
    }
    #[inline(always)]
    fn i32x4(self, [a, b, c, d]: [i32; 4]) -> __m256i {
        // SAFETY: an `Avx2` exists only on a processor with AVX2 (`Avx2::detect`).
        unsafe { _mm256_setr_epi32(a, b, c, d, a, b, c, d) }
    }
    #[inline(always)]
    fn add16(self, a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: an `Avx2` exists only on a processor with AVX2 (`Avx2::detect`).
        unsafe { _mm256_add_epi16(a, b) }
    }
    #[inline(always)]
    fn sub16(self, a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: an `Avx2` exists only on a processor with AVX2 (`Avx2::detect`).
        unsafe { _mm256_sub_epi16(a, b) }
    }
    #[inline(always)]
    fn mul16(self, a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: an `Avx2` exists only on a processor with AVX2 (`Avx2::detect`).
        unsafe { _mm256_mullo_epi16(a, b) }
    }
    #[inline(always)]
    fn add32(self, a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: an `Avx2` exists only on a processor with AVX2 (`Avx2::detect`).
        unsafe { _mm256_add_epi32(a, b) }
    }
    #[inline(always)]
    fn sub32(self, a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: an `Avx2` exists only on a processor with AVX2 (`Avx2::detect`).
        unsafe { _mm256_sub_epi32(a, b) }
    }
    #[inline(always)]
    fn mul32(self, a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: an `Avx2` exists only on a processor with AVX2 (`Avx2::detect`).
        unsafe { _mm256_mullo_epi32(a, b) }
    }
    #[inline(always)]
    fn shl32<const N: i32>(self, a: __m256i) -> __m256i {
        // SAFETY: an `Avx2` exists only on a processor with AVX2 (`Avx2::detect`).
        unsafe { _mm256_slli_epi32::<N>(a) }
    }
    #[inline(always)]
    fn or(self, a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: an `Avx2` exists only on a processor with AVX2 (`Avx2::detect`).
        unsafe { _mm256_or_si256(a, b) }
    }
    #[inline(always)]
    fn max16(self, a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: an `Avx2` exists only on a processor with AVX2 (`Avx2::detect`).
        unsafe { _mm256_max_epi16(a, b) }
    }
    #[inline(always)]
    fn min16(self, a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: an `Avx2` exists only on a processor with AVX2 (`Avx2::detect`).
        unsafe { _mm256_min_epi16(a, b) }
    }
    #[inline(always)]
    fn shru16<const N: i32>(self, a: __m256i) -> __m256i {
        // SAFETY: an `Avx2` exists only on a processor with AVX2 (`Avx2::detect`).
        unsafe { _mm256_srli_epi16::<N>(a) }
    }
    #[inline(always)]
    fn load_u16(self, [low, high]: [&[u16; 8]; 2]) -> __m256i {
        // SAFETY: reads the 16 bytes of each row, unaligned.
        let [low, high] = unsafe {
            [
                _mm_loadu_si128(low.as_ptr().cast()),
                _mm_loadu_si128(high.as_ptr().cast()),
            ]
        };
        join(low, high)
    }
    #[inline(always)]
    fn mul_wide16(self, a: __m256i, b: __m256i) -> [__m256i; 3] {
        // SAFETY: an `Avx2` exists only on a processor with AVX2 (`Avx2::detect`).
        unsafe {
            let (low, high) = (_mm256_mullo_epi16(a, b), _mm256_mulhi_epi16(a, b));
            [
                _mm256_unpacklo_epi16(low, high),
                _mm256_unpackhi_epi16(low, high),
                _mm256_xor_si256(high, _mm256_srai_epi16::<15>(low)),
            ]
        }
    }
    #[inline(always)]
    fn any(self, v: __m256i) -> bool {
        // SAFETY: an `Avx2` exists only on a processor with AVX2 (`Avx2::detect`).
        unsafe { _mm256_testz_si256(v, v) == 0 }
    }
    #[inline(always)]
    fn store16(self, v: __m256i, out: [&mut [u16; 8]; 2]) {
        for (part, out) in parts(v).into_iter().zip(out) {
            // SAFETY: writes the 16 bytes of `out`, unaligned.
            unsafe { _mm_storeu_si128(out.as_mut_ptr().cast(), part) }
        }
    }
    #[inline(always)]
    fn mulhrs16(self, a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: an `Avx2` exists only on a processor with AVX2 (`Avx2::detect`).
        unsafe { _mm256_mulhrs_epi16(a, b) }
    }
    #[inline(always)]
    fn shuffle8(self, v: __m256i, table: [u8; 16]) -> __m256i {
        // SAFETY: AVX2 (`Avx2::detect`); the table is loaded from its 16 bytes.
        unsafe {
            _mm256_shuffle_epi8(
                v,
                _mm256_broadcastsi128_si256(_mm_loadu_si128(table.as_ptr().cast())),
            )
        }
    }
    #[inline(always)]
    fn maddubs(self, a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: an `Avx2` exists only on a processor with AVX2 (`Avx2::detect`).
        unsafe { _mm256_maddubs_epi16(a, b) }
    }
    #[inline(always)]
    fn madd(self, a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: an `Avx2` exists only on a processor with AVX2 (`Avx2::detect`).
        unsafe { _mm256_madd_epi16(a, b) }
    }
    #[inline(always)]
    fn pack32(self, a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: an `Avx2` exists only on a processor with AVX2 (`Avx2::detect`).
        unsafe { _mm256_packs_epi32(a, b) }
    }
    #[inline(always)]
    fn pack16(self, a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: an `Avx2` exists only on a processor with AVX2 (`Avx2::detect`).
        unsafe { _mm256_packus_epi16(a, b) }
    }
    #[inline(always)]
    fn zip_low8(self, a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: an `Avx2` exists only on a processor with AVX2 (`Avx2::detect`).
        unsafe { _mm256_unpacklo_epi8(a, b) }
    }
    #[inline(always)]
    fn zip_high8(self, a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: an `Avx2` exists only on a processor with AVX2 (`Avx2::detect`).
        unsafe { _mm256_unpackhi_epi8(a, b) }
    }
    #[inline(always)]
    fn zip_low16(self, a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: an `Avx2` exists only on a processor with AVX2 (`Avx2::detect`).
        unsafe { _mm256_unpacklo_epi16(a, b) }
    }
    #[inline(always)]
    fn zip_high16(self, a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: an `Avx2` exists only on a processor with AVX2 (`Avx2::detect`).
        unsafe { _mm256_unpackhi_epi16(a, b) }
    }
    #[inline(always)]
    fn zip_low32(self, a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: an `Avx2` exists only on a processor with AVX2 (`Avx2::detect`).
        unsafe { _mm256_unpacklo_epi32(a, b) }
    }
    #[inline(always)]
    fn zip_high32(self, a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: an `Avx2` exists only on a processor with AVX2 (`Avx2::detect`).
        unsafe { _mm256_unpackhi_epi32(a, b) }
    }
    #[inline(always)]
    fn zip_low64(self, a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: an `Avx2` exists only on a processor with AVX2 (`Avx2::detect`).
        unsafe { _mm256_unpacklo_epi64(a, b) }
    }
    #[inline(always)]
    fn zip_high64(self, a: __m256i, b: __m256i) -> __m256i {
        // SAFETY: an `Avx2` exists only on a processor with AVX2 (`Avx2::detect`).
        unsafe { _mm256_unpackhi_epi64(a, b) }
    }
    #[inline(always)]
    fn shr16<const N: i32>(self, a: __m256i) -> __m256i {
        // SAFETY: an `Avx2` exists only on a processor with AVX2 (`Avx2::detect`).
        unsafe { _mm256_srai_epi16::<N>(a) }
    }
    #[inline(always)]
    fn shr32<const N: i32>(self, a: __m256i) -> __m256i {
        // SAFETY: an `Avx2` exists only on a processor with AVX2 (`Avx2::detect`).
        unsafe { _mm256_srai_epi32::<N>(a) }
    }

    #[inline(always)]
    fn load16(self, [low, high]: [&[i16; 8]; 2]) -> __m256i {
        // SAFETY: reads the 16 bytes of each row, unaligned.
        let [low, high] = unsafe {
            [
                _mm_loadu_si128(low.as_ptr().cast()),
                _mm_loadu_si128(high.as_ptr().cast()),
            ]
        };
        join(low, high)
    }
    #[inline(always)]
    fn load8(self, [low, high]: [&[u8; 16]; 2]) -> __m256i {
        // SAFETY: reads the 16 bytes of each row, unaligned.
        let [low, high] = unsafe {
            [
                _mm_loadu_si128(low.as_ptr().cast()),
                _mm_loadu_si128(high.as_ptr().cast()),
            ]
        };
        join(low, high)
    }
    #[inline(always)]
    fn store_low8(self, v: __m256i, out: [&mut [u8; 8]; 2]) {
        for (part, out) in parts(v).into_iter().zip(out) {
            // SAFETY: writes the 8 bytes of `out`, unaligned.
            unsafe { _mm_storel_epi64(out.as_mut_ptr().cast(), part) }
        }
    }
    #[inline(always)]
    fn store8(self, v: __m256i, out: [&mut [u8; 16]; 2]) {
        for (part, out) in parts(v).into_iter().zip(out) {
            // SAFETY: writes the 16 bytes of `out`, unaligned.
            unsafe { _mm_storeu_si128(out.as_mut_ptr().cast(), part) }
        }
    }
    #[inline(always)]
    fn store16_in32<const AT: usize>(self, v: __m256i, out: [&mut [u8; 32]; 2]) {
        const { assert!(AT <= 16) };
        for (part, out) in parts(v).into_iter().zip(out) {
            let to = out.as_mut_ptr().wrapping_add(AT);
            // SAFETY: writes 16 bytes from `AT`, which is at most 16, of the 32 of `out`.
            unsafe { _mm_storeu_si128(to.cast(), part) }
        }
    }
    #[inline(always)]
    fn store_pixels_into<const BYTES: usize>(
        self,
        r: __m256i,
        g: __m256i,
        b: __m256i,
        out: &mut [u8],
        at: [usize; 2],
    ) -> bool {
        const { assert!(BYTES == 3 || BYTES == 4) };
        if at.iter().any(|&start| {
            start
                .checked_add(8 * BYTES)
                .is_none_or(|end| end > out.len())
        }) {
            return false;
        }
        let red_green = self.zip_low8(r, g);
        let low_high = if BYTES == 3 {
            let blue = self.zip_low8(b, b);
            let (low, high) = (
                self.zip_low16(red_green, blue),
                self.zip_high16(red_green, blue),
            );
            // SAFETY: AVX2 (`Avx2::detect`). Drops every fourth byte of each 16, into the first 12,
            // then puts the 24 bytes of a part in 16 + 8.
            unsafe {
                let drop_alpha = _mm256_setr_epi8(
                    0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1, 0, 1, 2, 4, 5, 6, 8, 9,
                    10, 12, 13, 14, -1, -1, -1, -1,
                );
                let (low, high) = (
                    _mm256_shuffle_epi8(low, drop_alpha),
                    _mm256_shuffle_epi8(high, drop_alpha),
                );
                [
                    _mm256_or_si256(low, _mm256_slli_si256::<12>(high)),
                    _mm256_srli_si256::<4>(high),
                ]
            }
        } else {
            let blue_alpha = self.zip_low8(b, self.splat_i16(-1));
            [
                self.zip_low16(red_green, blue_alpha),
                self.zip_high16(red_green, blue_alpha),
            ]
        };
        let [first, second] = low_high;
        for ((first, second), &start) in parts(first).into_iter().zip(parts(second)).zip(&at) {
            let to = out.as_mut_ptr().wrapping_add(start);
            // SAFETY: `start + 8 * BYTES` is within `out` (checked above): 16 bytes from `start`.
            unsafe { _mm_storeu_si128(to.cast(), first) };
            if BYTES == 3 {
                // SAFETY: as above: 8 bytes from `start + 16`, which ends at `start + 24`.
                unsafe { _mm_storel_epi64(to.wrapping_add(16).cast(), second) };
            } else {
                // SAFETY: as above: 16 bytes from `start + 16`, which ends at `start + 32`.
                unsafe { _mm_storeu_si128(to.wrapping_add(16).cast(), second) };
            }
        }
        true
    }
    #[inline(always)]
    fn store_rgb(self, r: __m256i, g: __m256i, b: __m256i, out: [&mut [u8; 32]; 2]) {
        let red_green = self.zip_low8(r, g);
        let blue = self.zip_low8(b, b);
        let low = self.zip_low16(red_green, blue);
        let high = self.zip_high16(red_green, blue);
        // SAFETY: AVX2 (`Avx2::detect`). Drops every fourth byte of each part, into its first 12.
        let [low, high] = unsafe {
            let drop_alpha = _mm256_setr_epi8(
                0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1, 0, 1, 2, 4, 5, 6, 8, 9, 10,
                12, 13, 14, -1, -1, -1, -1,
            );
            [
                _mm256_shuffle_epi8(low, drop_alpha),
                _mm256_shuffle_epi8(high, drop_alpha),
            ]
        };
        for ((low, high), out) in parts(low).into_iter().zip(parts(high)).zip(out) {
            let to = out.as_mut_ptr();
            // SAFETY: writes bytes 0 to 16, then 12 to 28, of the 32 of `out`.
            unsafe { _mm_storeu_si128(to.cast(), low) };
            // SAFETY: as above.
            unsafe { _mm_storeu_si128(to.wrapping_add(12).cast(), high) };
        }
    }
}
