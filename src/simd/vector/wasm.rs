//! WebAssembly SIMD (128-bit), when the module is built with `+simd128`. Its arithmetic is
//! safe; loads and stores take pointers.
//!
//! Built with `+relaxed-simd` as well, the Q15 multiply takes the relaxed instruction, on inputs
//! where the relaxed-simd proposal leaves its result fully determined (never both operands
//! -32768), so the bytes stay those of every other build on every host.

use super::Simd;
use core::arch::wasm32::*;

#[derive(Clone, Copy)]
pub(crate) struct Wasm;

impl Simd<1> for Wasm {
    type V = v128;

    #[inline(always)]
    fn zero(self) -> v128 {
        i16x8_splat(0)
    }
    #[inline(always)]
    fn splat_i16(self, value: i16) -> v128 {
        i16x8_splat(value)
    }
    #[inline(always)]
    fn splat_i32(self, value: i32) -> v128 {
        i32x4_splat(value)
    }
    #[inline(always)]
    fn i32x4(self, [a, b, c, d]: [i32; 4]) -> v128 {
        i32x4(a, b, c, d)
    }
    #[inline(always)]
    fn add16(self, a: v128, b: v128) -> v128 {
        i16x8_add(a, b)
    }
    #[inline(always)]
    fn sub16(self, a: v128, b: v128) -> v128 {
        i16x8_sub(a, b)
    }
    #[inline(always)]
    fn mul16(self, a: v128, b: v128) -> v128 {
        i16x8_mul(a, b)
    }
    #[inline(always)]
    fn add32(self, a: v128, b: v128) -> v128 {
        i32x4_add(a, b)
    }
    #[inline(always)]
    fn sub32(self, a: v128, b: v128) -> v128 {
        i32x4_sub(a, b)
    }
    #[inline(always)]
    fn mul32(self, a: v128, b: v128) -> v128 {
        i32x4_mul(a, b)
    }
    #[inline(always)]
    fn shl32<const N: i32>(self, a: v128) -> v128 {
        i32x4_shl(a, N.cast_unsigned())
    }
    #[inline(always)]
    fn or(self, a: v128, b: v128) -> v128 {
        v128_or(a, b)
    }
    #[inline(always)]
    fn max16(self, a: v128, b: v128) -> v128 {
        i16x8_max(a, b)
    }
    #[inline(always)]
    fn min16(self, a: v128, b: v128) -> v128 {
        i16x8_min(a, b)
    }
    #[inline(always)]
    fn shru16<const N: i32>(self, a: v128) -> v128 {
        u16x8_shr(a, N.cast_unsigned())
    }
    #[inline(always)]
    fn load_u16(self, [row]: [&[u16; 8]; 1]) -> v128 {
        // SAFETY: reads the 16 bytes of `row`.
        unsafe { v128_load(row.as_ptr().cast()) }
    }
    #[inline(always)]
    fn mul_wide16(self, a: v128, b: v128) -> [v128; 3] {
        let low = i32x4_extmul_low_i16x8(a, b);
        let high = i32x4_extmul_high_i16x8(a, b);
        // the products saturated to 16 bits, widened back, against the products
        let saturated = i16x8_narrow_i32x4(low, high);
        let low_misfit = v128_xor(i32x4_extend_low_i16x8(saturated), low);
        let high_misfit = v128_xor(i32x4_extend_high_i16x8(saturated), high);
        [low, high, v128_or(low_misfit, high_misfit)]
    }
    #[inline(always)]
    fn any(self, v: v128) -> bool {
        v128_any_true(v)
    }
    #[inline(always)]
    fn store16(self, v: v128, [out]: [&mut [u16; 8]; 1]) {
        // SAFETY: writes the 16 bytes of `out`.
        unsafe { v128_store(out.as_mut_ptr().cast(), v) }
    }
    #[inline(always)]
    fn mulhrs16(self, a: v128, b: v128) -> v128 {
        // The relaxed form differs only when both lanes are -32768, which the callers' constant
        // weights never are.
        #[cfg(target_feature = "relaxed-simd")]
        return i16x8_relaxed_q15mulr(a, b);
        #[cfg(not(target_feature = "relaxed-simd"))]
        i16x8_q15mulr_sat(a, b)
    }
    #[inline(always)]
    fn madd(self, a: v128, b: v128) -> v128 {
        i32x4_dot_i16x8(a, b)
    }
    #[inline(always)]
    fn shr16<const N: i32>(self, a: v128) -> v128 {
        i16x8_shr(a, N.cast_unsigned())
    }
    #[inline(always)]
    fn shr32<const N: i32>(self, a: v128) -> v128 {
        i32x4_shr(a, N.cast_unsigned())
    }
    #[inline(always)]
    fn pack32(self, a: v128, b: v128) -> v128 {
        i16x8_narrow_i32x4(a, b)
    }
    #[inline(always)]
    fn pack16(self, a: v128, b: v128) -> v128 {
        u8x16_narrow_i16x8(a, b)
    }
    #[inline(always)]
    fn zip_low8(self, a: v128, b: v128) -> v128 {
        i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(a, b)
    }
    #[inline(always)]
    fn zip_high8(self, a: v128, b: v128) -> v128 {
        i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(a, b)
    }
    #[inline(always)]
    fn zip_low16(self, a: v128, b: v128) -> v128 {
        i16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(a, b)
    }
    #[inline(always)]
    fn zip_high16(self, a: v128, b: v128) -> v128 {
        i16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(a, b)
    }
    #[inline(always)]
    fn zip_low32(self, a: v128, b: v128) -> v128 {
        i32x4_shuffle::<0, 4, 1, 5>(a, b)
    }
    #[inline(always)]
    fn zip_high32(self, a: v128, b: v128) -> v128 {
        i32x4_shuffle::<2, 6, 3, 7>(a, b)
    }
    #[inline(always)]
    fn lanes16_from<const N: usize>(self, low: v128, high: v128) -> v128 {
        const { assert!(N == 1 || N == 2) };
        if N == 1 {
            i16x8_shuffle::<1, 2, 3, 4, 5, 6, 7, 8>(low, high)
        } else {
            i16x8_shuffle::<2, 3, 4, 5, 6, 7, 8, 9>(low, high)
        }
    }
    #[inline(always)]
    fn zip_low64(self, a: v128, b: v128) -> v128 {
        i64x2_shuffle::<0, 2>(a, b)
    }
    #[inline(always)]
    fn zip_high64(self, a: v128, b: v128) -> v128 {
        i64x2_shuffle::<1, 3>(a, b)
    }

    #[inline(always)]
    fn load16(self, [row]: [&[i16; 8]; 1]) -> v128 {
        // SAFETY: reads the 16 bytes of `row`; WebAssembly loads need no alignment.
        unsafe { v128_load(row.as_ptr().cast()) }
    }
    #[inline(always)]
    fn load8(self, [row]: [&[u8; 16]; 1]) -> v128 {
        // SAFETY: reads the 16 bytes of `row`.
        unsafe { v128_load(row.as_ptr().cast()) }
    }
    #[inline(always)]
    fn store_low8(self, v: v128, [out]: [&mut [u8; 8]; 1]) {
        // SAFETY: writes the 8 bytes of `out`.
        unsafe { v128_store64_lane::<0>(v, out.as_mut_ptr().cast()) }
    }
    #[inline(always)]
    fn store8(self, v: v128, [out]: [&mut [u8; 16]; 1]) {
        // SAFETY: writes the 16 bytes of `out`.
        unsafe { v128_store(out.as_mut_ptr().cast(), v) }
    }
    #[inline(always)]
    fn store16_in32<const AT: usize>(self, v: v128, [out]: [&mut [u8; 32]; 1]) {
        const { assert!(AT <= 16) };
        let to = out.as_mut_ptr().wrapping_add(AT);
        // SAFETY: writes 16 bytes from `AT`, which is at most 16, of the 32 of `out`.
        unsafe { v128_store(to.cast(), v) }
    }
    #[inline(always)]
    fn store_pixels_into<const BYTES: usize>(
        self,
        r: v128,
        g: v128,
        b: v128,
        out: &mut [u8],
        [start]: [usize; 1],
    ) -> bool {
        const { assert!(BYTES == 3 || BYTES == 4) };
        let Some(to) = out.get_mut(start..).and_then(|it| it.get_mut(..8 * BYTES)) else {
            return false;
        };
        let red_green = self.zip_low8(r, g);
        let to = to.as_mut_ptr();
        if BYTES == 3 {
            let first =
                i8x16_shuffle::<0, 1, 16, 2, 3, 17, 4, 5, 18, 6, 7, 19, 8, 9, 20, 10>(red_green, b);
            let second = i8x16_shuffle::<11, 21, 12, 13, 22, 14, 15, 23, 0, 0, 0, 0, 0, 0, 0, 0>(
                red_green, b,
            );
            // SAFETY: writes bytes 0 to 16 of the 24 of `to`.
            unsafe { v128_store(to.cast(), first) };
            // SAFETY: writes bytes 16 to 24 of the 24 of `to`.
            unsafe { v128_store64_lane::<0>(second, to.wrapping_add(16).cast()) };
        } else {
            let blue_alpha = self.zip_low8(b, i16x8_splat(-1));
            // SAFETY: writes bytes 0 to 16 of the 32 of `to`.
            unsafe { v128_store(to.cast(), self.zip_low16(red_green, blue_alpha)) };
            // SAFETY: writes bytes 16 to 32 of the 32 of `to`.
            unsafe {
                v128_store(
                    to.wrapping_add(16).cast(),
                    self.zip_high16(red_green, blue_alpha),
                )
            };
        }
        true
    }
    #[inline(always)]
    fn store_rgb(self, r: v128, g: v128, b: v128, [out]: [&mut [u8; 32]; 1]) {
        // r0 g0 r1 g1 ... r7 g7, then the 8 blues after it.
        let red_green = self.zip_low8(r, g);
        let [first, second] = {
            [
                i8x16_shuffle::<0, 1, 16, 2, 3, 17, 4, 5, 18, 6, 7, 19, 8, 9, 20, 10>(red_green, b),
                i8x16_shuffle::<11, 21, 12, 13, 22, 14, 15, 23, 0, 0, 0, 0, 0, 0, 0, 0>(
                    red_green, b,
                ),
            ]
        };
        let to = out.as_mut_ptr();
        // SAFETY: writes bytes 0 to 16 of the 32 of `out`.
        unsafe { v128_store(to.cast(), first) };
        // SAFETY: writes bytes 16 to 32 of the 32 of `out`.
        unsafe { v128_store(to.wrapping_add(16).cast(), second) };
    }
}
