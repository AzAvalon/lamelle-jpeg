//! NEON, always present on arm64 (Linux, Apple silicon).

use super::Simd;
use core::arch::aarch64::*;

#[derive(Clone, Copy)]
pub(crate) struct Neon;

#[inline(always)]
fn s32(v: int16x8_t) -> int32x4_t {
    // SAFETY: NEON is part of every arm64 target.
    unsafe { vreinterpretq_s32_s16(v) }
}

#[inline(always)]
fn u8s(v: int16x8_t) -> uint8x16_t {
    // SAFETY: NEON is part of every arm64 target.
    unsafe { vreinterpretq_u8_s16(v) }
}

#[inline(always)]
fn from_s32(v: int32x4_t) -> int16x8_t {
    // SAFETY: NEON is part of every arm64 target.
    unsafe { vreinterpretq_s16_s32(v) }
}

#[inline(always)]
fn from_u8(v: uint8x16_t) -> int16x8_t {
    // SAFETY: NEON is part of every arm64 target.
    unsafe { vreinterpretq_s16_u8(v) }
}

impl Simd<1> for Neon {
    type V = int16x8_t;

    #[inline(always)]
    fn zero(self) -> int16x8_t {
        // SAFETY: NEON is part of every arm64 target.
        unsafe { vdupq_n_s16(0) }
    }
    #[inline(always)]
    fn splat_i16(self, value: i16) -> int16x8_t {
        // SAFETY: NEON is part of every arm64 target.
        unsafe { vdupq_n_s16(value) }
    }
    #[inline(always)]
    fn splat_i32(self, value: i32) -> int16x8_t {
        // SAFETY: NEON is part of every arm64 target.
        unsafe { from_s32(vdupq_n_s32(value)) }
    }
    #[inline(always)]
    fn i32x4(self, lanes: [i32; 4]) -> int16x8_t {
        // SAFETY: reads the 16 bytes of `lanes`.
        from_s32(unsafe { vld1q_s32(lanes.as_ptr()) })
    }
    #[inline(always)]
    fn add16(self, a: int16x8_t, b: int16x8_t) -> int16x8_t {
        // SAFETY: NEON is part of every arm64 target.
        unsafe { vaddq_s16(a, b) }
    }
    #[inline(always)]
    fn sub16(self, a: int16x8_t, b: int16x8_t) -> int16x8_t {
        // SAFETY: NEON is part of every arm64 target.
        unsafe { vsubq_s16(a, b) }
    }
    #[inline(always)]
    fn mul16(self, a: int16x8_t, b: int16x8_t) -> int16x8_t {
        // SAFETY: NEON is part of every arm64 target.
        unsafe { vmulq_s16(a, b) }
    }
    #[inline(always)]
    fn add32(self, a: int16x8_t, b: int16x8_t) -> int16x8_t {
        // SAFETY: NEON is part of every arm64 target.
        unsafe { from_s32(vaddq_s32(s32(a), s32(b))) }
    }
    #[inline(always)]
    fn sub32(self, a: int16x8_t, b: int16x8_t) -> int16x8_t {
        // SAFETY: NEON is part of every arm64 target.
        unsafe { from_s32(vsubq_s32(s32(a), s32(b))) }
    }
    #[inline(always)]
    fn mul32(self, a: int16x8_t, b: int16x8_t) -> int16x8_t {
        // SAFETY: NEON is part of every arm64 target.
        unsafe { from_s32(vmulq_s32(s32(a), s32(b))) }
    }
    #[inline(always)]
    fn shl32<const N: i32>(self, a: int16x8_t) -> int16x8_t {
        // SAFETY: NEON is part of every arm64 target.
        unsafe { from_s32(vshlq_n_s32::<N>(s32(a))) }
    }
    #[inline(always)]
    fn or(self, a: int16x8_t, b: int16x8_t) -> int16x8_t {
        // SAFETY: NEON is part of every arm64 target.
        unsafe { vorrq_s16(a, b) }
    }
    #[inline(always)]
    fn max16(self, a: int16x8_t, b: int16x8_t) -> int16x8_t {
        // SAFETY: NEON is part of every arm64 target.
        unsafe { vmaxq_s16(a, b) }
    }
    #[inline(always)]
    fn min16(self, a: int16x8_t, b: int16x8_t) -> int16x8_t {
        // SAFETY: NEON is part of every arm64 target.
        unsafe { vminq_s16(a, b) }
    }
    #[inline(always)]
    fn shru16<const N: i32>(self, a: int16x8_t) -> int16x8_t {
        // SAFETY: NEON is part of every arm64 target.
        unsafe { vreinterpretq_s16_u16(vshrq_n_u16::<N>(vreinterpretq_u16_s16(a))) }
    }
    #[inline(always)]
    fn load_u16(self, [row]: [&[u16; 8]; 1]) -> int16x8_t {
        // SAFETY: reads the 16 bytes of `row`.
        unsafe { vreinterpretq_s16_u16(vld1q_u16(row.as_ptr())) }
    }
    #[inline(always)]
    fn mul_wide16(self, a: int16x8_t, b: int16x8_t) -> [int16x8_t; 3] {
        // SAFETY: NEON is part of every arm64 target.
        unsafe {
            let low = vmull_s16(vget_low_s16(a), vget_low_s16(b));
            let high = vmull_high_s16(a, b);
            // the products saturated to 16 bits, widened back, against the products
            let low_misfit = veorq_s32(vmovl_s16(vqmovn_s32(low)), low);
            let high_misfit = veorq_s32(vmovl_s16(vqmovn_s32(high)), high);
            [
                from_s32(low),
                from_s32(high),
                from_s32(vorrq_s32(low_misfit, high_misfit)),
            ]
        }
    }
    #[inline(always)]
    fn any(self, v: int16x8_t) -> bool {
        // SAFETY: NEON is part of every arm64 target.
        unsafe { vmaxvq_u16(vreinterpretq_u16_s16(v)) != 0 }
    }
    #[inline(always)]
    fn store16(self, v: int16x8_t, [out]: [&mut [u16; 8]; 1]) {
        // SAFETY: writes the 16 bytes of `out`.
        unsafe { vst1q_u16(out.as_mut_ptr(), vreinterpretq_u16_s16(v)) }
    }
    #[inline(always)]
    fn mulhrs16(self, a: int16x8_t, b: int16x8_t) -> int16x8_t {
        // SAFETY: NEON is part of every arm64 target.
        unsafe { vqrdmulhq_s16(a, b) }
    }
    #[inline(always)]
    fn shuffle8(self, v: int16x8_t, table: [u8; 16]) -> int16x8_t {
        // SAFETY: reads the 16 bytes of `table`; NEON is part of every arm64 target.
        unsafe { from_u8(vqtbl1q_u8(u8s(v), vld1q_u8(table.as_ptr()))) }
    }
    #[inline(always)]
    fn maddubs(self, a: int16x8_t, b: int16x8_t) -> int16x8_t {
        // SAFETY: NEON is part of every arm64 target.
        unsafe {
            let (a, b) = (u8s(a), vreinterpretq_s8_s16(b));
            let low = vmulq_s16(
                vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(a))),
                vmovl_s8(vget_low_s8(b)),
            );
            let high = vmulq_s16(vreinterpretq_s16_u16(vmovl_high_u8(a)), vmovl_high_s8(b));
            vpaddq_s16(low, high)
        }
    }
    #[inline(always)]
    fn madd(self, a: int16x8_t, b: int16x8_t) -> int16x8_t {
        // SAFETY: NEON is part of every arm64 target.
        unsafe {
            let low = vmull_s16(vget_low_s16(a), vget_low_s16(b));
            let high = vmull_high_s16(a, b);
            from_s32(vpaddq_s32(low, high))
        }
    }
    #[inline(always)]
    fn shr16<const N: i32>(self, a: int16x8_t) -> int16x8_t {
        // SAFETY: NEON is part of every arm64 target.
        unsafe { vshrq_n_s16::<N>(a) }
    }
    #[inline(always)]
    fn shr32<const N: i32>(self, a: int16x8_t) -> int16x8_t {
        // SAFETY: NEON is part of every arm64 target.
        unsafe { from_s32(vshrq_n_s32::<N>(s32(a))) }
    }
    #[inline(always)]
    fn pack32(self, a: int16x8_t, b: int16x8_t) -> int16x8_t {
        // SAFETY: NEON is part of every arm64 target.
        unsafe { vcombine_s16(vqmovn_s32(s32(a)), vqmovn_s32(s32(b))) }
    }
    #[inline(always)]
    fn pack16(self, a: int16x8_t, b: int16x8_t) -> int16x8_t {
        // SAFETY: NEON is part of every arm64 target.
        unsafe { from_u8(vcombine_u8(vqmovun_s16(a), vqmovun_s16(b))) }
    }
    #[inline(always)]
    fn zip_low8(self, a: int16x8_t, b: int16x8_t) -> int16x8_t {
        // SAFETY: NEON is part of every arm64 target.
        unsafe { from_u8(vzip1q_u8(u8s(a), u8s(b))) }
    }
    #[inline(always)]
    fn zip_high8(self, a: int16x8_t, b: int16x8_t) -> int16x8_t {
        // SAFETY: NEON is part of every arm64 target.
        unsafe { from_u8(vzip2q_u8(u8s(a), u8s(b))) }
    }
    #[inline(always)]
    fn zip_low16(self, a: int16x8_t, b: int16x8_t) -> int16x8_t {
        // SAFETY: NEON is part of every arm64 target.
        unsafe { vzip1q_s16(a, b) }
    }
    #[inline(always)]
    fn zip_high16(self, a: int16x8_t, b: int16x8_t) -> int16x8_t {
        // SAFETY: NEON is part of every arm64 target.
        unsafe { vzip2q_s16(a, b) }
    }
    #[inline(always)]
    fn zip_low32(self, a: int16x8_t, b: int16x8_t) -> int16x8_t {
        // SAFETY: NEON is part of every arm64 target.
        unsafe { from_s32(vzip1q_s32(s32(a), s32(b))) }
    }
    #[inline(always)]
    fn zip_high32(self, a: int16x8_t, b: int16x8_t) -> int16x8_t {
        // SAFETY: NEON is part of every arm64 target.
        unsafe { from_s32(vzip2q_s32(s32(a), s32(b))) }
    }
    #[inline(always)]
    fn zip_low64(self, a: int16x8_t, b: int16x8_t) -> int16x8_t {
        // SAFETY: NEON is part of every arm64 target.
        unsafe {
            let (a, b) = (vreinterpretq_s64_s16(a), vreinterpretq_s64_s16(b));
            vreinterpretq_s16_s64(vzip1q_s64(a, b))
        }
    }
    #[inline(always)]
    fn zip_high64(self, a: int16x8_t, b: int16x8_t) -> int16x8_t {
        // SAFETY: NEON is part of every arm64 target.
        unsafe {
            let (a, b) = (vreinterpretq_s64_s16(a), vreinterpretq_s64_s16(b));
            vreinterpretq_s16_s64(vzip2q_s64(a, b))
        }
    }

    #[inline(always)]
    fn load16(self, [row]: [&[i16; 8]; 1]) -> int16x8_t {
        // SAFETY: reads the 16 bytes of `row`.
        unsafe { vld1q_s16(row.as_ptr()) }
    }
    #[inline(always)]
    fn load8(self, [row]: [&[u8; 16]; 1]) -> int16x8_t {
        // SAFETY: reads the 16 bytes of `row`.
        from_u8(unsafe { vld1q_u8(row.as_ptr()) })
    }
    #[inline(always)]
    fn store_low8(self, v: int16x8_t, [out]: [&mut [u8; 8]; 1]) {
        // SAFETY: NEON is part of every arm64 target.
        let low = unsafe { vget_low_u8(u8s(v)) };
        // SAFETY: writes the 8 bytes of `out`.
        unsafe { vst1_u8(out.as_mut_ptr(), low) }
    }
    #[inline(always)]
    fn store8(self, v: int16x8_t, [out]: [&mut [u8; 16]; 1]) {
        // SAFETY: writes the 16 bytes of `out`.
        unsafe { vst1q_u8(out.as_mut_ptr(), u8s(v)) }
    }
    #[inline(always)]
    fn store16_in32<const AT: usize>(self, v: int16x8_t, [out]: [&mut [u8; 32]; 1]) {
        const { assert!(AT <= 16) };
        let to = out.as_mut_ptr().wrapping_add(AT);
        // SAFETY: writes 16 bytes from `AT`, which is at most 16, of the 32 of `out`.
        unsafe { vst1q_u8(to, u8s(v)) }
    }
    #[inline(always)]
    fn store_pixels_into<const BYTES: usize>(
        self,
        r: int16x8_t,
        g: int16x8_t,
        b: int16x8_t,
        out: &mut [u8],
        [start]: [usize; 1],
    ) -> bool {
        const { assert!(BYTES == 3 || BYTES == 4) };
        let Some(to) = out.get_mut(start..).and_then(|it| it.get_mut(..8 * BYTES)) else {
            return false;
        };
        // SAFETY: NEON is part of every arm64 target.
        let [r, g, b] = unsafe {
            [
                vget_low_u8(u8s(r)),
                vget_low_u8(u8s(g)),
                vget_low_u8(u8s(b)),
            ]
        };
        if BYTES == 3 {
            // SAFETY: writes the 24 bytes of `to`.
            unsafe { vst3_u8(to.as_mut_ptr(), uint8x8x3_t(r, g, b)) };
        } else {
            // SAFETY: NEON is part of every arm64 target.
            let alpha = unsafe { vdup_n_u8(255) };
            // SAFETY: writes the 32 bytes of `to`.
            unsafe { vst4_u8(to.as_mut_ptr(), uint8x8x4_t(r, g, b, alpha)) };
        }
        true
    }
    #[inline(always)]
    fn store_rgb(self, r: int16x8_t, g: int16x8_t, b: int16x8_t, [out]: [&mut [u8; 32]; 1]) {
        // SAFETY: NEON is part of every arm64 target.
        let pixels = unsafe {
            uint8x8x3_t(
                vget_low_u8(u8s(r)),
                vget_low_u8(u8s(g)),
                vget_low_u8(u8s(b)),
            )
        };
        // SAFETY: writes 24 of the 32 bytes of `out`.
        unsafe { vst3_u8(out.as_mut_ptr(), pixels) }
    }
    #[inline(always)]
    fn store_rgba(self, r: int16x8_t, g: int16x8_t, b: int16x8_t, [out]: [&mut [u8; 32]; 1]) {
        // SAFETY: NEON is part of every arm64 target.
        let pixels = unsafe {
            uint8x8x4_t(
                vget_low_u8(u8s(r)),
                vget_low_u8(u8s(g)),
                vget_low_u8(u8s(b)),
                vdup_n_u8(255),
            )
        };
        // SAFETY: writes the 32 bytes of `out`.
        unsafe { vst4_u8(out.as_mut_ptr(), pixels) }
    }
}
