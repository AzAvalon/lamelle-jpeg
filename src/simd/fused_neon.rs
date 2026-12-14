//! [`super::fused`] and [`super::color`] in NEON's own terms: widening multiply-adds for the upsampling, `sqrdmulh`
//! for `mulhrs`, `smull`/`smlal` and a rounding narrow for green, and `st3`/`st4` for the pixels.
//! The same arithmetic, so the same bytes.

use core::arch::aarch64::*;

use super::color::last_vector;

/// 16 bytes of `row` from `at`.
#[inline]
#[target_feature(enable = "neon")]
fn load16(row: &[u8], at: usize) -> Option<uint8x16_t> {
    let bytes = row.get(at..)?.first_chunk::<16>()?;
    // SAFETY: the 16 bytes of `bytes` are readable.
    Some(unsafe { vld1q_u8(bytes.as_ptr()) })
}

/// Chroma of 16 pixels (two vectors of 8) from 8 samples, the rows starting one sample early.
/// `TWO_ROWS` (h2v2): `(3 * sum + side + 8 or 7) >> 4` of `sum = 3 * near + far`; else (h2v1)
/// `(3 * this + side + 1 or 2) >> 2`.
#[inline]
#[target_feature(enable = "neon")]
fn chroma<const TWO_ROWS: bool>([near, far]: [&[u8]; 2], at: usize) -> Option<[int16x8_t; 2]> {
    let near = load16(near, at)?;
    let (low, high) = if TWO_ROWS {
        let far = load16(far, at)?;
        (
            vmlal_u8(vmovl_u8(vget_low_u8(far)), vget_low_u8(near), vdup_n_u8(3)),
            vmlal_high_u8(vmovl_high_u8(far), near, vdupq_n_u8(3)),
        )
    } else {
        (vmovl_u8(vget_low_u8(near)), vmovl_high_u8(near))
    };
    let (this, right) = (vextq_u16::<1>(low, high), vextq_u16::<2>(low, high));
    let (even, odd) = (vmlaq_n_u16(low, this, 3), vmlaq_n_u16(right, this, 3));
    let (even, odd) = if TWO_ROWS {
        (
            vrshrq_n_u16::<4>(even),
            vshrq_n_u16::<4>(vaddq_u16(odd, vdupq_n_u16(7))),
        )
    } else {
        (
            vshrq_n_u16::<2>(vaddq_u16(even, vdupq_n_u16(1))),
            vrshrq_n_u16::<2>(odd),
        )
    };
    Some([
        vreinterpretq_s16_u16(vzip1q_u16(even, odd)),
        vreinterpretq_s16_u16(vzip2q_u16(even, odd)),
    ])
}

/// Red, green and blue of 8 pixels, as [`super::color::convert8`].
#[inline]
#[target_feature(enable = "neon")]
fn convert8(y: int16x8_t, cb: int16x8_t, cr: int16x8_t) -> [int16x8_t; 3] {
    let center = vdupq_n_s16(128);
    let (cb, cr) = (vsubq_s16(cb, center), vsubq_s16(cr, center));
    let low = vmlal_n_s16(
        vmull_n_s16(vget_low_s16(cb), -11277),
        vget_low_s16(cr),
        -23401,
    );
    let high = vmlal_high_n_s16(vmull_high_n_s16(cb, -11277), cr, -23401);
    let green = vrshrn_high_n_s32::<15>(vrshrn_n_s32::<15>(low), high);
    [
        vaddq_s16(y, vaddq_s16(cr, vqrdmulhq_n_s16(cr, 13174))),
        vaddq_s16(y, green),
        vaddq_s16(y, vaddq_s16(cb, vqrdmulhq_n_s16(cb, 25298))),
    ]
}

/// Chroma of 32 pixels (bytes) from 16 samples, the rows starting one sample early: as
/// [`chroma`], narrowed by shifts of the 16-bit sums (h2v2), or by byte averages (h2v1:
/// `(3 * this + side + 1) >> 2` is `hadd(this, rhadd(this, side))`, `+ 2` is
/// `rhadd(this, hadd(this, side))`).
#[inline]
#[target_feature(enable = "neon")]
fn chroma32<const TWO_ROWS: bool>([near, far]: [&[u8]; 2], at: usize) -> Option<[uint8x16_t; 2]> {
    let n = [
        load16(near, at)?,
        load16(near, at + 1)?,
        load16(near, at + 2)?,
    ];
    let (even, odd) = if TWO_ROWS {
        let f = [load16(far, at)?, load16(far, at + 1)?, load16(far, at + 2)?];
        let (three, nine) = (vdup_n_u8(3), vdup_n_u8(9));
        let (three_q, nine_q) = (vdupq_n_u8(3), vdupq_n_u8(9));
        // 3 * (3 * near + far) of the sample itself
        let this_low = vmlal_u8(vmull_u8(vget_low_u8(n[1]), nine), vget_low_u8(f[1]), three);
        let this_high = vmlal_high_u8(vmull_high_u8(n[1], nine_q), f[1], three_q);
        // plus 3 * near + far of a side
        let left_low = vmlal_u8(
            vaddw_u8(this_low, vget_low_u8(f[0])),
            vget_low_u8(n[0]),
            three,
        );
        let left_high = vmlal_high_u8(vaddw_high_u8(this_high, f[0]), n[0], three_q);
        let right_low = vmlal_u8(
            vaddw_u8(this_low, vget_low_u8(f[2])),
            vget_low_u8(n[2]),
            three,
        );
        let right_high = vmlal_high_u8(vaddw_high_u8(this_high, f[2]), n[2], three_q);
        let seven = vdupq_n_u16(7);
        (
            vrshrn_high_n_u16::<4>(vrshrn_n_u16::<4>(left_low), left_high),
            vshrn_high_n_u16::<4>(
                vshrn_n_u16::<4>(vaddq_u16(right_low, seven)),
                vaddq_u16(right_high, seven),
            ),
        )
    } else {
        (
            vhaddq_u8(n[1], vrhaddq_u8(n[1], n[0])),
            vrhaddq_u8(n[1], vhaddq_u8(n[1], n[2])),
        )
    };
    Some([vzip1q_u8(even, odd), vzip2q_u8(even, odd)])
}

/// 16 bytes of chroma, centered, as two vectors of 8.
#[inline]
#[target_feature(enable = "neon")]
fn centered(bytes: uint8x16_t) -> [int16x8_t; 2] {
    let center = vdup_n_u8(128);
    [
        vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(bytes), center)),
        vreinterpretq_s16_u16(vsubl_high_u8(bytes, vdupq_n_u8(128))),
    ]
}

/// Red, green and blue of 8 pixels from centered chroma, as [`super::color::convert8`].
#[inline]
#[target_feature(enable = "neon")]
fn convert8_centered(y: int16x8_t, cb: int16x8_t, cr: int16x8_t) -> [int16x8_t; 3] {
    let low = vmlal_n_s16(
        vmull_n_s16(vget_low_s16(cb), -11277),
        vget_low_s16(cr),
        -23401,
    );
    let high = vmlal_high_n_s16(vmull_high_n_s16(cb, -11277), cr, -23401);
    let green = vrshrn_high_n_s32::<15>(vrshrn_n_s32::<15>(low), high);
    [
        vaddq_s16(y, vaddq_s16(cr, vqrdmulhq_n_s16(cr, 13174))),
        vaddq_s16(y, green),
        vaddq_s16(y, vaddq_s16(cb, vqrdmulhq_n_s16(cb, 25298))),
    ]
}

/// 16 pixels: luma bytes, centered chroma, to `to` (`BYTES` each; `BGR`: blue first).
///
/// # Safety
/// `to` is writable for `16 * BYTES` bytes.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn store_pixels<const BYTES: usize, const BGR: bool>(
    luma: uint8x16_t,
    cb: uint8x16_t,
    cr: uint8x16_t,
    to: *mut u8,
) {
    const { assert!(BYTES == 3 || BYTES == 4) };
    let ([cb_low, cb_high], [cr_low, cr_high]) = (centered(cb), centered(cr));
    let low = convert8_centered(
        vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(luma))),
        cb_low,
        cr_low,
    );
    let high = convert8_centered(vreinterpretq_s16_u16(vmovl_high_u8(luma)), cb_high, cr_high);
    let r = vqmovun_high_s16(vqmovun_s16(low[0]), high[0]);
    let g = vqmovun_high_s16(vqmovun_s16(low[1]), high[1]);
    let b = vqmovun_high_s16(vqmovun_s16(low[2]), high[2]);
    let (r, b) = if BGR { (b, r) } else { (r, b) };
    if BYTES == 3 {
        // SAFETY: `to` is writable for 48 bytes (the caller).
        unsafe { vst3q_u8(to, uint8x16x3_t(r, g, b)) };
    } else {
        let pixels = uint8x16x4_t(r, g, b, vdupq_n_u8(255));
        // SAFETY: `to` is writable for 64 bytes (the caller).
        unsafe { vst4q_u8(to, pixels) };
    }
}

/// Converts a row: `y` has a sample per pixel, `cb` and `cr` one per two pixels (`[near, far]`,
/// one sample early). Writes `BYTES` per pixel (`BGR`: blue first); returns how many pixels are
/// done: all of a row at least 16 wide but its last pixel if that is odd, else none.
#[target_feature(enable = "neon")]
pub(crate) fn ycc_upsampled<const BYTES: usize, const TWO_ROWS: bool, const BGR: bool>(
    y: &[u8],
    cb: [&[u8]; 2],
    cr: [&[u8]; 2],
    out: &mut [u8],
) -> usize {
    let mut x = 0;
    // 32 pixels at a time
    while let (Some(luma), Some(luma_high), Some(blue), Some(red), Some(to)) = (
        load16(y, x),
        load16(y, x + 16),
        chroma32::<TWO_ROWS>(cb, x / 2),
        chroma32::<TWO_ROWS>(cr, x / 2),
        out.get_mut(BYTES * x..BYTES * (x + 32)),
    ) {
        let to = to.as_mut_ptr();
        // SAFETY: `to` has `32 * BYTES` bytes.
        unsafe { store_pixels::<BYTES, BGR>(luma, blue[0], red[0], to) };
        let to = to.wrapping_add(16 * BYTES);
        // SAFETY: as above.
        unsafe { store_pixels::<BYTES, BGR>(luma_high, blue[1], red[1], to) };
        x += 32;
    }
    // then 16, and the rest with 16 more that overlap those before
    if convert16::<BYTES, TWO_ROWS, BGR>(y, cb, cr, out, x) {
        x += 16;
    }
    match last_vector(y.len(), 16, x) {
        Some(last) if convert16::<BYTES, TWO_ROWS, BGR>(y, cb, cr, out, last) => last + 16,
        _ => x,
    }
}

/// The 16 pixels of a row from `x`, a pixel of its own: as [`ycc_upsampled`].
#[inline]
#[target_feature(enable = "neon")]
fn convert16<const BYTES: usize, const TWO_ROWS: bool, const BGR: bool>(
    y: &[u8],
    cb: [&[u8]; 2],
    cr: [&[u8]; 2],
    out: &mut [u8],
    x: usize,
) -> bool {
    // It stores with `vst3q`/`vst4q` itself.
    const { assert!(BYTES == 3 || BYTES == 4) };
    let (Some(luma), Some([cb_low, cb_high]), Some([cr_low, cr_high]), Some(to)) = (
        load16(y, x),
        chroma::<TWO_ROWS>(cb, x / 2),
        chroma::<TWO_ROWS>(cr, x / 2),
        out.get_mut(BYTES * x..BYTES * (x + 16)),
    ) else {
        return false;
    };
    let low = convert8(
        vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(luma))),
        cb_low,
        cr_low,
    );
    let high = convert8(vreinterpretq_s16_u16(vmovl_high_u8(luma)), cb_high, cr_high);
    let r = vqmovun_high_s16(vqmovun_s16(low[0]), high[0]);
    let g = vqmovun_high_s16(vqmovun_s16(low[1]), high[1]);
    let b = vqmovun_high_s16(vqmovun_s16(low[2]), high[2]);
    let (r, b) = if BGR { (b, r) } else { (r, b) };
    if BYTES == 3 {
        // SAFETY: writes the 48 bytes of `to`.
        unsafe { vst3q_u8(to.as_mut_ptr(), uint8x16x3_t(r, g, b)) };
    } else {
        let pixels = uint8x16x4_t(r, g, b, vdupq_n_u8(255));
        // SAFETY: writes the 64 bytes of `to`.
        unsafe { vst4q_u8(to.as_mut_ptr(), pixels) };
    }
    true
}

/// YCbCr to pixels, a sample of each per pixel. Writes `BYTES` per pixel (`BGR`: blue first);
/// returns how many pixels are done.
#[target_feature(enable = "neon")]
pub(crate) fn ycc<const BYTES: usize, const BGR: bool>(
    y: &[u8],
    cb: &[u8],
    cr: &[u8],
    out: &mut [u8],
) -> usize {
    let mut x = 0;
    while let (Some(luma), Some(blue), Some(red), Some(to)) = (
        load16(y, x),
        load16(cb, x),
        load16(cr, x),
        out.get_mut(BYTES * x..BYTES * (x + 16)),
    ) {
        // SAFETY: `to` has `16 * BYTES` bytes.
        unsafe { store_pixels::<BYTES, BGR>(luma, blue, red, to.as_mut_ptr()) };
        x += 16;
    }
    x
}
