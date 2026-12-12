//! The row kernels as the decoder calls them: each returns how many pixels (or samples) it did,
//! and the scalar code does the rest of the row.

#[cfg(not(target_arch = "aarch64"))]
use super::color::ycc16;
use super::color::{load16, store16};
use super::dispatch::dispatch;
#[cfg(not(target_arch = "aarch64"))]
use super::fused::ycc_upsampled;
use super::upsample;
use super::vector::Simd;

#[inline(always)]
pub(super) fn ycc<S: Simd<L>, const L: usize, const BYTES: usize>(
    s: S,
    y: &[u8],
    cb: &[u8],
    cr: &[u8],
    out: &mut [u8],
) -> usize {
    // On arm64 only NEON gets here: its own kernel.
    #[cfg(target_arch = "aarch64")]
    {
        let _ = s;
        // SAFETY: NEON is part of every arm64 target.
        unsafe { super::fused_neon::ycc::<BYTES>(y, cb, cr, out) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    ycc_generic::<S, L, BYTES>(s, y, cb, cr, out)
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn ycc_generic<S: Simd<L>, const L: usize, const BYTES: usize>(
    s: S,
    y: &[u8],
    cb: &[u8],
    cr: &[u8],
    out: &mut [u8],
) -> usize {
    let (step, width) = (16 * L, y.len().min(cb.len()).min(cr.len()));
    let mut x = 0;
    while x + step <= width {
        let at: [usize; L] = core::array::from_fn(|part| x + 16 * part);
        let (Some(y), Some(cb), Some(cr)) =
            (load16(s, y, at), load16(s, cb, at), load16(s, cr, at))
        else {
            break;
        };
        if !store16::<S, L, BYTES>(s, ycc16(s, y, cb, cr), out, at.map(|it| BYTES * it)) {
            break;
        }
        x += step;
    }
    x
}

#[inline(always)]
pub(super) fn interleave<S: Simd<L>, const L: usize, const BYTES: usize>(
    s: S,
    r: &[u8],
    g: &[u8],
    b: &[u8],
    out: &mut [u8],
) -> usize {
    let (step, width) = (16 * L, r.len().min(g.len()).min(b.len()));
    let mut x = 0;
    while x + step <= width {
        let at: [usize; L] = core::array::from_fn(|part| x + 16 * part);
        let (Some(r), Some(g), Some(b)) = (load16(s, r, at), load16(s, g, at), load16(s, b, at))
        else {
            break;
        };
        if !store16::<S, L, BYTES>(s, [r, g, b], out, at.map(|it| BYTES * it)) {
            break;
        }
        x += step;
    }
    x
}

#[inline(always)]
fn ycc_to_rgb<S: Simd<L>, const L: usize>(
    s: S,
    y: &[u8],
    cb: &[u8],
    cr: &[u8],
    out: &mut [u8],
) -> usize {
    ycc::<S, L, 3>(s, y, cb, cr, out)
}

#[inline(always)]
fn ycc_to_rgba<S: Simd<L>, const L: usize>(
    s: S,
    y: &[u8],
    cb: &[u8],
    cr: &[u8],
    out: &mut [u8],
) -> usize {
    ycc::<S, L, 4>(s, y, cb, cr, out)
}

#[inline(always)]
fn to_rgb<S: Simd<L>, const L: usize>(s: S, r: &[u8], g: &[u8], b: &[u8], out: &mut [u8]) -> usize {
    interleave::<S, L, 3>(s, r, g, b, out)
}

#[inline(always)]
fn to_rgba<S: Simd<L>, const L: usize>(
    s: S,
    r: &[u8],
    g: &[u8],
    b: &[u8],
    out: &mut [u8],
) -> usize {
    interleave::<S, L, 4>(s, r, g, b, out)
}

#[inline(always)]
pub(super) fn h2v1<S: Simd<L>, const L: usize>(
    s: S,
    row: &[u8],
    width: usize,
    out: &mut [u8],
) -> usize {
    upsample::h2v1(s, row, width, out)
}

#[inline(always)]
pub(super) fn h2v2<S: Simd<L>, const L: usize>(
    s: S,
    near: &[u8],
    far: &[u8],
    width: usize,
    out: &mut [u8],
) -> usize {
    upsample::h2v2(s, near, far, width, out)
}

dispatch! {
    /// YCbCr rows to RGB pixels.
    pub(crate) fn ycc_rgb_row(y: &[u8], cb: &[u8], cr: &[u8], out: &mut [u8]) -> usize = ycc_to_rgb or 0
}
dispatch! {
    /// YCbCr rows to RGBA pixels.
    pub(crate) fn ycc_rgba_row(y: &[u8], cb: &[u8], cr: &[u8], out: &mut [u8]) -> usize = ycc_to_rgba or 0
}
dispatch! {
    /// Three rows to RGB pixels.
    pub(crate) fn rgb_row(r: &[u8], g: &[u8], b: &[u8], out: &mut [u8]) -> usize = to_rgb or 0
}
dispatch! {
    /// Three rows to RGBA pixels.
    pub(crate) fn rgba_row(r: &[u8], g: &[u8], b: &[u8], out: &mut [u8]) -> usize = to_rgba or 0
}
dispatch! {
    /// Fancy upsampling by 2 across; `row` starts one sample before the first of `width`.
    pub(crate) fn upsample_h2v1(row: &[u8], width: usize, out: &mut [u8]) -> usize = h2v1 or 0
}
dispatch! {
    /// Fancy upsampling by 2 across and down, from the nearer and the farther row.
    pub(crate) fn upsample_h2v2(near: &[u8], far: &[u8], width: usize, out: &mut [u8]) -> usize = h2v2 or 0
}

#[inline(always)]
pub(super) fn h2v2_rgb<S: Simd<L>, const L: usize>(
    s: S,
    y: &[u8],
    cb: [&[u8]; 2],
    cr: [&[u8]; 2],
    out: &mut [u8],
) -> usize {
    // On arm64 only NEON gets here: its own kernel.
    #[cfg(target_arch = "aarch64")]
    {
        let _ = s;
        // SAFETY: NEON is part of every arm64 target.
        unsafe { super::fused_neon::ycc_upsampled::<3, true>(y, cb, cr, out) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    ycc_upsampled::<S, L, 3, true>(s, y, cb, cr, out)
}

#[inline(always)]
pub(super) fn h2v2_rgba<S: Simd<L>, const L: usize>(
    s: S,
    y: &[u8],
    cb: [&[u8]; 2],
    cr: [&[u8]; 2],
    out: &mut [u8],
) -> usize {
    // On arm64 only NEON gets here: its own kernel.
    #[cfg(target_arch = "aarch64")]
    {
        let _ = s;
        // SAFETY: NEON is part of every arm64 target.
        unsafe { super::fused_neon::ycc_upsampled::<4, true>(y, cb, cr, out) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    ycc_upsampled::<S, L, 4, true>(s, y, cb, cr, out)
}

#[inline(always)]
pub(super) fn h2v1_rgb<S: Simd<L>, const L: usize>(
    s: S,
    y: &[u8],
    cb: [&[u8]; 2],
    cr: [&[u8]; 2],
    out: &mut [u8],
) -> usize {
    // On arm64 only NEON gets here: its own kernel.
    #[cfg(target_arch = "aarch64")]
    {
        let _ = s;
        // SAFETY: NEON is part of every arm64 target.
        unsafe { super::fused_neon::ycc_upsampled::<3, false>(y, cb, cr, out) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    ycc_upsampled::<S, L, 3, false>(s, y, cb, cr, out)
}

#[inline(always)]
pub(super) fn h2v1_rgba<S: Simd<L>, const L: usize>(
    s: S,
    y: &[u8],
    cb: [&[u8]; 2],
    cr: [&[u8]; 2],
    out: &mut [u8],
) -> usize {
    // On arm64 only NEON gets here: its own kernel.
    #[cfg(target_arch = "aarch64")]
    {
        let _ = s;
        // SAFETY: NEON is part of every arm64 target.
        unsafe { super::fused_neon::ycc_upsampled::<4, false>(y, cb, cr, out) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    ycc_upsampled::<S, L, 4, false>(s, y, cb, cr, out)
}

dispatch! {
    /// YCbCr to RGB with chroma upsampled 2 by 2 on the way.
    pub(crate) fn ycc_h2v2_rgb_row(y: &[u8], cb: [&[u8]; 2], cr: [&[u8]; 2], out: &mut [u8]) -> usize = h2v2_rgb or 0
}
dispatch! {
    /// YCbCr to RGBA with chroma upsampled 2 by 2 on the way.
    pub(crate) fn ycc_h2v2_rgba_row(y: &[u8], cb: [&[u8]; 2], cr: [&[u8]; 2], out: &mut [u8]) -> usize = h2v2_rgba or 0
}
dispatch! {
    /// YCbCr to RGB with chroma upsampled 2 by 1 on the way.
    pub(crate) fn ycc_h2v1_rgb_row(y: &[u8], cb: [&[u8]; 2], cr: [&[u8]; 2], out: &mut [u8]) -> usize = h2v1_rgb or 0
}
dispatch! {
    /// YCbCr to RGBA with chroma upsampled 2 by 1 on the way.
    pub(crate) fn ycc_h2v1_rgba_row(y: &[u8], cb: [&[u8]; 2], cr: [&[u8]; 2], out: &mut [u8]) -> usize = h2v1_rgba or 0
}
