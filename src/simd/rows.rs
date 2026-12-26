//! The row kernels as the decoder calls them: each returns how many pixels (or samples) it did,
//! and the scalar code does the rest of the row.

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::color::last_vector;
#[cfg(not(target_arch = "aarch64"))]
use super::color::ycc16;
use super::color::{load16, store16};
use super::dispatch::dispatch;
#[cfg(not(target_arch = "aarch64"))]
use super::fused::ycc_upsampled;
use super::upsample;
use super::vector::Simd;

/// `BGR`: blue first.
#[inline(always)]
pub(super) fn ycc<S: Simd<L>, const L: usize, const BYTES: usize, const BGR: bool>(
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
        unsafe { super::fused_neon::ycc::<BYTES, BGR>(y, cb, cr, out) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    ycc_generic::<S, L, BYTES, BGR>(s, y, cb, cr, out)
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn ycc_generic<S: Simd<L>, const L: usize, const BYTES: usize, const BGR: bool>(
    s: S,
    y: &[u8],
    cb: &[u8],
    cr: &[u8],
    out: &mut [u8],
) -> usize {
    let (step, width) = (16 * L, y.len().min(cb.len()).min(cr.len()));
    let mut x = 0;
    while x + step <= width {
        if !ycc_vector::<S, L, BYTES, BGR>(s, [y, cb, cr], x, out) {
            return x;
        }
        x += step;
    }
    // On AVX2 the last vector is over the one before; the others leave the rest to the scalar
    // code. After the loop, so that the whole vectors cost what they did.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if S::BYTE_SHUFFLE
        && let Some(last) = last_vector(width, step, x)
        && ycc_vector::<S, L, BYTES, BGR>(s, [y, cb, cr], last, out)
    {
        return last + step;
    }
    x
}

/// The pixels of one vector, from pixel `x` on. False if a row is too short.
#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn ycc_vector<S: Simd<L>, const L: usize, const BYTES: usize, const BGR: bool>(
    s: S,
    [y, cb, cr]: [&[u8]; 3],
    x: usize,
    out: &mut [u8],
) -> bool {
    let at: [usize; L] = core::array::from_fn(|part| x + 16 * part);
    let (Some(y), Some(cb), Some(cr)) = (load16(s, y, at), load16(s, cb, at), load16(s, cr, at))
    else {
        return false;
    };
    let [r, g, b] = ycc16(s, y, cb, cr);
    let pixels = if BGR { [b, g, r] } else { [r, g, b] };
    store16::<S, L, BYTES>(s, pixels, out, at.map(|it| BYTES * it))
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
    ycc::<S, L, 3, false>(s, y, cb, cr, out)
}

#[inline(always)]
fn ycc_to_rgba<S: Simd<L>, const L: usize>(
    s: S,
    y: &[u8],
    cb: &[u8],
    cr: &[u8],
    out: &mut [u8],
) -> usize {
    ycc::<S, L, 4, false>(s, y, cb, cr, out)
}

#[inline(always)]
fn ycc_to_bgr<S: Simd<L>, const L: usize>(
    s: S,
    y: &[u8],
    cb: &[u8],
    cr: &[u8],
    out: &mut [u8],
) -> usize {
    ycc::<S, L, 3, true>(s, y, cb, cr, out)
}

#[inline(always)]
fn ycc_to_bgra<S: Simd<L>, const L: usize>(
    s: S,
    y: &[u8],
    cb: &[u8],
    cr: &[u8],
    out: &mut [u8],
) -> usize {
    ycc::<S, L, 4, true>(s, y, cb, cr, out)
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
    pub(crate) fn ycc_rgb_row(y: &[u8], cb: &[u8], cr: &[u8], out: &mut [u8]) -> usize = ycc_to_rgb or 0, wide(y) = super::fused_avx512::ycc::<3, false>(y, cb, cr, out)
}
dispatch! {
    /// YCbCr rows to RGBA pixels.
    pub(crate) fn ycc_rgba_row(y: &[u8], cb: &[u8], cr: &[u8], out: &mut [u8]) -> usize = ycc_to_rgba or 0, wide(y) = super::fused_avx512::ycc::<4, false>(y, cb, cr, out)
}
dispatch! {
    /// YCbCr rows to BGR pixels.
    pub(crate) fn ycc_bgr_row(y: &[u8], cb: &[u8], cr: &[u8], out: &mut [u8]) -> usize = ycc_to_bgr or 0, wide(y) = super::fused_avx512::ycc::<3, true>(y, cb, cr, out)
}
dispatch! {
    /// YCbCr rows to BGRA pixels.
    pub(crate) fn ycc_bgra_row(y: &[u8], cb: &[u8], cr: &[u8], out: &mut [u8]) -> usize = ycc_to_bgra or 0, wide(y) = super::fused_avx512::ycc::<4, true>(y, cb, cr, out)
}
dispatch! {
    /// Three rows to RGB pixels.
    pub(crate) fn rgb_row(r: &[u8], g: &[u8], b: &[u8], out: &mut [u8]) -> usize = to_rgb or 0, wide(r) = super::fused_avx512::interleave::<3>(r, g, b, out)
}
dispatch! {
    /// Three rows to RGBA pixels.
    pub(crate) fn rgba_row(r: &[u8], g: &[u8], b: &[u8], out: &mut [u8]) -> usize = to_rgba or 0, wide(r) = super::fused_avx512::interleave::<4>(r, g, b, out)
}
dispatch! {
    /// Fancy upsampling by 2 across; `row` starts one sample before the first of `width`.
    pub(crate) fn upsample_h2v1(row: &[u8], width: usize, out: &mut [u8]) -> usize = h2v1 or 0
}
dispatch! {
    /// Fancy upsampling by 2 across and down, from the nearer and the farther row.
    pub(crate) fn upsample_h2v2(near: &[u8], far: &[u8], width: usize, out: &mut [u8]) -> usize = h2v2 or 0
}

/// YCbCr with the chroma upsampled 2 by 2 (`TWO_ROWS`) or 2 by 1 on the way, to pixels of
/// `BYTES` (`BGR`: blue first).
#[inline(always)]
fn fused<S: Simd<L>, const L: usize, const BYTES: usize, const TWO_ROWS: bool, const BGR: bool>(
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
        unsafe { super::fused_neon::ycc_upsampled::<BYTES, TWO_ROWS, BGR>(y, cb, cr, out) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    ycc_upsampled::<S, L, BYTES, TWO_ROWS, BGR>(s, y, cb, cr, out)
}

#[inline(always)]
pub(super) fn h2v2_rgb<S: Simd<L>, const L: usize>(
    s: S,
    y: &[u8],
    cb: [&[u8]; 2],
    cr: [&[u8]; 2],
    out: &mut [u8],
) -> usize {
    fused::<S, L, 3, true, false>(s, y, cb, cr, out)
}

#[inline(always)]
pub(super) fn h2v2_rgba<S: Simd<L>, const L: usize>(
    s: S,
    y: &[u8],
    cb: [&[u8]; 2],
    cr: [&[u8]; 2],
    out: &mut [u8],
) -> usize {
    fused::<S, L, 4, true, false>(s, y, cb, cr, out)
}

#[inline(always)]
pub(super) fn h2v2_bgr<S: Simd<L>, const L: usize>(
    s: S,
    y: &[u8],
    cb: [&[u8]; 2],
    cr: [&[u8]; 2],
    out: &mut [u8],
) -> usize {
    fused::<S, L, 3, true, true>(s, y, cb, cr, out)
}

#[inline(always)]
pub(super) fn h2v2_bgra<S: Simd<L>, const L: usize>(
    s: S,
    y: &[u8],
    cb: [&[u8]; 2],
    cr: [&[u8]; 2],
    out: &mut [u8],
) -> usize {
    fused::<S, L, 4, true, true>(s, y, cb, cr, out)
}

#[inline(always)]
pub(super) fn h2v1_rgb<S: Simd<L>, const L: usize>(
    s: S,
    y: &[u8],
    cb: [&[u8]; 2],
    cr: [&[u8]; 2],
    out: &mut [u8],
) -> usize {
    fused::<S, L, 3, false, false>(s, y, cb, cr, out)
}

#[inline(always)]
pub(super) fn h2v1_rgba<S: Simd<L>, const L: usize>(
    s: S,
    y: &[u8],
    cb: [&[u8]; 2],
    cr: [&[u8]; 2],
    out: &mut [u8],
) -> usize {
    fused::<S, L, 4, false, false>(s, y, cb, cr, out)
}

#[inline(always)]
pub(super) fn h2v1_bgr<S: Simd<L>, const L: usize>(
    s: S,
    y: &[u8],
    cb: [&[u8]; 2],
    cr: [&[u8]; 2],
    out: &mut [u8],
) -> usize {
    fused::<S, L, 3, false, true>(s, y, cb, cr, out)
}

#[inline(always)]
pub(super) fn h2v1_bgra<S: Simd<L>, const L: usize>(
    s: S,
    y: &[u8],
    cb: [&[u8]; 2],
    cr: [&[u8]; 2],
    out: &mut [u8],
) -> usize {
    fused::<S, L, 4, false, true>(s, y, cb, cr, out)
}

dispatch! {
    /// YCbCr to RGB with chroma upsampled 2 by 2 on the way.
    pub(crate) fn ycc_h2v2_rgb_row(y: &[u8], cb: [&[u8]; 2], cr: [&[u8]; 2], out: &mut [u8]) -> usize = h2v2_rgb or 0, wide(y) = super::fused_avx512::ycc_upsampled::<3, true, false>(y, cb, cr, out)
}
dispatch! {
    /// YCbCr to RGBA with chroma upsampled 2 by 2 on the way.
    pub(crate) fn ycc_h2v2_rgba_row(y: &[u8], cb: [&[u8]; 2], cr: [&[u8]; 2], out: &mut [u8]) -> usize = h2v2_rgba or 0, wide(y) = super::fused_avx512::ycc_upsampled::<4, true, false>(y, cb, cr, out)
}
dispatch! {
    /// YCbCr to RGB with chroma upsampled 2 by 1 on the way.
    pub(crate) fn ycc_h2v1_rgb_row(y: &[u8], cb: [&[u8]; 2], cr: [&[u8]; 2], out: &mut [u8]) -> usize = h2v1_rgb or 0, wide(y) = super::fused_avx512::ycc_upsampled::<3, false, false>(y, cb, cr, out)
}
dispatch! {
    /// YCbCr to RGBA with chroma upsampled 2 by 1 on the way.
    pub(crate) fn ycc_h2v1_rgba_row(y: &[u8], cb: [&[u8]; 2], cr: [&[u8]; 2], out: &mut [u8]) -> usize = h2v1_rgba or 0, wide(y) = super::fused_avx512::ycc_upsampled::<4, false, false>(y, cb, cr, out)
}
dispatch! {
    /// YCbCr to BGR with chroma upsampled 2 by 2 on the way.
    pub(crate) fn ycc_h2v2_bgr_row(y: &[u8], cb: [&[u8]; 2], cr: [&[u8]; 2], out: &mut [u8]) -> usize = h2v2_bgr or 0, wide(y) = super::fused_avx512::ycc_upsampled::<3, true, true>(y, cb, cr, out)
}
dispatch! {
    /// YCbCr to BGRA with chroma upsampled 2 by 2 on the way.
    pub(crate) fn ycc_h2v2_bgra_row(y: &[u8], cb: [&[u8]; 2], cr: [&[u8]; 2], out: &mut [u8]) -> usize = h2v2_bgra or 0, wide(y) = super::fused_avx512::ycc_upsampled::<4, true, true>(y, cb, cr, out)
}
dispatch! {
    /// YCbCr to BGR with chroma upsampled 2 by 1 on the way.
    pub(crate) fn ycc_h2v1_bgr_row(y: &[u8], cb: [&[u8]; 2], cr: [&[u8]; 2], out: &mut [u8]) -> usize = h2v1_bgr or 0, wide(y) = super::fused_avx512::ycc_upsampled::<3, false, true>(y, cb, cr, out)
}
dispatch! {
    /// YCbCr to BGRA with chroma upsampled 2 by 1 on the way.
    pub(crate) fn ycc_h2v1_bgra_row(y: &[u8], cb: [&[u8]; 2], cr: [&[u8]; 2], out: &mut [u8]) -> usize = h2v1_bgra or 0, wide(y) = super::fused_avx512::ycc_upsampled::<4, false, true>(y, cb, cr, out)
}
