//! YCbCr to RGB, and the interleaving of three rows into pixels, 16 pixels per 128 bits.
//!
//! The arithmetic is Bun's (16 bits, see [`convert8`]); the result is the scalar code's for every
//! input.

use super::vector::Simd;

/// The 16-bit lanes of the low (`HIGH` false) or high 8 bytes of each part, zero-extended.
#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn widen<S: Simd<L>, const L: usize, const HIGH: bool>(s: S, bytes: S::V) -> S::V {
    if HIGH {
        s.zip_high8(bytes, s.zero())
    } else {
        s.zip_low8(bytes, s.zero())
    }
}

/// Red, green and blue of 8 pixels per part, as 16-bit lanes, in Bun's 16-bit arithmetic, which
/// gives the bytes of `ycc_rgb_convert()` for every input (checked exhaustively):
/// - red `y + cr + mulhrs(cr, 13174)`, blue `y + cb + mulhrs(cb, 25298)` (`(c * w + 2^14) >> 15`);
/// - green `y + ((-11277 * cb - 23401 * cr + 2^14) >> 15)`, jdcolor.c's constants halved.
#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
pub(crate) fn convert8<S: Simd<L>, const L: usize>(s: S, y: S::V, cb: S::V, cr: S::V) -> [S::V; 3] {
    let center = s.splat_i16(128);
    let (cb, cr) = (s.sub16(cb, center), s.sub16(cr, center));
    let green = weigh15(s, cb, cr);
    [
        s.add16(y, s.add16(cr, s.mulhrs16(cr, s.splat_i16(13174)))),
        s.add16(y, green),
        s.add16(y, s.add16(cb, s.mulhrs16(cb, s.splat_i16(25298)))),
    ]
}

/// `(-11277 * cb - 23401 * cr + 2^14) >> 15`, 8 lanes per part.
#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn weigh15<S: Simd<L>, const L: usize>(s: S, cb: S::V, cr: S::V) -> S::V {
    let weights = s.pair(-11277, -23401);
    let round = s.splat_i32(1 << 14);
    let low = s.shr32::<15>(s.add32(s.madd(s.zip_low16(cb, cr), weights), round));
    let high = s.shr32::<15>(s.add32(s.madd(s.zip_high16(cb, cr), weights), round));
    s.pack32(low, high)
}

/// 16 pixels per part: red, green and blue bytes (saturated), each as one vector.
#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
pub(crate) fn ycc16<S: Simd<L>, const L: usize>(s: S, y: S::V, cb: S::V, cr: S::V) -> [S::V; 3] {
    let low = convert8(
        s,
        widen::<S, L, false>(s, y),
        widen::<S, L, false>(s, cb),
        widen::<S, L, false>(s, cr),
    );
    let high = convert8(
        s,
        widen::<S, L, true>(s, y),
        widen::<S, L, true>(s, cb),
        widen::<S, L, true>(s, cr),
    );
    [
        s.pack16(low[0], high[0]),
        s.pack16(low[1], high[1]),
        s.pack16(low[2], high[2]),
    ]
}

/// Writes 16 pixels per part from the bytes of `rgb`, 3 or 4 bytes each (`BYTES`), to `out`
/// at `at[part]`.
#[inline(always)]
pub(crate) fn store16<S: Simd<L>, const L: usize, const BYTES: usize>(
    s: S,
    [r, g, b]: [S::V; 3],
    out: &mut [u8],
    at: [usize; L],
) -> bool {
    let mut second = at;
    for start in &mut second {
        *start += 8 * BYTES;
    }
    let (r_high, g_high, b_high) = (s.zip_high64(r, r), s.zip_high64(g, g), s.zip_high64(b, b));
    s.store_pixels_into::<BYTES>(r, g, b, out, at)
        && s.store_pixels_into::<BYTES>(r_high, g_high, b_high, out, second)
}

/// 16 bytes per part from `row`, from `at[part]`.
#[inline(always)]
pub(crate) fn load16<S: Simd<L>, const L: usize>(s: S, row: &[u8], at: [usize; L]) -> Option<S::V> {
    let mut chunks = [&[0u8; 16]; L];
    for (chunk, start) in chunks.iter_mut().zip(at) {
        *chunk = row.get(start..)?.first_chunk::<16>()?;
    }
    Some(s.load8(chunks))
}

/// Where the vector of `step` pixels starts that ends a row of `len` pixels done up to `done`:
/// it overlaps the vector before, and starts on a pixel pair (that of a chroma sample), so it
/// ends on the last pixel or the one before. A pixel's bytes depend on its position only, so
/// those done again are the same. None if the row is done or narrower than a vector.
#[inline(always)]
pub(crate) fn last_vector(len: usize, step: usize, done: usize) -> Option<usize> {
    let last = len.checked_sub(step)? & !1;
    (done < len && last <= done).then_some(last)
}
