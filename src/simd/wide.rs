//! Row kernels of 16-bit samples, 8 per 128 bits: YCbCr to RGB of 12-bit images, the
//! interleaving of three rows into pixels, and the fancy upsampling of 12-bit chroma. Each returns
//! how many pixels (or samples) it did; the scalar code does the rest of the row, and gives the
//! same samples.
//!
//! Colour conversion and upsampling take samples of at most 4095 (12-bit DCT images, the only
//! ones that have them: lossless images are neither converted from YCbCr nor upsampled with
//! blending), so their sums fit in 16 bits.

use super::dispatch::dispatch;
use super::vector::Simd;

// No closures with vector operations here: a closure does not get the instruction set of the
// `target_feature` function that calls it, so its intrinsics would stay calls.

/// 8 samples per part from `row`, from `at[part]`.
#[inline(always)]
fn load<S: Simd<L>, const L: usize>(s: S, row: &[u16], at: [usize; L]) -> Option<S::V> {
    let mut chunks = [&[0u16; 8]; L];
    for (chunk, start) in chunks.iter_mut().zip(at) {
        *chunk = row.get(start..)?.first_chunk::<8>()?;
    }
    Some(s.load_u16(chunks))
}

/// `(a * weights[0] + b * weights[1] + round) >> 16` of each 16-bit lane.
#[inline(always)]
fn weigh<S: Simd<L>, const L: usize>(s: S, a: S::V, b: S::V, weights: S::V, round: S::V) -> S::V {
    let low = s.shr32::<16>(s.add32(s.madd(s.zip_low16(a, b), weights), round));
    let high = s.shr32::<16>(s.add32(s.madd(s.zip_high16(a, b), weights), round));
    s.pack32(low, high)
}

/// Red, green and blue of 8 pixels per part of a 12-bit image, as `color::wide::ycc()`: each
/// weight of jdcolor.c (scaled by 2^16) split into a multiple of 2^16 and a 16-bit rest,
/// - red `y + cr + ((26345 * cr + 2^15) >> 16)` (91881 = 2^16 + 26345),
/// - green `y - cr + ((-22554 * cb + 18734 * cr + 2^15) >> 16)` (-46802 = -2^16 + 18734),
/// - blue `y + 2 * cb + ((-14942 * cb + 2^15) >> 16)` (116130 = 2^17 - 14942),
///
/// which are the same sums, exactly; then clamped to 0..=4095.
#[inline(always)]
fn convert<S: Simd<L>, const L: usize>(s: S, y: S::V, cb: S::V, cr: S::V) -> [S::V; 3] {
    let center = s.splat_i16(2048);
    let (cb, cr) = (s.sub16(cb, center), s.sub16(cr, center));
    // `(c, 2)` pairs against `(weight, 2^14)`: the round of 2^15 in the same multiply-add
    let (two, none, half) = (s.splat_i16(2), s.zero(), s.splat_i32(1 << 15));
    let red = weigh(s, cr, two, s.pair(26345, 1 << 14), none);
    let green = weigh(s, cb, cr, s.pair(-22554, 18734), half);
    let blue = weigh(s, cb, two, s.pair(-14942, 1 << 14), none);
    let rgb = [
        s.add16(s.add16(y, cr), red),
        s.add16(s.sub16(y, cr), green),
        s.add16(s.add16(y, s.add16(cb, cb)), blue),
    ];
    let (least, most) = (s.zero(), s.splat_i16(4095));
    [
        s.min16(s.max16(rgb[0], least), most),
        s.min16(s.max16(rgb[1], least), most),
        s.min16(s.max16(rgb[2], least), most),
    ]
}

/// Writes 8 pixels per part, `CHANNELS` samples each (3: RGB, 4: RGBA with `alpha`), to `out` at
/// `at[part]`. False, if one does not fit.
#[inline(always)]
fn store<S: Simd<L>, const L: usize, const CHANNELS: usize>(
    s: S,
    [r, g, b]: [S::V; 3],
    alpha: S::V,
    out: &mut [u16],
    at: [usize; L],
) -> bool {
    let (red_green_low, red_green_high) = (s.zip_low16(r, g), s.zip_high16(r, g));
    let (blue_alpha_low, blue_alpha_high) = (s.zip_low16(b, alpha), s.zip_high16(b, alpha));
    let quads = [
        s.zip_low32(red_green_low, blue_alpha_low),
        s.zip_high32(red_green_low, blue_alpha_low),
        s.zip_low32(red_green_high, blue_alpha_high),
        s.zip_high32(red_green_high, blue_alpha_high),
    ];
    // 2 RGBA pixels per quad, by part
    let mut pixels = [[[0u16; 8]; L]; 4];
    for (quad, to) in quads.into_iter().zip(&mut pixels) {
        s.store16(quad, to.each_mut());
    }
    for (part, start) in at.into_iter().enumerate() {
        let Some(to) = out
            .get_mut(start..)
            .and_then(|it| it.get_mut(..8 * CHANNELS))
        else {
            return false;
        };
        let from = pixels.iter().filter_map(|quad| quad.get(part));
        let from = from.flat_map(|lanes| lanes.as_chunks::<4>().0);
        for (to, from) in to.as_chunks_mut::<CHANNELS>().0.iter_mut().zip(from) {
            if let Some(from) = from.first_chunk::<CHANNELS>() {
                *to = *from;
            }
        }
    }
    true
}

/// `BGR`: blue first.
#[inline(always)]
pub(super) fn ycc<S: Simd<L>, const L: usize, const CHANNELS: usize, const BGR: bool>(
    s: S,
    y: &[u16],
    cb: &[u16],
    cr: &[u16],
    out: &mut [u16],
) -> usize {
    let (step, width) = (8 * L, y.len().min(cb.len()).min(cr.len()));
    let alpha = s.splat_i16(4095);
    let mut x = 0;
    while x + step <= width {
        let at: [usize; L] = core::array::from_fn(|part| x + 8 * part);
        let (Some(y), Some(cb), Some(cr)) = (load(s, y, at), load(s, cb, at), load(s, cr, at))
        else {
            break;
        };
        let [r, g, b] = convert(s, y, cb, cr);
        let pixels = if BGR { [b, g, r] } else { [r, g, b] };
        if !store::<S, L, CHANNELS>(s, pixels, alpha, out, at.map(|it| CHANNELS * it)) {
            break;
        }
        x += step;
    }
    x
}

#[inline(always)]
pub(super) fn interleave<S: Simd<L>, const L: usize, const CHANNELS: usize>(
    s: S,
    r: &[u16],
    g: &[u16],
    b: &[u16],
    out: &mut [u16],
    max: u16,
) -> usize {
    let (step, width) = (8 * L, r.len().min(g.len()).min(b.len()));
    let alpha = s.splat_i16(max.cast_signed());
    let mut x = 0;
    while x + step <= width {
        let at: [usize; L] = core::array::from_fn(|part| x + 8 * part);
        let (Some(r), Some(g), Some(b)) = (load(s, r, at), load(s, g, at), load(s, b, at)) else {
            break;
        };
        if !store::<S, L, CHANNELS>(s, [r, g, b], alpha, out, at.map(|it| CHANNELS * it)) {
            break;
        }
        x += step;
    }
    x
}

#[inline(always)]
fn ycc_to_rgb<S: Simd<L>, const L: usize>(
    s: S,
    y: &[u16],
    cb: &[u16],
    cr: &[u16],
    out: &mut [u16],
) -> usize {
    ycc::<S, L, 3, false>(s, y, cb, cr, out)
}

#[inline(always)]
fn ycc_to_rgba<S: Simd<L>, const L: usize>(
    s: S,
    y: &[u16],
    cb: &[u16],
    cr: &[u16],
    out: &mut [u16],
) -> usize {
    ycc::<S, L, 4, false>(s, y, cb, cr, out)
}

#[inline(always)]
fn ycc_to_bgr<S: Simd<L>, const L: usize>(
    s: S,
    y: &[u16],
    cb: &[u16],
    cr: &[u16],
    out: &mut [u16],
) -> usize {
    ycc::<S, L, 3, true>(s, y, cb, cr, out)
}

#[inline(always)]
fn ycc_to_bgra<S: Simd<L>, const L: usize>(
    s: S,
    y: &[u16],
    cb: &[u16],
    cr: &[u16],
    out: &mut [u16],
) -> usize {
    ycc::<S, L, 4, true>(s, y, cb, cr, out)
}

#[inline(always)]
fn to_rgb<S: Simd<L>, const L: usize>(
    s: S,
    r: &[u16],
    g: &[u16],
    b: &[u16],
    out: &mut [u16],
) -> usize {
    interleave::<S, L, 3>(s, r, g, b, out, 0)
}

#[inline(always)]
fn to_rgba<S: Simd<L>, const L: usize>(
    s: S,
    r: &[u16],
    g: &[u16],
    b: &[u16],
    out: &mut [u16],
    max: u16,
) -> usize {
    interleave::<S, L, 4>(s, r, g, b, out, max)
}

#[inline(always)]
fn thrice<S: Simd<L>, const L: usize>(s: S, a: S::V) -> S::V {
    s.add16(s.add16(a, a), a)
}

/// `(3 * this + neighbour + bias) >> SHIFT`, unsigned.
#[inline(always)]
fn side<S: Simd<L>, const L: usize, const SHIFT: i32>(
    s: S,
    this: S::V,
    neighbour: S::V,
    bias: S::V,
) -> S::V {
    s.shru16::<SHIFT>(s.add16(s.add16(thrice(s, this), neighbour), bias))
}

/// Blends the sums of 8 samples per part (`this`) with those to their left and right, and writes
/// the 16 samples of each part to `out` at `at[part]`.
#[inline(always)]
fn blend<S: Simd<L>, const L: usize, const SHIFT: i32>(
    s: S,
    [left, this, right]: [S::V; 3],
    [even_bias, odd_bias]: [i16; 2],
    out: &mut [u16],
    at: [usize; L],
) -> bool {
    let even = side::<S, L, SHIFT>(s, this, left, s.splat_i16(even_bias));
    let odd = side::<S, L, SHIFT>(s, this, right, s.splat_i16(odd_bias));
    let mut halves = [[[0u16; 8]; L]; 2];
    let [first, second] = &mut halves;
    s.store16(s.zip_low16(even, odd), first.each_mut());
    s.store16(s.zip_high16(even, odd), second.each_mut());
    for ((start, first), second) in at.into_iter().zip(&*first).zip(&*second) {
        let Some(to) = out.get_mut(start..).and_then(|it| it.get_mut(..16)) else {
            return false;
        };
        let (to_first, to_second) = to.split_at_mut(8);
        to_first.copy_from_slice(first);
        to_second.copy_from_slice(second);
    }
    true
}

/// `3 * near + far` of 8 samples per part, from `at + offset`.
#[inline(always)]
fn column_sums<S: Simd<L>, const L: usize>(
    s: S,
    [near, far]: [&[u16]; 2],
    at: [usize; L],
    offset: usize,
) -> Option<S::V> {
    let starts = at.map(|it| it + offset);
    Some(s.add16(thrice(s, load(s, near, starts)?), load(s, far, starts)?))
}

/// `row` starts one sample before the first. Returns how many samples are done.
#[inline(always)]
pub(super) fn h2v1<S: Simd<L>, const L: usize>(
    s: S,
    row: &[u16],
    width: usize,
    out: &mut [u16],
) -> usize {
    let step = 8 * L;
    let mut x = 0;
    while x + step <= width {
        let at: [usize; L] = core::array::from_fn(|part| x + 8 * part);
        let (Some(left), Some(this), Some(right)) = (
            load(s, row, at),
            load(s, row, at.map(|it| it + 1)),
            load(s, row, at.map(|it| it + 2)),
        ) else {
            break;
        };
        if !blend::<S, L, 2>(s, [left, this, right], [1, 2], out, at.map(|it| 2 * it)) {
            break;
        }
        x += step;
    }
    x
}

/// `near` and `far` start one sample before the first. Returns how many samples are done.
#[inline(always)]
pub(super) fn h2v2<S: Simd<L>, const L: usize>(
    s: S,
    near: &[u16],
    far: &[u16],
    width: usize,
    out: &mut [u16],
) -> usize {
    let step = 8 * L;
    let mut x = 0;
    while x + step <= width {
        let at: [usize; L] = core::array::from_fn(|part| x + 8 * part);
        let rows = [near, far];
        let (Some(left), Some(this), Some(right)) = (
            column_sums(s, rows, at, 0),
            column_sums(s, rows, at, 1),
            column_sums(s, rows, at, 2),
        ) else {
            break;
        };
        if !blend::<S, L, 4>(s, [left, this, right], [8, 7], out, at.map(|it| 2 * it)) {
            break;
        }
        x += step;
    }
    x
}

dispatch! {
    /// 12-bit YCbCr to RGB. Returns how many pixels are done.
    pub(crate) fn ycc12_rgb_row(y: &[u16], cb: &[u16], cr: &[u16], out: &mut [u16]) -> usize = ycc_to_rgb or 0
}
dispatch! {
    /// 12-bit YCbCr to RGBA, alpha 4095. Returns how many pixels are done.
    pub(crate) fn ycc12_rgba_row(y: &[u16], cb: &[u16], cr: &[u16], out: &mut [u16]) -> usize = ycc_to_rgba or 0
}
dispatch! {
    /// 12-bit YCbCr to BGR. Returns how many pixels are done.
    pub(crate) fn ycc12_bgr_row(y: &[u16], cb: &[u16], cr: &[u16], out: &mut [u16]) -> usize = ycc_to_bgr or 0
}
dispatch! {
    /// 12-bit YCbCr to BGRA, alpha 4095. Returns how many pixels are done.
    pub(crate) fn ycc12_bgra_row(y: &[u16], cb: &[u16], cr: &[u16], out: &mut [u16]) -> usize = ycc_to_bgra or 0
}
dispatch! {
    /// Three rows interleaved into RGB pixels. Returns how many pixels are done.
    pub(crate) fn rgb16_row(r: &[u16], g: &[u16], b: &[u16], out: &mut [u16]) -> usize = to_rgb or 0
}
dispatch! {
    /// The same into RGBA pixels, alpha `max`.
    pub(crate) fn rgba16_row(r: &[u16], g: &[u16], b: &[u16], out: &mut [u16], max: u16) -> usize = to_rgba or 0
}
dispatch! {
    /// Fancy upsampling 2 by 1 of 12-bit samples. Returns how many samples of `row` are done.
    pub(crate) fn upsample12_h2v1(row: &[u16], width: usize, out: &mut [u16]) -> usize = h2v1 or 0
}
dispatch! {
    /// Fancy upsampling 2 by 2 of 12-bit samples, from the nearer and the farther row.
    pub(crate) fn upsample12_h2v2(near: &[u16], far: &[u16], width: usize, out: &mut [u16]) -> usize = h2v2 or 0
}
