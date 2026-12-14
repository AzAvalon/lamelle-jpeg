//! Fancy upsampling of the chroma and YCbCr to RGB in one pass (as Bun's kernels do): the
//! upsampled chroma stays in registers. The arithmetic is that of [`super::upsample`] and
//! [`super::color`], so the same bytes.

use super::color::{convert8, last_vector, load16, store16};
use super::vector::Simd;

/// For each of 8 samples from the second: the byte pairs (left, this) and (this, right).
#[cfg(not(target_arch = "wasm32"))]
const PAIRS_LOW: [u8; 16] = [0, 1, 1, 2, 1, 2, 2, 3, 2, 3, 3, 4, 3, 4, 4, 5];
#[cfg(not(target_arch = "wasm32"))]
const PAIRS_HIGH: [u8; 16] = [4, 5, 5, 6, 5, 6, 6, 7, 6, 7, 7, 8, 7, 8, 8, 9];

/// `w * left + 3w * this` and `3w * this + w * right` of 8 samples per part, interleaved as the
/// pixels are: 16 values as two vectors of 8 (16-bit). `row` starts one sample early.
#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn blend<S: Simd<L>, const L: usize>(s: S, row: &[u8], at: [usize; L], w: u8) -> Option<[S::V; 2]> {
    let bytes = load16(s, row, at)?;
    let thrice = 3 * w;
    let weights = s.splat_i32(i32::from_le_bytes([w, thrice, thrice, w]));
    Some([
        s.maddubs(s.shuffle8(bytes, PAIRS_LOW), weights),
        s.maddubs(s.shuffle8(bytes, PAIRS_HIGH), weights),
    ])
}

/// 16 output pixels per part from 8 chroma samples: `TWO_ROWS` blends the near and the far
/// chroma rows (h2v2: `(3 * sum + side + 8 or 7) >> 4` of `sum = 3 * near + far`), else `near`
/// alone (h2v1: `(3 * this + side + 1 or 2) >> 2`). Chroma rows start one sample early.
#[cfg(not(target_arch = "wasm32"))]
#[inline(always)]
fn chroma<S: Simd<L>, const L: usize, const TWO_ROWS: bool>(
    s: S,
    [near, far]: [&[u8]; 2],
    at: [usize; L],
) -> Option<[S::V; 2]> {
    if TWO_ROWS {
        let ([near_low, near_high], [far_low, far_high]) =
            (blend(s, near, at, 3)?, blend(s, far, at, 1)?);
        let bias = s.pair(8, 7);
        Some([
            s.shr16::<4>(s.add16(s.add16(near_low, far_low), bias)),
            s.shr16::<4>(s.add16(s.add16(near_high, far_high), bias)),
        ])
    } else {
        let [low, high] = blend(s, near, at, 1)?;
        let bias = s.pair(1, 2);
        Some([
            s.shr16::<2>(s.add16(low, bias)),
            s.shr16::<2>(s.add16(high, bias)),
        ])
    }
}

/// What the other targets' `chroma` gives, from the column sums of the samples instead of their
/// byte pairs: WebAssembly has no unsigned-by-signed byte dot product (only a relaxed one), and
/// this takes fewer instructions than its emulation. Each sum (`3 * near + far`, or `near`) is
/// computed once, then shifted by one and two lanes for `this` and `right`.
#[cfg(target_arch = "wasm32")]
#[inline(always)]
fn chroma<S: Simd<L>, const L: usize, const TWO_ROWS: bool>(
    s: S,
    [near, far]: [&[u8]; 2],
    at: [usize; L],
) -> Option<[S::V; 2]> {
    let three = s.splat_i16(3);
    let near = load16(s, near, at)?;
    let (mut low, mut high) = (s.zip_low8(near, s.zero()), s.zip_high8(near, s.zero()));
    if TWO_ROWS {
        let far = load16(s, far, at)?;
        low = s.add16(s.mul16(low, three), s.zip_low8(far, s.zero()));
        high = s.add16(s.mul16(high, three), s.zip_high8(far, s.zero()));
    }
    let this = s.mul16(s.lanes16_from::<1>(low, high), three);
    let right = s.lanes16_from::<2>(low, high);
    let (even, odd) = if TWO_ROWS {
        (
            s.shr16::<4>(s.add16(s.add16(this, low), s.splat_i16(8))),
            s.shr16::<4>(s.add16(s.add16(this, right), s.splat_i16(7))),
        )
    } else {
        (
            s.shr16::<2>(s.add16(s.add16(this, low), s.splat_i16(1))),
            s.shr16::<2>(s.add16(s.add16(this, right), s.splat_i16(2))),
        )
    };
    Some([s.zip_low16(even, odd), s.zip_high16(even, odd)])
}

/// Converts a row: `y` has a sample per pixel, `cb` and `cr` one per two pixels (`[near, far]`,
/// one sample early). Writes `BYTES` per pixel (`BGR`: blue first); returns how many pixels are
/// done: all of a row at least a vector wide but its last pixel if that is odd, else none (and
/// none on SSE2).
#[inline(always)]
pub(crate) fn ycc_upsampled<
    S: Simd<L>,
    const L: usize,
    const BYTES: usize,
    const TWO_ROWS: bool,
    const BGR: bool,
>(
    s: S,
    y: &[u8],
    cb: [&[u8]; 2],
    cr: [&[u8]; 2],
    out: &mut [u8],
) -> usize {
    // SSE2 has neither instruction of `blend`: their emulation makes this as slow as upsampling
    // then converting, or slower.
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if !S::BYTE_SHUFFLE {
        return 0;
    }
    let step = 16 * L;
    let mut x = 0;
    while x + step <= y.len() {
        if !convert::<S, L, BYTES, TWO_ROWS, BGR>(s, y, cb, cr, out, x) {
            return x;
        }
        x += step;
    }
    match last_vector(y.len(), step, x) {
        Some(last) if convert::<S, L, BYTES, TWO_ROWS, BGR>(s, y, cb, cr, out, last) => last + step,
        _ => x,
    }
}

/// The `16 * L` pixels of a row from `x`, a pixel of its own: as [`ycc_upsampled`].
#[inline(always)]
fn convert<
    S: Simd<L>,
    const L: usize,
    const BYTES: usize,
    const TWO_ROWS: bool,
    const BGR: bool,
>(
    s: S,
    y: &[u8],
    cb: [&[u8]; 2],
    cr: [&[u8]; 2],
    out: &mut [u8],
    x: usize,
) -> bool {
    let mut at = [0; L];
    let mut chroma_at = [0; L];
    for (part, (at, chroma_at)) in at.iter_mut().zip(&mut chroma_at).enumerate() {
        *at = x + 16 * part;
        *chroma_at = *at / 2;
    }
    let (Some(luma), Some([cb_low, cb_high]), Some([cr_low, cr_high])) = (
        load16(s, y, at),
        chroma::<S, L, TWO_ROWS>(s, cb, chroma_at),
        chroma::<S, L, TWO_ROWS>(s, cr, chroma_at),
    ) else {
        return false;
    };
    let low = convert8(s, s.zip_low8(luma, s.zero()), cb_low, cr_low);
    let high = convert8(s, s.zip_high8(luma, s.zero()), cb_high, cr_high);
    let [r, g, b] = [
        s.pack16(low[0], high[0]),
        s.pack16(low[1], high[1]),
        s.pack16(low[2], high[2]),
    ];
    let pixels = if BGR { [b, g, r] } else { [r, g, b] };
    let mut out_at = at;
    for it in &mut out_at {
        *it *= BYTES;
    }
    store16::<S, L, BYTES>(s, pixels, out, out_at)
}
