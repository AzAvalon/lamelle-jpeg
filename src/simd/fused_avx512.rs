//! Colour conversion on AVX-512, 64 pixels at a time: of YCbCr rows, of YCbCr rows with chroma
//! upsampled on the way, and the interleaving of three rows. The arithmetic is that of
//! [`super::color`] and [`super::upsample`], so the same bytes.
//!
//! The pixels of even and of odd positions are worked out apart, in 16 bits, and the VBMI byte
//! permutes put the three channels back in pixel order.

use super::color::last_vector;
use super::dispatch::align_frame;
#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

/// Pixels per vector.
pub(super) const STEP: usize = 64;

/// Which source byte goes to each byte of the output pixels of `BYTES`, 64 per vector (the
/// first `BYTES` vectors are used): the place of the pixel in its channel's vector, plus 64 for
/// the second channel. `SPLIT`: the vectors have, per 128 bits, 8 even pixels then 8 odd ones.
#[expect(clippy::indexing_slicing, reason = "evaluated by the compiler")]
const fn order<const BYTES: usize, const SPLIT: bool>() -> [[u8; 64]; 4] {
    let mut order = [[0; 64]; 4];
    let mut i = 0;
    while i < STEP * BYTES {
        let (pixel, channel) = (i / BYTES, i % BYTES);
        let place = if SPLIT {
            pixel / 16 * 16 + pixel % 16 / 2 + 8 * (pixel % 2)
        } else {
            pixel
        };
        order[i / 64][i % 64] = place as u8 + if channel == 1 { 64 } else { 0 };
        i += 1;
    }
    order
}

/// A bit for each byte of the `nth` 64 of the output pixels that is of `channel`.
const fn of_channel(nth: usize, bytes: usize, channel: usize) -> u64 {
    let mut mask = 0;
    let mut j = 0;
    while j < 64 {
        if (64 * nth + j) % bytes == channel {
            mask |= 1 << j;
        }
        j += 1;
    }
    mask
}

/// 64 bytes of `row` from `at`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni")]
fn load(row: &[u8], at: usize) -> Option<__m512i> {
    let chunk = row.get(at..)?.first_chunk::<64>()?;
    // SAFETY: the 64 bytes of `chunk`; no alignment needed.
    Some(unsafe { _mm512_loadu_si512(chunk.as_ptr().cast()) })
}

/// 32 bytes of `row` from `at`, in 16 bits.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni")]
fn load_wide(row: &[u8], at: usize) -> Option<__m512i> {
    let chunk = row.get(at..)?.first_chunk::<32>()?;
    // SAFETY: the 32 bytes of `chunk`; no alignment needed.
    let bytes = unsafe { _mm256_loadu_si256(chunk.as_ptr().cast()) };
    Some(_mm512_cvtepu8_epi16(bytes))
}

/// The bytes of even, then of odd positions, in 16 bits.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni")]
fn split(bytes: __m512i) -> [__m512i; 2] {
    [
        _mm512_and_si512(bytes, _mm512_set1_epi16(0xFF)),
        _mm512_srli_epi16::<8>(bytes),
    ]
}

/// Red, green and blue of 32 pixels in 16 bits, by the sums of [`super::color::convert8`].
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni")]
fn convert(y: __m512i, cb: __m512i, cr: __m512i) -> [__m512i; 3] {
    let center = _mm512_set1_epi16(128);
    let (cb, cr) = (_mm512_sub_epi16(cb, center), _mm512_sub_epi16(cr, center));
    // -11277 for cb, -23401 for cr, in turn
    let weights = _mm512_set1_epi32(i32::from((-11277_i16).cast_unsigned()) | (-23401 << 16));
    let round = _mm512_set1_epi32(1 << 14);
    let low = _mm512_dpwssd_epi32(round, _mm512_unpacklo_epi16(cb, cr), weights);
    let high = _mm512_dpwssd_epi32(round, _mm512_unpackhi_epi16(cb, cr), weights);
    let green = _mm512_packs_epi32(_mm512_srai_epi32::<15>(low), _mm512_srai_epi32::<15>(high));
    let red = _mm512_mulhrs_epi16(cr, _mm512_set1_epi16(13174));
    let blue = _mm512_mulhrs_epi16(cb, _mm512_set1_epi16(25298));
    [
        _mm512_add_epi16(y, _mm512_add_epi16(cr, red)),
        _mm512_add_epi16(y, green),
        _mm512_add_epi16(y, _mm512_add_epi16(cb, blue)),
    ]
}

/// Red, green and blue bytes (`BGR`: blue first) of 64 pixels, each vector [`order`]'s `SPLIT`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni")]
fn pixels<const BGR: bool>(
    [y_even, y_odd]: [__m512i; 2],
    [cb_even, cb_odd]: [__m512i; 2],
    [cr_even, cr_odd]: [__m512i; 2],
) -> [__m512i; 3] {
    let [r0, g0, b0] = convert(y_even, cb_even, cr_even);
    let [r1, g1, b1] = convert(y_odd, cb_odd, cr_odd);
    let r = _mm512_packus_epi16(r0, r1);
    let g = _mm512_packus_epi16(g0, g1);
    let b = _mm512_packus_epi16(b0, b1);
    if BGR { [b, g, r] } else { [r, g, b] }
}

/// Writes the pixels `x..x + 64` of `out`, `BYTES` each (4: the last one 255). False, and nothing
/// written, if they do not fit.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni")]
fn store<const BYTES: usize, const SPLIT: bool>(
    [first, second, third]: [__m512i; 3],
    out: &mut [u8],
    x: usize,
) -> bool {
    const { assert!(BYTES == 3 || BYTES == 4) };
    let Some(to) = x
        .checked_mul(BYTES)
        .and_then(|start| out.get_mut(start..))
        .and_then(|rest| rest.get_mut(..STEP * BYTES))
    else {
        return false;
    };
    let order = const { &order::<BYTES, SPLIT>() };
    let thirds = const {
        [
            of_channel(0, BYTES, 2),
            of_channel(1, BYTES, 2),
            of_channel(2, BYTES, 2),
            of_channel(3, BYTES, 2),
        ]
    };
    let (chunks, _) = to.as_chunks_mut::<64>();
    for (nth, ((chunk, order), third_at)) in chunks.iter_mut().zip(order).zip(thirds).enumerate() {
        // SAFETY: the 64 bytes of `order`; no alignment needed.
        let order = unsafe { _mm512_loadu_si512(order.as_ptr().cast()) };
        let two = _mm512_permutex2var_epi8(first, order, second);
        let mut v = _mm512_mask_permutexvar_epi8(two, third_at, order, third);
        if BYTES == 4 {
            v = _mm512_mask_mov_epi8(v, of_channel(nth, 4, 3), _mm512_set1_epi8(-1));
        }
        // SAFETY: writes the 64 bytes of `chunk`; no alignment needed.
        unsafe { _mm512_storeu_si512(chunk.as_mut_ptr().cast(), v) };
    }
    true
}

/// Where the vectors of a row of `width` start, the last one over the one before; none if the
/// row is narrower than a vector.
#[inline]
fn starts(width: usize) -> impl Iterator<Item = usize> {
    let whole = width / STEP * STEP;
    let last = last_vector(width, STEP, whole);
    (0..whole).step_by(STEP).chain(last)
}

/// As [`super::rows::ycc`], for a row of 64 pixels or more.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni")]
pub(super) fn ycc<const BYTES: usize, const BGR: bool>(
    y: &[u8],
    cb: &[u8],
    cr: &[u8],
    out: &mut [u8],
) -> usize {
    align_frame();
    let mut done = 0;
    for x in starts(y.len().min(cb.len()).min(cr.len())) {
        let (Some(y), Some(cb), Some(cr)) = (load(y, x), load(cb, x), load(cr, x)) else {
            break;
        };
        let pixels = pixels::<BGR>(split(y), split(cb), split(cr));
        if !store::<BYTES, true>(pixels, out, x) {
            break;
        }
        done = x + STEP;
    }
    done
}

/// As [`super::rows::interleave`], for rows of 64 samples or more.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni")]
pub(super) fn interleave<const BYTES: usize>(
    r: &[u8],
    g: &[u8],
    b: &[u8],
    out: &mut [u8],
) -> usize {
    align_frame();
    let mut done = 0;
    for x in starts(r.len().min(g.len()).min(b.len())) {
        let (Some(r), Some(g), Some(b)) = (load(r, x), load(g, x), load(b, x)) else {
            break;
        };
        if !store::<BYTES, false>([r, g, b], out, x) {
            break;
        }
        done = x + STEP;
    }
    done
}

/// The chroma of 64 pixels from the 32 samples of `near` (and `far`) at `at + 1`, the even
/// pixels and the odd ones, as [`super::fused`]: `TWO_ROWS` blends the near and the far rows
/// (h2v2), else `near` alone (h2v1). The rows start one sample early.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni")]
fn chroma<const TWO_ROWS: bool>([near, far]: [&[u8]; 2], at: usize) -> Option<[__m512i; 2]> {
    let column = |at: usize| {
        let near = load_wide(near, at)?;
        if !TWO_ROWS {
            return Some(near);
        }
        let thrice = _mm512_add_epi16(near, _mm512_add_epi16(near, near));
        Some(_mm512_add_epi16(thrice, load_wide(far, at)?))
    };
    let (left, this, right) = (column(at)?, column(at + 1)?, column(at + 2)?);
    let this = _mm512_add_epi16(this, _mm512_add_epi16(this, this));
    let (even, odd) = if TWO_ROWS { (8, 7) } else { (1, 2) };
    let even = _mm512_add_epi16(_mm512_add_epi16(this, left), _mm512_set1_epi16(even));
    let odd = _mm512_add_epi16(_mm512_add_epi16(this, right), _mm512_set1_epi16(odd));
    Some(if TWO_ROWS {
        [_mm512_srli_epi16::<4>(even), _mm512_srli_epi16::<4>(odd)]
    } else {
        [_mm512_srli_epi16::<2>(even), _mm512_srli_epi16::<2>(odd)]
    })
}

/// As [`super::fused::ycc_upsampled`], for a row of 64 pixels or more.
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni")]
pub(super) fn ycc_upsampled<const BYTES: usize, const TWO_ROWS: bool, const BGR: bool>(
    y: &[u8],
    cb: [&[u8]; 2],
    cr: [&[u8]; 2],
    out: &mut [u8],
) -> usize {
    align_frame();
    let mut done = 0;
    for x in starts(y.len()) {
        let (Some(y), Some(cb), Some(cr)) = (
            load(y, x),
            chroma::<TWO_ROWS>(cb, x / 2),
            chroma::<TWO_ROWS>(cr, x / 2),
        ) else {
            break;
        };
        if !store::<BYTES, true>(pixels::<BGR>(split(y), cb, cr), out, x) {
            break;
        }
        done = x + STEP;
    }
    done
}
