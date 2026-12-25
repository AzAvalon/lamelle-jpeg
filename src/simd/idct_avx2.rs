//! The 8 by 8 inverse DCT on AVX2, one block at a time, a row of 8 sums per vector.
//!
//! The same sums as [`super::idct`] (products of 16-bit pairs, wrapping 32-bit sums, 16-bit
//! saturation after pass 1), so the same bytes, without its transposes: pass 1 weighs pairs of
//! coefficient rows, which give 8 columns at once; pass 2 has one row per 128 bits, and broadcasts
//! each pair of its columns to the 4 samples they add to (Bun's `InverseTransform`).

use super::idct::{CENTER_AND_ROUND, HALVES_8};
use super::idct_dispatch::Out;
use crate::coefficients::block::Block;
#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

const SHIFT1: i32 = 11;
const SHIFT2: i32 = 18;

/// For row `y` of pass 1, the weights of rows (0, 4), (2, 6), (1, 5) and (3, 7), in turn in each
/// 32 bits, for `madd`.
#[expect(clippy::indexing_slicing, reason = "evaluated by the compiler")]
pub(super) static PAIRS: [[[i16; 16]; 4]; 4] = {
    const ROWS: [[usize; 2]; 4] = [[0, 4], [2, 6], [1, 5], [3, 7]];
    let mut pairs = [[[0; 16]; 4]; 4];
    let mut y = 0;
    while y < 4 {
        let mut p = 0;
        while p < 4 {
            let [a, b] = ROWS[p];
            let mut i = 0;
            while i < 8 {
                pairs[y][p][2 * i] = HALVES_8[y][a];
                pairs[y][p][2 * i + 1] = HALVES_8[y][b];
                i += 1;
            }
            p += 1;
        }
        y += 1;
    }
    pairs
};

/// For samples 0 to 3, the weights of coefficients (0, 2), (4, 6), (1, 3) and (5, 7) in turn,
/// twice (once per 128 bits).
#[expect(clippy::indexing_slicing, reason = "evaluated by the compiler")]
pub(super) static SPREAD: [[i16; 16]; 4] = {
    const PAIRS: [[usize; 2]; 4] = [[0, 2], [4, 6], [1, 3], [5, 7]];
    let mut spread = [[0; 16]; 4];
    let mut p = 0;
    while p < 4 {
        let [a, b] = PAIRS[p];
        let mut i = 0;
        while i < 8 {
            let sample = i % 4;
            spread[p][2 * i] = HALVES_8[sample][a];
            spread[p][2 * i + 1] = HALVES_8[sample][b];
            i += 1;
        }
        p += 1;
    }
    spread
};

/// 16 weights of [`SPREAD`] or [`PAIRS`].
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn weights(p: &[i16; 16]) -> __m256i {
    // SAFETY: 16 `i16` are 32 bytes, readable; no alignment needed.
    unsafe { _mm256_loadu_si256(p.as_ptr().cast()) }
}

/// Bytes that put 16-bit lanes `a` and `b` of each 128 bits in all four of its 32 bits.
#[inline]
#[target_feature(enable = "avx2")]
fn broadcast(a: i8, b: i8) -> __m256i {
    let (a0, a1, b0, b1) = (2 * a, 2 * a + 1, 2 * b, 2 * b + 1);
    _mm256_setr_epi8(
        a0, a1, b0, b1, a0, a1, b0, b1, a0, a1, b0, b1, a0, a1, b0, b1, a0, a1, b0, b1, a0, a1, b0,
        b1, a0, a1, b0, b1, a0, a1, b0, b1,
    )
}

/// Rows `2 * i` and `2 * i + 1` of `block`.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn rows(block: &Block) -> [__m256i; 4] {
    let (chunks, _) = block.0.as_chunks::<16>();
    let mut out = [_mm256_setzero_si256(); 4];
    for (to, from) in out.iter_mut().zip(chunks) {
        // SAFETY: 16 `i16` are 32 bytes, readable; no alignment needed.
        *to = unsafe { _mm256_loadu_si256(from.as_ptr().cast()) };
    }
    out
}

/// Stores the low and the high 8 bytes of `v` at `low` and `high`.
///
/// # Safety
/// `low` and `high` are writable for 8 bytes.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn store_halves(v: __m128i, low: *mut u8, high: *mut u8) {
    // SAFETY: `low` is writable for 8 bytes (the caller).
    unsafe { _mm_storel_epi64(low.cast(), v) };
    // `_mm_storel_epi64`, not `_mm_storeh_pd`: the latter takes an `f64` pointer, 8-byte aligned.
    let v = _mm_unpackhi_epi64(v, v);
    // SAFETY: `high` is writable for 8 bytes (the caller).
    unsafe { _mm_storel_epi64(high.cast(), v) };
}

/// Pass 2 of rows `y` (first 128 bits) and `7 - y` (second): per 128 bits, samples 0 to 3 then
/// 7 to 4, in 16 bits.
#[inline]
#[target_feature(enable = "avx2")]
fn horizontal(rows: __m256i) -> __m256i {
    let [w02, w46, w13, w57] = &SPREAD;
    let even = _mm256_add_epi32(
        _mm256_madd_epi16(_mm256_shuffle_epi8(rows, broadcast(0, 2)), weights(w02)),
        _mm256_madd_epi16(_mm256_shuffle_epi8(rows, broadcast(4, 6)), weights(w46)),
    );
    let odd = _mm256_add_epi32(
        _mm256_madd_epi16(_mm256_shuffle_epi8(rows, broadcast(1, 3)), weights(w13)),
        _mm256_madd_epi16(_mm256_shuffle_epi8(rows, broadcast(5, 7)), weights(w57)),
    );
    _mm256_packs_epi32(
        _mm256_srai_epi32::<SHIFT2>(_mm256_add_epi32(even, odd)),
        _mm256_srai_epi32::<SHIFT2>(_mm256_sub_epi32(even, odd)),
    )
}

/// Samples of two results of [`horizontal`] (rows `y`, `7 - y` and `y + 1`, `6 - y`) as bytes:
/// rows `y` and `y + 1` in the first 128 bits, rows `7 - y` and `6 - y` in the second.
#[inline]
#[target_feature(enable = "avx2")]
fn to_bytes(first: __m256i, second: __m256i) -> __m256i {
    let order = _mm256_setr_epi8(
        0, 1, 2, 3, 7, 6, 5, 4, 8, 9, 10, 11, 15, 14, 13, 12, 0, 1, 2, 3, 7, 6, 5, 4, 8, 9, 10, 11,
        15, 14, 13, 12,
    );
    _mm256_shuffle_epi8(_mm256_packus_epi16(first, second), order)
}

/// Pass 1 of rows `y` (first 128 bits) and `7 - y` (second), from the pairs of rows (0, 4),
/// (2, 6), (1, 5) and (3, 7), with their weights for `y`.
#[inline]
#[target_feature(enable = "avx2")]
fn vertical(inputs: &[__m256i; 4], pairs: &[[i16; 16]; 4], bias: __m256i) -> __m256i {
    let [p04, p26, p15, p37] = *inputs;
    let [w04, w26, w15, w37] = pairs;
    let even = _mm256_add_epi32(
        _mm256_add_epi32(bias, _mm256_madd_epi16(p04, weights(w04))),
        _mm256_madd_epi16(p26, weights(w26)),
    );
    let odd = _mm256_add_epi32(
        _mm256_madd_epi16(p15, weights(w15)),
        _mm256_madd_epi16(p37, weights(w37)),
    );
    let packed = _mm256_packs_epi32(
        _mm256_srai_epi32::<SHIFT1>(_mm256_add_epi32(even, odd)),
        _mm256_srai_epi32::<SHIFT1>(_mm256_sub_epi32(even, odd)),
    );
    _mm256_permute4x64_epi64::<0xD8>(packed)
}

/// Transforms `block` (`quant` its dequantization, by [`rows`]) to 8 rows of 8 samples.
///
/// # Safety
/// The 8 bytes from `first + y * stride` are writable, for `y` 0 to 7.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn full(
    block: [__m256i; 4],
    quant: &[__m256i; 4],
    first: *mut u8,
    stride: usize,
) {
    let [r01, r23, r45, r67] = block;
    let (r01, r23) = (
        _mm256_mullo_epi16(r01, quant[0]),
        _mm256_mullo_epi16(r23, quant[1]),
    );
    let (r45, r67) = (
        _mm256_mullo_epi16(r45, quant[2]),
        _mm256_mullo_epi16(r67, quant[3]),
    );
    // rows (0, 4) and (1, 5), then (2, 6) and (3, 7), lane by lane, columns 0 to 3 then 4 to 7
    let (low, high) = (
        _mm256_unpacklo_epi16(r01, r45),
        _mm256_unpackhi_epi16(r01, r45),
    );
    let (p04, p15) = (
        _mm256_permute2x128_si256::<0x20>(low, high),
        _mm256_permute2x128_si256::<0x31>(low, high),
    );
    let (low, high) = (
        _mm256_unpacklo_epi16(r23, r67),
        _mm256_unpackhi_epi16(r23, r67),
    );
    let (p26, p37) = (
        _mm256_permute2x128_si256::<0x20>(low, high),
        _mm256_permute2x128_si256::<0x31>(low, high),
    );

    // Pass 1: rows y and 7 - y, 8 columns each, in 16 bits, a row per 128 bits.
    let round = 1 << (SHIFT1 - 1);
    let bias = _mm256_setr_epi32(
        (CENTER_AND_ROUND << SHIFT1) + round,
        round,
        round,
        round,
        round,
        round,
        round,
        round,
    );
    let inputs = [p04, p26, p15, p37];
    let [w0, w1, w2, w3] = &PAIRS;
    let v0 = vertical(&inputs, w0, bias);
    let v1 = vertical(&inputs, w1, bias);
    let v2 = vertical(&inputs, w2, bias);
    let v3 = vertical(&inputs, w3, bias);

    // Pass 2, rows 0, 1 | 7, 6 then 2, 3 | 5, 4
    let outer = to_bytes(horizontal(v0), horizontal(v1));
    let inner = to_bytes(horizontal(v2), horizontal(v3));
    let mut row = [first; 8];
    for (y, at) in row.iter_mut().enumerate() {
        *at = first.wrapping_add(y * stride);
    }
    let [y0, y1, y2, y3, y4, y5, y6, y7] = row;
    let half = _mm256_castsi256_si128(outer);
    // SAFETY: the 8 rows are writable (the caller).
    unsafe { store_halves(half, y0, y1) };
    let half = _mm256_extracti128_si256::<1>(outer);
    // SAFETY: as above.
    unsafe { store_halves(half, y7, y6) };
    let half = _mm256_castsi256_si128(inner);
    // SAFETY: as above.
    unsafe { store_halves(half, y2, y3) };
    let half = _mm256_extracti128_si256::<1>(inner);
    // SAFETY: as above.
    unsafe { store_halves(half, y5, y4) };
}

/// For pass 1 of blocks zero outside the top-left 4 by 4, rows `2 * i` and `2 * i + 1` (one per
/// 128 bits): the weights of rows (0, 2), then those of rows (1, 3), in turn in each 32 bits.
#[expect(clippy::indexing_slicing, reason = "evaluated by the compiler")]
pub(super) static QUARTER_PAIRS: [[[i16; 16]; 2]; 2] = {
    let mut pairs = [[[0; 16]; 2]; 2];
    let mut i = 0;
    while i < 2 {
        let mut odd = 0;
        while odd < 2 {
            let mut lane = 0;
            while lane < 8 {
                let y = 2 * i + lane / 4;
                pairs[i][odd][2 * lane] = HALVES_8[y][odd];
                pairs[i][odd][2 * lane + 1] = HALVES_8[y][odd + 2];
                lane += 1;
            }
            odd += 1;
        }
        i += 1;
    }
    pairs
};

/// Pass 2 of two rows of 4 coefficients per 128 bits (the first and the second 64 bits): per 128
/// bits, the 8 samples of each, as bytes.
#[inline]
#[target_feature(enable = "avx2")]
fn quarter_horizontal(rows: __m256i) -> __m256i {
    let [w02, _, w13, _] = &SPREAD;
    let (w02, w13) = (weights(w02), weights(w13));
    let even = _mm256_madd_epi16(_mm256_shuffle_epi8(rows, broadcast(0, 2)), w02);
    let odd = _mm256_madd_epi16(_mm256_shuffle_epi8(rows, broadcast(1, 3)), w13);
    let first = _mm256_packs_epi32(
        _mm256_srai_epi32::<SHIFT2>(_mm256_add_epi32(even, odd)),
        _mm256_srai_epi32::<SHIFT2>(_mm256_sub_epi32(even, odd)),
    );
    let even = _mm256_madd_epi16(_mm256_shuffle_epi8(rows, broadcast(4, 6)), w02);
    let odd = _mm256_madd_epi16(_mm256_shuffle_epi8(rows, broadcast(5, 7)), w13);
    let second = _mm256_packs_epi32(
        _mm256_srai_epi32::<SHIFT2>(_mm256_add_epi32(even, odd)),
        _mm256_srai_epi32::<SHIFT2>(_mm256_sub_epi32(even, odd)),
    );
    to_bytes(first, second)
}

/// [`full`] for a block zero outside its top-left 4 by 4.
///
/// # Safety
/// As [`full`].
#[inline]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn quarter(
    block: [__m256i; 4],
    quant: &[__m256i; 4],
    first: *mut u8,
    stride: usize,
) {
    let (r01, r23) = (
        _mm256_mullo_epi16(block[0], quant[0]),
        _mm256_mullo_epi16(block[1], quant[1]),
    );
    // rows (0, 2) and (1, 3), columns 0 to 3, each in both 128 bits
    let pairs = _mm256_unpacklo_epi16(r01, r23);
    let (p02, p13) = (
        _mm256_permute4x64_epi64::<0x44>(pairs),
        _mm256_permute4x64_epi64::<0xEE>(pairs),
    );
    let round = 1 << (SHIFT1 - 1);
    let center = (CENTER_AND_ROUND << SHIFT1) + round;
    let bias = _mm256_setr_epi32(center, round, round, round, center, round, round, round);
    let [w01, w23] = &QUARTER_PAIRS;
    let [e01, o01] = w01;
    let [e23, o23] = w23;
    // rows 0 | 1 and 7 | 6, then 2 | 3 and 5 | 4: columns 0 to 3 (4 to 7 are zero)
    let even = _mm256_add_epi32(bias, _mm256_madd_epi16(p02, weights(e01)));
    let odd = _mm256_madd_epi16(p13, weights(o01));
    let (y01, y76) = (
        _mm256_srai_epi32::<SHIFT1>(_mm256_add_epi32(even, odd)),
        _mm256_srai_epi32::<SHIFT1>(_mm256_sub_epi32(even, odd)),
    );
    let even = _mm256_add_epi32(bias, _mm256_madd_epi16(p02, weights(e23)));
    let odd = _mm256_madd_epi16(p13, weights(o23));
    let (y23, y54) = (
        _mm256_srai_epi32::<SHIFT1>(_mm256_add_epi32(even, odd)),
        _mm256_srai_epi32::<SHIFT1>(_mm256_sub_epi32(even, odd)),
    );
    // rows 0, 2 | 1, 3 and 7, 5 | 6, 4
    let outer = quarter_horizontal(_mm256_packs_epi32(y01, y23));
    let inner = quarter_horizontal(_mm256_packs_epi32(y76, y54));
    let mut row = [first; 8];
    for (y, at) in row.iter_mut().enumerate() {
        *at = first.wrapping_add(y * stride);
    }
    let [y0, y1, y2, y3, y4, y5, y6, y7] = row;
    let half = _mm256_castsi256_si128(outer);
    // SAFETY: the 8 rows are writable (the caller).
    unsafe { store_halves(half, y0, y2) };
    let half = _mm256_extracti128_si256::<1>(outer);
    // SAFETY: as above.
    unsafe { store_halves(half, y1, y3) };
    let half = _mm256_castsi256_si128(inner);
    // SAFETY: as above.
    unsafe { store_halves(half, y7, y5) };
    let half = _mm256_extracti128_si256::<1>(inner);
    // SAFETY: as above.
    unsafe { store_halves(half, y6, y4) };
}

/// Every sample of the block at `first` (8 rows, `stride` apart) `value`.
///
/// # Safety
/// As [`full`].
#[inline]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn fill(value: u8, first: *mut u8, stride: usize) {
    let row = u64::from_ne_bytes([value; 8]);
    for y in 0..8 {
        // SAFETY: row `y` of the block, 8 bytes, is writable (the caller).
        unsafe {
            first
                .wrapping_add(y * stride)
                .cast::<u64>()
                .write_unaligned(row)
        };
    }
}

/// Transforms `blocks` of 8 by 8 into `out`.
#[target_feature(enable = "avx2")]
pub(super) fn transform_8(blocks: &[Block], quant: &Block, out: &mut Out<'_>) {
    let steps = rows(quant);
    // all but the DC coefficient; columns 4 to 7
    let ac = _mm256_setr_epi16(
        0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    );
    let right = _mm256_setr_epi16(0, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, 0, -1, -1, -1, -1);
    // the blocks whose 8 rows are within the samples
    let room = (out.stride.checked_mul(7))
        .and_then(|it| out.samples.len().checked_sub(it))
        .map_or(0, |it| it / 8);
    let (stride, samples) = (out.stride, out.samples.as_mut_ptr());
    if room < blocks.len() {
        out.misfit = true;
    }
    for (nth, block) in blocks.iter().enumerate().take(room) {
        let first = samples.wrapping_add(nth * 8);
        let r = rows(block);
        let bottom = _mm256_or_si256(r[2], r[3]);
        let top = _mm256_or_si256(r[0], r[1]);
        let any = _mm256_or_si256(_mm256_or_si256(_mm256_and_si256(r[0], ac), r[1]), bottom);
        if _mm256_testz_si256(any, any) != 0 {
            // SAFETY: the 8 rows of block `nth` are within the samples (`room`).
            unsafe {
                fill(
                    super::idct_dispatch::flat_sample(block, quant),
                    first,
                    stride,
                )
            };
            continue;
        }
        let outside = _mm256_or_si256(bottom, _mm256_and_si256(top, right));
        if _mm256_testz_si256(outside, outside) != 0 {
            // SAFETY: as above.
            unsafe { quarter(r, &steps, first, stride) };
            continue;
        }
        // SAFETY: as above.
        unsafe { full(r, &steps, first, stride) };
    }
}
