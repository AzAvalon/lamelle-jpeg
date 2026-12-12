//! The 8 by 8 inverse DCT on NEON, one block at a time, a row of 8 per vector.
//!
//! The same sums as [`super::idct`] (wrapping 32-bit sums of 16-bit products, 16-bit saturation
//! after pass 1), so the same bytes, without transposes: pass 1 multiplies whole coefficient rows
//! by a weight and accumulates them (`smlal`), pass 2 multiplies the weights of 4 samples by one
//! coefficient of a row (`smlal` by lane), as in Bun's NEON code.

use super::idct::{CENTER_AND_ROUND, HALVES_8};
use super::idct_dispatch::{Out, flat_sample};
use crate::coefficients::block::Block;
use core::arch::aarch64::*;

const SHIFT1: i32 = 11;

/// Row `y` of 8 is `[`HALVES_8`][y]`, the odd ones negated for `7 - y`.
const W: [[i16; 8]; 4] = HALVES_8;

/// For each coefficient `k`, its weights for samples 0 to 3, by pairs: coefficients (0, 1),
/// (2, 3), (4, 5), (6, 7).
#[expect(clippy::indexing_slicing, reason = "evaluated by the compiler")]
static BY_COEFFICIENT: [[i16; 8]; 4] = {
    let mut by = [[0; 8]; 4];
    let mut k = 0;
    while k < 8 {
        let mut sample = 0;
        while sample < 4 {
            by[k / 2][k % 2 * 4 + sample] = W[sample][k];
            sample += 1;
        }
        k += 1;
    }
    by
};

/// Loads the 8 rows of `block`.
#[inline]
#[target_feature(enable = "neon")]
fn rows(block: &Block) -> [int16x8_t; 8] {
    let (chunks, _) = block.0.as_chunks::<32>();
    let mut out = [vdupq_n_s16(0); 8];
    for (to, from) in out.as_chunks_mut::<4>().0.iter_mut().zip(chunks) {
        // SAFETY: 32 `i16` are readable.
        let four = unsafe { vld1q_s16_x4(from.as_ptr()) };
        *to = [four.0, four.1, four.2, four.3];
    }
    out
}

/// The coefficients of `block` but the DC one ORed together, and those outside its top-left 4 by
/// 4: zero for blocks that need no transform, or only its shorter form.
#[inline]
fn words(block: &Block) -> (u64, u64) {
    let (groups, _) = block.0.as_chunks::<4>();
    let mut words = [0; 16];
    for (word, &[a, b, c, d]) in words.iter_mut().zip(groups) {
        let [a, b, c, d] = [a, b, c, d].map(|it| u64::from(it.cast_unsigned()));
        *word = a | b << 16 | c << 32 | d << 48;
    }
    let [w0, w1, w2, w3, w4, w5, w6, w7, rest @ ..] = words;
    // rows 4 to 7, and columns 4 to 7 (odd words) of rows 0 to 3
    let outside = rest.iter().fold(w1 | w3 | w5 | w7, |all, it| all | it);
    (outside | w0 >> 16 | w2 | w4 | w6, outside)
}

/// Pass 1 of a block: rows `y` and `7 - y` from the even part `even` and the odd part `odd`
/// (columns 0 to 3, then 4 to 7), shifted and saturated to 16 bits.
#[inline]
#[target_feature(enable = "neon")]
fn butterfly(even: [int32x4_t; 2], odd: [int32x4_t; 2]) -> [int16x8_t; 2] {
    let [el, eh] = even;
    let [ol, oh] = odd;
    [
        vqshrn_high_n_s32::<SHIFT1>(vqshrn_n_s32::<SHIFT1>(vaddq_s32(el, ol)), vaddq_s32(eh, oh)),
        vqshrn_high_n_s32::<SHIFT1>(vqshrn_n_s32::<SHIFT1>(vsubq_s32(el, ol)), vsubq_s32(eh, oh)),
    ]
}

/// The odd part of pass 1 for sample `y`: rows 1, 3, 5 and 7, weighed.
#[inline]
#[target_feature(enable = "neon")]
fn odd(r: &[int16x8_t; 8], w: &[i16; 8]) -> [int32x4_t; 2] {
    let low = vmull_n_s16(vget_low_s16(r[1]), w[1]);
    let low = vmlal_n_s16(low, vget_low_s16(r[3]), w[3]);
    let low = vmlal_n_s16(low, vget_low_s16(r[5]), w[5]);
    let low = vmlal_n_s16(low, vget_low_s16(r[7]), w[7]);
    let high = vmull_high_n_s16(r[1], w[1]);
    let high = vmlal_high_n_s16(high, r[3], w[3]);
    let high = vmlal_high_n_s16(high, r[5], w[5]);
    let high = vmlal_high_n_s16(high, r[7], w[7]);
    [low, high]
}

/// `a` plus or minus `b`, half by half.
#[inline]
#[target_feature(enable = "neon")]
fn plus_minus(a: [int32x4_t; 2], b: [int32x4_t; 2]) -> [[int32x4_t; 2]; 2] {
    [
        [vaddq_s32(a[0], b[0]), vaddq_s32(a[1], b[1])],
        [vsubq_s32(a[0], b[0]), vsubq_s32(a[1], b[1])],
    ]
}

/// Pass 1 of a dequantized block: rows 0 to 7, 8 columns each.
#[inline]
#[target_feature(enable = "neon")]
fn vertical(r: &[int16x8_t; 8], bias: [int32x4_t; 2]) -> [int16x8_t; 8] {
    // Rows 0 and 4 weigh 8192 and ±8192 for every sample; rows 2 and 6 the opposite for samples
    // 3 and 2 of what they weigh for 0 and 1.
    let sum = [
        vaddl_s16(vget_low_s16(r[0]), vget_low_s16(r[4])),
        vaddl_high_s16(r[0], r[4]),
    ];
    let difference = [
        vsubl_s16(vget_low_s16(r[0]), vget_low_s16(r[4])),
        vsubl_high_s16(r[0], r[4]),
    ];
    let outer = [
        vaddq_s32(vshlq_n_s32::<13>(sum[0]), bias[0]),
        vaddq_s32(vshlq_n_s32::<13>(sum[1]), bias[1]),
    ];
    let inner = [
        vaddq_s32(vshlq_n_s32::<13>(difference[0]), bias[0]),
        vaddq_s32(vshlq_n_s32::<13>(difference[1]), bias[1]),
    ];
    let [w0, w1, w2, w3] = &W;
    let low = vmlal_n_s16(
        vmull_n_s16(vget_low_s16(r[2]), w0[2]),
        vget_low_s16(r[6]),
        w0[6],
    );
    let high = vmlal_high_n_s16(vmull_high_n_s16(r[2], w0[2]), r[6], w0[6]);
    let [e0, e3] = plus_minus(outer, [low, high]);
    let low = vmlal_n_s16(
        vmull_n_s16(vget_low_s16(r[2]), w1[2]),
        vget_low_s16(r[6]),
        w1[6],
    );
    let high = vmlal_high_n_s16(vmull_high_n_s16(r[2], w1[2]), r[6], w1[6]);
    let [e1, e2] = plus_minus(inner, [low, high]);
    let [y0, y7] = butterfly(e0, odd(r, w0));
    let [y1, y6] = butterfly(e1, odd(r, w1));
    let [y2, y5] = butterfly(e2, odd(r, w2));
    let [y3, y4] = butterfly(e3, odd(r, w3));
    [y0, y1, y2, y3, y4, y5, y6, y7]
}

/// Pass 2 of a row: samples 0 to 3, then 7 to 4, shifted right by 16 (2 more to go).
#[inline]
#[target_feature(enable = "neon")]
fn horizontal(row: int16x8_t, by: &[int16x8_t; 4]) -> int16x8_t {
    let [w01, w23, w45, w67] = *by;
    let even = vmull_laneq_s16::<0>(vget_low_s16(w01), row);
    let even = vmlal_laneq_s16::<2>(even, vget_low_s16(w23), row);
    let even = vmlal_laneq_s16::<4>(even, vget_low_s16(w45), row);
    let even = vmlal_laneq_s16::<6>(even, vget_low_s16(w67), row);
    let odd = vmull_laneq_s16::<1>(vget_high_s16(w01), row);
    let odd = vmlal_laneq_s16::<3>(odd, vget_high_s16(w23), row);
    let odd = vmlal_laneq_s16::<5>(odd, vget_high_s16(w45), row);
    let odd = vmlal_laneq_s16::<7>(odd, vget_high_s16(w67), row);
    vshrn_high_n_s32::<16>(
        vshrn_n_s32::<16>(vaddq_s32(even, odd)),
        vsubq_s32(even, odd),
    )
}

/// [`horizontal`] of a row of 4 (columns 4 to 7 zero).
#[inline]
#[target_feature(enable = "neon")]
fn quarter_horizontal(row: int16x4_t, by: &[int16x8_t; 4]) -> int16x8_t {
    let [w01, w23, _, _] = *by;
    let even = vmull_lane_s16::<0>(vget_low_s16(w01), row);
    let even = vmlal_lane_s16::<2>(even, vget_low_s16(w23), row);
    let odd = vmull_lane_s16::<1>(vget_high_s16(w01), row);
    let odd = vmlal_lane_s16::<3>(odd, vget_high_s16(w23), row);
    vshrn_high_n_s32::<16>(
        vshrn_n_s32::<16>(vaddq_s32(even, odd)),
        vsubq_s32(even, odd),
    )
}

/// Stores two results of [`horizontal`] as bytes, at `a` and `b`.
///
/// # Safety
/// `a` and `b` are writable for 8 bytes.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn store_two(first: int16x8_t, second: int16x8_t, a: *mut u8, b: *mut u8) {
    const ORDER: [u8; 16] = [0, 1, 2, 3, 7, 6, 5, 4, 8, 9, 10, 11, 15, 14, 13, 12];
    let bytes = vqshrun_high_n_s16::<2>(vqshrun_n_s16::<2>(first), second);
    // SAFETY: 16 bytes are readable.
    let order = unsafe { vld1q_u8(ORDER.as_ptr()) };
    let bytes = vqtbl1q_u8(bytes, order);
    let (low, high) = (vget_low_u8(bytes), vget_high_u8(bytes));
    // SAFETY: `a` is writable for 8 bytes (the caller).
    unsafe { vst1_u8(a, low) };
    // SAFETY: `b` is writable for 8 bytes (the caller).
    unsafe { vst1_u8(b, high) };
}

/// The rows of the block at `first`, `stride` apart.
#[inline]
fn row_starts(first: *mut u8, stride: usize) -> [*mut u8; 8] {
    let mut row = [first; 8];
    for (y, at) in row.iter_mut().enumerate() {
        *at = first.wrapping_add(y * stride);
    }
    row
}

/// Transforms 8 dequantized rows to samples at `first`, rows `stride` apart.
///
/// # Safety
/// The 8 bytes from `first + y * stride` are writable, for `y` 0 to 7.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn full(
    r: &[int16x8_t; 8],
    bias: [int32x4_t; 2],
    by: &[int16x8_t; 4],
    first: *mut u8,
    stride: usize,
) {
    let v = vertical(r, bias);
    let p = row_starts(first, stride);
    for (&[a, b], &[to_a, to_b]) in v.as_chunks::<2>().0.iter().zip(p.as_chunks::<2>().0) {
        let (a, b) = (horizontal(a, by), horizontal(b, by));
        // SAFETY: the rows are writable (the caller).
        unsafe { store_two(a, b, to_a, to_b) };
    }
}

/// [`full`] for a block zero outside its top-left 4 by 4.
///
/// # Safety
/// As [`full`].
#[inline]
#[target_feature(enable = "neon")]
unsafe fn quarter(
    r: &[int16x8_t; 8],
    bias: int32x4_t,
    by: &[int16x8_t; 4],
    first: *mut u8,
    stride: usize,
) {
    let (r0, r1) = (vget_low_s16(r[0]), vget_low_s16(r[1]));
    let (r2, r3) = (vget_low_s16(r[2]), vget_low_s16(r[3]));
    let outer = vaddq_s32(vshll_n_s16::<13>(r0), bias);
    let [w0, w1, w2, w3] = &W;
    let [e0, e3] = [vmlal_n_s16(outer, r2, w0[2]), vmlsl_n_s16(outer, r2, w0[2])];
    let [e1, e2] = [vmlal_n_s16(outer, r2, w1[2]), vmlsl_n_s16(outer, r2, w1[2])];
    let o0 = vmlal_n_s16(vmull_n_s16(r1, w0[1]), r3, w0[3]);
    let o1 = vmlal_n_s16(vmull_n_s16(r1, w1[1]), r3, w1[3]);
    let o2 = vmlal_n_s16(vmull_n_s16(r1, w2[1]), r3, w2[3]);
    let o3 = vmlal_n_s16(vmull_n_s16(r1, w3[1]), r3, w3[3]);
    let v = [
        vqshrn_n_s32::<SHIFT1>(vaddq_s32(e0, o0)),
        vqshrn_n_s32::<SHIFT1>(vaddq_s32(e1, o1)),
        vqshrn_n_s32::<SHIFT1>(vaddq_s32(e2, o2)),
        vqshrn_n_s32::<SHIFT1>(vaddq_s32(e3, o3)),
        vqshrn_n_s32::<SHIFT1>(vsubq_s32(e3, o3)),
        vqshrn_n_s32::<SHIFT1>(vsubq_s32(e2, o2)),
        vqshrn_n_s32::<SHIFT1>(vsubq_s32(e1, o1)),
        vqshrn_n_s32::<SHIFT1>(vsubq_s32(e0, o0)),
    ];
    let p = row_starts(first, stride);
    for (&[a, b], &[to_a, to_b]) in v.as_chunks::<2>().0.iter().zip(p.as_chunks::<2>().0) {
        let (a, b) = (quarter_horizontal(a, by), quarter_horizontal(b, by));
        // SAFETY: the rows are writable (the caller).
        unsafe { store_two(a, b, to_a, to_b) };
    }
}

/// Transforms `blocks` of 8 by 8 into `out`.
#[target_feature(enable = "neon")]
pub(super) fn transform_8(blocks: &[Block], quant: &Block, out: &mut Out<'_>) {
    let steps = rows(quant);
    let mut by = [vdupq_n_s16(0); 4];
    for (to, from) in by.iter_mut().zip(&BY_COEFFICIENT) {
        // SAFETY: 8 `i16` are readable.
        *to = unsafe { vld1q_s16(from.as_ptr()) };
    }
    let round = 1 << (SHIFT1 - 1);
    let center = (CENTER_AND_ROUND << SHIFT1) + round;
    let bias_low = vsetq_lane_s32::<0>(center, vdupq_n_s32(round));
    let bias = [bias_low, vdupq_n_s32(round)];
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
        // The checks in scalar code, as Bun's: the vector units are the bottleneck.
        let (words, outside) = words(block);
        if words == 0 {
            let value = u64::from_ne_bytes([flat_sample(block, quant); 8]);
            for at in row_starts(first, stride) {
                // SAFETY: the 8 rows of block `nth` are within the samples (`room`).
                unsafe { at.cast::<u64>().write_unaligned(value) };
            }
            continue;
        }
        let r = rows(block);
        let mut d = [vdupq_n_s16(0); 8];
        for ((to, &from), &step) in d.iter_mut().zip(&r).zip(&steps) {
            *to = vmulq_s16(from, step);
        }
        if outside == 0 {
            // SAFETY: as above.
            unsafe { quarter(&d, bias_low, &by, first, stride) };
            continue;
        }
        // SAFETY: as above.
        unsafe { full(&d, bias, &by, first, stride) };
    }
}
