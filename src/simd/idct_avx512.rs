//! The 8 by 8 inverse DCT on AVX-512, two blocks per pass, one per 256-bit half.
//!
//! The sums of [`super::idct_avx2`], step for step (with `vpdpwssd`, which wraps as `vpmaddwd`
//! then `vpaddd` do, for the pairs of them), so the same bytes. Blocks of a kind (zero outside
//! the top-left 4 by 4, or not) wait for one another; a block left over takes the AVX2 kernel.

use super::idct::CENTER_AND_ROUND;
use super::idct_avx2 as avx2;
use super::idct_dispatch::Out;
use crate::coefficients::block::Block;
#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

const SHIFT1: i32 = 11;
const SHIFT2: i32 = 18;

/// 16 weights, in both halves.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
fn weights(p: &[i16; 16]) -> __m512i {
    _mm512_broadcast_i64x4(avx2::weights(p))
}

/// Bytes that put 16-bit lanes `a` and `b` of each 128 bits in all four of its 32 bits.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
fn broadcast(a: u8, b: u8) -> __m512i {
    _mm512_set1_epi32(i32::from_le_bytes([2 * a, 2 * a + 1, 2 * b, 2 * b + 1]))
}

/// Rows 0 to 3, then 4 to 7, of `block`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
fn halves(block: &Block) -> [__m512i; 2] {
    let (chunks, _) = block.0.as_chunks::<32>();
    let mut out = [_mm512_setzero_si512(); 2];
    for (to, from) in out.iter_mut().zip(chunks) {
        // SAFETY: 32 `i16` are 64 bytes, readable; no alignment needed.
        *to = unsafe { _mm512_loadu_si512(from.as_ptr().cast()) };
    }
    out
}

/// The dequantized rows `2 * i` and `2 * i + 1` of blocks `a` (first half) and `b`, `i` the
/// `ROWS` (0x44: 0 and 1 of 4 rows, 0xEE: 2 and 3).
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
fn dequantize<const ROWS: i32>(a: __m512i, b: __m512i, quant: __m256i) -> __m512i {
    _mm512_mullo_epi16(
        _mm512_shuffle_i64x2::<ROWS>(a, b),
        _mm512_broadcast_i64x4(quant),
    )
}

/// The 128-bit parts of `v`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
fn parts(v: __m512i) -> [__m128i; 4] {
    [
        _mm512_castsi512_si128(v),
        _mm512_extracti32x4_epi32::<1>(v),
        _mm512_extracti32x4_epi32::<2>(v),
        _mm512_extracti32x4_epi32::<3>(v),
    ]
}

/// As the AVX2 `horizontal`, two blocks.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
fn horizontal(rows: __m512i) -> __m512i {
    let [w02, w46, w13, w57] = &avx2::SPREAD;
    let even = _mm512_dpwssd_epi32(
        _mm512_madd_epi16(_mm512_shuffle_epi8(rows, broadcast(0, 2)), weights(w02)),
        _mm512_shuffle_epi8(rows, broadcast(4, 6)),
        weights(w46),
    );
    let odd = _mm512_dpwssd_epi32(
        _mm512_madd_epi16(_mm512_shuffle_epi8(rows, broadcast(1, 3)), weights(w13)),
        _mm512_shuffle_epi8(rows, broadcast(5, 7)),
        weights(w57),
    );
    _mm512_packs_epi32(
        _mm512_srai_epi32::<18>(_mm512_add_epi32(even, odd)),
        _mm512_srai_epi32::<18>(_mm512_sub_epi32(even, odd)),
    )
}

/// As the AVX2 `to_bytes`, two blocks.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
fn to_bytes(first: __m512i, second: __m512i) -> __m512i {
    // bytes 0 to 3 and 7 to 4, then 8 to 11 and 15 to 12, of each 128 bits
    let order = _mm512_broadcast_i32x4(_mm_setr_epi8(
        0, 1, 2, 3, 7, 6, 5, 4, 8, 9, 10, 11, 15, 14, 13, 12,
    ));
    _mm512_shuffle_epi8(_mm512_packus_epi16(first, second), order)
}

/// As the AVX2 `vertical`, two blocks.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
fn vertical(inputs: &[__m512i; 4], pairs: &[[i16; 16]; 4], bias: __m512i) -> __m512i {
    let [p04, p26, p15, p37] = *inputs;
    let [w04, w26, w15, w37] = pairs;
    let even = _mm512_dpwssd_epi32(
        _mm512_dpwssd_epi32(bias, p04, weights(w04)),
        p26,
        weights(w26),
    );
    let odd = _mm512_dpwssd_epi32(_mm512_madd_epi16(p15, weights(w15)), p37, weights(w37));
    let packed = _mm512_packs_epi32(
        _mm512_srai_epi32::<11>(_mm512_add_epi32(even, odd)),
        _mm512_srai_epi32::<11>(_mm512_sub_epi32(even, odd)),
    );
    _mm512_permutex_epi64::<0xD8>(packed)
}

/// The rounding of pass 1 in every sum, and the level shift in that of the DC coefficient (lane 0
/// of each `LANES`).
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
fn bias<const DC: u16>() -> __m512i {
    let round = 1 << (SHIFT1 - 1);
    _mm512_mask_set1_epi32(
        _mm512_set1_epi32(round),
        DC,
        (CENTER_AND_ROUND << SHIFT1) + round,
    )
}

/// Stores the four 128-bit parts of `v`, two rows of 8 samples each, at `rows` of `first`, then
/// those of `second`.
///
/// # Safety
/// The 8 bytes from `first + y * stride` and from `second + y * stride` are writable, for `y`
/// in `rows`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn store(v: __m512i, rows: [[usize; 2]; 2], [first, second]: [*mut u8; 2], stride: usize) {
    let [a0, a1, b0, b1] = parts(v);
    let [[y0, y1], [y2, y3]] = rows;
    for (half, to, low, high) in [
        (a0, first, y0, y1),
        (a1, first, y2, y3),
        (b0, second, y0, y1),
        (b1, second, y2, y3),
    ] {
        let low = to.wrapping_add(low * stride);
        let high = to.wrapping_add(high * stride);
        // SAFETY: both rows are writable (the caller).
        unsafe { avx2::store_halves(half, low, high) };
    }
}

/// Transforms blocks `a` and `b`, given as [`halves`], to 8 rows of 8 samples each.
///
/// # Safety
/// The 8 bytes from `at[i] + y * stride` are writable, for both `i` and `y` 0 to 7.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn full([a, b]: [[__m512i; 2]; 2], quant: &[__m256i; 4], at: [*mut u8; 2], stride: usize) {
    let r01 = dequantize::<0x44>(a[0], b[0], quant[0]);
    let r23 = dequantize::<0xEE>(a[0], b[0], quant[1]);
    let r45 = dequantize::<0x44>(a[1], b[1], quant[2]);
    let r67 = dequantize::<0xEE>(a[1], b[1], quant[3]);
    // of each block: its columns 0 to 3, then 4 to 7, as `permute2x128` puts them together
    let first = _mm512_setr_epi64(0, 1, 8, 9, 4, 5, 12, 13);
    let second = _mm512_setr_epi64(2, 3, 10, 11, 6, 7, 14, 15);
    let (low, high) = (
        _mm512_unpacklo_epi16(r01, r45),
        _mm512_unpackhi_epi16(r01, r45),
    );
    let (p04, p15) = (
        _mm512_permutex2var_epi64(low, first, high),
        _mm512_permutex2var_epi64(low, second, high),
    );
    let (low, high) = (
        _mm512_unpacklo_epi16(r23, r67),
        _mm512_unpackhi_epi16(r23, r67),
    );
    let (p26, p37) = (
        _mm512_permutex2var_epi64(low, first, high),
        _mm512_permutex2var_epi64(low, second, high),
    );

    let bias = bias::<0x0101>();
    let inputs = [p04, p26, p15, p37];
    let [w0, w1, w2, w3] = &avx2::PAIRS;
    let v0 = vertical(&inputs, w0, bias);
    let v1 = vertical(&inputs, w1, bias);
    let v2 = vertical(&inputs, w2, bias);
    let v3 = vertical(&inputs, w3, bias);

    let outer = to_bytes(horizontal(v0), horizontal(v1));
    let inner = to_bytes(horizontal(v2), horizontal(v3));
    // SAFETY: the rows are writable (the caller).
    unsafe { store(outer, [[0, 1], [7, 6]], at, stride) };
    // SAFETY: as above.
    unsafe { store(inner, [[2, 3], [5, 4]], at, stride) };
}

/// As the AVX2 `quarter_horizontal`, two blocks.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
fn quarter_horizontal(rows: __m512i) -> __m512i {
    let [w02, _, w13, _] = &avx2::SPREAD;
    let (w02, w13) = (weights(w02), weights(w13));
    let even = _mm512_madd_epi16(_mm512_shuffle_epi8(rows, broadcast(0, 2)), w02);
    let odd = _mm512_madd_epi16(_mm512_shuffle_epi8(rows, broadcast(1, 3)), w13);
    let first = _mm512_packs_epi32(
        _mm512_srai_epi32::<18>(_mm512_add_epi32(even, odd)),
        _mm512_srai_epi32::<18>(_mm512_sub_epi32(even, odd)),
    );
    let even = _mm512_madd_epi16(_mm512_shuffle_epi8(rows, broadcast(4, 6)), w02);
    let odd = _mm512_madd_epi16(_mm512_shuffle_epi8(rows, broadcast(5, 7)), w13);
    let second = _mm512_packs_epi32(
        _mm512_srai_epi32::<18>(_mm512_add_epi32(even, odd)),
        _mm512_srai_epi32::<18>(_mm512_sub_epi32(even, odd)),
    );
    to_bytes(first, second)
}

/// [`full`] for blocks zero outside their top-left 4 by 4.
///
/// # Safety
/// As [`full`].
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn quarter(
    [a, b]: [[__m512i; 2]; 2],
    quant: &[__m256i; 4],
    at: [*mut u8; 2],
    stride: usize,
) {
    let r01 = dequantize::<0x44>(a[0], b[0], quant[0]);
    let r23 = dequantize::<0xEE>(a[0], b[0], quant[1]);
    let pairs = _mm512_unpacklo_epi16(r01, r23);
    let (p02, p13) = (
        _mm512_permutex_epi64::<0x44>(pairs),
        _mm512_permutex_epi64::<0xEE>(pairs),
    );
    let bias = bias::<0x1111>();
    let [w01, w23] = &avx2::QUARTER_PAIRS;
    let [e01, o01] = w01;
    let [e23, o23] = w23;
    let even = _mm512_dpwssd_epi32(bias, p02, weights(e01));
    let odd = _mm512_madd_epi16(p13, weights(o01));
    let (y01, y76) = (
        _mm512_srai_epi32::<11>(_mm512_add_epi32(even, odd)),
        _mm512_srai_epi32::<11>(_mm512_sub_epi32(even, odd)),
    );
    let even = _mm512_dpwssd_epi32(bias, p02, weights(e23));
    let odd = _mm512_madd_epi16(p13, weights(o23));
    let (y23, y54) = (
        _mm512_srai_epi32::<11>(_mm512_add_epi32(even, odd)),
        _mm512_srai_epi32::<11>(_mm512_sub_epi32(even, odd)),
    );
    let outer = quarter_horizontal(_mm512_packs_epi32(y01, y23));
    let inner = quarter_horizontal(_mm512_packs_epi32(y76, y54));
    // SAFETY: the rows are writable (the caller).
    unsafe { store(outer, [[0, 2], [1, 3]], at, stride) };
    // SAFETY: as above.
    unsafe { store(inner, [[7, 5], [6, 4]], at, stride) };
}

/// A block that waits for a second of its kind: its place, and its [`halves`].
type Waiting = Option<(usize, [__m512i; 2])>;

/// Transforms `blocks` of 8 by 8 into `out`.
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
pub(super) fn transform_8(blocks: &[Block], quant: &Block, out: &mut Out<'_>) {
    const { assert!(SHIFT1 == 11 && SHIFT2 == 18) };
    let steps = avx2::rows(quant);
    // the blocks whose 8 rows are within the samples
    let room = (out.stride.checked_mul(7))
        .and_then(|it| out.samples.len().checked_sub(it))
        .map_or(0, |it| it / 8);
    let (stride, samples) = (out.stride, out.samples.as_mut_ptr());
    if room < blocks.len() {
        out.misfit = true;
    }
    let place = |nth: usize| samples.wrapping_add(nth * 8);
    let (mut waiting_quarter, mut waiting_full): (Waiting, Waiting) = (None, None);
    for (nth, block) in blocks.iter().enumerate().take(room) {
        let rows = halves(block);
        // a bit per nonzero coefficient, of rows 0 to 3, then 4 to 7
        let top = _mm512_test_epi16_mask(rows[0], rows[0]);
        let bottom = _mm512_test_epi16_mask(rows[1], rows[1]);
        if (top & !1) | bottom == 0 {
            // SAFETY: the 8 rows of block `nth` are within the samples (`room`).
            unsafe {
                avx2::fill(
                    super::idct_dispatch::flat_sample(block, quant),
                    place(nth),
                    stride,
                )
            };
        } else if bottom | (top & 0xF0F0_F0F0) == 0 {
            match waiting_quarter.take() {
                Some((first, first_rows)) => {
                    let at = [place(first), place(nth)];
                    // SAFETY: the rows of both blocks are within the samples (`room`).
                    unsafe { quarter([first_rows, rows], &steps, at, stride) };
                }
                None => waiting_quarter = Some((nth, rows)),
            }
        } else {
            match waiting_full.take() {
                Some((first, first_rows)) => {
                    let at = [place(first), place(nth)];
                    // SAFETY: as above.
                    unsafe { full([first_rows, rows], &steps, at, stride) };
                }
                None => waiting_full = Some((nth, rows)),
            }
        }
    }
    if let Some((nth, _)) = waiting_quarter
        && let Some(block) = blocks.get(nth)
    {
        let rows = avx2::rows(block);
        // SAFETY: the 8 rows of block `nth` are within the samples (`room`).
        unsafe { avx2::quarter(rows, &steps, place(nth), stride) };
    }
    if let Some((nth, _)) = waiting_full
        && let Some(block) = blocks.get(nth)
    {
        let rows = avx2::rows(block);
        // SAFETY: as above.
        unsafe { avx2::full(rows, &steps, place(nth), stride) };
    }
}
