//! The 8 by 8 inverse DCT of 12-bit images (`jpeg12_idct_islow()`) in 32-bit lanes: one block
//! per 128-bit part, each row as two vectors of 4 lanes (columns 0 to 3, then 4 to 7).
//!
//! libjpeg-turbo computes in 64 bits (`JLONG`). In 32-bit lanes, sums and products wrap, but a
//! sum wrapped modulo 2^32 has the same low 32 bits, and:
//! - the second pass keeps bits 17 to 30 of its sums (`RANGE_MASK`), so it is exact for any
//!   input;
//! - the first pass keeps bits 12 to 43 of its sums, which 32 bits hold only if the sum does. A
//!   sum is at most 61214 times the largest dequantized coefficient (the absolute weights of an
//!   output add up to 61214), so it fits if every coefficient fits in 16 bits. Blocks with a
//!   larger one, which no real 12-bit image has, go to the scalar code.
//!
//! So the samples are those of the scalar code, and of libjpeg-turbo, for every input.

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::dispatch::align_frame;
use super::idct::transpose;
use super::idct_dispatch::{Sparsity, sparsity};
use super::isa::Isa;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::vector::Avx2;
#[cfg(target_arch = "aarch64")]
use super::vector::Neon;
use super::vector::Simd;
#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature = "sse2"
))]
use super::vector::Sse2;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use super::vector::Wasm;
use crate::coefficients::block::Block;
use crate::idct::{flat_sample_12, transform_12};

const CONST_BITS: i32 = 13;
const FIX_0_298631336: i32 = 2446;
const FIX_0_390180644: i32 = 3196;
const FIX_0_541196100: i32 = 4433;
const FIX_0_765366865: i32 = 6270;
const FIX_0_899976223: i32 = 7373;
const FIX_1_175875602: i32 = 9633;
const FIX_1_501321110: i32 = 12299;
const FIX_1_847759065: i32 = 15137;
const FIX_1_961570560: i32 = 16069;
const FIX_2_053119869: i32 = 16819;
const FIX_2_562915447: i32 = 20995;
const FIX_3_072711026: i32 = 25172;

// No closures below: a closure is a function of its own, which does not get the instruction set
// of the `target_feature` function it is called from, so its intrinsics would stay calls.

#[inline(always)]
fn times<S: Simd<L>, const L: usize>(s: S, a: S::V, factor: i32) -> S::V {
    s.mul32(a, s.splat_i32(factor))
}

/// The one-dimensional inverse DCT of 8 inputs (by frequency) in 32-bit lanes, scaled by 2^13,
/// as `islow12::butterfly()`. With `QUARTER`, inputs 4 to 7 are zero.
#[inline(always)]
fn butterfly<S: Simd<L>, const L: usize, const QUARTER: bool>(s: S, x: [S::V; 8]) -> [S::V; 8] {
    let zero = s.zero();
    let [x0, x1, x2, x3] = [x[0], x[1], x[2], x[3]];
    let [x4, x5, x6, x7] = if QUARTER {
        [zero; 4]
    } else {
        [x[4], x[5], x[6], x[7]]
    };
    // Even part.
    let z1 = times(s, s.add32(x2, x6), FIX_0_541196100);
    let tmp2 = s.add32(z1, times(s, x6, -FIX_1_847759065));
    let tmp3 = s.add32(z1, times(s, x2, FIX_0_765366865));
    let tmp0 = s.shl32::<CONST_BITS>(s.add32(x0, x4));
    let tmp1 = s.shl32::<CONST_BITS>(s.sub32(x0, x4));
    let (tmp10, tmp13) = (s.add32(tmp0, tmp3), s.sub32(tmp0, tmp3));
    let (tmp11, tmp12) = (s.add32(tmp1, tmp2), s.sub32(tmp1, tmp2));

    // Odd part.
    let (tmp0, tmp1, tmp2, tmp3) = (x7, x5, x3, x1);
    let (z1, z2) = (s.add32(tmp0, tmp3), s.add32(tmp1, tmp2));
    let (z3, z4) = (s.add32(tmp0, tmp2), s.add32(tmp1, tmp3));
    let z5 = times(s, s.add32(z3, z4), FIX_1_175875602);
    let tmp0 = times(s, tmp0, FIX_0_298631336);
    let tmp1 = times(s, tmp1, FIX_2_053119869);
    let tmp2 = times(s, tmp2, FIX_3_072711026);
    let tmp3 = times(s, tmp3, FIX_1_501321110);
    let z1 = times(s, z1, -FIX_0_899976223);
    let z2 = times(s, z2, -FIX_2_562915447);
    let z3 = s.add32(times(s, z3, -FIX_1_961570560), z5);
    let z4 = s.add32(times(s, z4, -FIX_0_390180644), z5);
    let tmp0 = s.add32(tmp0, s.add32(z1, z3));
    let tmp1 = s.add32(tmp1, s.add32(z2, z4));
    let tmp2 = s.add32(tmp2, s.add32(z2, z3));
    let tmp3 = s.add32(tmp3, s.add32(z1, z4));

    [
        s.add32(tmp10, tmp3),
        s.add32(tmp11, tmp2),
        s.add32(tmp12, tmp1),
        s.add32(tmp13, tmp0),
        s.sub32(tmp13, tmp0),
        s.sub32(tmp12, tmp1),
        s.sub32(tmp11, tmp2),
        s.sub32(tmp10, tmp3),
    ]
}

/// Transposes 4 rows of 4 32-bit lanes.
#[inline(always)]
fn transpose4<S: Simd<L>, const L: usize>(s: S, [a, b, c, d]: [S::V; 4]) -> [S::V; 4] {
    let (ab_low, ab_high) = (s.zip_low32(a, b), s.zip_high32(a, b));
    let (cd_low, cd_high) = (s.zip_low32(c, d), s.zip_high32(c, d));
    [
        s.zip_low64(ab_low, cd_low),
        s.zip_high64(ab_low, cd_low),
        s.zip_low64(ab_high, cd_high),
        s.zip_high64(ab_high, cd_high),
    ]
}

/// The first pass's rounded shift: `DESCALE(x, CONST_BITS - PASS1_BITS)`.
#[inline(always)]
fn descale_pass1<S: Simd<L>, const L: usize>(s: S, x: S::V) -> S::V {
    s.shr32::<12>(s.add32(x, s.splat_i32(1 << 11)))
}

/// The second pass's rounded shift by 17, its low 14 bits as a signed number (`RANGE_MASK`),
/// centred: bits 17 to 30 of the rounded sum.
#[inline(always)]
fn descale_pass2<S: Simd<L>, const L: usize>(s: S, x: S::V) -> S::V {
    let rounded = s.add32(x, s.splat_i32(1 << 16));
    s.add32(s.shr32::<18>(s.shl32::<1>(rounded)), s.splat_i32(2048))
}

/// No coefficients.
const ZERO_ROW: [i16; 8] = [0; 8];

/// The samples of `L` blocks: row by row, then block by block. `None` if a dequantized
/// coefficient does not fit in 16 bits.
#[inline(always)]
pub(super) fn transform<S: Simd<L>, const L: usize, const QUARTER: bool>(
    s: S,
    blocks: [&Block; L],
    quant: &Block,
) -> Option<[[[u16; 8]; L]; 8]> {
    let coefficients = blocks.map(|it| it.0.as_chunks::<8>().0);
    let steps = quant.0.as_chunks::<8>().0;
    let zero = s.zero();
    // Rows of dequantized coefficients, columns 0 to 3 then 4 to 7.
    let (mut low, mut high, mut misfit) = ([zero; 8], [zero; 8], zero);
    let rows = if QUARTER { 4 } else { 8 };
    for (y, (low, high)) in low.iter_mut().zip(&mut high).enumerate().take(rows) {
        let row = coefficients.map(|rows| rows.get(y).unwrap_or(&ZERO_ROW));
        let step = steps.get(y).unwrap_or(&ZERO_ROW);
        let [l, h, m] = s.mul_wide16(s.load16(row), s.load16([step; L]));
        (*low, *high, misfit) = (l, h, s.or(misfit, m));
    }
    if s.any(misfit) {
        return None;
    }

    // Pass 1: the columns, 4 at a time. With `QUARTER`, columns 4 to 7 are zero.
    let mut low = butterfly::<S, L, QUARTER>(s, low);
    for it in &mut low {
        *it = descale_pass1(s, *it);
    }
    if !QUARTER {
        high = butterfly::<S, L, false>(s, high);
        for it in &mut high {
            *it = descale_pass1(s, *it);
        }
    }
    // The work rows by column: rows 0 to 3, then 4 to 7.
    let [c0, c1, c2, c3] = transpose4(s, [low[0], low[1], low[2], low[3]]);
    let [d0, d1, d2, d3] = transpose4(s, [low[4], low[5], low[6], low[7]]);
    let [c4, c5, c6, c7] = transpose4(s, [high[0], high[1], high[2], high[3]]);
    let [d4, d5, d6, d7] = transpose4(s, [high[4], high[5], high[6], high[7]]);

    // Pass 2: the rows, 4 at a time; then each output column as 8 16-bit lanes, transposed.
    let top = butterfly::<S, L, QUARTER>(s, [c0, c1, c2, c3, c4, c5, c6, c7]);
    let bottom = butterfly::<S, L, QUARTER>(s, [d0, d1, d2, d3, d4, d5, d6, d7]);
    let (most, least) = (s.splat_i16(4095), s.zero());
    let mut columns = [zero; 8];
    for ((column, top), bottom) in columns.iter_mut().zip(top).zip(bottom) {
        let packed = s.pack32(descale_pass2(s, top), descale_pass2(s, bottom));
        *column = s.min16(s.max16(packed, least), most);
    }
    let mut samples = [[[0u16; 8]; L]; 8];
    for (row, out) in transpose(s, columns).into_iter().zip(&mut samples) {
        s.store16(row, out.each_mut());
    }
    Some(samples)
}

/// Writes the 8 rows of block `nth`. False if they do not fit in `out`.
#[inline(always)]
fn put(out: &mut [u16], stride: usize, nth: usize, rows: impl Iterator<Item = [u16; 8]>) -> bool {
    for (y, row) in rows.enumerate() {
        let start = y * stride + nth * 8;
        let Some(to) = out.get_mut(start..start + 8) else {
            return false;
        };
        to.copy_from_slice(&row);
    }
    true
}

/// Blocks waiting to be transformed `L` at a time.
struct Pending<const L: usize> {
    blocks: [usize; L],
    count: usize,
}

impl<const L: usize> Pending<L> {
    const EMPTY: Self = Self {
        blocks: [0; L],
        count: 0,
    };

    /// Adds block `nth`. True when full.
    #[inline(always)]
    fn push(&mut self, nth: usize) -> bool {
        if let Some(slot) = self.blocks.get_mut(self.count) {
            *slot = nth;
            self.count += 1;
        }
        self.count == L
    }

    /// Transforms the pending blocks (the last one repeated in the free parts). False if a block
    /// does not fit in `out`.
    #[inline(always)]
    fn flush<S: Simd<L>, const QUARTER: bool>(
        &mut self,
        s: S,
        blocks: &[Block],
        quant: &Block,
        out: &mut [u16],
        stride: usize,
    ) -> bool {
        let count = core::mem::replace(&mut self.count, 0);
        let pending = self.blocks.get(..count).unwrap_or_default();
        let Some(last_block) = pending.last().and_then(|&nth| blocks.get(nth)) else {
            return count == 0;
        };
        let refs = core::array::from_fn(|i| {
            let nth = pending.get(i).copied();
            nth.and_then(|nth| blocks.get(nth)).unwrap_or(last_block)
        });
        if let Some(samples) = transform::<S, L, QUARTER>(s, refs, quant) {
            for (part, &nth) in pending.iter().enumerate() {
                let rows = samples
                    .iter()
                    .map(|row| row.get(part).copied().unwrap_or_default());
                if !put(out, stride, nth, rows) {
                    return false;
                }
            }
        } else {
            for &nth in pending {
                let Some(block) = blocks.get(nth) else {
                    return false;
                };
                if !put(out, stride, nth, transform_12(block, quant).into_iter()) {
                    return false;
                }
            }
        }
        true
    }
}

#[inline(always)]
fn transform_all<S: Simd<L>, const L: usize>(
    s: S,
    blocks: &[Block],
    quant: &Block,
    out: &mut [u16],
    stride: usize,
) -> bool {
    let (mut quarter, mut full) = (Pending::<L>::EMPTY, Pending::<L>::EMPTY);
    for (nth, block) in blocks.iter().enumerate() {
        let done = match sparsity(block) {
            Sparsity::Flat => put(
                out,
                stride,
                nth,
                [[flat_sample_12(block, quant); 8]; 8].into_iter(),
            ),
            Sparsity::Quarter => {
                !quarter.push(nth) || quarter.flush::<S, true>(s, blocks, quant, out, stride)
            }
            Sparsity::Full => {
                !full.push(nth) || full.flush::<S, false>(s, blocks, quant, out, stride)
            }
        };
        if !done {
            return false;
        }
    }
    quarter.flush::<S, true>(s, blocks, quant, out, stride)
        && full.flush::<S, false>(s, blocks, quant, out, stride)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
fn avx2(s: Avx2, blocks: &[Block], quant: &Block, out: &mut [u16], stride: usize) -> bool {
    align_frame();
    transform_all(s, blocks, quant, out, stride)
}

/// Writes the 8 by 8 samples of each of `blocks`, side by side, rows `stride` apart, with the
/// instruction set at hand. False if there is no vector kernel, or a block does not fit in
/// `out` (which the caller rules out): then the scalar code writes them all.
pub(crate) fn inverse_transform_12(
    blocks: &[Block],
    quant: &Block,
    out: &mut [u16],
    stride: usize,
) -> bool {
    match Isa::current() {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        isa if isa >= Isa::Avx2 => match Avx2::detect() {
            // SAFETY: the processor has AVX2 (`Avx2::detect`).
            Some(s) => unsafe { avx2(s, blocks, quant, out, stride) },
            None => false,
        },
        #[cfg(all(
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "sse2"
        ))]
        Isa::Sse2 => transform_all(Sse2, blocks, quant, out, stride),
        #[cfg(target_arch = "aarch64")]
        Isa::Neon => transform_all(Neon, blocks, quant, out, stride),
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Isa::Simd128 => transform_all(Wasm, blocks, quant, out, stride),
        _ => false,
    }
}
