//! The 8 by 8 inverse DCT of `jpeg_idct_islow()` (jidctint.c): a butterfly in 32-bit integers.
//! Pass 1 transforms the columns, all 8 at once (one lane each), pass 2 the rows.
//!
//! Its sums are those of [`super::weights`] multiplied out, so it gives the bytes of
//! libjpeg-turbo's vector code: the coefficients are dequantized in 16 bits, the products and sums
//! wrap in 32 bits, and pass 1 saturates to 16 bits.

use super::lanes::{Lanes, add, mul, shl, sub};
use crate::coefficients::block::Block;

const CONST_BITS: u32 = 13;
const PASS1_BITS: u32 = 2;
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

/// Pass 1 rounds, and adds what makes pass 2 round and add 128: `(128 << 5) + 16` in column 0.
pub(super) const PASS1_SHIFT: u32 = CONST_BITS - PASS1_BITS;
pub(super) const PASS2_SHIFT: u32 = CONST_BITS + PASS1_BITS + 3;
pub(super) const CENTER_AND_ROUND: i32 = (128 << (PASS1_BITS + 3)) + (1 << (PASS1_BITS + 2));

/// One-dimensional inverse DCT of 8 inputs (by frequency) to 8 outputs, lane by lane, scaled by 2^13.
#[inline(always)]
fn butterfly(input: &[Lanes; 8]) -> [Lanes; 8] {
    // Even part.
    let (z2, z3) = (input[2], input[6]);
    let z1 = mul(add(z2, z3), FIX_0_541196100);
    let tmp2 = add(z1, mul(z3, -FIX_1_847759065));
    let tmp3 = add(z1, mul(z2, FIX_0_765366865));
    let (z2, z3) = (input[0], input[4]);
    let tmp0 = shl(add(z2, z3), CONST_BITS);
    let tmp1 = shl(sub(z2, z3), CONST_BITS);
    let (tmp10, tmp13) = (add(tmp0, tmp3), sub(tmp0, tmp3));
    let (tmp11, tmp12) = (add(tmp1, tmp2), sub(tmp1, tmp2));

    // Odd part.
    let (tmp0, tmp1, tmp2, tmp3) = (input[7], input[5], input[3], input[1]);
    let (z1, z2) = (add(tmp0, tmp3), add(tmp1, tmp2));
    let (z3, z4) = (add(tmp0, tmp2), add(tmp1, tmp3));
    let z5 = mul(add(z3, z4), FIX_1_175875602);
    let tmp0 = mul(tmp0, FIX_0_298631336);
    let tmp1 = mul(tmp1, FIX_2_053119869);
    let tmp2 = mul(tmp2, FIX_3_072711026);
    let tmp3 = mul(tmp3, FIX_1_501321110);
    let z1 = mul(z1, -FIX_0_899976223);
    let z2 = mul(z2, -FIX_2_562915447);
    let z3 = add(mul(z3, -FIX_1_961570560), z5);
    let z4 = add(mul(z4, -FIX_0_390180644), z5);
    let tmp0 = add(tmp0, add(z1, z3));
    let tmp1 = add(tmp1, add(z2, z4));
    let tmp2 = add(tmp2, add(z2, z3));
    let tmp3 = add(tmp3, add(z1, z4));

    [
        add(tmp10, tmp3),
        add(tmp11, tmp2),
        add(tmp12, tmp1),
        add(tmp13, tmp0),
        sub(tmp13, tmp0),
        sub(tmp12, tmp1),
        sub(tmp11, tmp2),
        sub(tmp10, tmp3),
    ]
}

#[inline(always)]
#[expect(clippy::indexing_slicing, reason = "both indices are below 8")]
fn transpose(rows: &[Lanes; 8]) -> [Lanes; 8] {
    core::array::from_fn(|x| core::array::from_fn(|y| rows[y][x]))
}

/// The coefficients times their quantization steps, in 16 bits as libjpeg-turbo's vector code does.
#[inline(always)]
pub(super) fn dequantize(block: &Block, quant: &Block) -> [Lanes; 8] {
    core::array::from_fn(|y| {
        core::array::from_fn(|x| {
            let at = 8 * y + x;
            let (coef, step) = (block.0.get(at), quant.0.get(at));
            i32::from(coef.unwrap_or(&0).wrapping_mul(*step.unwrap_or(&0)))
        })
    })
}

/// 8 rows of 8 samples.
#[inline(always)]
pub(super) fn transform(block: &Block, quant: &Block) -> [[u8; 8]; 8] {
    let input = dequantize(block, quant);
    let mut columns = butterfly(&input);
    for row in &mut columns {
        for (x, sum) in row.iter_mut().enumerate() {
            let bias = if x == 0 {
                CENTER_AND_ROUND << PASS1_SHIFT
            } else {
                0
            };
            let rounded = sum.wrapping_add(bias).wrapping_add(1 << (PASS1_SHIFT - 1));
            *sum = (rounded >> PASS1_SHIFT).clamp(i16::MIN.into(), i16::MAX.into());
        }
    }
    let by_column = butterfly(&transpose(&columns));
    // `by_column[x][y]`: the sample at `x` in row `y`.
    core::array::from_fn(|y| {
        core::array::from_fn(|x| {
            let sum = by_column
                .get(x)
                .and_then(|it| it.get(y))
                .copied()
                .unwrap_or(0);
            (sum >> PASS2_SHIFT).clamp(0, 255) as u8
        })
    })
}
