//! The 8 by 8 inverse DCT of 12-bit images: `jpeg12_idct_islow()` (jidctint.c built with
//! `BITS_IN_JSAMPLE` 12), which libjpeg-turbo runs in C on every processor. Products and sums are
//! in 64 bits (`JLONG` on 64-bit Linux and macOS), the work rows in 32 bits (`int`), as there.
//! The quantization steps are 16-bit signed, as `ISLOW_MULT_TYPE` is in a build with SIMD.
//! The arithmetic wraps, so that no input can panic; for coefficients of a real 12-bit image
//! nothing overflows, and the samples are those of libjpeg-turbo.

use crate::coefficients::block::Block;
use crate::{Error, Result};

const CONST_BITS: u32 = 13;
/// One bit less than for 8 bits, to avoid overflow.
const PASS1_BITS: u32 = 1;
const MAX_SAMPLE: i64 = 4095;
const CENTER_SAMPLE: i64 = 2048;
/// `RANGE_MASK`: the bits of a sum that `IDCT_range_limit()` looks at.
const RANGE_BITS: u32 = 14;

const FIX_0_298631336: i64 = 2446;
const FIX_0_390180644: i64 = 3196;
const FIX_0_541196100: i64 = 4433;
const FIX_0_765366865: i64 = 6270;
const FIX_0_899976223: i64 = 7373;
const FIX_1_175875602: i64 = 9633;
const FIX_1_501321110: i64 = 12299;
const FIX_1_847759065: i64 = 15137;
const FIX_1_961570560: i64 = 16069;
const FIX_2_053119869: i64 = 16819;
const FIX_2_562915447: i64 = 20995;
const FIX_3_072711026: i64 = 25172;

/// `DESCALE()`: a rounded shift right.
#[inline(always)]
fn descale(x: i64, n: u32) -> i64 {
    x.wrapping_add(1 << (n - 1)) >> n
}

/// One-dimensional inverse DCT of 8 inputs (by frequency), scaled by 2^13.
#[inline(always)]
fn butterfly(input: [i64; 8]) -> [i64; 8] {
    let mul = i64::wrapping_mul;
    let (add, sub) = (i64::wrapping_add, i64::wrapping_sub);
    // Even part.
    let (z2, z3) = (input[2], input[6]);
    let z1 = mul(add(z2, z3), FIX_0_541196100);
    let tmp2 = add(z1, mul(z3, -FIX_1_847759065));
    let tmp3 = add(z1, mul(z2, FIX_0_765366865));
    let tmp0 = add(input[0], input[4]).wrapping_shl(CONST_BITS);
    let tmp1 = sub(input[0], input[4]).wrapping_shl(CONST_BITS);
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

/// `IDCT_range_limit()`: the low [`RANGE_BITS`] of `sum` as a signed number, centred and
/// clamped. The C table gives the same for every index.
#[inline(always)]
fn range_limit(sum: i64) -> u16 {
    let wrapped = (sum << (64 - RANGE_BITS)) >> (64 - RANGE_BITS);
    (wrapped + CENTER_SAMPLE).clamp(0, MAX_SAMPLE) as u16
}

/// 8 rows of 8 samples.
pub(crate) fn transform(block: &Block, quant: &Block) -> [[u16; 8]; 8] {
    // Pass 1: the columns, into 32-bit work rows.
    let mut work = [[0i32; 8]; 8];
    for x in 0..8 {
        let input: [i64; 8] = core::array::from_fn(|y| {
            let at = 8 * y + x;
            let (coef, step) = (block.0.get(at), quant.0.get(at));
            // `ISLOW_MULT_TYPE` is a `short` in a build with vector code: a step above 32767
            // turns negative, as there
            i64::from(*coef.unwrap_or(&0)) * i64::from(*step.unwrap_or(&0))
        });
        for (y, sum) in butterfly(input).into_iter().enumerate() {
            if let Some(to) = work.get_mut(y).and_then(|row| row.get_mut(x)) {
                *to = descale(sum, CONST_BITS - PASS1_BITS) as i32;
            }
        }
    }
    // Pass 2: the rows.
    work.map(|row| {
        let sums = butterfly(row.map(i64::from));
        sums.map(|sum| range_limit(descale(sum, CONST_BITS + PASS1_BITS + 3)))
    })
}

/// The sample of every pixel of a block with no AC coefficients: [`transform`] of it.
#[cfg(feature = "simd")]
pub(crate) fn flat_sample(block: &Block, quant: &Block) -> u16 {
    let (coef, step) = (block.0.first(), quant.0.first());
    let dc = i64::from(*coef.unwrap_or(&0)) * i64::from(*step.unwrap_or(&0));
    let work = descale(dc << CONST_BITS, CONST_BITS - PASS1_BITS) as i32;
    range_limit(descale(
        i64::from(work) << CONST_BITS,
        CONST_BITS + PASS1_BITS + 3,
    ))
}

/// Writes 8 by 8 samples for each of `blocks`, side by side, rows `stride` apart. 12-bit images
/// are not scaled: `size` is 8.
pub(crate) fn inverse_transform_12(
    blocks: &[Block],
    quant: &Block,
    size: usize,
    out: &mut [u16],
    stride: usize,
) -> Result<()> {
    if size != 8 {
        return Err(Error::Internal);
    }
    for (nth, block) in blocks.iter().enumerate() {
        for (y, row) in transform(block, quant).iter().enumerate() {
            let start = y * stride + nth * 8;
            let to = out.get_mut(start..start + 8).ok_or(Error::Internal)?;
            to.copy_from_slice(row);
        }
    }
    Ok(())
}
