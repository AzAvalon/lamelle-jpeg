//! The other sizes: `N` by `N` samples from the 8 by 8 coefficients, as sums of weighted
//! coefficients ([`super::weights`]), with the rounding and 16-bit saturation of libjpeg-turbo.

use super::islow::{CENTER_AND_ROUND, dequantize};
use super::weights::Basis;
use crate::coefficients::block::Block;

/// `N` rows of `N` samples, in the first `N` of each row.
#[inline(always)]
pub(super) fn transform<const N: usize>(
    basis: &Basis<N>,
    block: &Block,
    quant: &Block,
) -> [[u8; 16]; N] {
    let input = dequantize(block, quant);
    let pass1_shift = 11 + basis.extra_bits;
    let pass2_shift = 18 + basis.extra_bits;
    // Pass 1, the columns: row `y` of 8 lanes.
    let rows: [[i32; 8]; N] = core::array::from_fn(|y| {
        let weights = basis.weights.get(y).copied().unwrap_or_default();
        core::array::from_fn(|x| {
            let bias = if x == 0 {
                CENTER_AND_ROUND << pass1_shift
            } else {
                0
            };
            let mut sum = bias.wrapping_add(1 << (pass1_shift - 1));
            for (row, &weight) in input.iter().zip(&weights) {
                sum = sum.wrapping_add(row.get(x).copied().unwrap_or(0).wrapping_mul(weight));
            }
            (sum >> pass1_shift).clamp(i16::MIN.into(), i16::MAX.into())
        })
    });
    // Pass 2, the rows.
    rows.map(|row| {
        core::array::from_fn(|x| {
            let weights = basis.weights.get(x).copied().unwrap_or_default();
            let mut sum = 0i32;
            for (&value, &weight) in row.iter().zip(&weights) {
                sum = sum.wrapping_add(value.wrapping_mul(weight));
            }
            (sum >> pass2_shift).clamp(0, 255) as u8
        })
    })
}
