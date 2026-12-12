//! Transforms a row of blocks into samples, side by side.

use super::weights::{
    BASIS_2, BASIS_3, BASIS_4, BASIS_5, BASIS_6, BASIS_7, BASIS_10, BASIS_12, BASIS_14,
};
use super::{islow, scaled};
use crate::coefficients::block::Block;
#[cfg(feature = "simd")]
use crate::simd;
use crate::{Error, Result};

/// Whether only coefficient 0 is nonzero.
#[inline(always)]
fn has_only_dc(block: &Block) -> bool {
    let (_, ac) = block.0.split_at(1);
    ac.iter().fold(0, |others, &it| others | it) == 0
}

/// Writes `rows` to `out`, from `at`, `stride` apart.
#[inline(always)]
fn put_rows<const W: usize>(
    rows: &[[u8; W]],
    size: usize,
    out: &mut [u8],
    at: usize,
    stride: usize,
) -> Result<()> {
    for (y, row) in rows.iter().enumerate() {
        let start = y * stride + at;
        let to = out.get_mut(start..start + size).ok_or(Error::Internal)?;
        to.copy_from_slice(row.get(..size).ok_or(Error::Internal)?);
    }
    Ok(())
}

/// Writes `size` by `size` samples for each of `blocks`, side by side, rows `stride` apart.
/// `size` is 2 to 8, 10, 12 or 14.
pub(crate) fn inverse_transform(
    blocks: &[Block],
    quant: &Block,
    size: usize,
    out: &mut [u8],
    stride: usize,
) -> Result<()> {
    #[cfg(feature = "fuzzing")]
    crate::fuzzing::record_coefficients(blocks, quant);
    #[cfg(feature = "simd")]
    {
        let mut to = simd::Out {
            samples: out,
            stride,
            size,
            misfit: false,
        };
        if simd::inverse_transform(size, blocks, quant, &mut to) {
            return if to.misfit {
                Err(Error::Internal)
            } else {
                Ok(())
            };
        }
    }
    inverse_transform_scalar(blocks, quant, size, out, stride)
}

/// [`inverse_transform`] without the vector kernels: the reference.
pub(crate) fn inverse_transform_scalar(
    blocks: &[Block],
    quant: &Block,
    size: usize,
    out: &mut [u8],
    stride: usize,
) -> Result<()> {
    for (nth, block) in blocks.iter().enumerate() {
        let at = nth * size;
        // For small sizes the check costs as much as the transform.
        if size > 4 && has_only_dc(block) {
            let dc = block.0[0].wrapping_mul(quant.0[0]);
            let mean = ((i32::from(dc) + 4) >> 3) + 128;
            let row = [mean.clamp(0, 255) as u8; 16];
            for y in 0..size {
                let start = y * stride + at;
                let to = out.get_mut(start..start + size).ok_or(Error::Internal)?;
                to.copy_from_slice(row.get(..size).ok_or(Error::Internal)?);
            }
            continue;
        }
        match size {
            8 => put_rows(&islow::transform(block, quant), 8, out, at, stride)?,
            2 => put_rows(
                &scaled::transform(&BASIS_2, block, quant),
                2,
                out,
                at,
                stride,
            )?,
            3 => put_rows(
                &scaled::transform(&BASIS_3, block, quant),
                3,
                out,
                at,
                stride,
            )?,
            4 => put_rows(
                &scaled::transform(&BASIS_4, block, quant),
                4,
                out,
                at,
                stride,
            )?,
            5 => put_rows(
                &scaled::transform(&BASIS_5, block, quant),
                5,
                out,
                at,
                stride,
            )?,
            6 => put_rows(
                &scaled::transform(&BASIS_6, block, quant),
                6,
                out,
                at,
                stride,
            )?,
            7 => put_rows(
                &scaled::transform(&BASIS_7, block, quant),
                7,
                out,
                at,
                stride,
            )?,
            10 => put_rows(
                &scaled::transform(&BASIS_10, block, quant),
                10,
                out,
                at,
                stride,
            )?,
            12 => put_rows(
                &scaled::transform(&BASIS_12, block, quant),
                12,
                out,
                at,
                stride,
            )?,
            14 => put_rows(
                &scaled::transform(&BASIS_14, block, quant),
                14,
                out,
                at,
                stride,
            )?,
            _ => return Err(Error::Internal),
        }
    }
    Ok(())
}
