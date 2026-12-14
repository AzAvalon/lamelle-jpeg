//! The two types of samples: bytes for 8-bit images, 16-bit words for 12-bit DCT images and
//! lossless images of 9 to 16 bits. libjpeg-turbo builds its code once for each (jsamplecomp.h);
//! here it is generic, and the vector kernels serve bytes only.

use core::ops::{Add, Mul, Shr};

use super::plane::Plane;
use crate::Result;
use crate::coefficients::Scratch;
use crate::coefficients::block::Block;
use crate::color::{rows, wide};
use crate::idct::{inverse_transform, inverse_transform_12};
use crate::options::PixelFormat;
#[cfg(feature = "simd")]
use crate::simd;

/// A sample of a component, and of the caller's pixels.
pub(crate) trait Sample: Copy + Default + Send + Sync + 'static {
    /// Wide enough for the sums of upsampling: 4 samples times 4, and a bias.
    type Sum: Copy
        + From<Self>
        + From<u8>
        + Add<Output = Self::Sum>
        + Mul<Output = Self::Sum>
        + Shr<u32, Output = Self::Sum>;

    /// 16 bits: images of more than 8 bits a sample.
    const IS_WIDE: bool;

    /// The planes of this type that `scratch` keeps from one image to the next.
    fn planes(scratch: &mut Scratch) -> &mut Vec<Plane<Self>>;

    /// The low bits of `sum`.
    fn narrow(sum: Self::Sum) -> Self;

    /// The low bits of a lossless sample.
    fn from_lossless(value: u16) -> Self;

    /// Writes `size` by `size` samples for each of `blocks`, side by side, rows `stride` apart.
    fn inverse_transform(
        blocks: &[Block],
        quant: &Block,
        size: usize,
        out: &mut [Self],
        stride: usize,
    ) -> Result<()>;

    /// The sample of a block reduced to its mean (1/8 scale), as libjpeg's `jpeg_idct_1x1()`.
    fn from_dc(dc: i32) -> Self;

    /// The samples of a row upsampled 2 by 1 that a vector kernel wrote. Returns how many.
    #[inline(always)]
    fn upsample_h2v1_vector(_row: &[Self], _width: usize, _out: &mut [Self]) -> usize {
        0
    }

    /// The same for 2 by 2, from the nearer and the farther row.
    #[inline(always)]
    fn upsample_h2v2_vector(
        _near: &[Self],
        _far: &[Self],
        _width: usize,
        _out: &mut [Self],
    ) -> usize {
        0
    }

    /// YCbCr upsampled and converted in one pass, row `y` from pixel `x` on. Returns false if
    /// there is no such kernel.
    #[inline(always)]
    fn fused(
        _luma: &[Self],
        _cb: &Plane<Self>,
        _cr: &Plane<Self>,
        _y: usize,
        _x: usize,
        _out: &mut [Self],
        _format: PixelFormat,
    ) -> bool {
        false
    }

    /// The rows of the components to pixels in `format`. `max` is the largest sample, which
    /// alpha takes; with `bounded`, no sample is larger.
    fn ycc(
        y: &[Self],
        cb: &[Self],
        cr: &[Self],
        out: &mut [Self],
        format: PixelFormat,
        max: u16,
        bounded: bool,
    );
    fn rgb(r: &[Self], g: &[Self], b: &[Self], out: &mut [Self], format: PixelFormat, max: u16);
    fn gray(gray: &[Self], out: &mut [Self], format: PixelFormat, max: u16);
    fn cmyk(c: [&[Self]; 4], out: &mut [Self], format: PixelFormat);
    fn ycck(c: [&[Self]; 4], out: &mut [Self], format: PixelFormat);
}

impl Sample for u8 {
    type Sum = u16;
    const IS_WIDE: bool = false;

    fn planes(scratch: &mut Scratch) -> &mut Vec<Plane<Self>> {
        &mut scratch.planes
    }

    #[inline(always)]
    fn narrow(sum: u16) -> Self {
        sum as u8
    }

    #[inline(always)]
    fn from_lossless(value: u16) -> Self {
        value as u8
    }

    #[inline(always)]
    fn inverse_transform(
        blocks: &[Block],
        quant: &Block,
        size: usize,
        out: &mut [Self],
        stride: usize,
    ) -> Result<()> {
        inverse_transform(blocks, quant, size, out, stride)
    }

    #[inline(always)]
    fn from_dc(dc: i32) -> Self {
        (((dc + 4) >> 3) + 128).clamp(0, 255) as u8
    }

    #[cfg(feature = "simd")]
    #[inline(always)]
    fn upsample_h2v1_vector(row: &[Self], width: usize, out: &mut [Self]) -> usize {
        simd::upsample_h2v1(row, width, out)
    }

    #[cfg(feature = "simd")]
    #[inline(always)]
    fn upsample_h2v2_vector(near: &[Self], far: &[Self], width: usize, out: &mut [Self]) -> usize {
        simd::upsample_h2v2(near, far, width, out)
    }

    #[cfg(feature = "simd")]
    #[inline(always)]
    fn fused(
        luma: &[Self],
        cb: &Plane<Self>,
        cr: &Plane<Self>,
        y: usize,
        x: usize,
        out: &mut [Self],
        format: PixelFormat,
    ) -> bool {
        let (Some((cb, two_rows)), Some((cr, two_rows_too))) =
            (cb.chroma_rows(y, x), cr.chroma_rows(y, x))
        else {
            return false;
        };
        let kernel = match (format, two_rows, two_rows_too) {
            (PixelFormat::Rgb, true, true) => simd::ycc_h2v2_rgb_row,
            (PixelFormat::Rgba, true, true) => simd::ycc_h2v2_rgba_row,
            (PixelFormat::Bgr, true, true) => simd::ycc_h2v2_bgr_row,
            (PixelFormat::Bgra, true, true) => simd::ycc_h2v2_bgra_row,
            (PixelFormat::Rgb, false, false) => simd::ycc_h2v1_rgb_row,
            (PixelFormat::Rgba, false, false) => simd::ycc_h2v1_rgba_row,
            (PixelFormat::Bgr, false, false) => simd::ycc_h2v1_bgr_row,
            (PixelFormat::Bgra, false, false) => simd::ycc_h2v1_bgra_row,
            _ => return false,
        };
        match kernel(luma, cb, cr, out) {
            0 => false,
            // a row the kernel did whole (most rows) needs no call
            done if done == luma.len() => true,
            done => rows::ycc_upsampled_rest(luma, [cb, cr], two_rows, done, out, format),
        }
    }

    #[inline(always)]
    fn ycc(
        y: &[Self],
        cb: &[Self],
        cr: &[Self],
        out: &mut [Self],
        format: PixelFormat,
        _: u16,
        _: bool,
    ) {
        rows::ycc(y, cb, cr, out, format);
    }

    #[inline(always)]
    fn rgb(r: &[Self], g: &[Self], b: &[Self], out: &mut [Self], format: PixelFormat, _: u16) {
        rows::rgb(r, g, b, out, format);
    }

    #[inline(always)]
    fn gray(gray: &[Self], out: &mut [Self], format: PixelFormat, _: u16) {
        rows::gray(gray, out, format);
    }

    #[inline(always)]
    fn cmyk([c, m, y, k]: [&[Self]; 4], out: &mut [Self], format: PixelFormat) {
        rows::cmyk(c, m, y, k, out, format);
    }

    #[inline(always)]
    fn ycck([y, cb, cr, k]: [&[Self]; 4], out: &mut [Self], format: PixelFormat) {
        rows::ycck(y, cb, cr, k, out, format);
    }
}

impl Sample for u16 {
    type Sum = u32;
    const IS_WIDE: bool = true;

    fn planes(scratch: &mut Scratch) -> &mut Vec<Plane<Self>> {
        &mut scratch.wide_planes
    }

    #[inline(always)]
    fn narrow(sum: u32) -> Self {
        sum as u16
    }

    #[inline(always)]
    fn from_lossless(value: u16) -> Self {
        value
    }

    fn inverse_transform(
        blocks: &[Block],
        quant: &Block,
        size: usize,
        out: &mut [Self],
        stride: usize,
    ) -> Result<()> {
        #[cfg(feature = "simd")]
        if size == 8 && simd::inverse_transform_12(blocks, quant, out, stride) {
            return Ok(());
        }
        inverse_transform_12(blocks, quant, size, out, stride)
    }

    /// 12-bit images are decoded at full size only, so this is not reached.
    fn from_dc(dc: i32) -> Self {
        (((dc + 4) >> 3) + 2048).clamp(0, 4095) as u16
    }

    fn ycc(
        y: &[Self],
        cb: &[Self],
        cr: &[Self],
        out: &mut [Self],
        format: PixelFormat,
        max: u16,
        bounded: bool,
    ) {
        wide::ycc(y, cb, cr, out, format, max, bounded);
    }

    /// Only DCT images, of at most 4095, are upsampled with blending.
    #[cfg(feature = "simd")]
    #[inline(always)]
    fn upsample_h2v1_vector(row: &[Self], width: usize, out: &mut [Self]) -> usize {
        simd::upsample12_h2v1(row, width, out)
    }

    #[cfg(feature = "simd")]
    #[inline(always)]
    fn upsample_h2v2_vector(near: &[Self], far: &[Self], width: usize, out: &mut [Self]) -> usize {
        simd::upsample12_h2v2(near, far, width, out)
    }

    fn rgb(r: &[Self], g: &[Self], b: &[Self], out: &mut [Self], format: PixelFormat, max: u16) {
        wide::rgb(r, g, b, out, format, max);
    }

    fn gray(gray: &[Self], out: &mut [Self], format: PixelFormat, max: u16) {
        wide::gray(gray, out, format, max);
    }

    /// Refused before decoding (`Decoder::decode_into_u16`).
    fn cmyk(_: [&[Self]; 4], _: &mut [Self], _: PixelFormat) {}

    fn ycck(_: [&[Self]; 4], _: &mut [Self], _: PixelFormat) {}
}
