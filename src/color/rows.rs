//! One row of pixels from the rows of samples of the components, in the caller's format.

use super::cmyk::mul_div_255;
use super::ycc::ycc_to_rgb;
use crate::options::PixelFormat;
#[cfg(feature = "simd")]
use crate::simd;

/// `FIX(0.29900)`, `FIX(0.58700)` and `FIX(0.11400)`: RGB to luminance (`rgb_gray_convert()`).
const RED_IN_GRAY: u32 = 19595;
const GREEN_IN_GRAY: u32 = 38470;
const BLUE_IN_GRAY: u32 = 7471;

#[inline(always)]
fn put_rgb(out: &mut [u8], format: PixelFormat, pixels: impl Iterator<Item = [u8; 3]>) {
    match format {
        PixelFormat::Rgb => {
            for (to, pixel) in out.as_chunks_mut::<3>().0.iter_mut().zip(pixels) {
                *to = pixel;
            }
        }
        PixelFormat::Rgba => {
            for (to, [r, g, b]) in out.as_chunks_mut::<4>().0.iter_mut().zip(pixels) {
                *to = [r, g, b, 255];
            }
        }
        PixelFormat::Bgr => {
            for (to, [r, g, b]) in out.as_chunks_mut::<3>().0.iter_mut().zip(pixels) {
                *to = [b, g, r];
            }
        }
        PixelFormat::Bgra => {
            for (to, [r, g, b]) in out.as_chunks_mut::<4>().0.iter_mut().zip(pixels) {
                *to = [b, g, r, 255];
            }
        }
        PixelFormat::Gray => {
            for (to, [r, g, b]) in out.iter_mut().zip(pixels) {
                let sum = RED_IN_GRAY * u32::from(r)
                    + GREEN_IN_GRAY * u32::from(g)
                    + BLUE_IN_GRAY * u32::from(b);
                *to = ((sum + (1 << 15)) >> 16) as u8;
            }
        }
    }
}

/// A vector kernel: three rows to pixels, returning how many it did.
#[cfg(feature = "simd")]
type RowKernel = fn(&[u8], &[u8], &[u8], &mut [u8]) -> usize;

/// How many pixels the vector kernel of `format` (RGB, RGBA, BGR or BGRA, in this order) has
/// done, and the rest of the rows and of `out`.
#[cfg(feature = "simd")]
#[inline(always)]
fn vector_part<'r, 'o>(
    rows: [&'r [u8]; 3],
    out: &'o mut [u8],
    format: PixelFormat,
    [rgb, rgba, bgr, bgra]: [RowKernel; 4],
) -> ([&'r [u8]; 3], &'o mut [u8]) {
    let [a, b, c] = rows;
    let done = match format {
        PixelFormat::Rgb => rgb(a, b, c, out),
        PixelFormat::Rgba => rgba(a, b, c, out),
        PixelFormat::Bgr => bgr(a, b, c, out),
        PixelFormat::Bgra => bgra(a, b, c, out),
        PixelFormat::Gray => 0,
    };
    let rest = |row: &'r [u8]| row.get(done..).unwrap_or_default();
    let out = out
        .get_mut(done * format.bytes_per_pixel()..)
        .unwrap_or_default();
    (rows.map(rest), out)
}

/// YCbCr: Gray takes the Y as it is.
pub(crate) fn ycc(y: &[u8], cb: &[u8], cr: &[u8], out: &mut [u8], format: PixelFormat) {
    if format == PixelFormat::Gray {
        return gray(y, out, format);
    }
    #[cfg(feature = "simd")]
    let ([y, cb, cr], out) = vector_part(
        [y, cb, cr],
        out,
        format,
        [
            simd::ycc_rgb_row,
            simd::ycc_rgba_row,
            simd::ycc_bgr_row,
            simd::ycc_bgra_row,
        ],
    );
    let pixels = y
        .iter()
        .zip(cb)
        .zip(cr)
        .map(|((&y, &cb), &cr)| ycc_to_rgb(y, cb, cr));
    put_rgb(out, format, pixels);
}

/// YCbCr to pixels from pixel `from` on, the chroma upsampled 2 by 2 (`two_rows`: `[near, far]`)
/// or 2 by 1 on the way, as `Plane::upsample` does: the pixels that a fused kernel leaves. Chroma
/// rows start one sample early. False if they are too short.
#[cfg(feature = "simd")]
pub(crate) fn ycc_upsampled_rest(
    y: &[u8],
    [cb, cr]: [[&[u8]; 2]; 2],
    two_rows: bool,
    from: usize,
    out: &mut [u8],
    format: PixelFormat,
) -> bool {
    // the sample right of the last pixel's
    let needed = y.len().div_ceil(2) + 2;
    if [cb, cr].as_flattened().iter().any(|row| row.len() < needed) {
        return false;
    }
    let upsampled = |[near, far]: [&[u8]; 2], x: usize| {
        let sum = |i: usize| {
            let near = u16::from(near.get(i).copied().unwrap_or_default());
            match two_rows {
                true => 3 * near + u16::from(far.get(i).copied().unwrap_or_default()),
                false => near,
            }
        };
        let (this, odd) = (x / 2 + 1, x % 2 == 1);
        let (this, side) = (sum(this), sum(if odd { this + 1 } else { this - 1 }));
        let blended = match (two_rows, odd) {
            (true, false) => (3 * this + side + 8) >> 4,
            (true, true) => (3 * this + side + 7) >> 4,
            (false, false) => (3 * this + side + 1) >> 2,
            (false, true) => (3 * this + side + 2) >> 2,
        };
        blended as u8
    };
    let pixels = y
        .iter()
        .enumerate()
        .skip(from)
        .map(|(x, &luma)| ycc_to_rgb(luma, upsampled(cb, x), upsampled(cr, x)));
    let out = out.get_mut(from * format.bytes_per_pixel()..);
    put_rgb(out.unwrap_or_default(), format, pixels);
    true
}

pub(crate) fn rgb(r: &[u8], g: &[u8], b: &[u8], out: &mut [u8], format: PixelFormat) {
    // BGR pixels are the RGB pixels of the rows taken the other way round.
    #[cfg(feature = "simd")]
    let ([r, g, b], out) = {
        let kernels = [simd::rgb_row, simd::rgba_row, simd::rgb_row, simd::rgba_row];
        match format {
            PixelFormat::Bgr | PixelFormat::Bgra => {
                let ([b, g, r], out) = vector_part([b, g, r], out, format, kernels);
                ([r, g, b], out)
            }
            _ => vector_part([r, g, b], out, format, kernels),
        }
    };
    put_rgb(
        out,
        format,
        r.iter().zip(g).zip(b).map(|((&r, &g), &b)| [r, g, b]),
    );
}

pub(crate) fn gray(gray: &[u8], out: &mut [u8], format: PixelFormat) {
    match format {
        PixelFormat::Gray => {
            let len = out.len().min(gray.len());
            if let (Some(to), Some(from)) = (out.get_mut(..len), gray.get(..len)) {
                to.copy_from_slice(from);
            }
        }
        _ => rgb(gray, gray, gray, out, format),
    }
}

/// Adobe's inverted CMYK to RGB, as Skia and pdf.js do (libjpeg has no such conversion).
pub(crate) fn cmyk(c: &[u8], m: &[u8], y: &[u8], k: &[u8], out: &mut [u8], format: PixelFormat) {
    let pixels = c.iter().zip(m).zip(y).zip(k);
    let pixels = pixels
        .map(|(((&c, &m), &y), &k)| [mul_div_255(c, k), mul_div_255(m, k), mul_div_255(y, k)]);
    put_rgb(out, format, pixels);
}

/// YCCK: YCbCr to inverted CMY, then as [`cmyk`].
pub(crate) fn ycck(y: &[u8], cb: &[u8], cr: &[u8], k: &[u8], out: &mut [u8], format: PixelFormat) {
    let pixels = y
        .iter()
        .zip(cb)
        .zip(cr)
        .zip(k)
        .map(|(((&y, &cb), &cr), &k)| {
            let [r, g, b] = ycc_to_rgb(y, cb, cr);
            [mul_div_255(!r, k), mul_div_255(!g, k), mul_div_255(!b, k)]
        });
    put_rgb(out, format, pixels);
}
