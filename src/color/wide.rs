//! Rows of 16-bit samples to pixels (jdcolor.c and jdcolext.c built for 12 and 16 bits). The
//! vector kernels (feature `simd`) do what they can of a row, this code the rest.

use crate::options::PixelFormat;
#[cfg(feature = "simd")]
use crate::simd;

const SCALE_BITS: u32 = 16;
const ONE_HALF: i64 = 1 << (SCALE_BITS - 1);
/// `FIX(1.40200)`, `FIX(1.77200)`, `FIX(0.71414)` and `FIX(0.34414)`, as in [`super::ycc`].
const CR_IN_RED: i64 = 91881;
const CB_IN_BLUE: i64 = 116130;
const CR_IN_GREEN: i64 = -46802;
const CB_IN_GREEN: i64 = -22554;
/// `FIX(0.29900)`, `FIX(0.58700)` and `FIX(0.11400)`.
const RED_IN_GRAY: u64 = 19595;
const GREEN_IN_GRAY: u64 = 38470;
const BLUE_IN_GRAY: u64 = 7471;

fn put_rgb(out: &mut [u16], format: PixelFormat, max: u16, pixels: impl Iterator<Item = [u16; 3]>) {
    match format {
        PixelFormat::Rgb => {
            for (to, pixel) in out.as_chunks_mut::<3>().0.iter_mut().zip(pixels) {
                *to = pixel;
            }
        }
        PixelFormat::Rgba => {
            for (to, [r, g, b]) in out.as_chunks_mut::<4>().0.iter_mut().zip(pixels) {
                *to = [r, g, b, max];
            }
        }
        PixelFormat::Bgr => {
            for (to, [r, g, b]) in out.as_chunks_mut::<3>().0.iter_mut().zip(pixels) {
                *to = [b, g, r];
            }
        }
        PixelFormat::Bgra => {
            for (to, [r, g, b]) in out.as_chunks_mut::<4>().0.iter_mut().zip(pixels) {
                *to = [b, g, r, max];
            }
        }
        PixelFormat::Gray => {
            for (to, [r, g, b]) in out.iter_mut().zip(pixels) {
                let sum = RED_IN_GRAY * u64::from(r)
                    + GREEN_IN_GRAY * u64::from(g)
                    + BLUE_IN_GRAY * u64::from(b);
                *to = ((sum + (1 << 15)) >> SCALE_BITS) as u16;
            }
        }
    }
}

/// The rows of the pixels from `done` on.
fn rest<'a>(
    [a, b, c]: [&'a [u16]; 3],
    out: &'a mut [u16],
    format: PixelFormat,
    done: usize,
) -> ([&'a [u16]; 3], &'a mut [u16]) {
    let from = [a, b, c].map(|row| row.get(done..).unwrap_or_default());
    let channels = format.bytes_per_pixel();
    (from, out.get_mut(done * channels..).unwrap_or_default())
}

/// Only images of 12 bits or less are converted from YCbCr (`max` 4095 or less); with `bounded`
/// no sample is above `max`, and the vector kernels take those of 12-bit images.
pub(crate) fn ycc(
    y: &[u16],
    cb: &[u16],
    cr: &[u16],
    out: &mut [u16],
    format: PixelFormat,
    max: u16,
    bounded: bool,
) {
    if format == PixelFormat::Gray {
        return gray(y, out, format, max);
    }
    #[cfg(feature = "simd")]
    let done = match format {
        _ if !bounded || max != 4095 => 0,
        PixelFormat::Rgb => simd::ycc12_rgb_row(y, cb, cr, out),
        PixelFormat::Rgba => simd::ycc12_rgba_row(y, cb, cr, out),
        PixelFormat::Bgr => simd::ycc12_bgr_row(y, cb, cr, out),
        PixelFormat::Bgra => simd::ycc12_bgra_row(y, cb, cr, out),
        PixelFormat::Gray => 0,
    };
    #[cfg(not(feature = "simd"))]
    let (done, _) = (0, bounded);
    let ([y, cb, cr], out) = rest([y, cb, cr], out, format, done);
    let center = (i64::from(max) + 1) / 2;
    let limit = |it: i64| it.clamp(0, max.into()) as u16;
    let pixels = y.iter().zip(cb).zip(cr).map(|((&y, &cb), &cr)| {
        let (y, cb, cr) = (i64::from(y), i64::from(cb) - center, i64::from(cr) - center);
        let red = y + ((CR_IN_RED * cr + ONE_HALF) >> SCALE_BITS);
        let green = y + ((CB_IN_GREEN * cb + CR_IN_GREEN * cr + ONE_HALF) >> SCALE_BITS);
        let blue = y + ((CB_IN_BLUE * cb + ONE_HALF) >> SCALE_BITS);
        [limit(red), limit(green), limit(blue)]
    });
    put_rgb(out, format, max, pixels);
}

pub(crate) fn rgb(r: &[u16], g: &[u16], b: &[u16], out: &mut [u16], format: PixelFormat, max: u16) {
    // BGR pixels are the RGB pixels of the rows taken the other way round.
    #[cfg(feature = "simd")]
    let done = match format {
        PixelFormat::Rgb => simd::rgb16_row(r, g, b, out),
        PixelFormat::Rgba => simd::rgba16_row(r, g, b, out, max),
        PixelFormat::Bgr => simd::rgb16_row(b, g, r, out),
        PixelFormat::Bgra => simd::rgba16_row(b, g, r, out, max),
        PixelFormat::Gray => 0,
    };
    #[cfg(not(feature = "simd"))]
    let done = 0;
    let ([r, g, b], out) = rest([r, g, b], out, format, done);
    let pixels = r.iter().zip(g).zip(b).map(|((&r, &g), &b)| [r, g, b]);
    put_rgb(out, format, max, pixels);
}

pub(crate) fn gray(gray: &[u16], out: &mut [u16], format: PixelFormat, max: u16) {
    match format {
        PixelFormat::Gray => {
            let len = out.len().min(gray.len());
            if let (Some(to), Some(from)) = (out.get_mut(..len), gray.get(..len)) {
                to.copy_from_slice(from);
            }
        }
        _ => rgb(gray, gray, gray, out, format, max),
    }
}
