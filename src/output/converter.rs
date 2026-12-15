//! From the planes of the components to rows of pixels in the caller's buffer (jdsample.c,
//! jdcolor.c), one strip (a row of MCUs) at a time.

use super::plane::{JPEG_PIXEL_GROUP, JPEG_ROW_SLACK, LEFT_MARGIN, Plane, Upsampling};
use super::sample::Sample;
use crate::options::{PixelFormat, Rect};
use crate::slices::fill_up;
use crate::syntax::frame::{ColorSpace, Component, Frame};
use crate::{Error, MAX_COMPONENTS, Result};
use core::ops::Range;

/// Where the pixels go: `height` rows of `width` pixels, `stride` bytes apart.
pub(crate) struct Target<'o, S> {
    pub(crate) pixels: &'o mut [S],
    pub(crate) stride: usize,
    pub(crate) format: PixelFormat,
}

/// What a crop needs of the frame: the blocks of `mcu_columns` (MCUs of the frame) are
/// transformed in the strips (rows of MCUs) from `first_strip` on; none after `end_strip`.
#[derive(Clone)]
pub(crate) struct CropPlan {
    pub(crate) mcu_columns: Range<usize>,
    pub(crate) first_strip: usize,
    pub(crate) end_strip: usize,
}

pub(crate) struct Output<'o, S> {
    height: usize,
    /// The pixels written: all of them, or those of a crop. The target's first pixel is that of
    /// `columns.start` in row `rows.start`.
    columns: Range<usize>,
    rows: Range<usize>,
    crop: Option<CropPlan>,
    color_space: ColorSpace,
    pub(crate) planes: Vec<Plane<S>>,
    /// The largest sample: alpha.
    max: u16,
    /// Whether every sample is at most `max`: those of a DCT image are, a lossless one's may not.
    bounded: bool,
    strip_height: usize,
    /// Whether the last row of pixels of a strip needs samples of the next strip.
    looks_ahead: bool,
    strips_done: usize,
    rows_done: usize,
    target: Target<'o, S>,
    /// For planes as decoded rather than pixels: the stride of each, in the order they follow
    /// each other in the target's buffer, and how many rows of each are written.
    raw: Option<(&'o [usize], [usize; MAX_COMPONENTS])>,
}

impl<'o, S: Sample> Output<'o, S> {
    /// The planes have room for one strip. A lossless frame ignores `eighths`. `planes` lends
    /// its buffers, which [`Self::into_planes`] gives back. `crop` is the rectangle of pixels to
    /// write, as [`crate::Header::cropped_rect`] gives it (pixels only).
    pub(crate) fn new(
        frame: &Frame,
        color_space: ColorSpace,
        eighths: u8,
        mut planes: Vec<Plane<S>>,
        target: Target<'o, S>,
        raw_strides: Option<&'o [usize]>,
        crop: Option<Rect>,
    ) -> Result<Self> {
        let scale = frame.block_size().min(eighths.into());
        let (mcu_width, mcu_height) = (frame.max_h() * scale, frame.max_v() * scale);
        let mcus_wide = frame.size_in_mcus().wide;
        let image = frame.size_in_units(mcu_width, mcu_height);
        let (width, height) = (image.wide, image.high);
        let padded_width = width.next_multiple_of(JPEG_PIXEL_GROUP);

        let count = frame.components().len();
        while planes.len() < count {
            planes.try_reserve(1)?;
            planes.push(Plane::default());
        }
        for (&Component { h, v, .. }, plane) in frame.components().iter().zip(&mut planes) {
            // A subsampled component gets a larger IDCT instead of upsampling where it can (jdmaster.c).
            let mut size = scale;
            let fits =
                |size| mcu_width.is_multiple_of(h * size) && mcu_height.is_multiple_of(v * size);
            while size < frame.block_size() && fits(2 * size) {
                size *= 2;
            }
            if !fits(size) {
                return Err(Error::Unsupported);
            }
            let grid = frame.size_in_units(h * size, v * size);
            let upsampling = match (mcu_width / (h * size), mcu_height / (v * size)) {
                (2, 1) if scale > 1 && grid.wide > 2 => Upsampling::BlendH2V1,
                (1, 2) if scale > 1 => Upsampling::BlendH1V2,
                (2, 2) if scale > 1 && grid.wide > 2 => Upsampling::BlendH2V2,
                (h, v) => Upsampling::Repeat { h, v },
            };
            let stride = LEFT_MARGIN
                + (mcus_wide * h * size).next_multiple_of(JPEG_PIXEL_GROUP)
                + JPEG_ROW_SLACK;
            let upsampled_len = match upsampling {
                Upsampling::Repeat { h: 1, .. } => 0,
                // Rounded up to whole triples.
                _ => padded_width + 2,
            };
            let (mut samples, mut upsampled) = (
                core::mem::take(&mut plane.samples),
                core::mem::take(&mut plane.upsampled),
            );
            samples.clear();
            fill_up(&mut samples, (1 + v * size) * stride, S::default())?;
            upsampled.clear();
            fill_up(&mut upsampled, upsampled_len, S::default())?;
            *plane = Plane {
                block_size: size,
                width: grid.wide,
                height: grid.high,
                upsampling,
                stride,
                strip_height: v * size,
                samples,
                top: 0,
                upsampled,
                unused: false,
                repeated: None,
            };
        }
        planes.truncate(count);
        // Gray takes the Y of YCbCr as it is.
        if raw_strides.is_none()
            && color_space == ColorSpace::Ycc
            && target.format == PixelFormat::Gray
        {
            planes.iter_mut().skip(1).for_each(|it| it.unused = true);
        }

        let looks_ahead = raw_strides.is_none()
            && planes.iter().any(|plane| {
                matches!(
                    plane.upsampling,
                    Upsampling::BlendH1V2 | Upsampling::BlendH2V2
                )
            });
        let (columns, rows) = match crop {
            None => (0..width, 0..height),
            Some(Rect {
                x,
                y,
                width: wide,
                height: high,
            }) => {
                let (x, y) = (x as usize, y as usize);
                (x..x + wide as usize, y..y + high as usize)
            }
        };
        if columns.is_empty() || columns.end > width || rows.is_empty() || rows.end > height {
            return Err(Error::Internal);
        }
        let crop = crop.map(|_| {
            // The samples next to those of the crop, for blending across: an MCU more each side.
            let blends_across = planes.iter().any(|plane| {
                !plane.unused
                    && matches!(
                        plane.upsampling,
                        Upsampling::BlendH2V1 | Upsampling::BlendH2V2
                    )
            });
            let (margin, ahead) = (usize::from(blends_across), usize::from(looks_ahead));
            let mcus = frame.size_in_mcus();
            let first = (columns.start / mcu_width).saturating_sub(margin);
            let end = (columns.end.div_ceil(mcu_width) + margin).min(mcus.wide);
            CropPlan {
                mcu_columns: first..end,
                // the row above, for blending down
                first_strip: rows.start.saturating_sub(ahead) / mcu_height,
                // the strip after, whose first row the last row of a strip waits for
                end_strip: (rows.end + ahead).div_ceil(mcu_height).min(mcus.high),
            }
        });

        Ok(Self {
            height,
            columns,
            rows,
            crop,
            color_space,
            // libjpeg-turbo's `MAXJSAMPLE` for the precision: 8, 12 or 16 bits
            max: match frame.precision {
                0..=8 => 0xFF,
                9..=12 => 0xFFF,
                _ => 0xFFFF,
            },
            bounded: frame.block_size() > 1,
            looks_ahead,
            planes,
            strip_height: mcu_height,
            strips_done: 0,
            rows_done: 0,
            target,
            raw: raw_strides.map(|it| (it, [0; MAX_COMPONENTS])),
        })
    }

    /// The planes, for the next image.
    pub(crate) fn into_planes(self) -> Vec<Plane<S>> {
        self.planes
    }

    /// What a crop needs decoded; None without a crop.
    pub(crate) fn crop_plan(&self) -> Option<&CropPlan> {
        self.crop.as_ref()
    }

    /// Converts the strip in the planes, and makes room for the next.
    pub(crate) fn finish_strip(&mut self) -> Result<()> {
        self.convert_strips(1)?;
        for plane in &mut self.planes {
            plane.advance(self.looks_ahead);
        }
        Ok(())
    }

    /// Converts the `count` strips in the planes.
    pub(crate) fn convert_strips(&mut self, count: usize) -> Result<()> {
        self.strips_done += count;
        let end = match self.strips_done * self.strip_height {
            end if end < self.height => end - usize::from(self.looks_ahead),
            _ => self.height,
        };
        if self.raw.is_some() {
            self.rows_done = end;
            return self.copy_planes();
        }
        let end = end.min(self.rows.end);
        self.rows_done = self.rows_done.max(self.rows.start);
        if self.rows_done < end {
            self.planes.iter_mut().for_each(Plane::fill_margins);
        }
        while self.rows_done < end {
            self.convert_row(self.rows_done)?;
            self.rows_done += 1;
        }
        Ok(())
    }

    /// Whether every row has been written.
    /// Copies the rows of each plane that the strips done have completed.
    fn copy_planes(&mut self) -> Result<()> {
        let Some((strides, rows_done)) = &mut self.raw else {
            return Ok(());
        };
        let mut start = 0;
        for ((plane, &stride), done) in self.planes.iter().zip(*strides).zip(rows_done) {
            let end = (self.strips_done * plane.strip_height).min(plane.height);
            for y in *done..end {
                let from = plane.row(y, 0).get(..plane.width).ok_or(Error::Internal)?;
                let at = start + y * stride;
                let to = self.target.pixels.get_mut(at..at + plane.width);
                to.ok_or(Error::Internal)?.copy_from_slice(from);
            }
            *done = end;
            start += stride * plane.height;
        }
        Ok(())
    }

    /// Whether every row has been written: the last of the crop, with one.
    pub(crate) fn is_complete(&self) -> bool {
        self.rows_done >= self.rows.end
    }

    fn convert_row(&mut self, y: usize) -> Result<()> {
        let Target {
            pixels,
            stride,
            format,
        } = &mut self.target;
        let columns = self.columns.clone();
        let len = columns.len() * format.bytes_per_pixel();
        let start = (y - self.rows.start) * *stride;
        let out = pixels.get_mut(start..start + len).ok_or(Error::Internal)?;
        let format = *format;
        let max = self.max;
        fn row<'p, S: Sample>(
            plane: &'p mut Plane<S>,
            y: usize,
            columns: &Range<usize>,
        ) -> Result<&'p [S]> {
            let row = plane.full_row(y, columns.clone()).get(..columns.len());
            row.ok_or(Error::Internal)
        }
        match (self.color_space, self.planes.as_mut_slice()) {
            (ColorSpace::Gray, [gray]) => S::gray(row(gray, y, &columns)?, out, format, max),
            (ColorSpace::Rgb, [r, g, b]) => S::rgb(
                row(r, y, &columns)?,
                row(g, y, &columns)?,
                row(b, y, &columns)?,
                out,
                format,
                max,
            ),
            (ColorSpace::Ycc, [luma, _, _]) if format == PixelFormat::Gray => {
                S::gray(row(luma, y, &columns)?, out, format, max);
            }
            (ColorSpace::Ycc, [luma, cb, cr]) => {
                if S::fused(
                    row(luma, y, &columns)?,
                    cb,
                    cr,
                    y,
                    columns.start,
                    out,
                    format,
                ) {
                    return Ok(());
                }
                S::ycc(
                    row(luma, y, &columns)?,
                    row(cb, y, &columns)?,
                    row(cr, y, &columns)?,
                    out,
                    format,
                    max,
                    self.bounded,
                );
            }
            (ColorSpace::Cmyk, [c, m, yellow, k]) => {
                S::cmyk(
                    [
                        row(c, y, &columns)?,
                        row(m, y, &columns)?,
                        row(yellow, y, &columns)?,
                        row(k, y, &columns)?,
                    ],
                    out,
                    format,
                );
            }
            (ColorSpace::Ycck, [luma, cb, cr, k]) => {
                S::ycck(
                    [
                        row(luma, y, &columns)?,
                        row(cb, y, &columns)?,
                        row(cr, y, &columns)?,
                        row(k, y, &columns)?,
                    ],
                    out,
                    format,
                );
            }
            _ => return Err(Error::Internal),
        }
        Ok(())
    }
}
