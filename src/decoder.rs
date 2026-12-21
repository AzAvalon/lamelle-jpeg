//! The decoder: tables and buffers kept from one image to the next.

use crate::coefficients::block::Block;
use crate::coefficients::{FrameDecoder, Scratch};
use crate::header::Header;
#[cfg(test)]
use crate::header::{Coding, ColorCoding};
use crate::options::{DecodeOptions, PixelFormat, Rect};
use crate::output::{Output, Sample, Target};
use crate::slices::fill_up;
use crate::syntax::frame::{ColorSpace, Frame, Process};
use crate::syntax::segments::Segments;
use crate::syntax::tables::Tables;
use crate::{Error, Result};

/// Decodes JPEG images into buffers of the caller. One decoder serves many images in turn (the
/// tiles of a slide): it keeps the tables of a table-specification stream, and its buffers, so
/// that decoding allocates nothing once an image of the same layout has been decoded.
///
/// A `Decoder` is `Send` and `Sync`; give each thread its own.
#[derive(Default)]
pub struct Decoder {
    tables: Tables,
    scratch: Scratch,
    /// The 8-bit pixels of an 8-bit image that [`Decoder::decode_into_u16`] widens.
    widening: Vec<u8>,
}

impl Default for Tables {
    fn default() -> Self {
        Self::EMPTY
    }
}

/// The header of `data`, read as far as the first scan, and its segments at that point.
fn read<'a>(data: &'a [u8], tables: &Tables) -> Result<(Header, FrameDecoder<'a>)> {
    let mut segments = Segments::new(data, tables)?;
    let frame = segments.read_frame()?;
    let first_scan = segments.next_scan(&frame)?.ok_or(Error::MissingScan)?;
    let header = Header::new(
        &frame,
        segments.color_space(&frame, Default::default()),
        segments.tables.restart_interval,
        segments.color_markers(),
    );
    let frame_decoder = FrameDecoder {
        segments,
        frame,
        first_scan,
        strict: true,
    };
    Ok((header, frame_decoder))
}

/// Where the samples go: pixels, or the planes of the components as decoded.
enum Destination<'o, S> {
    Pixels(Target<'o, S>),
    /// The buffer, and the stride of each plane, which follow each other.
    Planes(&'o mut [S], &'o [usize]),
}

impl<S> Destination<'_, S> {
    fn room(&self) -> Room<'_> {
        match self {
            Self::Pixels(target) => Room::Pixels {
                len: target.pixels.len(),
                stride: target.stride,
                format: target.format,
            },
            Self::Planes(out, strides) => Room::Planes {
                len: out.len(),
                strides,
            },
        }
    }
}

/// What the checks of a decode see of its destination: how many samples its buffer has, and how
/// they are laid out.
#[derive(Clone, Copy)]
enum Room<'o> {
    /// Rows of pixels of `format`, `stride` samples apart.
    Pixels {
        len: usize,
        stride: usize,
        format: PixelFormat,
    },
    /// Planes, the rows of each `strides` samples apart.
    Planes { len: usize, strides: &'o [usize] },
}

/// A decode that its checks admitted ([`Decoder::admit`]): the header, the frame ready to decode,
/// and how to decode it. Nothing is allocated for it yet.
struct Admitted<'a> {
    header: Header,
    frame_decoder: FrameDecoder<'a>,
    color_space: ColorSpace,
    eighths: u8,
    rect: Rect,
}

/// The rectangle of the scaled image that `options` decode: the whole image, or its crop
/// ([`Header::cropped_rect`]).
fn decoded_rect(header: &Header, options: &DecodeOptions) -> Result<Rect> {
    let eighths = options.scale_eighths;
    match options.crop {
        Some(crop) => header.cropped_rect(eighths, crop).ok_or(Error::InvalidCrop),
        None => {
            let (width, height) = header.scaled_size(eighths);
            Ok(Rect::new(0, 0, width, height))
        }
    }
}

/// A bound of the bytes that decoding `frame` allocates, samples of `sample_bytes`.
fn working_memory(frame: &Frame, is_only_scan: bool, sample_bytes: u64) -> u64 {
    let mcus = frame.size_in_mcus();
    let (wide, high) = (mcus.wide as u64, mcus.high as u64);
    let block = frame.block_size() as u64;
    let mut total: u64 = 0;
    for component in frame.components() {
        let (h, v) = (component.h as u64, component.v as u64);
        // a strip of rows, its margins, the row above, and a row upsampled
        let row = (wide * h * block + 64).saturating_mul(sample_bytes);
        total = total.saturating_add(row.saturating_mul(v * block + 3));
        if !is_only_scan {
            let units = (wide * h).saturating_mul(high * v);
            let unit_bytes = match frame.process {
                // the samples of the whole frame
                Process::Lossless => sample_bytes,
                // a block and its nonzero mask
                _ => size_of::<Block>() as u64 + 8,
            };
            total = total.saturating_add(units.saturating_mul(unit_bytes));
        }
    }
    total
}

impl Decoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Takes the quantization and Huffman tables of a table-specification ("abbreviated") stream:
    /// SOI, DQT and DHT segments, EOI, as TIFF's JPEGTABLES holds them. Every image decoded
    /// afterwards starts with these tables, and may redefine some. They replace those of an
    /// earlier call.
    pub fn set_tables(&mut self, stream: &[u8]) -> Result<()> {
        self.tables = Segments::new(stream, &Tables::EMPTY)?.read_tables_only()?;
        Ok(())
    }

    /// Forgets the tables of [`Self::set_tables`].
    pub fn clear_tables(&mut self) {
        self.tables = Tables::EMPTY;
    }

    /// Reads the headers of `data` up to its first scan, without decoding or allocating: the
    /// size, components, sampling, precision, colour markers, coding and restart interval.
    pub fn read_header(&self, data: &[u8]) -> Result<Header> {
        read(data, &self.tables).map(|(header, _)| header)
    }

    /// Decodes `data`, an image of 8 bits a sample at most, into `out`: the rows of the image,
    /// scaled as `options` says ([`Header::scaled_size`]), `stride` bytes apart, each
    /// `width * bytes_per_pixel` long. The bytes between rows are left as they are. Returns the
    /// header of the image.
    ///
    /// With a crop ([`DecodeOptions::with_crop`]), the rows are those of the rectangle that
    /// [`Header::cropped_rect`] gives, its first pixel at the start of `out`.
    pub fn decode_into(
        &mut self,
        data: &[u8],
        options: &DecodeOptions,
        out: &mut [u8],
        stride: usize,
    ) -> Result<Header> {
        let target = Target {
            pixels: out,
            stride,
            format: options.format,
        };
        self.decode(data, options, Destination::Pixels(target))
    }

    /// [`Self::decode_into`] into `u16` samples, for an image of any precision. `stride` counts
    /// samples.
    ///
    /// The samples are in the image's own range, not scaled to 16 bits: from 0 to `2^precision
    /// - 1`, so 0 to 4095 for a 12-bit image, as libjpeg-turbo's `tj3Decompress12()` and
    /// `tj3Decompress16()` give them; alpha is that largest value.
    ///
    /// An image of 8 bits at most gives the samples of [`Self::decode_into`] (0 to 255) widened to
    /// `u16`, at every scale and in every format that `decode_into` takes: it is decoded as 8
    /// bits, into a buffer that the decoder keeps with its other buffers
    /// ([`Self::retained_bytes`]), and its rows are widened. That buffer is allocated once the
    /// decode passes the checks of `decode_into` (on `out`): a decode that they refuse gives the
    /// same error, and does not allocate it. An image of more than 8 bits (12-bit DCT images,
    /// baseline, extended or progressive, and lossless images of 9 to 16 bits) is decoded at full
    /// size only (a scale of a 12-bit DCT image gives [`Error::Unsupported`]; a lossless image
    /// keeps its size whatever the scale). [`Header::precision`] still tells the precision.
    pub fn decode_into_u16(
        &mut self,
        data: &[u8],
        options: &DecodeOptions,
        out: &mut [u16],
        stride: usize,
    ) -> Result<Header> {
        let header = self.read_header(data)?;
        let target = Target {
            pixels: out,
            stride,
            format: options.format,
        };
        if !header.is_wide() {
            return self.decode_widened(data, options, target);
        }
        self.decode(data, options, Destination::Pixels(target))
    }

    /// An image of 8 bits at most into `target`: decoded as 8 bits into `self.widening`, then
    /// widened.
    fn decode_widened(
        &mut self,
        data: &[u8],
        options: &DecodeOptions,
        target: Target<'_, u16>,
    ) -> Result<Header> {
        let mut pixels = core::mem::take(&mut self.widening);
        let result = self.widen_with_scratch(data, options, target, &mut pixels);
        self.widening = pixels;
        self.trim(options, result.is_err());
        result
    }

    /// [`Self::decode_widened`] with `pixels` for the 8-bit samples: admitted into the caller's
    /// buffer, as [`Self::decode_into`] would admit it, before `pixels` grows.
    fn widen_with_scratch(
        &mut self,
        data: &[u8],
        options: &DecodeOptions,
        target: Target<'_, u16>,
        pixels: &mut Vec<u8>,
    ) -> Result<Header> {
        let room = Room::Pixels {
            len: target.pixels.len(),
            stride: target.stride,
            format: target.format,
        };
        let admitted = self.admit::<u8>(data, options, room)?;
        let Rect { width, height, .. } = admitted.rect;
        // the rows packed: no larger than `target`, whose room was checked
        let row = width as usize * target.format.bytes_per_pixel();
        pixels.clear();
        fill_up(pixels, row * height as usize, 0)?;
        let narrow = Target {
            pixels,
            stride: row,
            format: target.format,
        };
        let header = self.decode_admitted(admitted, options, Destination::Pixels(narrow))?;
        for (from, to) in pixels
            .chunks_exact(row)
            .zip(target.pixels.chunks_mut(target.stride))
        {
            for (to, &from) in to.iter_mut().zip(from) {
                *to = u16::from(from);
            }
        }
        Ok(header)
    }

    /// Decodes `data` (8 bits a sample at most) into the planes of its components as coded,
    /// without upsampling or colour conversion: YCbCr stays YCbCr, RGB stays RGB, each
    /// component at its own size ([`Header::plane_size`]), as libjpeg's `jpeg_read_raw_data()`
    /// and TurboJPEG's `tj3DecompressToYUV8()` give them. The planes follow each other in `out`:
    /// plane `i` has rows `strides[i]` bytes apart, as many as its height, the next plane starts
    /// after its last row. Full size only, and not cropped; `options.format` is not used.
    pub fn decode_planes_into(
        &mut self,
        data: &[u8],
        options: &DecodeOptions,
        out: &mut [u8],
        strides: &[usize],
    ) -> Result<Header> {
        self.decode(data, options, Destination::Planes(out, strides))
    }

    /// Frees the buffers kept from earlier images. The next decode allocates again. The tables
    /// of [`Self::set_tables`] stay.
    pub fn shrink(&mut self) {
        self.scratch.release();
        self.widening = Vec::new();
    }

    /// Bytes of working memory kept for the next image, as of the last one, by capacity.
    #[must_use]
    pub fn retained_bytes(&self) -> usize {
        self.scratch
            .retained_bytes()
            .saturating_add(self.widening.capacity())
    }

    /// Frees the buffers if the decode failed or they are over `options.limits.max_retained`: a
    /// capacity check, nothing more, on the way out.
    fn trim(&mut self, options: &DecodeOptions, failed: bool) {
        let cap = usize::try_from(options.limits.max_retained).unwrap_or(usize::MAX);
        if failed || self.retained_bytes() > cap {
            self.shrink();
        }
    }

    fn decode<S: Sample>(
        &mut self,
        data: &[u8],
        options: &DecodeOptions,
        destination: Destination<'_, S>,
    ) -> Result<Header> {
        let result = self.decode_with_scratch(data, options, destination);
        self.trim(options, result.is_err());
        result
    }

    fn decode_with_scratch<S: Sample>(
        &mut self,
        data: &[u8],
        options: &DecodeOptions,
        destination: Destination<'_, S>,
    ) -> Result<Header> {
        let admitted = self.admit::<S>(data, options, destination.room())?;
        self.decode_admitted(admitted, options, destination)
    }

    /// Reads the headers of `data` and checks all that decoding it into `room` as samples `S`
    /// depends on, before anything is allocated for it: the sample type, the frame against
    /// `max_frame` and the limits, the mode, the room of the buffer, the working memory and, in
    /// strict decoding, enough scan data.
    fn admit<'a, S: Sample>(
        &self,
        data: &'a [u8],
        options: &DecodeOptions,
        room: Room<'_>,
    ) -> Result<Admitted<'a>> {
        let (header, mut frame_decoder) = read(data, &self.tables)?;
        frame_decoder.strict = options.strict;
        if header.is_wide() != S::IS_WIDE {
            return Err(Error::WrongSampleType);
        }
        if let Some((width, height)) = options.max_frame
            && (header.width > width || header.height > height)
        {
            return Err(Error::FrameTooLarge);
        }
        if u64::from(header.width) * u64::from(header.height) > options.limits.max_pixels {
            return Err(Error::LimitExceeded);
        }
        let frame = &mut frame_decoder.frame;
        let color_space = frame_decoder
            .segments
            .color_space(frame, options.color_transform);
        let is_lossless = frame.process == Process::Lossless;
        let is_raw = matches!(room, Room::Planes { .. });
        let needs_conversion = !is_raw
            && !matches!(
                color_space,
                ColorSpace::Rgb | ColorSpace::Cmyk | ColorSpace::Gray
            );
        let cmyk_to_gray = options.format == PixelFormat::Gray
            && matches!(color_space, ColorSpace::Cmyk | ColorSpace::Ycck);
        let eighths = options.scale_eighths.clamp(1, 8);
        let is_cropped = options.crop.is_some();
        if is_lossless && (frame.is_arithmetic || needs_conversion || is_cropped)
            || is_raw && is_cropped
            || !is_raw && cmyk_to_gray
            || (S::IS_WIDE || is_raw) && eighths != 8 && !is_lossless
            || S::IS_WIDE && matches!(color_space, ColorSpace::Cmyk | ColorSpace::Ycck)
        {
            return Err(Error::Unsupported);
        }

        let rect = decoded_rect(&header, options)?;
        let (width, height) = (rect.width, rect.height);
        match room {
            Room::Pixels {
                len: available,
                stride,
                format,
            } => {
                let row_len = (width as usize).checked_mul(format.bytes_per_pixel());
                let row_len = row_len
                    .filter(|&len| len <= stride)
                    .ok_or(Error::InvalidBufferSize)?;
                let needed = (height as usize - 1)
                    .checked_mul(stride)
                    .and_then(|it| it.checked_add(row_len));
                if needed.is_none_or(|needed| needed > available) {
                    return Err(Error::InvalidBufferSize);
                }
            }
            Room::Planes {
                len: available,
                strides,
            } => {
                if strides.len() != usize::from(header.components) {
                    return Err(Error::InvalidBufferSize);
                }
                let mut needed: usize = 0;
                for (index, &stride) in strides.iter().enumerate() {
                    let (w, h) = header.plane_size(index).ok_or(Error::Internal)?;
                    if (w as usize) > stride {
                        return Err(Error::InvalidBufferSize);
                    }
                    let len = stride.checked_mul(h as usize);
                    needed = len
                        .and_then(|len| needed.checked_add(len))
                        .ok_or(Error::InvalidBufferSize)?;
                }
                if needed > available {
                    return Err(Error::InvalidBufferSize);
                }
            }
        }

        let is_only_scan = frame.process != Process::Progressive
            && frame_decoder.first_scan.components().len() == frame.components().len();
        let memory = working_memory(frame, is_only_scan, size_of::<S>() as u64);
        if memory > options.limits.max_memory {
            return Err(Error::LimitExceeded);
        }
        // Each block of a Huffman-coded scan takes a bit at least: a scan that would need more
        // data than the file has is refused before the coefficients of the frame are allocated.
        if options.strict && !is_only_scan && !frame.is_arithmetic {
            let first_scan = frame_decoder.first_scan.components().iter();
            let blocks = first_scan.fold(0u64, |sum, it| {
                let component = frame.components().get(usize::from(it.index));
                let grid = component.map(|it| frame.size_in_blocks(*it));
                sum + grid.map_or(0, |it| it.wide as u64 * it.high as u64)
            });
            let bits = (frame_decoder.segments.input.len_left() as u64).saturating_mul(8);
            if bits < blocks {
                return Err(Error::TruncatedData);
            }
        }
        if is_only_scan {
            frame.ignore_lone_sampling();
        }
        Ok(Admitted {
            header,
            frame_decoder,
            color_space,
            eighths,
            rect,
        })
    }

    /// Decodes what [`Self::admit`] admitted into `destination`, the room it checked.
    fn decode_admitted<S: Sample>(
        &mut self,
        admitted: Admitted<'_>,
        options: &DecodeOptions,
        destination: Destination<'_, S>,
    ) -> Result<Header> {
        let Admitted {
            header,
            frame_decoder,
            color_space,
            eighths,
            rect,
        } = admitted;
        let frame = &frame_decoder.frame;
        let planes = core::mem::take(S::planes(&mut self.scratch));
        let mut output = match destination {
            Destination::Pixels(target) => {
                let crop = options.crop.map(|_| rect);
                Output::new(frame, color_space, eighths, planes, target, None, crop)?
            }
            Destination::Planes(out, strides) => {
                let target = Target {
                    pixels: out,
                    stride: 0,
                    format: options.format,
                };
                Output::new(
                    frame,
                    color_space,
                    eighths,
                    planes,
                    target,
                    Some(strides),
                    None,
                )?
            }
        };
        let result = frame_decoder.decode(&mut output, &mut self.scratch);
        *S::planes(&mut self.scratch) = output.into_planes();
        result.map(|()| header)
    }
}

#[cfg(test)]
mod tests;
