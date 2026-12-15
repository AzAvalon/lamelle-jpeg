//! Entry points of the fuzz targets (`fuzz/`), behind the feature `fuzzing`: not part of the API.
//! Each takes any bytes and ends in an image or an error. A panic, or the error `Internal`
//! (which the code rules out), is a bug: it panics here so that the fuzzer reports it.
#![allow(clippy::panic, reason = "a fuzz target reports a bug by panicking")]

use crate::coefficients::block::Block;
use crate::{
    ColorTransform, DecodeOptions, Decoder, Error, Header, Limits, PixelFormat, Rect, Result,
};
use core::cell::Cell;

/// The largest dequantized coefficient (in magnitude) that a JPEG encoder of 8-bit samples can
/// write: the transform of 8-bit samples is at most 1024 in magnitude (scaled by 8), and rounding
/// to a quantization step adds at most half a step (127 for the largest step, 255): 1151 in all.
/// Beyond it, the pixels follow Bun's rule (the same on every processor), not libjpeg-turbo's,
/// whose own results differ between its C and vector code there.
pub const IN_RANGE: i32 = 1151;

std::thread_local! {
    static LARGEST: Cell<i32> = const { Cell::new(0) };
}

/// Notes the largest dequantized coefficient of `blocks`.
pub(crate) fn record_coefficients(blocks: &[Block], quant: &Block) {
    let mut largest = LARGEST.get();
    for block in blocks {
        for (&coef, &step) in block.0.iter().zip(&quant.0) {
            largest = largest.max((i32::from(coef) * i32::from(step)).abs());
        }
    }
    LARGEST.set(largest);
}

/// The largest dequantized coefficient (in magnitude) of the decodes since the last call.
pub fn take_largest_coefficient() -> i32 {
    LARGEST.replace(0)
}

/// Every instruction set of this processor, by name (`scalar` first).
pub fn instruction_sets() -> Vec<&'static str> {
    #[cfg(feature = "simd")]
    return crate::simd::available_isas();
    #[cfg(not(feature = "simd"))]
    vec!["scalar"]
}

/// Runs `run` with the instruction set `name` on this thread.
pub fn with_instruction_set<T>(name: &str, run: impl FnOnce() -> T) -> T {
    #[cfg(feature = "simd")]
    return crate::simd::with_isa(name, run);
    #[cfg(not(feature = "simd"))]
    {
        let _ = name;
        run()
    }
}

/// Decodes `data` at every instruction set and panics unless they all give the same result.
pub fn decode_on_every_isa(data: &[u8], options: &DecodeOptions) -> Option<Result<Vec<u8>, Error>> {
    let mut first: Option<Option<Result<Vec<u8>, Error>>> = None;
    for isa in instruction_sets() {
        let result = with_instruction_set(isa, || decode_with(&mut Decoder::new(), data, options));
        match &first {
            None => first = Some(result),
            Some(expected) if *expected != result => panic!("{isa} gives other pixels than scalar"),
            Some(_) => {}
        }
    }
    first.flatten()
}

/// The largest image the targets decode. A larger one is only refused: by `max_frame`, as a
/// caller that knows the size of its tiles would refuse it, then by the limits or the size of
/// the buffer, before anything is allocated.
const MAX_PIXELS: u64 = 1 << 22;
/// A side of [`MAX_PIXELS`].
const MAX_SIDE: u32 = 1 << 11;
/// The memory of a decode: a progressive frame of [`MAX_PIXELS`] takes less than half of it, one
/// of 64 times as many pixels (scaled by 1/8) is refused.
const MAX_MEMORY: u64 = 1 << 26;
/// Samples between the rows of the image, which decoding leaves as they are.
const GAP: usize = 5;

/// The options a mode byte picks: format (bits 0 and 1: RGB, RGBA, gray, BGRA), scale (bits 2 to 4), colour
/// transform (bits 5 and 6; 3 asks for the planes, [`wants_planes`]) and lenient decoding (bit 7).
pub fn options(mode: u8) -> DecodeOptions {
    let format = match mode & 3 {
        0 => PixelFormat::Rgb,
        1 => PixelFormat::Rgba,
        2 => PixelFormat::Gray,
        _ => PixelFormat::Bgra,
    };
    let transform = match mode >> 5 & 3 {
        1 => ColorTransform::None,
        2 => ColorTransform::YCbCr,
        _ => ColorTransform::Auto,
    };
    DecodeOptions::new(format)
        .with_scale((mode >> 2 & 7) + 1)
        .with_color_transform(transform)
        .with_strict(mode & 0x80 == 0)
        .with_limits(Limits::default().with_max_memory(MAX_MEMORY))
}

/// Whether a mode byte asks for the planes of the components ([`Decoder::decode_planes_into`]).
pub fn wants_planes(mode: u8) -> bool {
    mode >> 5 & 3 == 3
}

/// Decodes `data` with `decoder`; `None` if its frame is too large to try, once it is refused. An
/// image of more than 8 bits gives its samples little-endian ([`Decoder::decode_into_u16`]); one
/// of 8 bits at most is decoded by `decode_into_u16` too, which must give the same samples,
/// widened, and be refused alike. The rows are a few samples apart in the buffer, and given
/// without the gaps.
pub fn decode_with(
    decoder: &mut Decoder,
    data: &[u8],
    options: &DecodeOptions,
) -> Option<Result<Vec<u8>, Error>> {
    let header = match decoder.read_header(data) {
        Ok(header) => header,
        Err(error) => return Some(Err(checked(error))),
    };
    let (width, height) = header.scaled_size(options.scale_eighths);
    if u64::from(width) * u64::from(height) > MAX_PIXELS {
        refuse_without_buffer(&header, options, None, |options| {
            if header.is_wide() {
                decoder.decode_into_u16(data, options, &mut [], 0)
            } else {
                decoder.decode_into(data, options, &mut [], 0)
            }
        });
        if !header.is_wide() {
            refuse_without_buffer(&header, options, None, |options| {
                decoder.decode_into_u16(data, options, &mut [], 0)
            });
        }
        return None;
    }
    let row = width as usize * options.format.bytes_per_pixel();
    let height = height as usize;
    let result = if header.is_wide() {
        let run = |out: &mut [u16], stride| decoder.decode_into_u16(data, options, out, stride);
        let result = decode_rows(row, height, 0xA5A5, run);
        result.map(|out| out.iter().flat_map(|it| it.to_le_bytes()).collect())
    } else {
        let run = |out: &mut [u8], stride| decoder.decode_into(data, options, out, stride);
        let result = decode_rows(row, height, 0xA5, run);
        // an 8-bit image through `decode_into_u16`: the same samples, widened
        let run = |out: &mut [u16], stride| decoder.decode_into_u16(data, options, out, stride);
        match (&result, decode_rows(row, height, 0xA5A5, run)) {
            (Ok(narrow), Ok(wide)) => assert!(
                narrow.iter().zip(&wide).all(|(&n, &w)| u16::from(n) == w),
                "decode_into_u16 gives other samples than decode_into"
            ),
            (Err(a), Err(b)) => assert_eq!(*a, b, "the two decodes fail differently"),
            _ => panic!("decode_into and decode_into_u16 do not both succeed or fail"),
        }
        result
    };
    Some(result.map_err(checked))
}

/// Runs `decode` on rows of `row` samples, [`GAP`] apart, which start as `fill`: panics if a
/// sample between them changes. Returns the rows, back to back.
fn decode_rows<S: Copy + PartialEq>(
    row: usize,
    height: usize,
    fill: S,
    decode: impl FnOnce(&mut [S], usize) -> Result<Header>,
) -> Result<Vec<S>> {
    let stride = row + GAP;
    // No gap after the last row: the buffer is as small as it may be.
    let mut out = vec![fill; (stride * height).saturating_sub(GAP)];
    let result = decode(&mut out, stride);
    let rows = out.chunks(stride);
    if rows
        .clone()
        .any(|it| it.iter().skip(row).any(|&sample| sample != fill))
    {
        panic!("a decode wrote between the rows");
    }
    result.map(|_| rows.flat_map(|it| it.iter().take(row)).copied().collect())
}

/// A frame over [`MAX_PIXELS`] is refused, each time with its own error: larger than
/// `max_frame`, over the limit of pixels, and with no buffer (unless it is not supported, which
/// is found first). `first` is an error that comes before all of these.
fn refuse_without_buffer(
    header: &Header,
    options: &DecodeOptions,
    first: Option<Error>,
    mut decode: impl FnMut(&DecodeOptions) -> Result<Header>,
) {
    let small_frame = options.with_max_frame(MAX_SIDE, MAX_SIDE);
    let few_pixels = options.with_limits(options.limits.with_max_pixels(MAX_PIXELS));
    for (options, refusal) in [
        (&small_frame, Error::FrameTooLarge),
        (&few_pixels, Error::LimitExceeded),
        (options, Error::InvalidBufferSize),
    ] {
        let (width, height) = (header.width, header.height);
        let error = match decode(options) {
            Ok(_) => panic!("decoded a frame of {width}x{height} into no buffer"),
            Err(error) => checked(error),
        };
        let expected = first.unwrap_or(refusal);
        let unsupported =
            first.is_none() && refusal == Error::InvalidBufferSize && error == Error::Unsupported;
        if error != expected && !unsupported {
            panic!("refused a frame of {width}x{height} with {error:?}, not {expected:?}");
        }
    }
}

/// The planes of `data` ([`Decoder::decode_planes_into`]), each row as wide as the plane; `None`
/// if its frame is too large to try, once it is refused. The rows are a few samples apart in the
/// buffer, and given without the gaps.
pub fn decode_planes_with(
    decoder: &mut Decoder,
    data: &[u8],
    options: &DecodeOptions,
) -> Option<Result<Vec<u8>, Error>> {
    let header = match decoder.read_header(data) {
        Ok(header) => header,
        Err(error) => return Some(Err(checked(error))),
    };
    if u64::from(header.width) * u64::from(header.height) > MAX_PIXELS {
        let first = header.is_wide().then_some(Error::WrongSampleType);
        refuse_without_buffer(&header, options, first, |options| {
            decoder.decode_planes_into(data, options, &mut [], &[])
        });
        return None;
    }
    let (mut sizes, mut strides, mut len) = ([(0, 0); 4], [0; 4], 0);
    let components = usize::from(header.components);
    for (index, (size, stride)) in sizes.iter_mut().zip(&mut strides).enumerate() {
        if index == components {
            break;
        }
        let (width, height) = header.plane_size(index)?;
        *size = (width as usize, height as usize);
        *stride = size.0 + GAP;
        len += *stride * size.1;
    }
    let (sizes, strides) = (sizes.get(..components)?, strides.get(..components)?);
    let mut out = vec![0xA5; len];
    let result = decoder.decode_planes_into(data, options, &mut out, strides);
    let mut rows = Vec::new();
    let mut planes = out.as_slice();
    for (&(width, height), &stride) in sizes.iter().zip(strides) {
        let (plane, rest) = planes.split_at(stride * height);
        for row in plane.chunks(stride) {
            if row.iter().skip(width).any(|&sample| sample != 0xA5) {
                panic!("a decode wrote between the rows of a plane");
            }
            rows.extend_from_slice(row.get(..width)?);
        }
        planes = rest;
    }
    Some(result.map(|_| rows).map_err(checked))
}

/// The headers alone: what they say holds together, and a decode that succeeds read them too.
pub fn header(data: &[u8]) {
    let Some((&mode, stream)) = data.split_first() else {
        return;
    };
    let mut decoder = Decoder::new();
    let Ok(header) = decoder.read_header(stream) else {
        if let Some(Ok(_)) = decode_with(&mut decoder, stream, &options(mode)) {
            panic!("decoded a file whose headers it refuses");
        }
        return;
    };
    assert!(header.width > 0 && header.height > 0 && header.components > 0);
    assert!(header.precision >= 2 && header.precision <= 16);
    for index in 0..usize::from(header.components) {
        let (width, height) = header.plane_size(index).unwrap_or_default();
        assert!(width > 0 && width <= header.width && height > 0 && height <= header.height);
    }
    for eighths in 0..=9 {
        let (width, height) = header.scaled_size(eighths);
        assert!(width > 0 && width <= header.width && height > 0 && height <= header.height);
    }
}

fn checked(error: Error) -> Error {
    if error == Error::Internal {
        panic!("Error::Internal: the code was meant to rule this out");
    }
    error
}

/// A small progressive 4:2:0 image (24 by 16, optimized tables) that another is decoded after.
const OTHER: &[u8] = &[
    0xFF, 0xD8, 0xFF, 0xDB, 0x00, 0x43, 0x00, 0x14, 0x0E, 0x0F, 0x12, 0x0F, 0x0D, 0x14, 0x12, 0x10,
    0x12, 0x17, 0x15, 0x14, 0x18, 0x1E, 0x32, 0x21, 0x1E, 0x1C, 0x1C, 0x1E, 0x3D, 0x2C, 0x2E, 0x24,
    0x32, 0x49, 0x40, 0x4C, 0x4B, 0x47, 0x40, 0x46, 0x45, 0x50, 0x5A, 0x73, 0x62, 0x50, 0x55, 0x6D,
    0x56, 0x45, 0x46, 0x64, 0x88, 0x65, 0x6D, 0x77, 0x7B, 0x81, 0x82, 0x81, 0x4E, 0x60, 0x8D, 0x97,
    0x8C, 0x7D, 0x96, 0x73, 0x7E, 0x81, 0x7C, 0xFF, 0xDB, 0x00, 0x43, 0x01, 0x15, 0x17, 0x17, 0x1E,
    0x1A, 0x1E, 0x3B, 0x21, 0x21, 0x3B, 0x7C, 0x53, 0x46, 0x53, 0x7C, 0x7C, 0x7C, 0x7C, 0x7C, 0x7C,
    0x7C, 0x7C, 0x7C, 0x7C, 0x7C, 0x7C, 0x7C, 0x7C, 0x7C, 0x7C, 0x7C, 0x7C, 0x7C, 0x7C, 0x7C, 0x7C,
    0x7C, 0x7C, 0x7C, 0x7C, 0x7C, 0x7C, 0x7C, 0x7C, 0x7C, 0x7C, 0x7C, 0x7C, 0x7C, 0x7C, 0x7C, 0x7C,
    0x7C, 0x7C, 0x7C, 0x7C, 0x7C, 0x7C, 0x7C, 0x7C, 0x7C, 0x7C, 0x7C, 0x7C, 0xFF, 0xC2, 0x00, 0x11,
    0x08, 0x00, 0x10, 0x00, 0x18, 0x03, 0x01, 0x22, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x01, 0xFF,
    0xC4, 0x00, 0x16, 0x00, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x01, 0xFF, 0xC4, 0x00, 0x15, 0x01, 0x01, 0x01, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0xFF, 0xDA,
    0x00, 0x0C, 0x03, 0x01, 0x00, 0x02, 0x10, 0x03, 0x10, 0x00, 0x00, 0x01, 0xC5, 0x01, 0xC2, 0x8F,
    0xFF, 0xC4, 0x00, 0x18, 0x10, 0x00, 0x03, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x41, 0x11, 0x21, 0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01,
    0x00, 0x01, 0x05, 0x02, 0xE6, 0xCA, 0x31, 0x36, 0x7F, 0xFF, 0xC4, 0x00, 0x15, 0x11, 0x01, 0x01,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x11,
    0xFF, 0xDA, 0x00, 0x08, 0x01, 0x03, 0x01, 0x01, 0x3F, 0x01, 0x47, 0xFF, 0xC4, 0x00, 0x15, 0x11,
    0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x11, 0x00, 0xFF, 0xDA, 0x00, 0x08, 0x01, 0x02, 0x01, 0x01, 0x3F, 0x01, 0x58, 0x6F, 0xFF, 0xC4,
    0x00, 0x14, 0x10, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x20, 0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x06, 0x3F, 0x02, 0x5F, 0xFF,
    0xC4, 0x00, 0x1A, 0x10, 0x01, 0x00, 0x02, 0x03, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x11, 0x21, 0x41, 0x71, 0x51, 0xFF, 0xDA, 0x00, 0x08, 0x01,
    0x01, 0x00, 0x01, 0x3F, 0x21, 0x68, 0xAA, 0x5F, 0xB8, 0x0A, 0x0D, 0x4A, 0xAD, 0x76, 0x27, 0x46,
    0x27, 0x04, 0xFF, 0xDA, 0x00, 0x0C, 0x03, 0x01, 0x00, 0x02, 0x00, 0x03, 0x00, 0x00, 0x00, 0x10,
    0xB4, 0x3F, 0xFF, 0xC4, 0x00, 0x17, 0x11, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x11, 0x41, 0xFF, 0xDA, 0x00, 0x08, 0x01,
    0x03, 0x01, 0x01, 0x3F, 0x10, 0xC1, 0x05, 0x23, 0x7C, 0xBF, 0xFF, 0xC4, 0x00, 0x18, 0x11, 0x01,
    0x01, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
    0x00, 0x11, 0x21, 0x31, 0xFF, 0xDA, 0x00, 0x08, 0x01, 0x02, 0x01, 0x01, 0x3F, 0x10, 0x12, 0xD4,
    0xB5, 0xDC, 0x5F, 0xFF, 0xC4, 0x00, 0x19, 0x10, 0x01, 0x00, 0x03, 0x01, 0x01, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x11, 0x21, 0x41, 0x31, 0xFF, 0xDA,
    0x00, 0x08, 0x01, 0x01, 0x00, 0x01, 0x3F, 0x10, 0x62, 0x14, 0x47, 0x6A, 0x03, 0x46, 0x2F, 0x42,
    0x39, 0x2C, 0xA4, 0x71, 0xBD, 0x10, 0x84, 0xD5, 0x70, 0x9E, 0x07, 0xA9, 0xFF, 0xD9,
];

/// A mode byte, then a JPEG stream. A decoder that has decoded another image first, with other
/// options, gives the same result as a new one.
pub fn decode(data: &[u8]) {
    let Some((&mode, stream)) = data.split_first() else {
        return;
    };
    let run = |decoder: &mut Decoder| {
        if wants_planes(mode) {
            decode_planes_with(decoder, stream, &options(mode))
        } else {
            decode_with(decoder, stream, &options(mode))
        }
    };
    let fresh = run(&mut Decoder::new());
    let mut used = Decoder::new();
    let other = options(mode.wrapping_add(1) & 0x9F);
    if !matches!(decode_with(&mut used, OTHER, &other), Some(Ok(_))) {
        panic!("the image decoded first does not decode");
    }
    if run(&mut used) != fresh {
        panic!("a decoder that decoded another image first gave another result");
    }
}

/// A mode byte, a byte for the cap on what a decoder keeps, a 2-byte little-endian length, an
/// image A of that length (any bytes: truncated, corrupt, hostile), then an image B. A decoder
/// that decoded A, or A and then `shrink`, gives for B what a new one gives; it never keeps more
/// than the cap.
pub fn reuse(data: &[u8]) {
    let Some((&[mode, cap, low, high], rest)) = data.split_first_chunk::<4>() else {
        return;
    };
    let (a, b) = rest.split_at(usize::from(u16::from_le_bytes([low, high])).min(rest.len()));
    let retained = match cap {
        0 => 0,
        1 => 4096,
        _ => Limits::default().max_retained,
    };
    let with_cap =
        |options: DecodeOptions| options.with_limits(options.limits.with_max_retained(retained));
    let run = |decoder: &mut Decoder, stream: &[u8], mode: u8| {
        let result = if wants_planes(mode) {
            decode_planes_with(decoder, stream, &with_cap(options(mode)))
        } else {
            decode_with(decoder, stream, &with_cap(options(mode)))
        };
        if decoder.retained_bytes() as u64 > retained {
            panic!("a decoder keeps more than the cap");
        }
        result
    };
    let fresh = run(&mut Decoder::new(), b, mode);
    let mut used = Decoder::new();
    // A is decoded as another request than B: other format, scale, strictness
    run(&mut used, a, mode.rotate_left(3));
    if run(&mut used, b, mode) != fresh {
        panic!("a decoder that decoded another image first gave another result");
    }
    run(&mut used, a, mode.rotate_left(5));
    used.shrink();
    if used.retained_bytes() != 0 {
        panic!("shrink keeps memory");
    }
    if run(&mut used, b, mode) != fresh {
        panic!("a decoder that was shrunk gave another result");
    }
}

/// A mode byte, a 2-byte little-endian length, a table-specification stream of that length, then
/// an abbreviated JPEG stream; the stream is decoded twice with the same decoder.
pub fn decode_with_tables(data: &[u8]) {
    let Some((&mode, rest)) = data.split_first() else {
        return;
    };
    let Some(([low, high], rest)) = rest.split_first_chunk::<2>() else {
        return;
    };
    let (tables, stream) =
        rest.split_at(usize::from(u16::from_le_bytes([*low, *high])).min(rest.len()));
    let mut decoder = Decoder::new();
    if let Err(error) = decoder.set_tables(tables) {
        checked(error);
    }
    let options = options(mode);
    let first = decode_with(&mut decoder, stream, &options);
    let second = decode_with(&mut decoder, stream, &options);
    if first != second {
        panic!("a second decode with the same decoder gave another result");
    }
}

/// The crop of `data` that 4 bytes pick in an image `width` by `height`: each byte a fraction
/// of the room left (`x`, `y`, then the width and height). Bit 7 of the mode byte takes the
/// bytes as they are instead, mostly outside the image.
fn pick_crop([a, b, c, d]: [u8; 4], width: u32, height: u32, raw: bool) -> Rect {
    if raw {
        let at = |byte: u8| u32::from(byte) * 97;
        return Rect::new(at(a), at(b), at(c), at(d));
    }
    let part = |byte: u8, of: u32| (u64::from(byte) * u64::from(of) / 256) as u32;
    let (x, y) = (part(a, width), part(b, height));
    let (w, h) = (width - x, height - y);
    Rect::new(x, y, 1 + part(c, w), 1 + part(d, h))
}

/// A mode byte ([`options`]; a mode for the planes asks for a crop outside the image), 4 bytes
/// for a crop (`pick_crop`), then a JPEG stream. At every instruction set, strict and lenient
/// (whatever the mode byte says): the crop ([`DecodeOptions::with_crop`]) is decoded first, and
/// neither panics nor gives [`Error::Internal`], whether the whole image decodes or not; samples
/// between its rows stay as they are; where it decodes and the whole image does too, it is the
/// rectangle of [`Header::cropped_rect`] in the whole image, byte for byte; where the whole image
/// decodes, the crop does too. A crop outside the image, or of a lossless image, is refused.
pub fn crop(data: &[u8]) {
    let Some((&[mode, a, b, c, d], stream)) = data.split_first_chunk::<5>() else {
        return;
    };
    let raw = wants_planes(mode);
    let options = options(if raw { mode & 0x9F } else { mode });
    let mut decoder = Decoder::new();
    let Ok(header) = decoder.read_header(stream) else {
        return;
    };
    let (width, height) = header.scaled_size(options.scale_eighths);
    if u64::from(width) * u64::from(height) > MAX_PIXELS {
        return;
    }
    let crop = pick_crop([a, b, c, d], width, height, raw);
    let rect = header.cropped_rect(options.scale_eighths, crop);
    let Some(rect) = rect.filter(|_| header.coding != crate::Coding::Lossless) else {
        // refused: outside the image, or lossless (or for an error found first)
        let cropped = options.with_crop_rect(crop);
        let result = match header.is_wide() {
            true => decoder.decode_into_u16(stream, &cropped, &mut [0; 64], 8),
            false => decoder.decode_into(stream, &cropped, &mut [0; 64], 8),
        };
        if result.map_err(checked).is_ok() {
            panic!("decoded the crop {crop:?} of an image of {width}x{height}: {header:?}");
        }
        return;
    };
    assert!(rect.x <= crop.x && rect.x + rect.width == crop.x + crop.width);
    assert!(rect.y == crop.y && rect.height == crop.height);
    let bytes = options.format.bytes_per_pixel() * if header.is_wide() { 2 } else { 1 };
    let samples = rect.width as usize * options.format.bytes_per_pixel();
    let rows = rect.height as usize;
    for isa in instruction_sets() {
        for strict in [true, false] {
            with_instruction_set(isa, || {
                let options = options.with_strict(strict);
                let cropped = options.with_crop_rect(crop);
                // the crop first, on its own
                let got = if header.is_wide() {
                    let run = |out: &mut [u16], stride| {
                        decoder.decode_into_u16(stream, &cropped, out, stride)
                    };
                    decode_rows(samples, rows, 0xA5A5, run).map(|out| {
                        out.iter()
                            .flat_map(|it| it.to_le_bytes())
                            .collect::<Vec<_>>()
                    })
                } else {
                    let run =
                        |out: &mut [u8], stride| decoder.decode_into(stream, &cropped, out, stride);
                    decode_rows(samples, rows, 0xA5, run)
                }
                .map_err(checked);
                // then the whole image, if it decodes, to compare with
                let Some(Ok(whole)) = decode_with(&mut decoder, stream, &options) else {
                    return;
                };
                let row = rect.width as usize * bytes;
                let mut expected = Vec::with_capacity(row * rows);
                for it in whole
                    .chunks(width as usize * bytes)
                    .skip(rect.y as usize)
                    .take(rows)
                {
                    let at = rect.x as usize * bytes;
                    expected.extend_from_slice(it.get(at..at + row).unwrap_or_default());
                }
                match got {
                    Ok(got) if got == expected => {}
                    Ok(_) => panic!(
                        "{isa} strict {strict}: the crop {crop:?} ({rect:?}) differs from the whole image"
                    ),
                    Err(error) => panic!(
                        "{isa} strict {strict}: the whole image decodes, its crop {crop:?} fails: {error:?}"
                    ),
                }
            });
        }
    }
}

/// The differential target without libjpeg-turbo: every instruction set alike.
#[cfg(test)]
fn differential_replay(data: &[u8]) {
    decode(data);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    /// The seeds and regressions of the targets (`fuzz/seeds/<target>/`,
    /// `fuzz/regressions/<target>/`) end in an image or an error.
    #[test]
    fn seeds_and_regressions_replay() {
        let fuzz = Path::new(env!("CARGO_MANIFEST_DIR")).join("fuzz");
        let mut replayed = 0;
        for kind in ["seeds", "regressions"] {
            for (target, run) in [
                ("decode", decode as fn(&[u8])),
                ("tables", decode_with_tables),
                ("reuse", reuse),
                ("differential", differential_replay),
                ("header", header),
                ("crop", crop),
            ] {
                let Ok(entries) = std::fs::read_dir(fuzz.join(kind).join(target)) else {
                    continue;
                };
                let mut paths: Vec<_> = entries
                    .map(|entry| entry.unwrap().path())
                    .filter(|path| !path.file_name().is_some_and(|it| it == ".gitkeep"))
                    .collect();
                paths.sort();
                // Miri (15 s for a 2 KiB file, 2 minutes for 16 KiB): files of at most 4 KiB, one
                // seed per target, so the decode paths keep UB coverage in about a minute
                let max_bytes = if cfg!(miri) { 4096 } else { u64::MAX };
                let max_seeds = if cfg!(miri) { 1 } else { usize::MAX };
                paths.retain(|path| std::fs::metadata(path).unwrap().len() <= max_bytes);
                if kind == "seeds" {
                    paths.truncate(max_seeds);
                }
                for path in paths {
                    run(&std::fs::read(path).unwrap());
                    replayed += 1;
                }
            }
        }
        assert!(replayed > 0);
    }
}
