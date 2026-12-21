//! A mode byte, then a JPEG stream. Every instruction set of lamelle-jpeg gives the same result,
//! always. Wherever libjpeg-turbo decodes the stream with no error and no warning, and every
//! dequantized coefficient is in range (`IN_RANGE`), lamelle-jpeg gives its bytes too, strict or
//! lenient (mode bit 7). Beyond the range the pixels follow Bun's rule (the same on every
//! processor), not libjpeg-turbo's. Images of more than 8 bits (12-bit DCT, lossless) are
//! compared with `tj3Decompress12()` and `tj3Decompress16()`, which run the same C code on every
//! processor: there every stream gives libjpeg-turbo's samples. Streams whose entropy-coded data
//! holds fill bytes before a stuffed zero (`FF FF 00`) are not compared (`fill_before_stuffed_ff`).
#![no_main]

use lamelle_jpeg::fuzzing::{
    IN_RANGE, decode_on_every_isa, decode_with, options, take_largest_coefficient,
};
use lamelle_jpeg::{ColorTransform, DecodeOptions, Decoder, Error, Limits, PixelFormat};
use turbojpeg::{Decompressor, Image, ScalingFactor, raw};

/// libjpeg-turbo's samples of an image of 9 to 16 bits, little-endian; None on any error or
/// warning.
fn turbo_wide(
    stream: &[u8],
    format: PixelFormat,
    width: usize,
    height: usize,
    precision: u8,
) -> Option<Vec<u8>> {
    let (pixel_format, size) = match format {
        PixelFormat::Rgb => (raw::TJPF_TJPF_RGB, 3),
        PixelFormat::Rgba => (raw::TJPF_TJPF_RGBA, 4),
        PixelFormat::Bgr => (raw::TJPF_TJPF_BGR, 3),
        PixelFormat::Bgra => (raw::TJPF_TJPF_BGRA, 4),
        _ => (raw::TJPF_TJPF_GRAY, 1),
    };
    let mut out = vec![0u16; width * size * height];
    let pitch = i32::try_from(width * size).ok()?;
    // SAFETY: a new handle, destroyed below.
    let handle = unsafe { raw::tj3Init(raw::TJINIT_TJINIT_DECOMPRESS as i32) };
    if handle.is_null() {
        return None;
    }
    let len = stream.len() as raw::size_t;
    // SAFETY: `out` holds `height` rows of `pitch` samples, what the image takes (the frame
    // size is the one lamelle-jpeg read, which a successful decode confirms).
    let status = unsafe {
        if precision <= 12 {
            raw::tj3Decompress12(
                handle,
                stream.as_ptr(),
                len,
                out.as_mut_ptr().cast(),
                pitch,
                pixel_format as i32,
            )
        } else {
            raw::tj3Decompress16(
                handle,
                stream.as_ptr(),
                len,
                out.as_mut_ptr(),
                pitch,
                pixel_format as i32,
            )
        }
    };
    // SAFETY: the handle of tj3Init, destroyed once.
    unsafe { raw::tj3Destroy(handle) };
    (status == 0).then(|| out.iter().flat_map(|it| it.to_le_bytes()).collect())
}

/// Whether `stream` holds 0xFF fill bytes before a stuffed zero (`FF FF 00`, a 0xFF of data).
/// libjpeg-turbo's fast Huffman path takes `FF FF` for a marker, decodes the rest of the MCU from
/// zero bits, then hands the MCU to its slow path, which decodes it right but writes only the
/// nonzero coefficients: those the fast path wrote stay. Its pixels are wrong there, and it does
/// not warn (lamelle-jpeg gives the pixels of the stream without the fill bytes, as libjpeg's
/// slow path does).
fn fill_before_stuffed_ff(stream: &[u8]) -> bool {
    stream.windows(3).any(|it| it == [0xFF, 0xFF, 0x00])
}

/// `ours` and whether its coefficients are in range, or where the memory limit of the targets
/// refused the image, those of a decode with the default limits, which has to give the image:
/// libjpeg-turbo, which has no such limit, decodes it, so an estimate of the memory far over what
/// a decode takes is a bug.
fn within_default_limits(
    (ours, in_range): (Result<Vec<u8>, Error>, bool),
    stream: &[u8],
    options: &DecodeOptions,
) -> (Result<Vec<u8>, Error>, bool) {
    if ours != Err(Error::LimitExceeded) {
        return (ours, in_range);
    }
    let options = options.with_limits(Limits::default());
    take_largest_coefficient();
    match decode_with(&mut Decoder::new(), stream, &options) {
        Some(Ok(pixels)) => (Ok(pixels), take_largest_coefficient() <= IN_RANGE),
        other => {
            panic!("over the memory limit of the targets, and with the default limits: {other:?}")
        }
    }
}

libfuzzer_sys::fuzz_target!(|data: &[u8]| {
    let Some((&mode, stream)) = data.split_first() else {
        return;
    };
    // libjpeg-turbo takes the colour transform from the file only.
    let options = options(mode).with_color_transform(ColorTransform::Auto);
    take_largest_coefficient();
    let Some(ours) = decode_on_every_isa(stream, &options) else {
        return;
    };
    let in_range = take_largest_coefficient() <= IN_RANGE;
    let Ok(header) = Decoder::new().read_header(stream) else {
        return;
    };
    if fill_before_stuffed_ff(stream) {
        return;
    }
    if header.is_wide() {
        let (width, height) = (header.width as usize, header.height as usize);
        if options.scale_eighths != 8 {
            return;
        }
        let Some(turbo) = turbo_wide(stream, options.format, width, height, header.precision)
        else {
            return;
        };
        match within_default_limits((ours, in_range), stream, &options).0 {
            Ok(ours) => assert!(ours == turbo, "samples differ from libjpeg-turbo's"),
            Err(error) => panic!("libjpeg-turbo decodes this; lamelle-jpeg: {error}"),
        }
        return;
    }
    let Ok(mut turbo) = Decompressor::new() else {
        return;
    };
    let eighths = options.scale_eighths;
    let Ok(()) = turbo.set_scaling_factor(ScalingFactor::new(eighths.into(), 8)) else {
        return;
    };
    let Ok(header) = turbo.read_header(stream) else {
        return;
    };
    let scaled = header.scaled(ScalingFactor::new(eighths.into(), 8));
    let format = match options.format {
        PixelFormat::Rgb => turbojpeg::PixelFormat::RGB,
        PixelFormat::Rgba => turbojpeg::PixelFormat::RGBA,
        PixelFormat::Bgr => turbojpeg::PixelFormat::BGR,
        PixelFormat::Bgra => turbojpeg::PixelFormat::BGRA,
        _ => turbojpeg::PixelFormat::GRAY,
    };
    let pitch = scaled.width * format.size();
    let mut pixels = vec![0; pitch * scaled.height];
    let image = Image {
        pixels: &mut pixels[..],
        width: scaled.width,
        pitch,
        height: scaled.height,
        format,
    };
    // An error or a warning (damaged data): libjpeg-turbo's guesses are not compared.
    if turbo.decompress(stream, image).is_err() {
        return;
    }
    let (ours, in_range) = within_default_limits((ours, in_range), stream, &options);
    match ours {
        Ok(ours) => assert!(
            ours == pixels || !in_range,
            "pixels differ from libjpeg-turbo's"
        ),
        Err(error) => panic!("libjpeg-turbo decodes this; lamelle-jpeg: {error}"),
    }
});
