use super::*;
use crate::options::ColorTransform;

/// One gray block with the DC coefficient 5, and 8 for all quantization steps.
fn one_block() -> Vec<u8> {
    let mut file = Vec::new();
    file.extend([0xFF, 0xD8, 0xFF, 0xDB, 0, 67, 0]);
    file.extend([8; 64]);
    file.extend([0xFF, 0xC0, 0, 11, 8, 0, 8, 0, 8, 1, 1, 0x11, 0]);
    file.extend([0xFF, 0xDA, 0, 8, 1, 1, 0, 0, 63, 0]);
    file.extend([0b1001_0110, 0b1011_1111, 0xFF, 0xD9]);
    file
}

#[test]
fn a_file_starts_with_soi() {
    for bytes in [&b""[..], b"\xFF", b"\xD8\xFF", b"\x89PNG"] {
        assert_eq!(
            Decoder::new().read_header(bytes),
            Err(Error::InvalidSignature)
        );
    }
}

#[test]
fn the_smallest_scale_is_an_eighth() -> Result<()> {
    let mut decoder = Decoder::new();
    for eighths in [0, 1] {
        let mut out = [0; 4];
        let options = DecodeOptions::new(PixelFormat::Rgba).with_scale(eighths);
        let header = decoder.decode_into(&one_block(), &options, &mut out, 4)?;
        assert_eq!(header.scaled_size(eighths), (1, 1));
        assert_eq!(out, [133, 133, 133, 255]);
    }
    Ok(())
}

#[test]
fn every_format_has_its_bytes() -> Result<()> {
    let mut decoder = Decoder::new();
    let file = one_block();
    for (format, pixel) in [
        (PixelFormat::Gray, &[133][..]),
        (PixelFormat::Rgb, &[133, 133, 133]),
        (PixelFormat::Rgba, &[133, 133, 133, 255]),
        (PixelFormat::Bgr, &[133, 133, 133]),
        (PixelFormat::Bgra, &[133, 133, 133, 255]),
    ] {
        let stride = 8 * format.bytes_per_pixel() + 5;
        let mut out = vec![7; 7 * stride + 8 * format.bytes_per_pixel()];
        decoder.decode_into(&file, &DecodeOptions::new(format), &mut out, stride)?;
        for row in out.chunks(stride) {
            let (pixels, padding) = row.split_at(8 * format.bytes_per_pixel());
            assert!(pixels.chunks(pixel.len()).all(|it| it == pixel));
            assert!(padding.iter().all(|&it| it == 7), "padding untouched");
        }
    }
    Ok(())
}

#[test]
fn a_short_buffer_or_stride_is_refused() {
    let mut decoder = Decoder::new();
    let options = DecodeOptions::new(PixelFormat::Rgb);
    let mut out = vec![0; 8 * 8 * 3];
    let file = one_block();
    assert_eq!(
        decoder.decode_into(&file, &options, &mut out[..191], 24),
        Err(Error::InvalidBufferSize)
    );
    assert_eq!(
        decoder.decode_into(&file, &options, &mut out, 23),
        Err(Error::InvalidBufferSize)
    );
    assert_eq!(
        decoder.decode_into(&file, &options, &mut out, usize::MAX),
        Err(Error::InvalidBufferSize)
    );
    assert!(decoder.decode_into(&file, &options, &mut out, 24).is_ok());
}

#[test]
fn the_header_says_what_the_frame_does() -> Result<()> {
    let header = Decoder::new().read_header(&one_block())?;
    assert_eq!(
        (
            header.width,
            header.height,
            header.components,
            header.precision
        ),
        (8, 8, 1, 8)
    );
    assert_eq!(
        (header.coding, header.color),
        (Coding::Sequential, ColorCoding::Gray)
    );
    let _ = ColorTransform::Auto;
    Ok(())
}
