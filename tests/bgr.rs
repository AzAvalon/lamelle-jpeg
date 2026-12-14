//! BGR and BGRA pixels are the RGB and RGBA pixels with red and blue swapped, byte for byte:
//! every synthetic file at every scale, crops, and the samples of more than 8 bits.

mod common;

use common::{decode_with, reduced, synthetic_dir, synthetic_files};
use lamelle_jpeg::{Coding, DecodeOptions, Decoder, PixelFormat};

/// `pixels` of `bytes` each with the first and third swapped.
fn swapped<T: Copy>(pixels: &[T], bytes: usize) -> Vec<T> {
    let mut out = pixels.to_vec();
    out.chunks_exact_mut(bytes).for_each(|it| it.swap(0, 2));
    out
}

#[test]
fn bgr_is_rgb_with_red_and_blue_swapped() {
    let mut decoder = Decoder::new();
    let mut checked = 0;
    for (name, data) in synthetic_files() {
        let lossless = decoder.read_header(&data).unwrap().coding == Coding::Lossless;
        for eighths in if lossless { 8..=8 } else { 1..=8 } {
            if reduced() && eighths != 8 {
                continue;
            }
            for (rgb, bgr) in [
                (PixelFormat::Rgb, PixelFormat::Bgr),
                (PixelFormat::Rgba, PixelFormat::Bgra),
            ] {
                let options = DecodeOptions::new(rgb).with_scale(eighths);
                let Ok(expected) = decode_with(&mut decoder, &data, &options) else {
                    continue;
                };
                let options = DecodeOptions::new(bgr).with_scale(eighths);
                let got = decode_with(&mut decoder, &data, &options)
                    .unwrap_or_else(|error| panic!("{name} {bgr:?} {eighths}/8: {error}"));
                let bytes = rgb.bytes_per_pixel();
                assert!(
                    got == swapped(&expected, bytes),
                    "{name} {bgr:?} {eighths}/8"
                );
                checked += 1;
            }
        }
    }
    assert!(checked > if reduced() { 60 } else { 100 }, "{checked}");
}

#[test]
fn bgr_crops_are_rgb_crops_swapped() {
    let mut decoder = Decoder::new();
    let data = std::fs::read(synthetic_dir().join("pattern-420.jpg")).unwrap();
    let header = decoder.read_header(&data).unwrap();
    for (rgb, bgr) in [
        (PixelFormat::Rgb, PixelFormat::Bgr),
        (PixelFormat::Rgba, PixelFormat::Bgra),
    ] {
        let rect = header
            .cropped_rect(8, lamelle_jpeg::Rect::new(37, 11, 101, 77))
            .unwrap();
        let bytes = rgb.bytes_per_pixel();
        let row = rect.width as usize * bytes;
        let decode = |decoder: &mut Decoder, format| {
            let mut out = vec![0; row * rect.height as usize];
            let options = DecodeOptions::new(format).with_crop(37, 11, 101, 77);
            decoder.decode_into(&data, &options, &mut out, row).unwrap();
            out
        };
        let expected = decode(&mut decoder, rgb);
        assert!(
            decode(&mut decoder, bgr) == swapped(&expected, bytes),
            "{bgr:?}"
        );
    }
}

/// The images of more than 8 bits (12-bit DCT, lossless), and of 8 through `decode_into_u16`.
#[test]
fn wide_bgr_is_wide_rgb_swapped() {
    let mut decoder = Decoder::new();
    let mut checked = 0;
    for entry in std::fs::read_dir(synthetic_dir().join("../wide")).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|it| it != "jpg") {
            continue;
        }
        let data = std::fs::read(&path).unwrap();
        let header = decoder.read_header(&data).unwrap();
        let (width, height) = (header.width as usize, header.height as usize);
        for (rgb, bgr) in [
            (PixelFormat::Rgb, PixelFormat::Bgr),
            (PixelFormat::Rgba, PixelFormat::Bgra),
        ] {
            let bytes = rgb.bytes_per_pixel();
            let mut decode = |format| {
                let mut out = vec![0u16; width * height * bytes];
                let options = DecodeOptions::new(format);
                decoder
                    .decode_into_u16(&data, &options, &mut out, width * bytes)
                    .map(|_| out)
            };
            let Ok(expected) = decode(rgb) else {
                continue;
            };
            let got = decode(bgr).unwrap();
            assert!(
                got == swapped(&expected, bytes),
                "{} {bgr:?}",
                path.display()
            );
            checked += 1;
        }
    }
    assert!(checked > 20, "{checked}");
}
