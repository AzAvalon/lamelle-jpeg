//! The colour transform can be forced: RGB-coded components (Aperio) are taken as they are.

mod common;

use common::{decode, synthetic_files};
use lamelle_jpeg::{ColorCoding, ColorTransform, DecodeOptions, Decoder, PixelFormat};

fn decode_with(data: &[u8], transform: ColorTransform) -> Vec<u8> {
    let mut decoder = Decoder::new();
    let (width, height) = decoder.read_header(data).unwrap().scaled_size(8);
    let mut out = vec![0; width as usize * height as usize * 3];
    let options = DecodeOptions::new(PixelFormat::Rgb).with_color_transform(transform);
    decoder
        .decode_into(data, &options, &mut out, width as usize * 3)
        .unwrap();
    out
}

/// The file without its APP segments, and with component identifiers 1, 2 and 3: nothing says RGB.
fn anonymous(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0xFF, 0xD8];
    let mut at = 2;
    loop {
        let marker = data[at + 1];
        let length = usize::from(u16::from_be_bytes([data[at + 2], data[at + 3]]));
        let mut segment = data[at..at + 2 + length].to_vec();
        if marker == 0xC0 {
            for (nth, id) in [10, 13, 16].into_iter().enumerate() {
                segment[id] = nth as u8 + 1;
            }
        }
        if marker == 0xDA {
            for (nth, id) in [5, 7, 9].into_iter().enumerate() {
                segment[id] = nth as u8 + 1;
            }
            out.extend_from_slice(&segment);
            out.extend_from_slice(&data[at + 2 + length..]);
            return out;
        }
        if !(0xE0..=0xEF).contains(&marker) {
            out.extend_from_slice(&segment);
        }
        at += 2 + length;
    }
}

#[test]
fn rgb_coded_components_can_be_named() {
    let (_, rgb) = synthetic_files()
        .into_iter()
        .find(|(name, _)| name == "pattern-rgb.jpg")
        .unwrap();
    let expected = decode(&mut Decoder::new(), &rgb, PixelFormat::Rgb, 8).unwrap();
    assert_eq!(
        Decoder::new().read_header(&rgb).unwrap().color,
        ColorCoding::Rgb
    );

    let unnamed = anonymous(&rgb);
    assert_eq!(
        Decoder::new().read_header(&unnamed).unwrap().color,
        ColorCoding::YCbCr
    );
    assert_ne!(decode_with(&unnamed, ColorTransform::Auto), expected);
    assert_eq!(decode_with(&unnamed, ColorTransform::None), expected);
    assert_eq!(decode_with(&rgb, ColorTransform::None), expected);
}

#[test]
fn ycbcr_can_be_forced() {
    let (_, rgb) = synthetic_files()
        .into_iter()
        .find(|(name, _)| name == "pattern-rgb.jpg")
        .unwrap();
    assert_eq!(
        decode_with(&rgb, ColorTransform::YCbCr),
        decode_with(&anonymous(&rgb), ColorTransform::Auto)
    );
}
