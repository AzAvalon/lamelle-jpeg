//! The headers alone, and the planes of the components as decoded.

mod common;

use common::{decode_with, synthetic_dir};
use lamelle_jpeg::{Coding, ColorCoding, ColorTransform, DecodeOptions, Decoder, PixelFormat};

fn read(name: &str) -> Vec<u8> {
    std::fs::read(synthetic_dir().join(name)).unwrap()
}

#[test]
fn the_header_says_what_decoding_needs() {
    let decoder = Decoder::new();
    let header = decoder
        .read_header(&read("odd-420-restart-every-mcu.jpg"))
        .unwrap();
    assert_eq!((header.width, header.height, header.precision), (67, 45, 8));
    assert_eq!(header.sampling[..3], [(2, 2), (1, 1), (1, 1)]);
    assert_eq!(
        (header.coding, header.restart_interval),
        (Coding::Sequential, 1)
    );
    assert_eq!(
        (header.jfif, header.adobe_transform, header.color),
        (true, None, ColorCoding::YCbCr)
    );
    assert_eq!(header.plane_size(0), Some((67, 45)));
    assert_eq!(header.plane_size(1), Some((34, 23)));
    assert_eq!(header.plane_size(3), None);

    let header = decoder.read_header(&read("odd-rgb.jpg")).unwrap();
    assert_eq!(
        (header.color, header.adobe_transform),
        (ColorCoding::Rgb, Some(0))
    );
    let header = decoder.read_header(&read("odd-lossless-1.jpg")).unwrap();
    assert_eq!(
        (header.coding, header.restart_interval),
        (Coding::Lossless, 0)
    );
}

/// The fields are public: sizes from values that no file has do not panic.
#[test]
fn sizes_from_changed_fields_do_not_panic() {
    let mut header = Decoder::new().read_header(&read("odd-420.jpg")).unwrap();
    header.sampling = [(0, 0); 4];
    assert_eq!(header.plane_size(0), None);
    header.width = u32::MAX;
    assert_eq!(header.scaled_size(8).0, u32::MAX);
    assert_eq!(header.scaled_size(1).0, u32::MAX / 8 + 1);
}

/// The planes of an RGB-coded 4:4:4 file, interleaved, are its RGB pixels: what lamelle's
/// libjpeg-turbo back-end did by hand for Aperio's RGB tiles.
#[test]
fn rgb_planes_are_the_pixels() {
    let mut decoder = Decoder::new();
    for name in ["odd-rgb.jpg", "pattern-rgb.jpg"] {
        let data = read(name);
        let header = decoder.read_header(&data).unwrap();
        let (width, height) = (header.width as usize, header.height as usize);
        let mut planes = vec![0; 3 * width * height];
        let options = DecodeOptions::new(PixelFormat::Rgb);
        decoder
            .decode_planes_into(&data, &options, &mut planes, &[width; 3])
            .unwrap();
        let pixels = decode_with(&mut decoder, &data, &options).unwrap();
        let interleaved: Vec<u8> = (0..width * height)
            .flat_map(|i| {
                [
                    planes[i],
                    planes[width * height + i],
                    planes[2 * width * height + i],
                ]
            })
            .collect();
        assert!(interleaved == pixels, "{name}");
        // the same with the transform named, as for a tile without an Adobe marker
        let none = options.with_color_transform(ColorTransform::None);
        assert!(
            decode_with(&mut decoder, &data, &none).unwrap() == pixels,
            "{name}"
        );
    }
}

#[test]
fn planes_need_their_buffer() {
    let mut decoder = Decoder::new();
    let data = read("odd-420.jpg");
    let options = DecodeOptions::new(PixelFormat::Rgb);
    let strides = [67, 34, 34];
    let needed = 67 * 45 + 2 * 34 * 23;
    let mut out = vec![0; needed];
    assert!(
        decoder
            .decode_planes_into(&data, &options, &mut out, &strides)
            .is_ok()
    );
    let error = Err(lamelle_jpeg::Error::InvalidBufferSize);
    assert_eq!(
        decoder
            .decode_planes_into(&data, &options, &mut out[..needed - 1], &strides)
            .map(|_| ()),
        error
    );
    assert_eq!(
        decoder
            .decode_planes_into(&data, &options, &mut out, &[66, 34, 34])
            .map(|_| ()),
        error
    );
    assert_eq!(
        decoder
            .decode_planes_into(&data, &options, &mut out, &[67, 34])
            .map(|_| ()),
        error
    );
}
