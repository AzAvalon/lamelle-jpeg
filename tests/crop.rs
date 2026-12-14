//! A crop gives the pixels of the whole image at the same place, byte for byte: every synthetic
//! file, in every format, at every scale, strict and lenient, for crops at the edges, at odd
//! places and at random ones; the images of more than 8 bits too.

mod common;

use common::{
    decode_with, reduced, restart_block, restart_segments, synthetic_dir, synthetic_files,
};
use lamelle_jpeg::{Coding, DecodeOptions, Decoder, Error, Header, PixelFormat, Rect};

/// A small deterministic generator (xorshift64*).
struct Random(u64);

impl Random {
    fn below(&mut self, n: u32) -> u32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32 % n.max(1)
    }
}

/// The pixels of `rect` in an image `width` pixels wide, `bytes` a pixel.
fn cut(image: &[u8], width: u32, bytes: usize, rect: Rect) -> Vec<u8> {
    let (width, x) = (width as usize * bytes, rect.x as usize * bytes);
    let len = rect.width as usize * bytes;
    let rows = image
        .chunks(width)
        .skip(rect.y as usize)
        .take(rect.height as usize);
    rows.flat_map(|row| &row[x..x + len]).copied().collect()
}

/// The crop `crop` of `data`, rows packed, and the rectangle it is.
fn decode_crop(
    decoder: &mut Decoder,
    data: &[u8],
    options: &DecodeOptions,
    crop: Rect,
) -> Result<(Vec<u8>, Rect), Error> {
    let header = decoder.read_header(data)?;
    let rect = header
        .cropped_rect(options.scale_eighths, crop)
        .ok_or(Error::InvalidCrop)?;
    let row = rect.width as usize * options.format.bytes_per_pixel();
    // a gap between the rows, which the decode leaves as it is
    let stride = row + 3;
    let mut out = vec![0xA5; stride * rect.height as usize - 3];
    let options = options.with_crop(crop.x, crop.y, crop.width, crop.height);
    decoder.decode_into(data, &options, &mut out, stride)?;
    let rows = out.chunks(stride);
    assert!(
        rows.clone()
            .all(|it| it[row..].iter().all(|&byte| byte == 0xA5))
    );
    Ok((rows.flat_map(|it| &it[..row]).copied().collect(), rect))
}

/// The crops of an image `width` by `height`: the whole, the corners, a column and a row, odd
/// places, and `random` more.
fn crops(width: u32, height: u32, random: usize, seed: u64) -> Vec<Rect> {
    let mut crops = vec![
        Rect::new(0, 0, width, height),
        Rect::new(0, 0, 1, 1),
        Rect::new(width - 1, height - 1, 1, 1),
        Rect::new(width - 1, 0, 1, height),
        Rect::new(0, height - 1, width, 1),
        Rect::new(width / 3, height / 3, width.div_ceil(3), height.div_ceil(3)),
        Rect::new((width / 2) | 1, (height / 2) | 1, 1, 1).clamp_to(width, height),
    ];
    let mut random_place = Random(seed | 1);
    for _ in 0..random {
        let x = random_place.below(width);
        let y = random_place.below(height);
        let w = 1 + random_place.below(width - x);
        let h = 1 + random_place.below(height - y);
        crops.push(Rect::new(x, y, w, h));
    }
    crops
}

trait ClampTo {
    fn clamp_to(self, width: u32, height: u32) -> Self;
}

impl ClampTo for Rect {
    fn clamp_to(self, width: u32, height: u32) -> Self {
        let (x, y) = (self.x.min(width - 1), self.y.min(height - 1));
        Rect::new(x, y, self.width.min(width - x), self.height.min(height - y))
    }
}

/// Every crop of `data` with `options` is the same rectangle of its whole image.
fn check_crops(
    decoder: &mut Decoder,
    name: &str,
    data: &[u8],
    options: &DecodeOptions,
    random: usize,
) {
    let header = decoder.read_header(data).unwrap();
    let Ok(whole) = decode_with(decoder, data, options) else {
        return;
    };
    let (width, height) = header.scaled_size(options.scale_eighths);
    let bytes = options.format.bytes_per_pixel();
    let seed = u64::from(width) << 32 | u64::from(height) << 8 | u64::from(options.scale_eighths);
    for crop in crops(width, height, random, seed) {
        let label = format!(
            "{name} {:?} {}/8 strict {} crop {crop:?}",
            options.format, options.scale_eighths, options.strict
        );
        let (got, rect) = decode_crop(decoder, data, options, crop)
            .unwrap_or_else(|error| panic!("{label}: {error}"));
        assert_eq!(rect.x + rect.width, crop.x + crop.width, "{label}");
        assert!(
            rect.x <= crop.x && (rect.y, rect.height) == (crop.y, crop.height),
            "{label}"
        );
        assert!(
            got == cut(&whole, width, bytes, rect),
            "{label}: {rect:?} differs"
        );
    }
}

#[test]
fn a_crop_is_the_rectangle_of_the_whole_image() {
    let mut decoder = Decoder::new();
    // an unoptimised build (`make test`) takes fewer crops and scales; `--cargo-profile ci` all
    let quick = reduced() || cfg!(debug_assertions);
    let random = if reduced() {
        2
    } else if quick {
        4
    } else {
        24
    };
    let mut checked = 0;
    for (name, data) in synthetic_files() {
        if decoder.read_header(&data).unwrap().coding == Coding::Lossless {
            continue;
        }
        for format in [PixelFormat::Rgb, PixelFormat::Rgba, PixelFormat::Gray] {
            for eighths in 1..=8 {
                if quick && ![8, 5, 4, 1].contains(&eighths) {
                    continue;
                }
                for strict in [true, false] {
                    if quick && !strict && eighths != 8 {
                        continue;
                    }
                    let options = DecodeOptions::new(format)
                        .with_scale(eighths)
                        .with_strict(strict);
                    check_crops(&mut decoder, &name, &data, &options, random);
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 200, "{checked}");
}

/// The left edge moves to a whole iMCU, as `jpeg_crop_scanline()` moves it: 16 pixels of 4:2:0,
/// 8 of 4:4:4 and of gray, scaled as the image.
#[test]
fn the_left_edge_moves_to_an_imcu() {
    let decoder = Decoder::new();
    for (name, imcu) in [
        ("pattern-420.jpg", 16),
        ("pattern-444.jpg", 8),
        ("pattern-gray.jpg", 8),
        ("pattern-411.jpg", 32),
    ] {
        let header = decoder
            .read_header(&std::fs::read(synthetic_dir().join(name)).unwrap())
            .unwrap();
        for eighths in 1..=8u8 {
            let imcu = imcu * u32::from(eighths) / 8;
            // a pixel into the third iMCU
            let x = 2 * imcu + 1;
            let rect = header.cropped_rect(eighths, Rect::new(x, 5, 7, 2)).unwrap();
            let left = x - x % imcu;
            assert_eq!(
                rect,
                Rect::new(left, 5, x + 7 - left, 2),
                "{name} {eighths}/8"
            );
        }
    }
}

#[test]
fn a_crop_outside_the_image_is_refused() {
    let mut decoder = Decoder::new();
    let data = std::fs::read(synthetic_dir().join("odd-420.jpg")).unwrap();
    let header = decoder.read_header(&data).unwrap();
    let (width, height) = (header.width, header.height);
    for crop in [
        Rect::new(0, 0, 0, 1),
        Rect::new(0, 0, 1, 0),
        Rect::new(width, 0, 1, 1),
        Rect::new(0, height, 1, 1),
        Rect::new(1, 0, width, 1),
        Rect::new(u32::MAX, 0, 2, 1),
        Rect::new(0, u32::MAX, 1, 2),
    ] {
        assert_eq!(header.cropped_rect(8, crop), None, "{crop:?}");
        let options =
            DecodeOptions::new(PixelFormat::Rgb).with_crop(crop.x, crop.y, crop.width, crop.height);
        assert_eq!(
            options,
            DecodeOptions::new(PixelFormat::Rgb).with_crop_rect(crop)
        );
        let mut out = vec![0; 3 * width as usize * height as usize];
        assert_eq!(
            decoder.decode_into(&data, &options, &mut out, 3 * width as usize),
            Err(Error::InvalidCrop),
            "{crop:?}"
        );
    }
    // the crop of a scaled image is within the scaled image
    let (w, h) = header.scaled_size(2);
    assert!(header.cropped_rect(2, Rect::new(0, 0, w, h)).is_some());
    assert_eq!(header.cropped_rect(2, Rect::new(0, 0, w + 1, h)), None);
}

#[test]
fn planes_and_lossless_images_are_not_cropped() {
    let mut decoder = Decoder::new();
    let data = std::fs::read(synthetic_dir().join("odd-420.jpg")).unwrap();
    let options = DecodeOptions::new(PixelFormat::Rgb).with_crop(0, 0, 4, 4);
    let mut out = vec![0; 1 << 16];
    let strides = [67, 34, 34];
    assert_eq!(
        decoder.decode_planes_into(&data, &options, &mut out, &strides),
        Err(Error::Unsupported)
    );
    let data = std::fs::read(synthetic_dir().join("odd-lossless-1.jpg")).unwrap();
    assert_eq!(
        decoder.decode_into(&data, &options, &mut out, 12),
        Err(Error::Unsupported)
    );
}

/// The rows of a crop of a file with restart markers, strict, whose intervals before and around
/// the crop are passed over: the pixels of the whole image. A marker missing or out of order in
/// an interval that the crop reads is still an error; in one that it passes over, it is not.
#[test]
fn restart_intervals_before_a_crop_are_passed_over() {
    let mut decoder = Decoder::new();
    for name in [
        "pattern-420-restart-every-mcu.jpg",
        "odd-420-restart-every-mcu.jpg",
        "pattern-444-restart-every-row.jpg",
        "odd-444-restart-every-row.jpg",
    ] {
        let data = std::fs::read(synthetic_dir().join(name)).unwrap();
        for format in [PixelFormat::Rgb, PixelFormat::Gray] {
            for eighths in [8, 4, 1] {
                let options = DecodeOptions::new(format).with_scale(eighths);
                check_crops(&mut decoder, name, &data, &options, 40);
            }
        }
    }

    // Cut the data of the first interval short: the whole image is an error, strict; crops
    // below it pass over that interval, and give the whole image's pixels.
    let name = "pattern-444-restart-every-row.jpg";
    let data = std::fs::read(synthetic_dir().join(name)).unwrap();
    let header = decoder.read_header(&data).unwrap();
    let (head, segments) = restart_segments(&data);
    let options = DecodeOptions::new(PixelFormat::Rgb);
    let whole = decode_with(&mut decoder, &data, &options).unwrap();
    let mut corrupt = head.clone();
    corrupt.extend_from_slice(&[0x12, 0xFF, 0xD0]);
    for segment in &segments[1..] {
        corrupt.extend_from_slice(segment);
    }
    assert!(decode_with(&mut decoder, &corrupt, &options).is_err());
    let crop = Rect::new(0, 8, header.width, 16);
    let (got, rect) = decode_crop(&mut decoder, &corrupt, &options, crop).unwrap();
    assert!(got == cut(&whole, header.width, 3, rect));
    // the same interval read by the crop is an error
    let crop = Rect::new(0, 4, header.width, 8);
    assert!(decode_crop(&mut decoder, &corrupt, &options, crop).is_err());

    // A block of segments as lamelle builds it (restart.rs): a crop of it
    let wide = header.width.div_ceil(8);
    let block: Vec<&[u8]> = segments[2..6].iter().map(Vec::as_slice).collect();
    let stream = restart_block(&head, &block, header.width as u16, 32);
    let rows = decode_with(&mut decoder, &stream, &options).unwrap();
    let crop = Rect::new(9, 17, 20, 9);
    let (got, rect) = decode_crop(&mut decoder, &stream, &options, crop).unwrap();
    assert!(got == cut(&rows, header.width, 3, rect), "{wide}");
}

/// The images of more than 8 bits (12-bit DCT), and those of 8 bits through `decode_into_u16`.
#[test]
fn wide_samples_are_cropped_too() {
    let mut decoder = Decoder::new();
    let dir = synthetic_dir().join("../wide");
    let mut checked = 0;
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|it| it != "jpg") {
            continue;
        }
        let data = std::fs::read(&path).unwrap();
        let header: Header = decoder.read_header(&data).unwrap();
        if header.coding == Coding::Lossless {
            continue;
        }
        for format in [PixelFormat::Rgb, PixelFormat::Rgba, PixelFormat::Gray] {
            let options = DecodeOptions::new(format);
            let bytes = format.bytes_per_pixel();
            let (width, height) = (header.width, header.height);
            let stride = width as usize * bytes;
            let mut whole = vec![0u16; stride * height as usize];
            if decoder
                .decode_into_u16(&data, &options, &mut whole, stride)
                .is_err()
            {
                continue;
            }
            for crop in crops(width, height, 12, u64::from(width)) {
                let rect = header.cropped_rect(8, crop).unwrap();
                let row = rect.width as usize * bytes;
                let mut got = vec![0u16; row * rect.height as usize];
                let cropped = options.with_crop(crop.x, crop.y, crop.width, crop.height);
                decoder
                    .decode_into_u16(&data, &cropped, &mut got, row)
                    .unwrap();
                let expected: Vec<u16> = whole
                    .chunks(stride)
                    .skip(rect.y as usize)
                    .take(rect.height as usize)
                    .flat_map(|it| &it[rect.x as usize * bytes..][..row])
                    .copied()
                    .collect();
                assert!(got == expected, "{} {format:?} {crop:?}", path.display());
                checked += 1;
            }
        }
    }
    assert!(checked > 50, "{checked}");
}

/// A frame of many batches of MCUs (48 MCUs of 4:2:0 across, 3 rows), made of the restart
/// segments of a file, as lamelle's `restart.rs` makes one: crops anywhere in it, strict (whole
/// intervals passed over) and lenient (every interval decoded), give the rectangles of its
/// whole image.
#[test]
fn crops_of_a_wide_frame_of_restart_intervals() {
    let mut decoder = Decoder::new();
    let data = std::fs::read(synthetic_dir().join("pattern-420-restart-every-mcu.jpg")).unwrap();
    let (head, segments) = restart_segments(&data);
    let block: Vec<&[u8]> = (0..48 * 3)
        .map(|nth| segments[(nth * 7) % segments.len()].as_slice())
        .collect();
    let stream = restart_block(&head, &block, 48 * 16 - 5, 3 * 16 - 3);
    for strict in [true, false] {
        for format in [PixelFormat::Rgb, PixelFormat::Gray] {
            for eighths in [8, 3] {
                let options = DecodeOptions::new(format)
                    .with_scale(eighths)
                    .with_strict(strict);
                check_crops(&mut decoder, "48x3 segments", &stream, &options, 60);
            }
        }
    }
}

/// Restart intervals that cross the batches of MCUs and the rows (tools/make-crop.sh): 3 and 7
/// MCUs, and two rows and one MCU, on a frame 63 MCUs of 4:2:0 wide (16 a batch), 126 of 4:4:4
/// (32 a batch) and of gray (96 a batch). An interval passed over that runs past the batch, or
/// past the row, is passed over to its end, not decoded again from the next batch: the crops
/// to the right of the frame and rows below its top, strict, give the whole image's pixels.
#[test]
fn intervals_passed_over_across_batches_and_rows() {
    let mut decoder = Decoder::new();
    let dir = synthetic_dir().join("../crop");
    for name in [
        "wide-420-restart-3.jpg",
        "wide-420-restart-7.jpg",
        "wide-420-restart-127.jpg",
        "wide-444-restart-7.jpg",
        "wide-gray-restart-253.jpg",
    ] {
        let data = std::fs::read(dir.join(name)).unwrap();
        let header = decoder.read_header(&data).unwrap();
        assert!(header.restart_interval > 0, "{name}");
        for format in [PixelFormat::Rgb, PixelFormat::Gray] {
            for eighths in [8, 4] {
                let options = DecodeOptions::new(format).with_scale(eighths);
                check_crops(&mut decoder, name, &data, &options, 16);
                // a column of each iMCU from the right half, at the top, the middle and the bottom
                let (width, height) = header.scaled_size(eighths);
                let whole = decode_with(&mut decoder, &data, &options).unwrap();
                let bytes = format.bytes_per_pixel();
                for x in (width / 2..width).step_by(16 * usize::from(eighths) / 8 + 1) {
                    for (y, h) in [(0, 1), (height / 2, 2), (height - 1, 1)] {
                        let crop = Rect::new(x, y, (width - x).min(5), h);
                        let label = format!("{name} {format:?} {eighths}/8 {crop:?}");
                        let (got, rect) = decode_crop(&mut decoder, &data, &options, crop)
                            .unwrap_or_else(|error| panic!("{label}: {error}"));
                        assert!(got == cut(&whole, width, bytes, rect), "{label}");
                    }
                }
            }
        }
    }
}
