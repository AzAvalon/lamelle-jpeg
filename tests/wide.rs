//! The files of tests/data/wide (12-bit DCT, lossless of 2 to 16 bits) decode to the samples of
//! libjpeg-turbo, recorded in their golden.txt by tools/make-wide.sh.

mod common;

use common::fnv1a64;
use lamelle_jpeg::{Coding, DecodeOptions, Decoder, Error, PixelFormat};
use std::path::PathBuf;

fn wide_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/wide")
}

/// The samples of `data` in `format`, rows packed, as bytes (16-bit samples little-endian).
fn decode(
    decoder: &mut Decoder,
    data: &[u8],
    format: PixelFormat,
) -> lamelle_jpeg::Result<Vec<u8>> {
    let header = decoder.read_header(data)?;
    let row = header.width as usize * format.bytes_per_pixel();
    let len = row * header.height as usize;
    let options = DecodeOptions::new(format);
    if header.is_wide() {
        let mut out = vec![0u16; len];
        decoder.decode_into_u16(data, &options, &mut out, row)?;
        Ok(out.iter().flat_map(|it| it.to_le_bytes()).collect())
    } else {
        let mut out = vec![0u8; len];
        decoder.decode_into(data, &options, &mut out, row)?;
        Ok(out)
    }
}

#[test]
fn wide_files_decode_to_their_golden_samples() {
    let golden = std::fs::read_to_string(wide_dir().join("golden.txt")).unwrap();
    let mut decoder = Decoder::new();
    let mut checked = 0;
    for line in golden.lines().filter(|line| !line.starts_with('#')) {
        let [name, format, _, hash] = line.split(' ').collect::<Vec<_>>()[..] else {
            panic!("{line}")
        };
        let format = match format {
            "rgb" => PixelFormat::Rgb,
            _ => PixelFormat::Gray,
        };
        let data = std::fs::read(wide_dir().join(name)).unwrap();
        let samples = decode(&mut decoder, &data, format)
            .unwrap_or_else(|error| panic!("{name} {format:?}: {error}"));
        assert_eq!(
            format!("{:016x}", fnv1a64(&samples)),
            hash,
            "{name} {format:?}"
        );
        checked += 1;
    }
    assert!(checked >= 60, "{checked} checks");
}

#[test]
fn the_sample_type_follows_the_precision() {
    let mut decoder = Decoder::new();
    let options = DecodeOptions::new(PixelFormat::Rgb);
    let twelve = std::fs::read(wide_dir().join("dct12-444.jpg")).unwrap();
    let header = decoder.read_header(&twelve).unwrap();
    assert_eq!((header.precision, header.coding), (12, Coding::Sequential));
    let mut bytes = vec![0u8; 3 * 67 * 45];
    assert_eq!(
        decoder.decode_into(&twelve, &options, &mut bytes, 3 * 67),
        Err(Error::WrongSampleType)
    );
    let eight = std::fs::read(wide_dir().join("lossless-p8-psv1.jpg")).unwrap();
    // an 8-bit image goes through either, and keeps its precision
    let mut words = vec![0u16; 3 * 29 * 19];
    let header = decoder
        .decode_into_u16(&eight, &options, &mut words, 3 * 29)
        .unwrap();
    assert_eq!(header.precision, 8);
    assert!(!header.is_wide());
    // 12-bit images are decoded at full size only
    let half = options.with_scale(4);
    let mut words = vec![0u16; 3 * 67 * 45];
    assert_eq!(
        decoder.decode_into_u16(&twelve, &half, &mut words, 3 * 67),
        Err(Error::Unsupported)
    );
}

#[test]
fn alpha_is_the_largest_sample() {
    let mut decoder = Decoder::new();
    let options = DecodeOptions::new(PixelFormat::Rgba);
    for (name, max) in [
        ("dct12-420.jpg", 4095),
        ("lossless-p12-psv6.jpg", 4095),
        ("lossless-p16-psv3.jpg", 65535),
    ] {
        let data = std::fs::read(wide_dir().join(name)).unwrap();
        let header = decoder.read_header(&data).unwrap();
        let mut out = vec![0u16; 4 * (header.width * header.height) as usize];
        decoder
            .decode_into_u16(&data, &options, &mut out, 4 * header.width as usize)
            .unwrap();
        assert!(out.chunks(4).all(|it| it[3] == max), "{name}");
        assert!(
            out.chunks(4).all(|it| it[..3].iter().all(|&s| s <= max)),
            "{name}"
        );
    }
}

#[test]
fn wide_scan_data_cut_short_is_an_error() {
    let mut decoder = Decoder::new();
    for name in [
        "dct12-420.jpg",
        "lossless-p16-psv7-restart.jpg",
        "lossless-p12-gray.jpg",
    ] {
        let data = std::fs::read(wide_dir().join(name)).unwrap();
        let header = decoder.read_header(&data).unwrap();
        let cut = [&data[..data.len() * 2 / 3], &[0xFF, 0xD9]].concat();
        let stride = 3 * header.width as usize;
        let mut out = vec![0u16; stride * header.height as usize];
        let options = DecodeOptions::new(PixelFormat::Rgb);
        assert_eq!(
            decoder.decode_into_u16(&cut, &options, &mut out, stride),
            Err(Error::TruncatedData),
            "{name}"
        );
        let lenient = options.with_strict(false);
        assert!(
            decoder
                .decode_into_u16(&cut, &lenient, &mut out, stride)
                .is_ok(),
            "{name}"
        );
    }
}

#[test]
fn damaged_wide_files_do_not_panic() {
    let mut decoder = Decoder::new();
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    for entry in std::fs::read_dir(wide_dir()).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|it| it != "jpg") {
            continue;
        }
        let data = std::fs::read(&path).unwrap();
        for round in 0..if cfg!(debug_assertions) { 10 } else { 100 } {
            let mut damaged = data.clone();
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let at = (state % damaged.len() as u64) as usize;
            damaged[at] ^= (state >> 32) as u8 | 1;
            if round % 2 == 1 {
                damaged.truncate(at);
            }
            for strict in [true, false] {
                let options = DecodeOptions::new(PixelFormat::Rgb).with_strict(strict);
                let _ = decode_options(&mut decoder, &damaged, &options);
            }
        }
    }
}

fn decode_options(
    decoder: &mut Decoder,
    data: &[u8],
    options: &DecodeOptions,
) -> lamelle_jpeg::Result<()> {
    let header = decoder.read_header(data)?;
    if u64::from(header.width) * u64::from(header.height) > 1 << 22 {
        return Ok(());
    }
    let row = 3 * header.width as usize;
    if header.is_wide() {
        decoder.decode_into_u16(
            data,
            options,
            &mut vec![0; row * header.height as usize],
            row,
        )?;
    } else {
        decoder.decode_into(
            data,
            options,
            &mut vec![0; row * header.height as usize],
            row,
        )?;
    }
    Ok(())
}

/// An 8-bit image through `decode_into_u16` is `decode_into`'s samples, widened, in every format,
/// at every scale, with the gaps between rows left alone.
#[test]
fn eight_bits_through_u16_are_the_widened_u8() {
    let mut decoder = Decoder::new();
    let mut compared = 0;
    // under MemorySanitizer (LAMELLE_TEST_REDUCED): three scales and the row gap only
    let reduced = common::reduced();
    let scales: &[u8] = if reduced {
        &[1, 4, 8]
    } else {
        &[1, 2, 3, 4, 5, 6, 7, 8]
    };
    let gaps: &[usize] = if reduced { &[3] } else { &[0, 3] };
    for (name, data) in common::synthetic_files() {
        let header = decoder.read_header(&data).unwrap();
        for format in [PixelFormat::Rgb, PixelFormat::Rgba, PixelFormat::Gray] {
            for &eighths in scales {
                let options = DecodeOptions::new(format).with_scale(eighths);
                let (width, height) = header.scaled_size(eighths);
                let row = width as usize * format.bytes_per_pixel();
                for &gap in gaps {
                    let stride = row + gap;
                    let len = (height as usize - 1) * stride + row;
                    let mut narrow = vec![0xA5u8; len];
                    let mut wide = vec![0xA5A5u16; len];
                    let a = decoder.decode_into(&data, &options, &mut narrow, stride);
                    let b = decoder.decode_into_u16(&data, &options, &mut wide, stride);
                    assert_eq!(a, b, "{name} {format:?} {eighths}/8");
                    if a.is_err() {
                        continue;
                    }
                    compared += 1;
                    for (n, w) in narrow.chunks(stride).zip(wide.chunks(stride)) {
                        let (n, w) = (n.split_at(row.min(n.len())), w.split_at(row.min(w.len())));
                        assert!(
                            n.0.iter().zip(w.0).all(|(&n, &w)| u16::from(n) == w),
                            "{name} {format:?} {eighths}/8"
                        );
                        assert!(n.1.iter().all(|&it| it == 0xA5));
                        assert!(w.1.iter().all(|&it| it == 0xA5A5), "gap written");
                    }
                }
            }
        }
    }
    let least = if reduced { 30 } else { 200 };
    assert!(compared > least, "{compared} decodes compared");
}

#[test]
fn widening_buffers_are_bounded_and_buffers_checked() {
    let (_, data) = common::synthetic_files().into_iter().next().unwrap();
    let mut decoder = Decoder::new();
    let options = DecodeOptions::new(PixelFormat::Rgb);
    let header = decoder.read_header(&data).unwrap();
    let row = header.width as usize * 3;
    let mut out = vec![0u16; row * header.height as usize];
    decoder
        .decode_into_u16(&data, &options, &mut out, row)
        .unwrap();
    assert!(decoder.retained_bytes() >= out.len());
    assert_eq!(
        decoder.decode_into_u16(&data, &options, &mut out[1..], row),
        Err(Error::InvalidBufferSize)
    );
    assert_eq!(
        decoder.decode_into_u16(&data, &options, &mut out, row - 1),
        Err(Error::InvalidBufferSize)
    );
    let limits = options.limits.with_max_retained(0);
    let options = options.with_limits(limits);
    decoder
        .decode_into_u16(&data, &options, &mut out, row)
        .unwrap();
    assert_eq!(decoder.retained_bytes(), 0);
}
