//! Strict decoding (the default) refuses scan data that ends early or is corrupt, where
//! libjpeg-turbo warns and fills the rest; lenient decoding gives that image.

mod common;

use common::{decode_with, fnv1a64, restart_segments, synthetic_dir, synthetic_files};
use lamelle_jpeg::{DecodeOptions, Decoder, Error, Limits, PixelFormat};
use std::path::PathBuf;

fn read(name: &str) -> Vec<u8> {
    std::fs::read(synthetic_dir().join(name)).unwrap()
}

fn strict() -> DecodeOptions {
    DecodeOptions::new(PixelFormat::Rgb)
}

fn lenient() -> DecodeOptions {
    strict().with_strict(false)
}

/// Where the entropy-coded data of the first scan starts.
fn first_scan_data(data: &[u8]) -> usize {
    restart_segments(data).0.len()
}

#[test]
fn intact_files_decode_the_same_strict_or_not() {
    let mut decoder = Decoder::new();
    for (name, data) in synthetic_files() {
        let a = decode_with(&mut decoder, &data, &strict());
        let b = decode_with(&mut decoder, &data, &lenient());
        assert_eq!(a, b, "{name}");
        // the last scan of the truncated progressive file is complete: it decodes strict
        assert!(a.is_ok(), "{name}");
    }
}

#[test]
fn a_file_without_eoi_decodes() {
    let mut decoder = Decoder::new();
    for (name, data) in synthetic_files() {
        let cut = &data[..data.len() - 2];
        assert_eq!(
            decode_with(&mut decoder, cut, &strict()),
            decode_with(&mut decoder, &data, &strict()),
            "{name}"
        );
    }
}

#[test]
fn scan_data_cut_short_is_an_error() {
    let mut decoder = Decoder::new();
    for (name, data) in synthetic_files() {
        let start = first_scan_data(&data);
        let cut = [&data[..start + (data.len() - start) / 3], &[0xFF, 0xD9]].concat();
        let got = decode_with(&mut decoder, &cut, &strict());
        if name.contains("arithmetic") {
            // the arithmetic decoder reads zeros past the data, as in libjpeg, which does not
            // warn (encoders leave out the last zero bytes): only a code it cannot decode shows
            let lenient = decode_with(&mut decoder, &cut, &lenient());
            assert!(lenient.is_ok(), "{name}: {lenient:?}");
            assert!(
                got == lenient || got == Err(Error::CorruptData),
                "{name}: {got:?}"
            );
            continue;
        }
        // a progressive file may be cut in the headers of a later scan
        let progressive = name.contains("progressive");
        assert!(
            matches!(got, Err(Error::TruncatedData | Error::CorruptData))
                || progressive && got.is_err(),
            "{name}: {got:?}"
        );
        let lenient = decode_with(&mut decoder, &cut, &lenient());
        assert!(lenient.is_ok() || progressive, "{name}: {lenient:?}");
    }
}

#[test]
fn codes_that_no_table_has_are_an_error() {
    let mut decoder = Decoder::new();
    for name in [
        "odd-444.jpg",
        "odd-420-progressive.jpg",
        "odd-lossless-1.jpg",
        "odd-gray.jpg",
    ] {
        let mut data = read(name);
        // all ones: no Huffman table has a code of 16 ones. 300 bytes before the end, where
        // libjpeg-turbo warns of it in a sequential scan too (fewer than 512 bytes a block of
        // the MCU left: decode_mcu_slow()).
        let at = data.len() - 2 - 300;
        assert!(at > first_scan_data(&data), "{name}");
        let ones = [0xFF, 0x00].repeat(16);
        data.splice(at..at + ones.len(), ones);
        assert_eq!(
            decode_with(&mut decoder, &data, &strict()),
            Err(Error::CorruptData),
            "{name}"
        );
        assert!(
            decode_with(&mut decoder, &data, &lenient()).is_ok(),
            "{name}"
        );
    }
}

#[test]
fn a_wrong_restart_marker_is_an_error() {
    let mut decoder = Decoder::new();
    for name in [
        "odd-420-restart-every-mcu.jpg",
        "odd-444-restart-every-row.jpg",
    ] {
        let mut data = read(name);
        let (head, segments) = restart_segments(&data);
        // the end of the second segment: RST1 becomes RST3
        let at = head.len() + segments[0].len() + segments[1].len() - 1;
        assert_eq!(data[at], 0xD1);
        data[at] = 0xD3;
        assert_eq!(
            decode_with(&mut decoder, &data, &strict()),
            Err(Error::CorruptData),
            "{name}"
        );
        assert!(
            decode_with(&mut decoder, &data, &lenient()).is_ok(),
            "{name}"
        );
    }
}

/// A progressive frame declares its size: a scan far too short for it is refused before its
/// coefficients are allocated; a frame over the memory limit is refused in any mode.
#[test]
fn a_large_frame_with_little_data_is_refused_before_allocating() {
    let mut decoder = Decoder::new();
    let mut data = read("odd-420-progressive.jpg");
    common::patch_frame_size(&mut data, 8000, 8000);
    let start = first_scan_data(&data);
    let data = [&data[..start + 100], &[0xFF, 0xD9]].concat();
    let options = DecodeOptions::new(PixelFormat::Gray);
    let mut out = vec![0; 8000 * 8000];
    assert_eq!(
        decoder.decode_into(&data, &options, &mut out, 8000),
        Err(Error::TruncatedData)
    );
    let small = Limits::default().with_max_memory(64 << 20);
    let lenient = options.with_strict(false).with_limits(small);
    assert_eq!(
        decoder.decode_into(&data, &lenient, &mut out, 8000),
        Err(Error::LimitExceeded)
    );
    let few = Limits::default().with_max_pixels(4000 * 4000);
    assert_eq!(
        decoder.decode_into(&data, &options.with_limits(few), &mut out, 8000),
        Err(Error::LimitExceeded)
    );
    assert_eq!(
        decoder.decode_into(&data, &options.with_max_frame(512, 512), &mut out, 8000),
        Err(Error::FrameTooLarge)
    );
}

/// Arithmetic-coded data that ends early decodes on from zeros, as in libjpeg-turbo, which does
/// not warn: the zeros make an image, not grey. Stopping where the data ends would change it; a
/// large frame of such scans takes as long as in libjpeg-turbo, and only the limits bound it.
#[test]
fn arithmetic_data_decodes_on_from_zeros() {
    let mut data = read("odd-420-progressive-arithmetic.jpg");
    common::patch_frame_size(&mut data, 64, 64);
    let start = first_scan_data(&data);
    let mut stream = data[..data[..start]
        .windows(2)
        .rposition(|it| it == [0xFF, 0xDA])
        .unwrap()]
        .to_vec();
    // each scan header, then 2 bytes of data
    let mut at = stream.len();
    while let Some(sos) = data[at..].windows(2).position(|it| it == [0xFF, 0xDA]) {
        let header = at + sos;
        let len = usize::from(u16::from_be_bytes([data[header + 2], data[header + 3]]));
        stream.extend_from_slice(&data[header..header + 2 + len]);
        stream.extend_from_slice(&[0, 0]);
        at = header + 2 + len;
    }
    stream.extend_from_slice(&[0xFF, 0xD9]);
    assert_eq!(stream.len(), 315);
    let mut decoder = Decoder::new();
    let options = DecodeOptions::new(PixelFormat::Gray);
    let strict = decode_with(&mut decoder, &stream, &options).unwrap();
    // the pixels of libjpeg-turbo 3.1.0 (tj3Decompress8, which stops on no warning), as FNV-1a 64
    assert_eq!(fnv1a64(&strict), 0x5adf_33a7_8fef_f270);
    let lenient = decode_with(&mut decoder, &stream, &options.with_strict(false));
    assert_eq!(lenient, Ok(strict));
}

/// libjpeg-turbo reads an MCU of a sequential Huffman scan with decode_mcu_fast() when the scan
/// has no restarts and at least 512 bytes a block of the MCU are left in the file: a code that
/// no table has is a zero there, with no warning. Strict decoding accepts it as well. In this
/// fuzz input (12-bit, 4:1:1, 67 x 45, 4.8 KB of data) such codes come early in the scan.
#[test]
fn codes_that_no_table_has_where_libjpeg_turbo_does_not_warn_decode() {
    let path = "fuzz/regressions/differential/ljt-fast-path-bad-code-12-bit-48980587";
    let file = std::fs::read(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(path)).unwrap();
    // the mode byte of the differential target, then the stream
    let mut data = file[1..].to_vec();
    let mut decoder = Decoder::new();
    let header = decoder.read_header(&data).unwrap();
    assert_eq!((header.precision, header.sampling[0]), (12, (4, 1)));
    // the samples of libjpeg-turbo 3.1.0 (tj3Decompress12), as FNV-1a 64 of u16 LE
    for (format, golden) in [
        (PixelFormat::Rgb, 0x0db4_e85a_dcbb_5cbc_u64),
        (PixelFormat::Gray, 0x950f_a9e4_6474_dc8f),
    ] {
        let row = header.width as usize * format.bytes_per_pixel();
        let mut out = vec![0u16; row * header.height as usize];
        let options = DecodeOptions::new(format);
        decoder
            .decode_into_u16(&data, &options, &mut out, row)
            .unwrap();
        let bytes: Vec<u8> = out.iter().flat_map(|it| it.to_le_bytes()).collect();
        assert_eq!(fnv1a64(&bytes), golden, "{format:?}");
    }
    // the same stream at 8 bits (libjpeg-turbo decodes it with no warning too): the same rule
    let frame = data.windows(2).position(|it| it == [0xFF, 0xC1]).unwrap();
    data[frame + 4] = 8;
    let strict = decode_with(&mut decoder, &data, &strict());
    assert!(strict.is_ok(), "{strict:?}");
    assert_eq!(strict, decode_with(&mut decoder, &data, &lenient()));
}
