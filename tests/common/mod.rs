//! What the integration tests share: the synthetic files, and decoding one to a buffer.
// Each test binary uses some of these.
#![allow(dead_code)]

use lamelle_jpeg::{DecodeOptions, Decoder, PixelFormat, Result};
use std::path::PathBuf;

pub fn synthetic_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/synthetic")
}

/// Whether the tests take fewer inputs (`LAMELLE_TEST_REDUCED`, set by `make msan`, where an
/// unoptimised, instrumented build is about 50 times slower).
pub fn reduced() -> bool {
    std::env::var_os("LAMELLE_TEST_REDUCED").is_some()
}

/// The synthetic files, with their names.
pub fn synthetic_files() -> Vec<(String, Vec<u8>)> {
    let mut files: Vec<_> = std::fs::read_dir(synthetic_dir())
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|it| it == "jpg"))
        .map(|path| {
            (
                path.file_name().unwrap().to_string_lossy().into_owned(),
                std::fs::read(&path).unwrap(),
            )
        })
        .collect();
    files.sort();
    files
}

/// The image of `data`, rows packed.
pub fn decode(
    decoder: &mut Decoder,
    data: &[u8],
    format: PixelFormat,
    eighths: u8,
) -> Result<Vec<u8>> {
    decode_with(
        decoder,
        data,
        &DecodeOptions::new(format).with_scale(eighths),
    )
}

/// The same with any options.
pub fn decode_with(decoder: &mut Decoder, data: &[u8], options: &DecodeOptions) -> Result<Vec<u8>> {
    let (format, eighths) = (options.format, options.scale_eighths);
    let (width, height) = decoder.read_header(data)?.scaled_size(eighths);
    // A damaged header can claim 65500 by 65500: the tests skip what is not a test file.
    if u64::from(width) * u64::from(height) > 1 << 24 {
        return Err(lamelle_jpeg::Error::InvalidSize);
    }
    let row = width as usize * format.bytes_per_pixel();
    let mut out = vec![0; row * height as usize];
    decoder.decode_into(data, options, &mut out, row)?;
    Ok(out)
}

/// The segments of a file: the header up to its first scan's data, then the entropy-coded data
/// of each restart interval, each with the marker that ends it.
pub fn restart_segments(data: &[u8]) -> (Vec<u8>, Vec<Vec<u8>>) {
    let mut at = 2;
    while data[at + 1] != 0xDA {
        at += 2 + usize::from(u16::from_be_bytes([data[at + 2], data[at + 3]]));
    }
    let start = at + 2 + usize::from(u16::from_be_bytes([data[at + 2], data[at + 3]]));
    let (mut segments, mut from) = (Vec::new(), start);
    let mut i = start;
    while i + 1 < data.len() {
        if data[i] == 0xFF && (data[i + 1] == 0xD9 || (0xD0..=0xD7).contains(&data[i + 1])) {
            segments.push(data[from..i + 2].to_vec());
            from = i + 2;
            if data[i + 1] == 0xD9 {
                break;
            }
            i += 2;
        } else {
            i += 1;
        }
    }
    (data[..start].to_vec(), segments)
}

/// The frame size of a header, as `restart.rs` of lamelle patches it: the SOF segment's height
/// and width.
pub fn patch_frame_size(header: &mut [u8], width: u16, height: u16) {
    let mut at = 2;
    while !matches!(header[at + 1], 0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF) {
        at += 2 + usize::from(u16::from_be_bytes([header[at + 2], header[at + 3]]));
    }
    header[at + 5..at + 7].copy_from_slice(&height.to_be_bytes());
    header[at + 7..at + 9].copy_from_slice(&width.to_be_bytes());
}

/// A stream of `header` and `segments` as one frame of `width` x `height`, the segment ends
/// renumbered RST0, RST1... and the last one EOI, as lamelle's `restart.rs` builds it.
pub fn restart_block(header: &[u8], segments: &[&[u8]], width: u16, height: u16) -> Vec<u8> {
    let mut stream = header.to_vec();
    patch_frame_size(&mut stream, width, height);
    for (nth, segment) in segments.iter().enumerate() {
        let (data, _) = segment.split_at(segment.len() - 2);
        stream.extend_from_slice(data);
        let marker = if nth + 1 == segments.len() {
            0xD9
        } else {
            0xD0 + (nth % 8) as u8
        };
        stream.extend_from_slice(&[0xFF, marker]);
    }
    stream
}

pub fn fnv1a64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xCBF2_9CE4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01B3)
    })
}

/// Splits a file into a table-specification stream (SOI, its DQT and DHT segments, EOI) and an
/// abbreviated image stream (the rest), as TIFF stores JPEG tiles with JPEGTABLES.
pub fn split_tables(data: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let (mut tables, mut image) = (vec![0xFF, 0xD8], vec![0xFF, 0xD8]);
    let mut at = 2;
    while at + 4 <= data.len() {
        let marker = data[at + 1];
        let length = usize::from(u16::from_be_bytes([data[at + 2], data[at + 3]]));
        let segment = &data[at..at + 2 + length];
        if marker == 0xDA {
            image.extend_from_slice(&data[at..]);
            break;
        }
        if matches!(marker, 0xC4 | 0xDB) {
            tables.extend_from_slice(segment);
        } else {
            image.extend_from_slice(segment);
        }
        at += 2 + length;
    }
    tables.extend_from_slice(&[0xFF, 0xD9]);
    (tables, image)
}
