//! Restart segments decoded on their own, as lamelle reads NDPI and VMS images too large to
//! decode whole (its `restart.rs`): a header with the frame size of a block of segments, then
//! their data, the segment ends renumbered RST0, RST1... and the last one EOI.

mod common;

use common::{decode_with, restart_block, restart_segments, synthetic_dir};
use lamelle_jpeg::{DecodeOptions, Decoder, PixelFormat};

fn read(name: &str) -> Vec<u8> {
    std::fs::read(synthetic_dir().join(name)).unwrap()
}

/// Rows `top..top + height` of an image `width` wide, 3 bytes a pixel.
fn rows(image: &[u8], width: usize, top: usize, height: usize) -> &[u8] {
    &image[3 * width * top..3 * width * (top + height)]
}

/// With a restart after each row of MCUs (8 rows of pixels, 4:4:4), a block of consecutive
/// segments decodes to the same rows of the whole image: no sample depends on another block.
#[test]
fn a_block_of_segments_is_the_rows_of_the_image() {
    let mut decoder = Decoder::new();
    for name in [
        "odd-444-restart-every-row.jpg",
        "pattern-444-restart-every-row.jpg",
    ] {
        let data = read(name);
        let header = decoder.read_header(&data).unwrap();
        assert_eq!(
            u32::from(header.restart_interval),
            header.width.div_ceil(8),
            "{name}"
        );
        let width = header.width as usize;
        let options = DecodeOptions::new(PixelFormat::Rgb);
        let whole = decode_with(&mut decoder, &data, &options).unwrap();
        let (head, segments) = restart_segments(&data);
        assert_eq!(segments.len(), header.height.div_ceil(8) as usize, "{name}");
        for (first, count) in [(0, 1), (1, 2), (2, 3), (segments.len() - 2, 1)] {
            let block: Vec<&[u8]> = segments[first..first + count]
                .iter()
                .map(Vec::as_slice)
                .collect();
            let stream = restart_block(&head, &block, width as u16, 8 * count as u16);
            let got = decode_with(&mut decoder, &stream, &options)
                .unwrap_or_else(|error| panic!("{name} {first}+{count}: {error}"));
            assert!(
                got == rows(&whole, width, 8 * first, 8 * count),
                "{name} {first}+{count}"
            );
        }
    }
}

/// With a restart after each MCU (16 by 16 pixels, 4:2:0), a block of 2 by 2 segments decodes,
/// strict, at every scale; its inner pixels, which upsampling takes from that block alone, are
/// those of the whole image.
#[test]
fn a_rectangle_of_segments_decodes_at_every_scale() {
    let mut decoder = Decoder::new();
    let data = read("pattern-420-restart-every-mcu.jpg");
    let header = decoder.read_header(&data).unwrap();
    assert_eq!(header.restart_interval, 1);
    let (head, segments) = restart_segments(&data);
    let wide = header.width.div_ceil(16) as usize;
    let options = DecodeOptions::new(PixelFormat::Rgb);
    let whole = decode_with(&mut decoder, &data, &options).unwrap();
    for (x, y) in [(0, 0), (3, 2), (wide - 2, 1)] {
        let block: Vec<&[u8]> = [(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)]
            .iter()
            .map(|&(x, y)| segments[y * wide + x].as_slice())
            .collect();
        let stream = restart_block(&head, &block, 32, 32);
        // segments in block order: the decoder sees MCUs left to right, top to bottom, of a
        // frame 2 MCUs wide
        for eighths in 1..=8 {
            let got = decode_with(&mut decoder, &stream, &options.with_scale(eighths));
            let size = (32 * u32::from(eighths)).div_ceil(8) as usize;
            assert_eq!(
                got.map(|it| it.len()).unwrap(),
                3 * size * size,
                "{x},{y} {eighths}/8"
            );
        }
        let got = decode_with(&mut decoder, &stream, &options).unwrap();
        for row in 2..30 {
            let ours = &got[3 * (32 * row + 2)..3 * (32 * row + 30)];
            let start = 3 * (header.width as usize * (16 * y + row) + 16 * x + 2);
            assert!(ours == &whole[start..start + 3 * 28], "{x},{y} row {row}");
        }
    }
}

/// A segment missing from a block (one marker too few) is an error in strict decoding.
#[test]
fn a_missing_segment_is_an_error() {
    let mut decoder = Decoder::new();
    let data = read("odd-420-restart-every-mcu.jpg");
    let (head, segments) = restart_segments(&data);
    let block: Vec<&[u8]> = segments[..3].iter().map(Vec::as_slice).collect();
    let stream = restart_block(&head, &block, 32, 32);
    let options = DecodeOptions::new(PixelFormat::Rgb);
    assert!(decode_with(&mut decoder, &stream, &options).is_err());
    assert!(decode_with(&mut decoder, &stream, &options.with_strict(false)).is_ok());
}
