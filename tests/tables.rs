//! Tiles that take their tables from a table-specification stream (TIFF's JPEGTABLES) decode to
//! the pixels of the whole file, with one decoder for every tile.

mod common;

use common::{decode, split_tables, synthetic_files};
use lamelle_jpeg::{Decoder, Error, PixelFormat};

#[test]
fn abbreviated_streams_decode_with_their_tables() {
    let mut whole = Decoder::new();
    let mut tiled = Decoder::new();
    for (name, data) in synthetic_files() {
        let (tables, image) = split_tables(&data);
        tiled.set_tables(&tables).unwrap();
        for format in [PixelFormat::Rgb, PixelFormat::Gray] {
            let expected = decode(&mut whole, &data, format, 8);
            let got = decode(&mut tiled, &image, format, 8);
            assert_eq!(got, expected, "{name} {format:?}");
        }
    }
}

#[test]
fn an_abbreviated_stream_needs_its_tables() {
    let (name, data) = synthetic_files()
        .into_iter()
        .find(|(name, _)| name == "pattern-420.jpg")
        .unwrap();
    let (tables, image) = split_tables(&data);
    let mut decoder = Decoder::new();
    assert_eq!(
        decode(&mut decoder, &image, PixelFormat::Rgb, 8),
        Err(Error::MissingTable),
        "{name}"
    );
    decoder.set_tables(&tables).unwrap();
    assert!(decode(&mut decoder, &image, PixelFormat::Rgb, 8).is_ok());
    decoder.clear_tables();
    assert_eq!(
        decode(&mut decoder, &image, PixelFormat::Rgb, 8),
        Err(Error::MissingTable)
    );
}

#[test]
fn a_table_stream_has_only_tables() {
    let (_, data) = synthetic_files()
        .into_iter()
        .find(|(name, _)| name == "pattern-420.jpg")
        .unwrap();
    assert_eq!(
        Decoder::new().set_tables(&data),
        Err(Error::MarkerOutOfPlace)
    );
}
