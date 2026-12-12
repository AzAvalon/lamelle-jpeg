//! Sets of JPEG files, read into memory.

use std::path::{Path, PathBuf};

/// A JPEG file.
pub struct Tile {
    pub name: String,
    pub data: Vec<u8>,
}

/// The `.jpg` files of `dir`, sorted by name.
pub fn read_dir(dir: &Path) -> std::io::Result<Vec<Tile>> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)?
        .map(|entry| entry.map(|it| it.path()))
        .collect::<Result<_, _>>()?;
    paths.retain(|path| {
        path.extension()
            .is_some_and(|it| it.eq_ignore_ascii_case("jpg") || it.eq_ignore_ascii_case("jpeg"))
    });
    paths.sort();
    paths
        .into_iter()
        .map(|path| {
            let name = path
                .file_name()
                .map(|it| it.to_string_lossy().into_owned())
                .unwrap_or_default();
            Ok(Tile {
                name,
                data: std::fs::read(&path)?,
            })
        })
        .collect()
}

/// The synthetic files of the tests of lamelle-jpeg.
pub fn synthetic_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/data/synthetic")
}

/// Splits a file into a table-specification stream (SOI, DQT and DHT segments, EOI) and an
/// abbreviated image stream, as TIFF stores tiles with JPEGTABLES. None if it is not that simple.
pub fn split_tables(data: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    let (mut tables, mut image) = (vec![0xFF, 0xD8], vec![0xFF, 0xD8]);
    let mut at = 2;
    loop {
        let header = data.get(at..at + 4)?;
        let length = usize::from(u16::from_be_bytes([header[2], header[3]]));
        let segment = data.get(at..at + 2 + length)?;
        match header[1] {
            0xDA => {
                image.extend_from_slice(data.get(at..)?);
                tables.extend_from_slice(&[0xFF, 0xD9]);
                return Some((tables, image));
            }
            0xC4 | 0xDB => tables.extend_from_slice(segment),
            _ => image.extend_from_slice(segment),
        }
        at += 2 + length;
    }
}
