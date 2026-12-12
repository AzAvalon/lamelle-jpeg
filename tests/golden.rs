//! The synthetic files decode to the bytes of libjpeg-turbo, recorded in golden.txt, in every
//! format and at every scale.

mod common;

use common::{decode, fnv1a64, reduced, synthetic_dir, synthetic_files};
use lamelle_jpeg::{Decoder, PixelFormat};

#[test]
fn synthetic_files_decode_to_their_golden_bytes() {
    let golden = std::fs::read_to_string(synthetic_dir().join("golden.txt")).unwrap();
    let files = synthetic_files();
    let mut decoder = Decoder::new();
    let mut checked = 0;
    for line in golden.lines().filter(|line| !line.starts_with('#')) {
        let [name, format, eighths, hash] = line.split(' ').collect::<Vec<_>>()[..] else {
            panic!("{line}")
        };
        let format = match format {
            "rgb" => PixelFormat::Rgb,
            _ => PixelFormat::Gray,
        };
        let eighths: u8 = eighths.parse().unwrap();
        // under MemorySanitizer: full size only, every file and format
        if reduced() && eighths != 8 {
            continue;
        }
        let (_, data) = files.iter().find(|(it, _)| it == name).unwrap();
        let pixels = decode(&mut decoder, data, format, eighths)
            .unwrap_or_else(|error| panic!("{name} {format:?} {eighths}/8: {error}"));
        assert_eq!(
            format!("{:016x}", fnv1a64(&pixels)),
            hash,
            "{name} {format:?} {eighths}/8"
        );
        checked += 1;
    }
    assert!(
        checked > if reduced() { 60 } else { 400 },
        "{checked} checks"
    );
}
