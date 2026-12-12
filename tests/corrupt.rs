//! Damaged files give an error or an image, never a panic: every truncation, and bytes flipped
//! all over each synthetic file.

mod common;

use common::{decode, decode_with, reduced, synthetic_files};
use lamelle_jpeg::{DecodeOptions, Decoder, PixelFormat};

#[test]
fn truncated_files_do_not_panic() {
    let mut decoder = Decoder::new();
    for (_, data) in synthetic_files() {
        // fewer in a debug build, which is ten times slower, and fewer still under MemorySanitizer
        let cuts = if reduced() {
            8
        } else if cfg!(debug_assertions) {
            40
        } else {
            300
        };
        let step = (data.len() / cuts).max(1);
        for len in (0..data.len()).step_by(step) {
            let _ = decode(&mut decoder, &data[..len], PixelFormat::Rgb, 8);
            let lenient = DecodeOptions::new(PixelFormat::Rgb).with_strict(false);
            let _ = decode_with(&mut decoder, &data[..len], &lenient);
        }
    }
}

#[test]
fn flipped_bytes_do_not_panic() {
    let mut decoder = Decoder::new();
    let mut state = 0x1234_5678_9ABC_DEF0u64;
    for (_, data) in synthetic_files() {
        let rounds = if reduced() {
            4
        } else if cfg!(debug_assertions) {
            25
        } else {
            200
        };
        for round in 0..rounds {
            let mut damaged = data.clone();
            for _ in 0..1 + round % 4 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let at = (state % damaged.len() as u64) as usize;
                damaged[at] ^= (state >> 32) as u8 | 1;
            }
            for (format, eighths) in [(PixelFormat::Rgb, 8), (PixelFormat::Gray, 3)] {
                let _ = decode(&mut decoder, &damaged, format, eighths);
                let lenient = DecodeOptions::new(format)
                    .with_scale(eighths)
                    .with_strict(false);
                let _ = decode_with(&mut decoder, &damaged, &lenient);
            }
        }
    }
}
