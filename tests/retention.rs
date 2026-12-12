//! What a decoder keeps between images: bounded by `Limits::max_retained`, freed by `shrink`,
//! and without effect on the pixels of the next image. A decoder that decoded one image first,
//! even a truncated or damaged one, gives for the next what a new one gives.

mod common;

use common::{decode_with, synthetic_files};
use lamelle_jpeg::{DecodeOptions, Decoder, Limits, PixelFormat};

fn options(max_retained: u64) -> DecodeOptions {
    DecodeOptions::new(PixelFormat::Rgb)
        .with_limits(Limits::default().with_max_retained(max_retained))
}

fn largest() -> Vec<u8> {
    synthetic_files()
        .into_iter()
        .filter(|(name, _)| name.ends_with(".jpg"))
        .max_by_key(|(_, data)| data.len())
        .unwrap()
        .1
}

#[test]
fn a_decode_over_the_cap_keeps_nothing() {
    let data = largest();
    let mut decoder = Decoder::new();
    decode_with(&mut decoder, &data, &options(u64::MAX)).unwrap();
    let kept = decoder.retained_bytes();
    assert!(kept > 0);
    decode_with(&mut decoder, &data, &options(kept as u64 - 1)).unwrap();
    assert_eq!(decoder.retained_bytes(), 0);
    decode_with(&mut decoder, &data, &options(u64::MAX)).unwrap();
    decode_with(&mut decoder, &data, &options(kept as u64)).unwrap();
    assert_eq!(decoder.retained_bytes(), kept);
    decode_with(&mut decoder, &data, &options(0)).unwrap();
    assert_eq!(decoder.retained_bytes(), 0);
}

#[test]
fn a_failed_decode_keeps_nothing() {
    let data = largest();
    let mut decoder = Decoder::new();
    decode_with(&mut decoder, &data, &options(u64::MAX)).unwrap();
    assert!(decoder.retained_bytes() > 0);
    let options = options(u64::MAX);
    let mut out = vec![0u8; 3 * 4096 * 4096];
    assert!(
        decoder
            .decode_into(&data[..100], &options, &mut out, 3 * 4096)
            .is_err()
    );
    assert_eq!(decoder.retained_bytes(), 0);
}

#[test]
fn shrink_frees_and_the_next_decode_is_the_same() {
    for (name, data) in synthetic_files() {
        if !name.ends_with(".jpg") {
            continue;
        }
        let options = options(u64::MAX);
        let mut decoder = Decoder::new();
        let first = decode_with(&mut decoder, &data, &options).unwrap();
        decoder.shrink();
        assert_eq!(decoder.retained_bytes(), 0, "{name}");
        assert_eq!(
            decode_with(&mut decoder, &data, &options).unwrap(),
            first,
            "{name}"
        );
    }
}

/// B after A with one decoder is B with a new one, for every A: another image, a truncated one,
/// a damaged one; with the working memory kept, freed by the cap or freed by `shrink`.
#[test]
fn a_decoder_that_decoded_another_image_gives_what_a_new_one_gives() {
    let files: Vec<_> = synthetic_files()
        .into_iter()
        .filter(|(name, data)| name.ends_with(".jpg") && data.len() < 20_000)
        .collect();
    assert!(files.len() > 10);
    let mut seed = 0x9E37_79B9_u32;
    let mut next = move || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as usize
    };
    for (nth, (name_b, b)) in files.iter().enumerate() {
        let wanted = decode_with(&mut Decoder::new(), b, &options(u64::MAX));
        let (name_a, a) = &files[(nth * 7 + 3) % files.len()];
        let mut damaged = a.clone();
        for _ in 0..6 {
            let at = 2 + next() % (damaged.len() - 2);
            damaged[at] ^= 1 << (next() % 8);
        }
        let candidates = [
            ("whole", a.clone()),
            ("truncated", a[..a.len() * 2 / 3].to_vec()),
            ("header only", a[..a.len().min(60)].to_vec()),
            ("damaged", damaged),
        ];
        for (how, first) in &candidates {
            for cap in [u64::MAX, 0] {
                let mut decoder = Decoder::new();
                let _ = decode_with(&mut decoder, first, &options(cap));
                assert_eq!(
                    decode_with(&mut decoder, b, &options(cap)),
                    wanted,
                    "{name_b} after {name_a} ({how}, cap {cap})"
                );
            }
            let mut decoder = Decoder::new();
            let _ = decode_with(&mut decoder, first, &options(u64::MAX));
            decoder.shrink();
            assert_eq!(
                decode_with(&mut decoder, b, &options(u64::MAX)),
                wanted,
                "{name_b} after {name_a} ({how}), shrunk"
            );
        }
    }
}
