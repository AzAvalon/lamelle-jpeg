//! The benchmark of crops (`DecodeOptions::with_crop`): a 512-pixel-wide crop of an NDPI-like
//! strip (3840 by 8) and of a 4096 by 4096 frame, against the whole image, with and without
//! restart markers. The images are made on the spot with libjpeg-turbo's encoder (no corpus):
//! a noisy picture, quality 85. RGB into a buffer, one process, the median of `reps` passes of
//! each, after a warm-up; the crop's pixels are checked against the whole image first.
#![cfg(not(target_family = "wasm"))]

use crate::decoders::Error;
use crate::reference::{Encoder, Encoding, picture};
use lamelle_jpeg::{DecodeOptions, Decoder, PixelFormat, Rect};
use std::time::Instant;

/// One case: an image and a crop of it.
pub struct Case {
    pub name: String,
    pub data: Vec<u8>,
    pub crop: Rect,
}

/// The cases: the strip in 4:2:2 and 4:4:4 (one row of MCUs), and the frame in 4:2:0, each
/// without restart markers and with an interval of 8 MCUs (the strip) or of 16 MCUs and of a row
/// (the frame).
pub fn cases() -> Result<Vec<Case>, Error> {
    let mut encoder = Encoder::new()?;
    let mut cases = Vec::new();
    let strip = picture(3840, 8, 1);
    for (subsampling, label) in [(1, "4:2:2"), (0, "4:4:4")] {
        for restart_mcus in [0, 8] {
            let encoding = Encoding {
                subsampling,
                quality: 85,
                restart_mcus,
                progressive: false,
                arithmetic: false,
            };
            cases.push(Case {
                name: format!("3840x8 {label} restart {restart_mcus}"),
                data: encoder.encode(&strip, 3840, 8, encoding)?,
                crop: Rect::new(1664, 0, 512, 8),
            });
        }
    }
    let frame = picture(4096, 4096, 2);
    for restart_mcus in [0, 16, 256] {
        let encoding = Encoding {
            subsampling: 2,
            quality: 85,
            restart_mcus,
            progressive: false,
            arithmetic: false,
        };
        let data = encoder.encode(&frame, 4096, 4096, encoding)?;
        for (crop, where_) in [
            (Rect::new(1792, 1792, 512, 512), "middle"),
            (Rect::new(1792, 0, 512, 512), "top"),
        ] {
            cases.push(Case {
                name: format!("4096x4096 4:2:0 restart {restart_mcus} 512x512 {where_}"),
                data: data.clone(),
                crop,
            });
        }
    }
    Ok(cases)
}

/// The median of `reps` timed runs of `run`, in ms, after one untimed.
fn time(reps: usize, mut run: impl FnMut() -> Result<(), Error>) -> Result<f64, Error> {
    run()?;
    let mut times = Vec::with_capacity(reps);
    for _ in 0..reps {
        let start = Instant::now();
        run()?;
        times.push(start.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(f64::total_cmp);
    Ok(times.get(times.len() / 2).copied().unwrap_or_default())
}

/// For each case: its name, the ms of the whole image and of the crop.
pub fn run(reps: usize) -> Result<Vec<(String, f64, f64)>, Error> {
    let mut decoder = Decoder::new();
    let mut rows = Vec::new();
    for case in cases()? {
        let header = decoder.read_header(&case.data)?;
        let (width, height) = (header.width as usize, header.height as usize);
        let options = DecodeOptions::new(PixelFormat::Rgb);
        let Rect {
            x,
            y,
            width: w,
            height: h,
        } = case.crop;
        let cropped = options.with_crop(x, y, w, h);
        let rect = header
            .cropped_rect(8, case.crop)
            .ok_or("crop outside the image")?;
        let mut whole = vec![0; 3 * width * height];
        let mut part = vec![0; 3 * rect.width as usize * rect.height as usize];
        decoder.decode_into(&case.data, &options, &mut whole, 3 * width)?;
        decoder.decode_into(&case.data, &cropped, &mut part, 3 * rect.width as usize)?;
        let rows_of_whole = whole
            .chunks(3 * width)
            .skip(rect.y as usize)
            .take(rect.height as usize);
        let expected =
            rows_of_whole.flat_map(|it| &it[3 * rect.x as usize..][..3 * rect.width as usize]);
        if !expected.copied().eq(part.iter().copied()) {
            return Err(format!("{}: the crop differs from the whole image", case.name).into());
        }
        let whole_ms = time(reps, || {
            decoder.decode_into(&case.data, &options, &mut whole, 3 * width)?;
            Ok(())
        })?;
        let crop_ms = time(reps, || {
            decoder.decode_into(&case.data, &cropped, &mut part, 3 * rect.width as usize)?;
            Ok(())
        })?;
        rows.push((case.name, whole_ms, crop_ms));
    }
    Ok(rows)
}
