//! The benchmark of images of more than 8 bits (12-bit DCT, lossless up to 16 bits): lamelle-jpeg
//! (`decode_into_u16`) against libjpeg-turbo (`tj3Decompress12()`, `tj3Decompress16()`), the only
//! other decoder that reads them. RGB samples into a buffer (gray for images of one component,
//! as libjpeg-turbo converts no lossless image), in one process: each round times
//! each decoder in turn (two warm-up passes, then the median of `reps` passes), the median of the
//! rounds is kept. The samples are compared first and must be identical.
#![cfg(not(target_family = "wasm"))]

use crate::corpus::{Tile, read_dir};
use crate::decoders::{Error, Format};
use crate::reference::TurboRaw;
use std::path::Path;
use std::time::Instant;

/// The decoders, by id.
pub const DECODERS: [&str; 2] = ["lamelle-jpeg", "libjpeg-turbo"];

fn decode(
    decoder: usize,
    lamelle: &mut lamelle_jpeg::Decoder,
    turbo: &mut TurboRaw,
    tile: &Tile,
    out: &mut Vec<u16>,
) -> Result<(), Error> {
    let header = lamelle.read_header(&tile.data)?;
    let (format, channels) = match header.components {
        1 => (lamelle_jpeg::PixelFormat::Gray, 1),
        _ => (lamelle_jpeg::PixelFormat::Rgb, 3),
    };
    if decoder == 0 {
        let stride = channels * header.width as usize;
        out.resize(stride * header.height as usize, 0);
        let options = lamelle_jpeg::DecodeOptions::new(format);
        lamelle.decode_into_u16(&tile.data, &options, out, stride)?;
    } else {
        let format = match channels {
            1 => Format::Gray,
            _ => Format::Rgb,
        };
        *out = turbo.decode_wide(&tile.data, format)?;
    }
    Ok(())
}

/// One corpus: for each decoder, the rounds' times in ms, and the megapixels of the corpus.
pub fn run(dir: &Path, rounds: usize, reps: usize) -> Result<(Vec<Vec<f64>>, f64, usize), Error> {
    let tiles = read_dir(dir)?;
    let (mut lamelle, mut turbo) = (lamelle_jpeg::Decoder::new(), TurboRaw::new()?);
    let (mut ours, mut theirs) = (Vec::new(), Vec::new());
    let mut mpix = 0.0;
    for tile in &tiles {
        decode(0, &mut lamelle, &mut turbo, tile, &mut ours)?;
        decode(1, &mut lamelle, &mut turbo, tile, &mut theirs)?;
        if ours != theirs {
            return Err(format!("{}: samples differ from libjpeg-turbo's", tile.name).into());
        }
        let header = lamelle.read_header(&tile.data)?;
        mpix += f64::from(header.width) * f64::from(header.height) / 1e6;
    }
    let mut times = vec![Vec::new(); DECODERS.len()];
    let mut out = Vec::new();
    for _ in 0..rounds {
        for (decoder, times) in times.iter_mut().enumerate() {
            let mut pass = || -> Result<f64, Error> {
                let start = Instant::now();
                for tile in &tiles {
                    decode(decoder, &mut lamelle, &mut turbo, tile, &mut out)?;
                }
                std::hint::black_box(&out);
                Ok(start.elapsed().as_secs_f64() * 1e3)
            };
            pass()?;
            pass()?;
            let mut passes = (0..reps).map(|_| pass()).collect::<Result<Vec<_>, _>>()?;
            passes.sort_by(f64::total_cmp);
            times.push(passes[passes.len() / 2]);
        }
    }
    Ok((times, mpix, tiles.len()))
}
