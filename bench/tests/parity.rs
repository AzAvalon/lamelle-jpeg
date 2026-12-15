//! lamelle-jpeg gives libjpeg-turbo's bytes: every file of the synthetic set and of the
//! directories in `LAMELLE_JPEG_CORPUS` (separated by `:`; real tiles stay outside the
//! repository), in RGB, RGBA and gray, at every scale, and as tiles with JPEGTABLES.
//! `LAMELLE_JPEG_SIMD` picks the instruction set, as for every test.
#![cfg(not(target_family = "wasm"))]

use lamelle_jpeg_bench::corpus::{Tile, read_dir, split_tables, synthetic_dir};
use lamelle_jpeg_bench::decoders::{Decode, Format, Lamelle, Turbo};
use lamelle_jpeg_bench::reference::TurboRaw;
use std::path::PathBuf;

fn corpora() -> Vec<(PathBuf, Vec<Tile>)> {
    let mut dirs = vec![synthetic_dir()];
    if let Ok(extra) = std::env::var("LAMELLE_JPEG_CORPUS") {
        dirs.extend(
            extra
                .split(':')
                .filter(|it| !it.is_empty())
                .map(PathBuf::from),
        );
    }
    dirs.into_iter()
        .map(|dir| {
            let tiles = read_dir(&dir).unwrap_or_else(|error| panic!("{}: {error}", dir.display()));
            (dir, tiles)
        })
        .collect()
}

fn decode(
    decoder: &mut impl Decode,
    data: &[u8],
    format: Format,
    eighths: u8,
) -> Result<Vec<u8>, String> {
    let (width, height) = decoder.size(data, eighths).map_err(|it| it.to_string())?;
    let stride = width * format.bytes_per_pixel();
    let mut out = vec![0; stride * height];
    decoder
        .decode(data, format, eighths, &mut out, stride)
        .map_err(|it| it.to_string())?;
    Ok(out)
}

#[test]
fn lamelle_jpeg_gives_the_bytes_of_libjpeg_turbo() {
    let (mut lamelle, mut turbo) = (Lamelle::default(), Turbo::new().unwrap());
    let mut failures = Vec::new();
    let mut checks = 0;
    for (dir, tiles) in corpora() {
        for tile in &tiles {
            let lossless = lamelle
                .0
                .read_header(&tile.data)
                .is_ok_and(|it| it.coding == lamelle_jpeg::Coding::Lossless);
            for format in [
                Format::Rgb,
                Format::Rgba,
                Format::Gray,
                Format::Bgr,
                Format::Bgra,
            ] {
                for eighths in if lossless { 8..=8 } else { 1..=8 } {
                    // What libjpeg-turbo refuses (gray from lossless RGB) is not compared.
                    let Ok(expected) = decode(&mut turbo, &tile.data, format, eighths) else {
                        continue;
                    };
                    checks += 1;
                    match decode(&mut lamelle, &tile.data, format, eighths) {
                        Ok(got) if got == expected => {}
                        Ok(got) => {
                            let differ = got.iter().zip(&expected).filter(|(a, b)| a != b).count();
                            failures.push(format!(
                                "{}/{} {format:?} {eighths}/8: {differ} bytes differ",
                                dir.display(),
                                tile.name
                            ));
                        }
                        Err(error) => failures.push(format!(
                            "{}/{} {format:?} {eighths}/8: {error}",
                            dir.display(),
                            tile.name
                        )),
                    }
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {checks} decodes differ:\n{}",
        failures.len(),
        failures.join("\n")
    );
    assert!(checks > 0);
}

#[test]
fn tiles_with_jpegtables_give_the_bytes_of_the_whole_file() {
    let (mut whole, mut turbo) = (Lamelle::default(), Turbo::new().unwrap());
    let mut tiled = lamelle_jpeg::Decoder::new();
    for (dir, tiles) in corpora() {
        for tile in &tiles {
            let Some((tables, image)) = split_tables(&tile.data) else {
                continue;
            };
            let Ok(expected) = decode(&mut turbo, &tile.data, Format::Rgb, 8) else {
                continue;
            };
            tiled.set_tables(&tables).unwrap();
            let (width, height) = tiled.read_header(&image).unwrap().scaled_size(8);
            let mut got = vec![0; 3 * width as usize * height as usize];
            let options = lamelle_jpeg::DecodeOptions::new(lamelle_jpeg::PixelFormat::Rgb);
            tiled
                .decode_into(&image, &options, &mut got, 3 * width as usize)
                .unwrap();
            assert!(got == expected, "{}/{}", dir.display(), tile.name);
            assert_eq!(
                decode(&mut whole, &tile.data, Format::Rgb, 8).unwrap(),
                expected
            );
        }
    }
}

/// The test files of more than 8 bits (12-bit DCT, lossless up to 16 bits) and the lossless
/// files of 2 to 8 bits.
fn wide_files() -> Vec<Tile> {
    let dir = synthetic_dir().join("../wide");
    read_dir(&dir).unwrap_or_else(|error| panic!("{}: {error}", dir.display()))
}

#[test]
fn wide_samples_are_those_of_libjpeg_turbo() {
    let (mut lamelle, mut turbo) = (lamelle_jpeg::Decoder::new(), TurboRaw::new().unwrap());
    let (mut turbo8, mut lamelle8) = (Turbo::new().unwrap(), Lamelle::default());
    let mut failures = Vec::new();
    let mut checks = 0;
    for tile in wide_files() {
        let header = lamelle.read_header(&tile.data).unwrap();
        for format in [
            Format::Rgb,
            Format::Rgba,
            Format::Gray,
            Format::Bgr,
            Format::Bgra,
        ] {
            let (expected, got) = if header.is_wide() {
                let Ok(expected) = turbo.decode_wide(&tile.data, format) else {
                    continue;
                };
                let pixel_format = match format {
                    Format::Rgb => lamelle_jpeg::PixelFormat::Rgb,
                    Format::Rgba => lamelle_jpeg::PixelFormat::Rgba,
                    Format::Gray => lamelle_jpeg::PixelFormat::Gray,
                    Format::Bgr => lamelle_jpeg::PixelFormat::Bgr,
                    Format::Bgra => lamelle_jpeg::PixelFormat::Bgra,
                };
                let stride = header.width as usize * format.bytes_per_pixel();
                let mut got = vec![0u16; stride * header.height as usize];
                let options = lamelle_jpeg::DecodeOptions::new(pixel_format);
                let got = lamelle
                    .decode_into_u16(&tile.data, &options, &mut got, stride)
                    .map(|_| got)
                    .map_err(|it| it.to_string());
                (expected, got)
            } else {
                let Ok(expected) = decode(&mut turbo8, &tile.data, format, 8) else {
                    continue;
                };
                let widen = |it: Vec<u8>| it.into_iter().map(u16::from).collect::<Vec<_>>();
                (
                    widen(expected),
                    decode(&mut lamelle8, &tile.data, format, 8).map(widen),
                )
            };
            checks += 1;
            match got {
                Ok(got) if got == expected => {}
                Ok(got) => {
                    let differ = got.iter().zip(&expected).filter(|(a, b)| a != b).count();
                    failures.push(format!("{} {format:?}: {differ} samples differ", tile.name));
                }
                Err(error) => failures.push(format!("{} {format:?}: {error}", tile.name)),
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {checks} differ:\n{}",
        failures.len(),
        failures.join("\n")
    );
    assert!(checks >= 100, "{checks} checks");
}

#[test]
fn raw_planes_are_those_of_libjpeg_turbo() {
    let (mut lamelle, mut turbo) = (lamelle_jpeg::Decoder::new(), TurboRaw::new().unwrap());
    let options = lamelle_jpeg::DecodeOptions::default();
    let (mut checks, mut failures) = (0, Vec::<String>::new());
    for (dir, tiles) in corpora() {
        for tile in &tiles {
            let Ok(header) = lamelle.read_header(&tile.data) else {
                continue;
            };
            let components = usize::from(header.components);
            let Ok((expected, sizes)) = turbo.decode_planes(&tile.data, components) else {
                continue;
            };
            let strides: Vec<usize> = sizes.iter().map(|it| it.0).collect();
            let mut got = vec![0; expected.len()];
            lamelle
                .decode_planes_into(&tile.data, &options, &mut got, &strides)
                .unwrap_or_else(|error| panic!("{}/{}: {error}", dir.display(), tile.name));
            // TurboJPEG pads the planes of subsampled images to whole MCUs: the samples of
            // `plane_size` are compared.
            let (mut ours, mut theirs) = (0, 0);
            for (index, &(stride, padded_height)) in sizes.iter().enumerate() {
                let (width, height) = header.plane_size(index).unwrap();
                for y in 0..height as usize {
                    let at = |start: usize| start + y * stride..start + y * stride + width as usize;
                    if got[at(ours)] != expected[at(theirs)] {
                        failures.push(format!(
                            "{}/{}: plane {index} row {y}",
                            dir.display(),
                            tile.name
                        ));
                        break;
                    }
                }
                ours += stride * height as usize;
                theirs += stride * padded_height;
            }
            checks += 1;
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert!(checks > 10, "{checks} checks");
}

/// Images made with libjpeg-turbo on the spot: every subsampling, restart intervals of one MCU,
/// a few, a row and more than a row, progressive and arithmetic coding, and an NDPI-like strip.
fn encoded_images() -> Vec<(String, Vec<u8>)> {
    use lamelle_jpeg_bench::reference::{Encoder, Encoding, picture};
    let mut encoder = Encoder::new().unwrap();
    let mut images = Vec::new();
    for (width, height) in [(203, 77), (3840, 8), (64, 40)] {
        let rgb = picture(width, height, (width * height) as u32);
        for subsampling in 0..=5 {
            // MCUs of 8, 16 or 32 pixels across
            let mcu = [8, 16, 16, 8, 8, 32][subsampling as usize];
            let row = width.div_ceil(mcu) as i32;
            for (restart_mcus, progressive, arithmetic) in [
                (0, false, false),
                (1, false, false),
                (3, false, false),
                (row, false, false),
                (2 * row + 1, false, false),
                (0, true, false),
                (5, true, false),
                (2, false, true),
            ] {
                let encoding = Encoding {
                    subsampling,
                    quality: 85,
                    restart_mcus,
                    progressive,
                    arithmetic,
                };
                let data = encoder.encode(&rgb, width, height, encoding).unwrap();
                images.push((format!("{width}x{height} {encoding:?}"), data));
            }
        }
    }
    images
}

/// lamelle-jpeg's crops (`DecodeOptions::with_crop`) are rectangles of libjpeg-turbo's whole
/// image, byte for byte, in every format and at several scales: those of the synthetic files and
/// of the files of `encoded_images`.
#[test]
fn crops_are_rectangles_of_libjpeg_turbos_image() {
    let (mut lamelle, mut turbo) = (lamelle_jpeg::Decoder::new(), Turbo::new().unwrap());
    let mut files = encoded_images();
    for tile in read_dir(&synthetic_dir()).unwrap() {
        files.push((tile.name, tile.data));
    }
    let (mut checks, mut failures) = (0, Vec::new());
    let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
    let mut random = |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % n.max(1) as u64) as usize
    };
    for (name, data) in &files {
        let Ok(header) = lamelle.read_header(data) else {
            continue;
        };
        if header.coding == lamelle_jpeg::Coding::Lossless {
            continue;
        }
        for (format, pixel_format) in [
            (Format::Rgb, lamelle_jpeg::PixelFormat::Rgb),
            (Format::Rgba, lamelle_jpeg::PixelFormat::Rgba),
            (Format::Gray, lamelle_jpeg::PixelFormat::Gray),
            (Format::Bgra, lamelle_jpeg::PixelFormat::Bgra),
        ] {
            for eighths in [8, 5, 4, 2, 1] {
                let Ok(whole) = decode(&mut turbo, data, format, eighths) else {
                    continue;
                };
                let (width, height) = header.scaled_size(eighths);
                let (width, height) = (width as usize, height as usize);
                let bytes = format.bytes_per_pixel();
                for _ in 0..12 {
                    let (x, y) = (random(width), random(height));
                    let (w, h) = (1 + random(width - x), 1 + random(height - y));
                    let crop = lamelle_jpeg::Rect::new(x as u32, y as u32, w as u32, h as u32);
                    let rect = header.cropped_rect(eighths, crop).unwrap();
                    let row = rect.width as usize * bytes;
                    let expected: Vec<u8> = whole
                        .chunks(width * bytes)
                        .skip(y)
                        .take(h)
                        .flat_map(|it| &it[rect.x as usize * bytes..][..row])
                        .copied()
                        .collect();
                    let mut got = vec![0; row * h];
                    let options = lamelle_jpeg::DecodeOptions::new(pixel_format)
                        .with_scale(eighths)
                        .with_crop(crop.x, crop.y, crop.width, crop.height);
                    checks += 1;
                    match lamelle.decode_into(data, &options, &mut got, row) {
                        Ok(_) if got == expected => {}
                        Ok(_) => failures.push(format!("{name} {format:?} {eighths}/8 {crop:?}")),
                        Err(error) => failures
                            .push(format!("{name} {format:?} {eighths}/8 {crop:?}: {error}")),
                    }
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {checks} crops differ:\n{}",
        failures.len(),
        failures.join("\n")
    );
    assert!(checks > 5000, "{checks} checks");
}

/// What libjpeg-turbo's own crop (`jpeg_crop_scanline()`) gives at the edges of a crop of 4:2:0
/// and 4:2:2 images: it upsamples the cropped columns as an image of their own, so the first
/// column (and the last, when the crop ends on an iMCU) differs from its whole image, which
/// lamelle-jpeg's crops keep.
#[test]
fn libjpeg_turbos_own_crop_differs_at_its_edges() {
    use lamelle_jpeg_bench::reference::{Encoder, Encoding, picture};
    let (mut turbo, mut raw) = (Turbo::new().unwrap(), TurboRaw::new().unwrap());
    let (width, height) = (203, 77);
    let rgb = picture(width, height, 7);
    for subsampling in [0, 1, 2] {
        let encoding = Encoding {
            subsampling,
            quality: 85,
            restart_mcus: 0,
            progressive: false,
            arithmetic: false,
        };
        let data = Encoder::new()
            .unwrap()
            .encode(&rgb, width, height, encoding)
            .unwrap();
        let whole = decode(&mut turbo, &data, Format::Rgb, 8).unwrap();
        for [x, y, w, h] in [[32, 20, 61, 30], [32, 20, 64, 30]] {
            let theirs = raw
                .decode_cropped(&data, Format::Rgb, 8, [x, y, w, h])
                .unwrap();
            let columns_differ: Vec<usize> = (0..w)
                .filter(|&column| {
                    (0..h).any(|row| {
                        let at = 3 * ((y + row) * width + x + column);
                        whole[at..at + 3] != theirs[3 * (row * w + column)..][..3]
                    })
                })
                .collect();
            eprintln!(
                "subsampling {subsampling}, {w} wide: columns that differ {columns_differ:?}"
            );
            if subsampling == 0 {
                assert!(columns_differ.is_empty());
            } else {
                assert!(columns_differ.iter().all(|&it| it == 0 || it == w - 1));
                assert!(columns_differ.first() == Some(&0));
            }
        }
    }
}
