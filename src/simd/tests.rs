//! Every kernel of every instruction set the processor has gives the bytes of the scalar code.

use super::idct::{WEIGHTS_2, WEIGHTS_4, WEIGHTS_8, transform};
use super::vector::Simd;
use crate::coefficients::block::Block;
use crate::color::ycc::ycc_to_rgb;
use crate::idct::tests::Random;
use crate::idct::{inverse_transform_12, inverse_transform_scalar, transform_12};

/// `LAMELLE_JPEG_EXPECT_ISA` names a level that this run must cover: a processor or a build without
/// it fails here, where the other tests would pass without a word.
#[test]
fn covers_the_expected_isa() {
    if let Ok(name) = std::env::var("LAMELLE_JPEG_EXPECT_ISA") {
        let available = super::isa::available();
        assert!(available.contains(&name.as_str()), "{name}: {available:?}");
    }
}

/// Blocks: random of growing range, extreme values, and a few by hand.
fn blocks() -> Vec<Block> {
    let mut random = Random(0x9E37_79B9);
    let mut blocks = Vec::new();
    for limit in [16, 256, 1024, 2047, 8191, i16::MAX] {
        // Miri runs ~100x slower: fewer blocks
        blocks.extend((0..if cfg!(miri) { 2 } else { 4000 }).map(|_| random.block(limit)));
    }
    for value in [i16::MIN, -1, 1, i16::MAX] {
        blocks.push(Block([value; 64]));
        let mut dc = Block([0; 64]);
        dc.0[0] = value;
        blocks.push(dc);
    }
    blocks.push(Block(core::array::from_fn(|k| {
        if k % 2 == 0 { i16::MAX } else { i16::MIN }
    })));
    blocks
}

fn quants() -> [Block; 3] {
    [
        Block([1; 64]),
        Block(core::array::from_fn(|k| 1 + k as i16)),
        Block([255; 64]),
    ]
}

fn scalar(size: usize, block: &Block, quant: &Block) -> [[u8; 8]; 8] {
    let mut out = [0; 64];
    inverse_transform_scalar(core::slice::from_ref(block), quant, size, &mut out, 8).unwrap();
    let mut rows = [[0; 8]; 8];
    for (row, from) in rows.iter_mut().zip(out.as_chunks::<8>().0) {
        row[..size].copy_from_slice(&from[..size]);
    }
    rows
}

fn trim(size: usize, mut rows: [[u8; 8]; 8]) -> [[u8; 8]; 8] {
    for (y, row) in rows.iter_mut().enumerate() {
        for (x, sample) in row.iter_mut().enumerate() {
            if x >= size || y >= size {
                *sample = 0;
            }
        }
    }
    rows
}

/// Every (Cb, Cr) with several Y, and every Y with several (Cb, Cr), as [Y, Cb, Cr].
fn colours() -> Vec<[u8; 3]> {
    let mut triples = Vec::new();
    for y in [0u8, 1, 16, 77, 128, 200, 235, 254, 255] {
        // Miri runs ~100x slower: every 51st (Cb, Cr)
        let step = if cfg!(miri) { 51 } else { 1 };
        for cb in (0..=255u8).step_by(step) {
            triples.extend((0..=255u8).step_by(step).map(|cr| [y, cb, cr]));
        }
    }
    for (cb, cr) in [(0u8, 0u8), (255, 255), (0, 255), (128, 128), (90, 200)] {
        triples.extend((0..=255u8).map(|y| [y, cb, cr]));
    }
    triples
}

/// The conversion of [`colours`]: RGB, RGBA, BGR and BGRA.
#[inline(always)]
fn check_colour<S: Simd<L>, const L: usize>(s: S) {
    let triples = colours();
    // A width that is not a whole number of steps: AVX2 ends with a vector over the one before
    // (on a pixel pair), the others leave the rest.
    let triples = &triples[..triples.len() - 7];
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    let overlaps = S::BYTE_SHUFFLE;
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    let overlaps = false;
    let whole = if overlaps && !triples.len().is_multiple_of(16 * L) {
        triples.len() & !1
    } else {
        triples.len() / (16 * L) * 16 * L
    };
    let [y, cb, cr] = [0, 1, 2].map(|i| triples.iter().map(|it| it[i]).collect::<Vec<_>>());
    let expected: Vec<[u8; 3]> = triples
        .iter()
        .map(|&[y, cb, cr]| ycc_to_rgb(y, cb, cr))
        .collect();

    let mut rgb = vec![0; 3 * y.len()];
    let done = super::rows::ycc::<S, L, 3, false>(s, &y, &cb, &cr, &mut rgb);
    assert_eq!(done, whole);
    assert_eq!(rgb[..3 * done], expected[..done].as_flattened()[..]);
    let mut rgba = vec![0; 4 * y.len()];
    let done = super::rows::ycc::<S, L, 4, false>(s, &y, &cb, &cr, &mut rgba);
    let expected_rgba: Vec<u8> = expected[..done]
        .iter()
        .flat_map(|&[r, g, b]| [r, g, b, 255])
        .collect();
    assert_eq!(rgba[..4 * done], expected_rgba[..]);
    // blue first
    let mut bgr = vec![0; 3 * y.len()];
    let done = super::rows::ycc::<S, L, 3, true>(s, &y, &cb, &cr, &mut bgr);
    assert_eq!(done, whole);
    let expected_bgr: Vec<u8> = expected[..done]
        .iter()
        .flat_map(|&[r, g, b]| [b, g, r])
        .collect();
    assert_eq!(bgr[..3 * done], expected_bgr[..]);
    let mut bgra = vec![0; 4 * y.len()];
    let done = super::rows::ycc::<S, L, 4, true>(s, &y, &cb, &cr, &mut bgra);
    let expected_bgra: Vec<u8> = expected[..done]
        .iter()
        .flat_map(|&[r, g, b]| [b, g, r, 255])
        .collect();
    assert_eq!(bgra[..4 * done], expected_bgra[..]);

    // Interleaving alone, from three rows.
    let mut out = vec![0; 3 * y.len()];
    let done = super::rows::interleave::<S, L, 3>(s, &y, &cb, &cr, &mut out);
    let expected: Vec<u8> = triples[..done].as_flattened().to_vec();
    assert_eq!(out[..3 * done], expected[..]);
}

/// The same rows of every length around the vector, the end of each done as the rest.
#[inline(always)]
fn check_colour_lengths<S: Simd<L>, const L: usize>(s: S) {
    let mut random = Random(0x1E46);
    for len in 0..=5 * 16 * L + 1 {
        let [y, cb, cr] =
            [(); 3].map(|()| (0..len).map(|_| random.next() as u8).collect::<Vec<u8>>());
        let mut got = vec![0; 3 * len];
        let done = super::rows::ycc::<S, L, 3, false>(s, &y, &cb, &cr, &mut got);
        assert!(done <= len && len - done < 16 * L);
        let expected: Vec<u8> = (0..done)
            .flat_map(|x| ycc_to_rgb(y[x], cb[x], cr[x]))
            .collect();
        assert_eq!(got[..3 * done], expected[..], "ycc, {len}");
        assert!(got[3 * done..].iter().all(|&it| it == 0));
        let mut got = vec![0; 3 * len];
        let done = super::rows::interleave::<S, L, 3>(s, &y, &cb, &cr, &mut got);
        assert!(done <= len && len - done < 16 * L);
        let expected: Vec<u8> = (0..done).flat_map(|x| [y[x], cb[x], cr[x]]).collect();
        assert_eq!(got[..3 * done], expected[..], "planar, {len}");
    }
}

/// Fancy upsampling of random rows, against libjpeg's formulas.
#[inline(always)]
fn check_upsampling<S: Simd<L>, const L: usize>(s: S) {
    let mut random = Random(0xDEAD_BEEF);
    for width in [16, 31, 32, 64, 100, 257] {
        let mut row = |len: usize| (0..len).map(|_| random.next() as u8).collect::<Vec<u8>>();
        // One sample before, and room after, as the planes have.
        let (near, far) = (row(width + 40), row(width + 40));
        let mut out = vec![0; 2 * width + 64];
        let done = super::rows::h2v1(s, &near, width, &mut out);
        for i in 0..done {
            let (left, this, right) = (
                u16::from(near[i]),
                u16::from(near[i + 1]),
                u16::from(near[i + 2]),
            );
            assert_eq!(
                out[2 * i],
                ((3 * this + left + 1) >> 2) as u8,
                "h2v1 width {width} at {i}"
            );
            assert_eq!(
                out[2 * i + 1],
                ((3 * this + right + 2) >> 2) as u8,
                "h2v1 width {width} at {i}"
            );
        }
        let done = super::rows::h2v2(s, &near, &far, width, &mut out);
        let sum = |i: usize| 3 * u16::from(near[i]) + u16::from(far[i]);
        for i in 0..done {
            assert_eq!(
                out[2 * i],
                ((3 * sum(i + 1) + sum(i) + 8) >> 4) as u8,
                "h2v2 width {width} at {i}"
            );
            assert_eq!(
                out[2 * i + 1],
                ((3 * sum(i + 1) + sum(i + 2) + 7) >> 4) as u8,
                "h2v2 width {width} at {i}"
            );
        }
        assert!(done >= (width / (16 * L) * 16 * L).saturating_sub(16 * L));
    }
}

/// Fused upsampling and colour conversion, against libjpeg's formulas then the scalar colour code.
#[inline(always)]
fn check_fused<S: Simd<L>, const L: usize>(s: S) {
    let mut random = Random(0xFACE);
    // whole vectors, then rows that end with a vector over the one before, odd ones a pixel short
    for width in [32, 64, 96, 128, 17, 20, 40, 47, 100, 129, 240, 241] {
        let mut row = |len: usize| (0..len).map(|_| random.next() as u8).collect::<Vec<u8>>();
        let y = row(width);
        // chroma rows start one sample early, with room after
        let (cb, cr) = (
            [row(width / 2 + 40), row(width / 2 + 40)],
            [row(width / 2 + 40), row(width / 2 + 40)],
        );
        for two_rows in [true, false] {
            let upsampled = |[near, far]: &[Vec<u8>; 2], x: usize| -> u8 {
                let (i, odd) = (x / 2 + 1, x % 2 == 1);
                let side = if odd { i + 1 } else { i - 1 };
                if two_rows {
                    let sum = |j: usize| 3 * u16::from(near[j]) + u16::from(far[j]);
                    ((3 * sum(i) + sum(side) + if odd { 7 } else { 8 }) >> 4) as u8
                } else {
                    ((3 * u16::from(near[i]) + u16::from(near[side]) + if odd { 2 } else { 1 })
                        >> 2) as u8
                }
            };
            let expected: Vec<[u8; 3]> = (0..width)
                .map(|x| ycc_to_rgb(y[x], upsampled(&cb, x), upsampled(&cr, x)))
                .collect();
            let far = usize::from(two_rows);
            let (cb, cr) = ([&cb[0][..], &cb[far][..]], [&cr[0][..], &cr[far][..]]);
            // the same pixels in RGBA, BGR and BGRA, from the same number done
            let others: [(usize, [usize; 3], Option<u8>); 3] = [
                (4, [0, 1, 2], Some(255)),
                (3, [2, 1, 0], None),
                (4, [2, 1, 0], Some(255)),
            ];
            for (nth, (bytes, order, alpha)) in others.into_iter().enumerate() {
                let mut got = vec![0; bytes * width];
                let done = match (two_rows, nth) {
                    (true, 0) => super::rows::h2v2_rgba::<S, L>(s, &y, cb, cr, &mut got),
                    (true, 1) => super::rows::h2v2_bgr::<S, L>(s, &y, cb, cr, &mut got),
                    (true, _) => super::rows::h2v2_bgra::<S, L>(s, &y, cb, cr, &mut got),
                    (false, 0) => super::rows::h2v1_rgba::<S, L>(s, &y, cb, cr, &mut got),
                    (false, 1) => super::rows::h2v1_bgr::<S, L>(s, &y, cb, cr, &mut got),
                    (false, _) => super::rows::h2v1_bgra::<S, L>(s, &y, cb, cr, &mut got),
                };
                let expected: Vec<u8> = expected[..done]
                    .iter()
                    .flat_map(|pixel| order.map(|it| pixel[it]).into_iter().chain(alpha))
                    .collect();
                assert_eq!(got[..bytes * done], expected[..], "width {width}, {nth}");
            }
            let mut rgb = vec![0; 3 * width];
            let done = if two_rows {
                super::rows::h2v2_rgb::<S, L>(s, &y, cb, cr, &mut rgb)
            } else {
                super::rows::h2v1_rgb::<S, L>(s, &y, cb, cr, &mut rgb)
            };
            // none on SSE2
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            let skipped = !S::BYTE_SHUFFLE;
            #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
            let skipped = false;
            let whole = if skipped || width < 16 * L {
                0
            } else {
                width & !1
            };
            assert_eq!(done, whole, "width {width}");
            assert_eq!(
                rgb[..3 * done],
                expected[..done].as_flattened()[..],
                "width {width}, two rows {two_rows}"
            );
        }
    }
}

#[inline(always)]
fn check<S: Simd<L>, const L: usize>(s: S) {
    check_12(s);
    check_wide(s);
    check_colour(s);
    check_colour_lengths(s);
    check_fused(s);
    check_upsampling(s);
    check_transforms(s);
}

/// The 8 by 8, 4 by 4 and 2 by 2 transforms, of whole blocks and of top-left quarters.
#[inline(always)]
fn check_transforms<S: Simd<L>, const L: usize>(s: S) {
    for quant in &quants() {
        for chunk in blocks().as_chunks::<L>().0 {
            let refs: [&Block; L] = chunk.each_ref();
            let mut results = vec![
                (
                    8,
                    transform::<S, L, 4, 11, 18, false>(s, &WEIGHTS_8, refs, quant),
                ),
                (
                    4,
                    transform::<S, L, 2, 12, 19, false>(s, &WEIGHTS_4, refs, quant),
                ),
                (
                    2,
                    transform::<S, L, 1, 13, 20, false>(s, &WEIGHTS_2, refs, quant),
                ),
            ];
            let is_quarter = |block: &&Block| {
                block
                    .0
                    .iter()
                    .enumerate()
                    .all(|(k, &it)| it == 0 || (k / 8 < 4 && k % 8 < 4))
            };
            if refs.iter().all(is_quarter) {
                results.extend([
                    (
                        8,
                        transform::<S, L, 4, 11, 18, true>(s, &WEIGHTS_8, refs, quant),
                    ),
                    (
                        4,
                        transform::<S, L, 2, 12, 19, true>(s, &WEIGHTS_4, refs, quant),
                    ),
                    (
                        2,
                        transform::<S, L, 1, 13, 20, true>(s, &WEIGHTS_2, refs, quant),
                    ),
                ]);
            }
            for (size, samples) in results {
                for (block, samples) in chunk.iter().zip(samples) {
                    assert_eq!(
                        trim(size, samples),
                        scalar(size, block, quant),
                        "size {size}: {:?}",
                        block.0
                    );
                }
            }
        }
    }
}

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature = "sse2"
))]
#[test]
fn sse2_kernels_are_the_scalar_code() {
    check(super::vector::Sse2);
}

/// [`check`] with AVX2, each part in a function, and a stack frame, of its own: the kernels all
/// inlined into one frame need more than the 2 MiB stack of a test thread in an unoptimised build
/// (MemorySanitizer).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn check_avx2(s: super::vector::Avx2) {
    macro_rules! on_avx2 {
        ($($part:ident),+) => {$({
            #[target_feature(enable = "avx2")]
            #[inline(never)]
            fn part(s: super::vector::Avx2) {
                $part(s);
            }
            // SAFETY: an `Avx2` exists only on a processor with AVX2 (`Avx2::detect`).
            unsafe { part(s) };
        })+};
    }
    on_avx2!(
        check_12,
        check_wide,
        check_colour,
        check_colour_lengths,
        check_fused,
        check_upsampling,
        check_transforms
    );
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[test]
fn avx2_kernels_are_the_scalar_code() {
    let Some(s) = super::vector::Avx2::detect() else {
        eprintln!("no AVX2 here: not tested");
        return;
    };
    check_avx2(s);
}

/// Whether the AVX-512 tests run here.
#[cfg(all(feature = "avx512", any(target_arch = "x86", target_arch = "x86_64")))]
fn avx512() -> bool {
    let has = super::isa::has_avx512();
    if !has {
        eprintln!("no AVX-512 here: not tested");
    }
    has
}

/// The AVX-512 8 by 8 transform, on rows of every length around its pairs, of blocks of every
/// kind in every order.
#[cfg(all(feature = "avx512", any(target_arch = "x86", target_arch = "x86_64")))]
#[test]
fn avx512_transform_is_the_scalar_code() {
    if !avx512() {
        return;
    }
    let blocks = sparse_blocks();
    for quant in &quants() {
        for len in [1, 2, 3, 4, 5, 37] {
            for row in blocks.chunks(len) {
                let stride = 8 * row.len() + 3;
                let mut expected = vec![0; stride * 8];
                inverse_transform_scalar(row, quant, 8, &mut expected, stride).unwrap();
                let mut got = vec![0; stride * 8];
                let mut out = super::Out::new(&mut got, stride, 8);
                // SAFETY: the processor has AVX-512 (`avx512`).
                unsafe { super::idct_avx512::transform_8(row, quant, &mut out) };
                assert!(!out.misfit);
                assert_eq!(got, expected, "{len} blocks");
            }
        }
    }
}

/// The AVX-512 conversion of [`colours`], in every format.
#[cfg(all(feature = "avx512", any(target_arch = "x86", target_arch = "x86_64")))]
#[test]
fn avx512_colour_is_the_scalar_code() {
    if !avx512() {
        return;
    }
    let triples = colours();
    check_avx512_colour::<3, false>(&triples);
    check_avx512_colour::<4, false>(&triples);
    check_avx512_colour::<3, true>(&triples);
    check_avx512_colour::<4, true>(&triples);
}

/// [`avx512_colour_is_the_scalar_code`] for one pixel format.
#[cfg(all(feature = "avx512", any(target_arch = "x86", target_arch = "x86_64")))]
fn check_avx512_colour<const BYTES: usize, const BGR: bool>(triples: &[[u8; 3]]) {
    let [y, cb, cr] = [0, 1, 2].map(|i| triples.iter().map(|it| it[i]).collect::<Vec<_>>());
    let mut got = vec![0; BYTES * triples.len()];
    // SAFETY: the processor has AVX-512 (`avx512`).
    let done = unsafe { super::fused_avx512::ycc::<BYTES, BGR>(&y, &cb, &cr, &mut got) };
    assert_eq!(done, triples.len());
    for (&[y, cb, cr], got) in triples.iter().zip(got.as_chunks::<BYTES>().0) {
        let [r, g, b] = ycc_to_rgb(y, cb, cr);
        let expected = if BGR { [b, g, r, 255] } else { [r, g, b, 255] };
        assert_eq!(
            got[..],
            expected[..BYTES],
            "{BYTES} bytes, blue first {BGR}: {y} {cb} {cr}"
        );
    }
}

/// The AVX-512 row kernels against the scalar code, on random rows of every length around their
/// vector, every format, with no room after.
#[cfg(all(feature = "avx512", any(target_arch = "x86", target_arch = "x86_64")))]
#[test]
fn avx512_rows_are_the_scalar_code() {
    if !avx512() {
        return;
    }
    let mut random = Random(0x0A5C_E55E);
    for width in (64..=200).chain([240, 241, 256, 512, 3840]) {
        let mut row = |len: usize| -> Vec<u8> {
            // the extremes often, for the saturation
            let byte = |it: u64| match it % 4 {
                0 => 0,
                1 => 255,
                _ => (it >> 8) as u8,
            };
            (0..len).map(|_| byte(random.next())).collect()
        };
        let [y, cb, cr] = [(); 3].map(|()| row(width));
        // chroma rows start one sample early and end one late
        let [cb_near, cb_far, cr_near, cr_far] = [(); 4].map(|()| row(width.div_ceil(2) + 2));
        check_avx512_format::<3, false>(&y, &cb, &cr, [[&cb_near, &cb_far], [&cr_near, &cr_far]]);
        check_avx512_format::<4, false>(&y, &cb, &cr, [[&cb_near, &cb_far], [&cr_near, &cr_far]]);
        check_avx512_format::<3, true>(&y, &cb, &cr, [[&cb_near, &cb_far], [&cr_near, &cr_far]]);
        check_avx512_format::<4, true>(&y, &cb, &cr, [[&cb_near, &cb_far], [&cr_near, &cr_far]]);
    }
}

/// [`avx512_rows_are_the_scalar_code`] for one pixel format.
#[cfg(all(feature = "avx512", any(target_arch = "x86", target_arch = "x86_64")))]
fn check_avx512_format<const BYTES: usize, const BGR: bool>(
    y: &[u8],
    cb: &[u8],
    cr: &[u8],
    [cb_rows, cr_rows]: [[&[u8]; 2]; 2],
) {
    use super::fused_avx512 as wide;
    let width = y.len();
    let pixels = |colour: &dyn Fn(usize) -> [u8; 3], done: usize| -> Vec<u8> {
        let mut out = vec![0; BYTES * width];
        for (x, to) in out
            .as_chunks_mut::<BYTES>()
            .0
            .iter_mut()
            .take(done)
            .enumerate()
        {
            let mut pixel = [255; 4];
            pixel[..3].copy_from_slice(&colour(x));
            if BGR {
                pixel[..3].reverse();
            }
            to.copy_from_slice(&pixel[..BYTES]);
        }
        out
    };
    // the whole row, but its last pixel if that is odd and past the last whole vector
    let whole = if width.is_multiple_of(64) {
        width
    } else {
        width & !1
    };

    let mut got = vec![0; BYTES * width];
    // SAFETY: the processor has AVX-512 (`avx512`).
    let done = unsafe { wide::ycc::<BYTES, BGR>(y, cb, cr, &mut got) };
    assert_eq!(done, whole, "width {width}");
    let expected = pixels(&|x| ycc_to_rgb(y[x], cb[x], cr[x]), done);
    assert_eq!(got, expected, "ycc, width {width}");

    // three rows, blue first being the caller's order of them
    if !BGR {
        let mut got = vec![0; BYTES * width];
        // SAFETY: as above.
        let done = unsafe { wide::interleave::<BYTES>(y, cb, cr, &mut got) };
        assert_eq!(done, whole, "width {width}");
        assert_eq!(
            got,
            pixels(&|x| [y[x], cb[x], cr[x]], done),
            "planar, {width}"
        );
    }

    for two_rows in [false, true] {
        let upsampled = |[near, far]: [&[u8]; 2], x: usize| -> u8 {
            let (i, odd) = (x / 2 + 1, x % 2 == 1);
            let side = if odd { i + 1 } else { i - 1 };
            if two_rows {
                let sum = |j: usize| 3 * u16::from(near[j]) + u16::from(far[j]);
                ((3 * sum(i) + sum(side) + if odd { 7 } else { 8 }) >> 4) as u8
            } else {
                let sum = 3 * u16::from(near[i]) + u16::from(near[side]);
                ((sum + if odd { 2 } else { 1 }) >> 2) as u8
            }
        };
        let mut got = vec![0; BYTES * width];
        let (cb, cr) = (cb_rows, cr_rows);
        let done = if two_rows {
            // SAFETY: as above.
            unsafe { wide::ycc_upsampled::<BYTES, true, BGR>(y, cb, cr, &mut got) }
        } else {
            // SAFETY: as above.
            unsafe { wide::ycc_upsampled::<BYTES, false, BGR>(y, cb, cr, &mut got) }
        };
        assert_eq!(done, whole, "width {width}");
        let expected = pixels(
            &|x| ycc_to_rgb(y[x], upsampled(cb, x), upsampled(cr, x)),
            done,
        );
        assert_eq!(got, expected, "two rows {two_rows}, width {width}");
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn neon_kernels_are_the_scalar_code() {
    check(super::vector::Neon);
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[test]
fn simd128_kernels_are_the_scalar_code() {
    check(super::vector::Wasm);
}

/// [`blocks`], and the same with only some coefficients kept: the DC alone, one column or row,
/// the top-left 4 by 4, one coefficient: the shapes the kernels pick shortcuts for.
fn sparse_blocks() -> Vec<Block> {
    let keeps: [fn(usize) -> bool; 6] = [
        |k| k == 0,
        |k| k % 8 == 0,
        |k| k < 8,
        |k| k / 8 < 4 && k % 8 < 4,
        |k| k / 8 < 2 && k % 8 < 2,
        |k| k == 0 || k == 36,
    ];
    let mut out = blocks();
    let some: Vec<Block> = out.iter().step_by(7).copied().collect();
    for keep in keeps {
        out.extend(some.iter().map(|block| {
            Block(core::array::from_fn(
                |k| if keep(k) { block.0[k] } else { 0 },
            ))
        }));
    }
    let mut random = Random(0x5EED);
    for _ in 0..if cfg!(miri) { 5 } else { 2000 } {
        let mut block = Block([0; 64]);
        let k = (random.next() % 64) as usize;
        block.0[k] = (random.next() % 4096) as i16 - 2048;
        out.push(block);
    }
    out
}

/// What the dispatch picks on this processor (at most `LAMELLE_JPEG_SIMD`), on rows of blocks.
#[test]
fn dispatched_transform_is_the_scalar_code() {
    let blocks = sparse_blocks();
    for quant in &quants() {
        for size in [8, 4, 2] {
            for row in blocks.chunks(37) {
                let stride = size * row.len() + 3;
                let mut expected = vec![0; stride * size];
                inverse_transform_scalar(row, quant, size, &mut expected, stride).unwrap();
                let mut got = vec![0; stride * size];
                let mut out = super::Out::new(&mut got, stride, size);
                if super::inverse_transform(size, row, quant, &mut out) {
                    assert!(!out.misfit);
                    assert_eq!(got, expected, "size {size}");
                }
            }
        }
    }
}

/// Samples of the exact size take every block; with one byte less, the last block is refused and
/// nothing of it is written.
#[test]
fn transform_stays_within_the_samples() {
    const UNTOUCHED: u8 = 0xA5;
    let blocks = sparse_blocks();
    let [quant, ..] = quants();
    for size in [8, 4, 2] {
        for count in 1..=9 {
            for (row, gap) in blocks
                .chunks_exact(count)
                .take(40)
                .zip([0, 3].into_iter().cycle())
            {
                let stride = size * count + gap;
                let exact = (size - 1) * stride + count * size;
                for (len, fit) in [(exact, count), (exact - 1, count - 1)] {
                    let mut expected = vec![UNTOUCHED; size * stride];
                    let (fitting, _) = row.split_at(fit);
                    inverse_transform_scalar(fitting, &quant, size, &mut expected, stride).unwrap();
                    // the bytes past `len` are there, to see what is written to them
                    let mut got = vec![UNTOUCHED; size * stride];
                    let mut out = super::Out::new(&mut got[..len], stride, size);
                    if super::inverse_transform(size, row, &quant, &mut out) {
                        assert_eq!(out.misfit, fit < count, "size {size}, {count} blocks");
                        assert_eq!(got, expected, "size {size}, {count} blocks");
                    }
                }
            }
        }
    }
}

/// The quantization steps of 12-bit images: also the largest, and negative ones (a step above
/// 32767 turns negative, as `ISLOW_MULT_TYPE` is a `short`).
fn quants_12() -> [Block; 5] {
    let [ones, growing, large] = quants();
    let negative = Block(core::array::from_fn(|k| {
        if k % 3 == 0 { i16::MIN } else { -1 - k as i16 }
    }));
    [ones, growing, large, Block([i16::MAX; 64]), negative]
}

/// Whether every dequantized coefficient of `block` fits in 16 bits.
fn fits_in_16_bits(block: &Block, quant: &Block) -> bool {
    let mut products = block.0.iter().zip(&quant.0);
    products.all(|(&coef, &step)| i16::try_from(i32::from(coef) * i32::from(step)).is_ok())
}

/// The 12-bit kernel gives the samples of the scalar code wherever it runs, and declines exactly
/// where a dequantized coefficient does not fit in 16 bits.
fn check_12<S: Simd<L>, const L: usize>(s: S) {
    let is_quarter = |block: &&Block| {
        let mut coefficients = block.0.iter().enumerate();
        coefficients.all(|(k, &it)| it == 0 || (k / 8 < 4 && k % 8 < 4))
    };
    for quant in &quants_12() {
        for chunk in sparse_blocks()
            .as_chunks::<L>()
            .0
            .iter()
            .step_by(if cfg!(miri) { 97 } else { 3 })
        {
            let refs: [&Block; L] = chunk.each_ref();
            let fits = refs.iter().all(|block| fits_in_16_bits(block, quant));
            let mut results = vec![super::idct12::transform::<S, L, false>(s, refs, quant)];
            if refs.iter().all(is_quarter) {
                results.push(super::idct12::transform::<S, L, true>(s, refs, quant));
            }
            for samples in results {
                assert_eq!(samples.is_some(), fits);
                for (part, block) in chunk.iter().enumerate().filter(|_| fits) {
                    let samples = samples.unwrap();
                    let rows: [[u16; 8]; 8] = core::array::from_fn(|y| samples[y][part]);
                    assert_eq!(rows, transform_12(block, quant), "{:?}", block.0);
                }
            }
        }
    }
}

/// What the dispatch picks for 12-bit images on this processor (at most `LAMELLE_JPEG_SIMD`),
/// on rows of blocks, the coefficients too large for its 32 bits included.
#[test]
fn dispatched_12_bit_transform_is_the_scalar_code() {
    let blocks = sparse_blocks();
    for quant in &quants_12() {
        for row in blocks.chunks(37).step_by(if cfg!(miri) { 41 } else { 1 }) {
            let stride = 8 * row.len() + 3;
            let mut expected = vec![0; stride * 8];
            inverse_transform_12(row, quant, 8, &mut expected, stride).unwrap();
            let mut got = vec![0; stride * 8];
            if super::inverse_transform_12(row, quant, &mut got, stride) {
                assert_eq!(got, expected);
            }
        }
    }
}

/// Rows of 16-bit samples: of at most `max`, random and the extremes.
fn wide_rows(random: &mut Random, len: usize, max: u16) -> Vec<u16> {
    let mut row: Vec<u16> = (0..len)
        .map(|_| (random.next() % (u64::from(max) + 1)) as u16)
        .collect();
    let ends = len.min(4);
    row[..ends].copy_from_slice(&[0, max, 0, max][..ends]);
    row
}

/// The 16-bit kernels give the scalar code's samples: colour conversion and upsampling of 12-bit
/// samples, interleaving of any.
fn check_wide<S: Simd<L>, const L: usize>(s: S) {
    use crate::color::wide;
    use crate::options::PixelFormat;
    let mut random = Random(0x0C0F_FEE5);
    for len in [0, 7, 8, 16, 17, 33, 100, 257] {
        for _ in 0..if cfg!(miri) { 1 } else { 20 } {
            let [a, b, c] = [(); 3].map(|()| wide_rows(&mut random, len + 2, 4095));
            for (channels, format) in [
                (3, PixelFormat::Rgb),
                (4, PixelFormat::Rgba),
                (3, PixelFormat::Bgr),
                (4, PixelFormat::Bgra),
            ] {
                let mut expected = vec![0; channels * len];
                wide::ycc(
                    &a[..len],
                    &b[..len],
                    &c[..len],
                    &mut expected,
                    format,
                    4095,
                    false,
                );
                let mut got = vec![0; channels * len];
                let (y, cb, cr) = (&a[..len], &b[..len], &c[..len]);
                let done = match format {
                    PixelFormat::Rgb => super::wide::ycc::<S, L, 3, false>(s, y, cb, cr, &mut got),
                    PixelFormat::Rgba => super::wide::ycc::<S, L, 4, false>(s, y, cb, cr, &mut got),
                    PixelFormat::Bgr => super::wide::ycc::<S, L, 3, true>(s, y, cb, cr, &mut got),
                    _ => super::wide::ycc::<S, L, 4, true>(s, y, cb, cr, &mut got),
                };
                assert_eq!(got[..channels * done], expected[..channels * done]);
                assert!(len - done < 8 * L);
            }
            let [red, green, blue] = [(); 3].map(|()| wide_rows(&mut random, len, u16::MAX));
            for (channels, format) in [(3, PixelFormat::Rgb), (4, PixelFormat::Rgba)] {
                let mut expected = vec![0; channels * len];
                for (k, pixel) in expected.chunks_exact_mut(channels).enumerate() {
                    pixel[..3].copy_from_slice(&[red[k], green[k], blue[k]]);
                    if channels == 4 {
                        pixel[3] = 4095;
                    }
                }
                let mut got = vec![0; channels * len];
                let done = match channels {
                    3 => super::wide::interleave::<S, L, 3>(s, &red, &green, &blue, &mut got, 4095),
                    _ => super::wide::interleave::<S, L, 4>(s, &red, &green, &blue, &mut got, 4095),
                };
                assert_eq!(
                    got[..channels * done],
                    expected[..channels * done],
                    "{format:?}"
                );
            }
            // Upsampling: the rows start one sample before the first.
            let sums: Vec<u32> = (0..len + 2)
                .map(|k| 3 * u32::from(a[k]) + u32::from(b[k]))
                .collect();
            let mut expected = vec![0; 2 * len];
            for (k, out) in expected.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let (left, this, right) =
                    (u32::from(a[k]), u32::from(a[k + 1]), u32::from(a[k + 2]));
                out[0] = ((3 * this + left + 1) >> 2) as u16;
                out[1] = ((3 * this + right + 2) >> 2) as u16;
            }
            let mut got = vec![0; 2 * len];
            let done = super::wide::h2v1(s, &a, len, &mut got);
            assert_eq!(got[..2 * done], expected[..2 * done], "h2v1");
            for (k, out) in expected.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let (left, this, right) = (sums[k], sums[k + 1], sums[k + 2]);
                out[0] = ((3 * this + left + 8) >> 4) as u16;
                out[1] = ((3 * this + right + 7) >> 4) as u16;
            }
            let done = super::wide::h2v2(s, &a, &b, len, &mut got);
            assert_eq!(got[..2 * done], expected[..2 * done], "h2v2");
        }
    }
}
