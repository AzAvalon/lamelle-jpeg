//! The inverse DCT for 8, 4 and 2 samples a side: the sums of [`crate::idct`]'s weights, by pairs
//! of rows (`madd`: two 16-bit products added in 32 bits), with its rounding and 16-bit
//! saturation, so the same bytes.

use super::vector::Simd;
use crate::coefficients::block::Block;

/// Per output sample `y` of the first half: the weights of rows (0, 4), (2, 6), (1, 3), (5, 7).
pub(crate) struct Weights<const H: usize> {
    pairs: [[[i16; 2]; 4]; H],
    /// For inputs 4 to 7 all zero: the weights of inputs (0, 2) and (1, 3).
    quarter_pairs: [[[i16; 2]; 2]; H],
    /// The weight of row 0 is twice what is stored (32768 does not fit 16 bits).
    doubles_dc: bool,
}

#[expect(clippy::indexing_slicing, reason = "evaluated by the compiler")]
const fn quarter_pairs<const H: usize>(halves: [[i16; 8]; H]) -> [[[i16; 2]; 2]; H] {
    let mut pairs = [[[0; 2]; 2]; H];
    let mut y = 0;
    while y < H {
        let w = halves[y];
        pairs[y] = [[w[0], w[2]], [w[1], w[3]]];
        y += 1;
    }
    pairs
}

#[expect(clippy::indexing_slicing, reason = "evaluated by the compiler")]
const fn pairs<const H: usize>(halves: [[i16; 8]; H]) -> [[[i16; 2]; 4]; H] {
    let mut pairs = [[[0; 2]; 4]; H];
    let mut y = 0;
    while y < H {
        let w = halves[y];
        pairs[y] = [[w[0], w[4]], [w[2], w[6]], [w[1], w[3]], [w[5], w[7]]];
        y += 1;
    }
    pairs
}

/// For samples 0 to 3 of 8: the weight of each coefficient (samples 7 to 4 negate the odd ones).
pub(crate) const HALVES_8: [[i16; 8]; 4] = [
    [8192, 11363, 10703, 9633, 8192, 6437, 4433, 2260],
    [8192, 9633, 4433, -2259, -8192, -11362, -10704, -6436],
    [8192, 6437, -4433, -11362, -8192, 2261, 10704, 9633],
    [8192, 2260, -10703, -6436, 8192, 9633, -4433, -11363],
];

pub(crate) static WEIGHTS_8: Weights<4> = Weights {
    pairs: pairs(HALVES_8),
    quarter_pairs: quarter_pairs(HALVES_8),
    doubles_dc: false,
};

pub(crate) static WEIGHTS_4: Weights<2> = {
    const HALVES: [[i16; 8]; 2] = [
        [16384, 20995, 15137, 7373, 0, -4926, -6270, -4176],
        [16384, 8697, -15137, -17799, 0, 11893, 6270, -1730],
    ];
    Weights {
        pairs: pairs(HALVES),
        quarter_pairs: quarter_pairs(HALVES),
        doubles_dc: false,
    }
};

pub(crate) static WEIGHTS_2: Weights<1> = {
    const HALVES: [[i16; 8]; 1] = [[16384, 29692, 0, -10426, 0, 6967, 0, -5906]];
    Weights {
        pairs: pairs(HALVES),
        quarter_pairs: quarter_pairs(HALVES),
        doubles_dc: true,
    }
};

/// Rounding, and `128 << 5` plus the rounding of pass 2, in column 0 (as [`crate::idct`]).
pub(crate) const CENTER_AND_ROUND: i32 = (128 << 5) + 16;

/// Transposes 8 rows of 8 16-bit lanes.
#[inline(always)]
pub(super) fn transpose<S: Simd<L>, const L: usize>(s: S, r: [S::V; 8]) -> [S::V; 8] {
    let a = [
        s.zip_low16(r[0], r[1]),
        s.zip_high16(r[0], r[1]),
        s.zip_low16(r[2], r[3]),
        s.zip_high16(r[2], r[3]),
        s.zip_low16(r[4], r[5]),
        s.zip_high16(r[4], r[5]),
        s.zip_low16(r[6], r[7]),
        s.zip_high16(r[6], r[7]),
    ];
    let b = [
        s.zip_low32(a[0], a[2]),
        s.zip_high32(a[0], a[2]),
        s.zip_low32(a[1], a[3]),
        s.zip_high32(a[1], a[3]),
        s.zip_low32(a[4], a[6]),
        s.zip_high32(a[4], a[6]),
        s.zip_low32(a[5], a[7]),
        s.zip_high32(a[5], a[7]),
    ];
    [
        s.zip_low64(b[0], b[4]),
        s.zip_high64(b[0], b[4]),
        s.zip_low64(b[1], b[5]),
        s.zip_high64(b[1], b[5]),
        s.zip_low64(b[2], b[6]),
        s.zip_high64(b[2], b[6]),
        s.zip_low64(b[3], b[7]),
        s.zip_high64(b[3], b[7]),
    ]
}

// No closures below: a closure is a function of its own, which does not get the instruction set
// of the `target_feature` function it is called from, so its intrinsics would stay calls.

/// Rows `a` and `b` interleaved, as the low and the high four lanes.
#[inline(always)]
fn zip_rows<S: Simd<L>, const L: usize>(s: S, a: S::V, b: S::V) -> [S::V; 2] {
    [s.zip_low16(a, b), s.zip_high16(a, b)]
}

/// The weights of a pair, for `madd`.
#[inline(always)]
fn pairs4<S: Simd<L>, const L: usize>(s: S, weights: &[[i16; 2]; 4]) -> [S::V; 4] {
    let [[a0, a1], [b0, b1], [c0, c1], [d0, d1]] = *weights;
    [
        s.pair(a0, a1),
        s.pair(b0, b1),
        s.pair(c0, c1),
        s.pair(d0, d1),
    ]
}

/// `even ± odd`, shifted right by `SHIFT`.
#[inline(always)]
fn butterfly<S: Simd<L>, const L: usize, const SHIFT: i32>(
    s: S,
    even: S::V,
    odd: S::V,
) -> [S::V; 2] {
    [
        s.shr32::<SHIFT>(s.add32(even, odd)),
        s.shr32::<SHIFT>(s.sub32(even, odd)),
    ]
}

/// One pass: from 8 input rows (16-bit, by frequency) to `2 * H` output rows, each the sum of
/// the weighted inputs plus `bias`, shifted right by `SHIFT` and saturated to 16 bits. Rows from
/// `2 * H` on are zero.
#[inline(always)]
#[expect(clippy::indexing_slicing, reason = "constant indices, below 8")]
fn pass<S: Simd<L>, const L: usize, const H: usize, const SHIFT: i32, const QUARTER: bool>(
    s: S,
    weights: &Weights<H>,
    rows: &[S::V; 8],
    bias: [S::V; 2],
) -> [S::V; 8] {
    let mut out = [s.zero(); 8];
    if QUARTER {
        // Rows 4 to 7 are zero: (0, 2) give the even part, (1, 3) the odd part.
        let (even_in, odd_in) = (zip_rows(s, rows[0], rows[2]), zip_rows(s, rows[1], rows[3]));
        for y in 0..H {
            let [[a0, a1], [b0, b1]] = weights.quarter_pairs[y];
            let (we, wo) = (s.pair(a0, a1), s.pair(b0, b1));
            let mut halves = [[s.zero(); 2]; 2];
            for h in 0..2 {
                let mut even = s.add32(bias[h], s.madd(even_in[h], we));
                if weights.doubles_dc {
                    even = s.add32(even, s.madd(even_in[h], s.pair(weights.pairs[y][0][0], 0)));
                }
                halves[h] = butterfly::<S, L, SHIFT>(s, even, s.madd(odd_in[h], wo));
            }
            out[y] = s.pack32(halves[0][0], halves[1][0]);
            out[2 * H - 1 - y] = s.pack32(halves[0][1], halves[1][1]);
        }
        return out;
    }
    let inputs = [
        zip_rows(s, rows[0], rows[4]),
        zip_rows(s, rows[2], rows[6]),
        zip_rows(s, rows[1], rows[3]),
        zip_rows(s, rows[5], rows[7]),
    ];
    for y in 0..H {
        let w = pairs4(s, &weights.pairs[y]);
        let mut halves = [[s.zero(); 2]; 2];
        for h in 0..2 {
            let mut even = s.add32(
                s.add32(bias[h], s.madd(inputs[0][h], w[0])),
                s.madd(inputs[1][h], w[1]),
            );
            if weights.doubles_dc {
                even = s.add32(even, s.madd(inputs[0][h], w[0]));
            }
            let odd = s.add32(s.madd(inputs[2][h], w[2]), s.madd(inputs[3][h], w[3]));
            halves[h] = butterfly::<S, L, SHIFT>(s, even, odd);
        }
        out[y] = s.pack32(halves[0][0], halves[1][0]);
        out[2 * H - 1 - y] = s.pack32(halves[0][1], halves[1][1]);
    }
    out
}

/// `L` blocks (one per 128 bits); with `QUARTER`, blocks whose coefficients are zero outside the
/// top-left 4 by 4 (then the columns 4 to 7 of pass 1's output are zero too), to `2 * H` rows of `2 * H` samples each, in the first bytes of
/// the rows of each result.
#[inline(always)]
#[expect(clippy::indexing_slicing, reason = "constant indices, below 8")]
pub(crate) fn transform<
    S: Simd<L>,
    const L: usize,
    const H: usize,
    const SHIFT1: i32,
    const SHIFT2: i32,
    const QUARTER: bool,
>(
    s: S,
    weights: &Weights<H>,
    blocks: [&Block; L],
    quant: &Block,
) -> [[[u8; 8]; 8]; L] {
    let quant_rows = quant.0.as_chunks::<8>().0;
    let mut rows = [s.zero(); 8];
    for (r, row) in rows.iter_mut().enumerate() {
        let coefficients = blocks.map(|block| &block.0.as_chunks::<8>().0[r]);
        *row = s.mul16(s.load16(coefficients), s.load16([&quant_rows[r]; L]));
    }
    let round = 1 << (SHIFT1 - 1);
    let bias = [
        s.i32x4([(CENTER_AND_ROUND << SHIFT1) + round, round, round, round]),
        s.splat_i32(round),
    ];
    let columns = transpose(s, pass::<S, L, H, SHIFT1, QUARTER>(s, weights, &rows, bias));
    let samples = transpose(
        s,
        pass::<S, L, H, SHIFT2, QUARTER>(s, weights, &columns, [s.zero(); 2]),
    );
    let mut out = [[[0; 8]; 8]; L];
    for (y, row) in samples.into_iter().enumerate().take(2 * H) {
        s.store_low8(s.pack16(row, row), out.each_mut().map(|it| &mut it[y]));
    }
    out
}
