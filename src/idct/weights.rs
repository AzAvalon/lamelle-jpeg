//! jidctint.c and jidctred.c multiplied out, as in Bun's kernels: `HALVES[y][k]` weighs
//! coefficient `k` for sample `y` of `N`, and, the odd coefficients negated, for `N - 1 - y`.
//! Scaled by 2^(13 + extra_bits(N)).

/// The weights of the sizes that the decoder transforms to, besides 8 by 8, which has a
/// butterfly of its own ([`super::islow`]).
pub(super) struct Basis<const N: usize> {
    /// `[sample][coefficient]`, all `N` samples.
    pub(super) weights: [[i32; 8]; N],
    /// How many more bits than 13 the weights have.
    pub(super) extra_bits: u32,
}

impl<const N: usize> Basis<N> {
    #[expect(clippy::indexing_slicing, reason = "evaluated by the compiler")]
    const fn mirrored(halves: &[[i32; 8]], extra_bits: u32) -> Self {
        let mut weights = [[0; 8]; N];
        let mut y = 0;
        while y < N {
            let (from, sign) = if y < N.div_ceil(2) {
                (y, 1)
            } else {
                (N - 1 - y, -1)
            };
            let mut k = 0;
            while k < 8 {
                let odd = if k % 2 == 1 { sign } else { 1 };
                weights[y][k] = halves[from][k] * odd;
                k += 1;
            }
            y += 1;
        }
        Self {
            weights,
            extra_bits,
        }
    }
}

// The first weight is 32768 (2^15), which Bun halves to fit 16 bits; it is whole here.
pub(super) static BASIS_2: Basis<2> =
    Basis::mirrored(&[[32768, 29692, 0, -10426, 0, 6967, 0, -5906]], 2);

pub(super) static BASIS_3: Basis<3> = Basis::mirrored(
    &[
        [8192, 10033, 5793, 0, 0, 0, 0, 0],
        [8192, 0, -11586, 0, 0, 0, 0, 0],
    ],
    0,
);

pub(super) static BASIS_4: Basis<4> = Basis::mirrored(
    &[
        [16384, 20995, 15137, 7373, 0, -4926, -6270, -4176],
        [16384, 8697, -15137, -17799, 0, 11893, 6270, -1730],
    ],
    1,
);

pub(super) static BASIS_5: Basis<5> = Basis::mirrored(
    &[
        [8192, 11019, 9372, 6810, 3580, 0, 0, 0],
        [8192, 6810, -3580, -11018, -9372, 0, 0, 0],
        [8192, 0, -11584, 0, 11584, 0, 0, 0],
    ],
    0,
);

pub(super) static BASIS_6: Basis<6> = Basis::mirrored(
    &[
        [8192, 11190, 10033, 8192, 5793, 2998, 0, 0],
        [8192, 8192, 0, -8192, -11586, -8192, 0, 0],
        [8192, 2998, -10033, -8192, 5793, 11190, 0, 0],
    ],
    0,
);

pub(super) static BASIS_7: Basis<7> = Basis::mirrored(
    &[
        [8192, 11295, 10438, 9058, 7223, 5027, 2578, 0],
        [8192, 9058, 2578, -5027, -10438, -11295, -7223, 0],
        [8192, 5027, -7223, -11295, -2578, 9058, 10438, 0],
        [8192, 0, -11585, 0, 11585, 0, -11585, 0],
    ],
    0,
);

/// Only for tests: the butterfly of [`super::islow`] computes the same sums.
#[cfg(test)]
pub(super) static BASIS_8: Basis<8> = Basis::mirrored(
    &[
        [8192, 11363, 10703, 9633, 8192, 6437, 4433, 2260],
        [8192, 9633, 4433, -2259, -8192, -11362, -10704, -6436],
        [8192, 6437, -4433, -11362, -8192, 2261, 10704, 9633],
        [8192, 2260, -10703, -6436, 8192, 9633, -4433, -11363],
    ],
    0,
);

pub(super) static BASIS_10: Basis<10> = Basis::mirrored(
    &[
        [8192, 11443, 11019, 10322, 9373, 8192, 6810, 5260],
        [8192, 10323, 6810, 1812, -3580, -8192, -11018, -11442],
        [8192, 8192, 0, -8192, -11586, -8192, 0, 8192],
        [8192, 5260, -6810, -11442, -3580, 8192, 11018, 1812],
        [8192, 1812, -11019, -5260, 9373, 8192, -6810, -10322],
    ],
    0,
);

pub(super) static BASIS_12: Basis<12> = Basis::mirrored(
    &[
        [8192, 11487, 11190, 10703, 10033, 9192, 8192, 7053],
        [8192, 10703, 8192, 4433, 0, -4433, -8192, -10703],
        [8192, 9192, 2998, -4433, -10033, -11485, -8192, -1512],
        [8192, 7053, -2998, -10703, -10033, -1512, 8192, 11486],
        [8192, 4433, -8192, -10704, 0, 10704, 8192, -4433],
        [8192, 1513, -11190, -4433, 10033, 7053, -8192, -9191],
    ],
    0,
);

pub(super) static BASIS_14: Basis<14> = Basis::mirrored(
    &[
        [8192, 11513, 11295, 10935, 10438, 9810, 9058, 8192],
        [8192, 10935, 9058, 6164, 2578, -1297, -5026, -8192],
        [8192, 9810, 5027, -1297, -7223, -10934, -11295, -8192],
        [8192, 8192, 0, -8192, -11586, -8192, 0, 8192],
        [8192, 6164, -5027, -11512, -7223, 3826, 11295, 8192],
        [8192, 3826, -9058, -9809, 2578, 11512, 5026, -8192],
        [8192, 1297, -11295, -3826, 10438, 6164, -9058, -8192],
    ],
    0,
);
