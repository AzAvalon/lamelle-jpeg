//! Blocks of coefficients, row by row (natural order).

use crate::slices::{wrapped, wrapped_mut};
use core::hint::select_unpredictable;

/// 8 by 8 coefficients, row by row: `8 * row + column`.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub(crate) struct Block(pub(crate) [i16; 64]);

pub(crate) const ZERO: Block = Block([0; 64]);

/// For each coefficient in zigzag order, `8 * row + column`.
#[rustfmt::skip]
pub(crate) const NATURAL_ORDER: [u8; 64] = [
     0,  1,  8, 16,  9,  2,  3, 10, 17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// Where in a [`Block`] coefficient `index - 1` is. As in libjpeg, runs past the end, of up to a `u8`, land on coefficient 63.
#[expect(clippy::indexing_slicing, reason = "evaluated by the compiler")]
static POSITIONS: [u8; 512] = {
    let mut positions = [63; 512];
    let mut k = 0;
    while k < 64 {
        positions[k + 1] = NATURAL_ORDER[k];
        k += 1;
    }
    positions
};

/// A bit for each coefficient from `first` to `last`.
#[inline(always)]
pub(crate) fn band(first: u32, last: u32) -> u64 {
    u64::MAX << first & u64::MAX >> (63 - last)
}

/// Clears the lowest `count` set bits. `count` is unpredictable, but mostly small.
#[inline(always)]
pub(crate) fn without_lowest(bits: u64, count: usize) -> u64 {
    let next = |bits: u64| bits & bits.wrapping_sub(1);
    let (one, two) = (next(bits), next(next(bits)));
    let mut left = select_unpredictable(
        count & 1 == 0,
        select_unpredictable(count & 2 == 0, bits, two),
        select_unpredictable(count & 2 == 0, one, next(two)),
    );
    for _ in 0..count / 4 {
        left = next(next(next(next(left))));
    }
    left
}

pub(crate) trait Zigzag {
    fn dc(&self) -> i16;
    fn dc_mut(&mut self) -> &mut i16;
    fn at(&self, k: usize) -> i16;
    fn at_mut(&mut self, k: usize) -> &mut i16;
    /// `at_mut(k - 1)`, without the subtraction.
    fn before_mut(&mut self, k: usize) -> &mut i16;
}

impl Zigzag for Block {
    #[inline(always)]
    fn dc(&self) -> i16 {
        self.0[0]
    }

    #[inline(always)]
    fn dc_mut(&mut self) -> &mut i16 {
        &mut self.0[0]
    }

    #[inline(always)]
    fn at(&self, k: usize) -> i16 {
        *wrapped(&self.0, (*wrapped(&POSITIONS, k + 1)).into())
    }

    #[inline(always)]
    fn at_mut(&mut self, k: usize) -> &mut i16 {
        self.before_mut(k + 1)
    }

    #[inline(always)]
    fn before_mut(&mut self, k: usize) -> &mut i16 {
        wrapped_mut(&mut self.0, (*wrapped(&POSITIONS, k)).into())
    }
}
