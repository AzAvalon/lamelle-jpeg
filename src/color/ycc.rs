//! YCbCr to RGB in the fixed-point arithmetic of `ycc_rgb_convert()` (jdcolor.c), with its
//! tables computed in place: 16 fraction bits, rounded once.

const SCALE_BITS: u32 = 16;
const ONE_HALF: i32 = 1 << (SCALE_BITS - 1);
/// `FIX(1.40200)`, `FIX(1.77200)`, `FIX(0.71414)` and `FIX(0.34414)`.
const CR_IN_RED: i32 = 91881;
const CB_IN_BLUE: i32 = 116130;
const CR_IN_GREEN: i32 = -46802;
const CB_IN_GREEN: i32 = -22554;

/// One pixel.
#[inline(always)]
pub(crate) fn ycc_to_rgb(y: u8, cb: u8, cr: u8) -> [u8; 3] {
    let (y, cb, cr) = (i32::from(y), i32::from(cb) - 128, i32::from(cr) - 128);
    let red = y + ((CR_IN_RED * cr + ONE_HALF) >> SCALE_BITS);
    let green = y + ((CB_IN_GREEN * cb + CR_IN_GREEN * cr + ONE_HALF) >> SCALE_BITS);
    let blue = y + ((CB_IN_BLUE * cb + ONE_HALF) >> SCALE_BITS);
    [red, green, blue].map(|it| it.clamp(0, 255) as u8)
}
