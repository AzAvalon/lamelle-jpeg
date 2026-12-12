//! libjpeg's fancy upsampling of chroma (jdsample.c): each sample becomes two, blended with its
//! nearest neighbours, 16 samples (32 out) per 128 bits.
//! - `h2v1_fancy_upsample()`: `(3 * s + left + 1) >> 2`, `(3 * s + right + 2) >> 2`;
//! - `h2v2_fancy_upsample()`: the same on `3 * near + far` of two rows, with `+ 8` and `+ 7`, `>> 4`.

use super::color::load16;
use super::vector::Simd;

#[inline(always)]
fn thrice<S: Simd<L>, const L: usize>(s: S, a: S::V) -> S::V {
    s.add16(s.add16(a, a), a)
}

/// The 16-bit lanes of the low and of the high 8 bytes of each part.
#[inline(always)]
fn halves<S: Simd<L>, const L: usize>(s: S, bytes: S::V) -> [S::V; 2] {
    [s.zip_low8(bytes, s.zero()), s.zip_high8(bytes, s.zero())]
}

// No closures here: a closure does not get the instruction set of the `target_feature` function
// that calls it, so its intrinsics would stay calls.

/// `(3 * this + neighbour + bias) >> SHIFT`, both halves, packed to bytes.
#[inline(always)]
fn side<S: Simd<L>, const L: usize, const SHIFT: i32>(
    s: S,
    [this_low, this_high]: [S::V; 2],
    [low, high]: [S::V; 2],
    bias: i16,
) -> S::V {
    let bias = s.splat_i16(bias);
    let low = s.shr16::<SHIFT>(s.add16(s.add16(thrice(s, this_low), low), bias));
    let high = s.shr16::<SHIFT>(s.add16(s.add16(thrice(s, this_high), high), bias));
    s.pack16(low, high)
}

/// The 16-bit halves of 16 bytes per part of `row`, from `at + offset`.
#[inline(always)]
fn load_halves<S: Simd<L>, const L: usize>(
    s: S,
    row: &[u8],
    at: [usize; L],
    offset: usize,
) -> Option<[S::V; 2]> {
    let mut starts = at;
    for start in &mut starts {
        *start += offset;
    }
    Some(halves(s, load16(s, row, starts)?))
}

/// `3 * near + far` of 16 samples per part, from `at + offset`.
#[inline(always)]
fn column_sums<S: Simd<L>, const L: usize>(
    s: S,
    near: &[u8],
    far: &[u8],
    at: [usize; L],
    offset: usize,
) -> Option<[S::V; 2]> {
    let [near_low, near_high] = load_halves(s, near, at, offset)?;
    let [far_low, far_high] = load_halves(s, far, at, offset)?;
    Some([
        s.add16(thrice(s, near_low), far_low),
        s.add16(thrice(s, near_high), far_high),
    ])
}

/// Blends the sums of each sample (`this`) with those to its left and right, and writes the 32
/// samples of each part to `out` at `at[part]`.
#[inline(always)]
fn blend<S: Simd<L>, const L: usize, const SHIFT: i32>(
    s: S,
    [left, this, right]: [[S::V; 2]; 3],
    [even_bias, odd_bias]: [i16; 2],
    out: &mut [u8],
    at: [usize; L],
) -> bool {
    let even = side::<S, L, SHIFT>(s, this, left, even_bias);
    let odd = side::<S, L, SHIFT>(s, this, right, odd_bias);
    let mut chunks = [[[0u8; 16]; L]; 2];
    let [first, second] = &mut chunks;
    s.store8(s.zip_low8(even, odd), first.each_mut());
    s.store8(s.zip_high8(even, odd), second.each_mut());
    for (part, &start) in at.iter().enumerate() {
        let Some(to) = out.get_mut(start..start + 32) else {
            return false;
        };
        let (Some(a), Some(b)) = (first.get(part), second.get(part)) else {
            return false;
        };
        let (to_a, to_b) = to.split_at_mut(16);
        to_a.copy_from_slice(a);
        to_b.copy_from_slice(b);
    }
    true
}

/// `row` starts one sample before the first. Returns how many samples are done.
#[inline(always)]
pub(crate) fn h2v1<S: Simd<L>, const L: usize>(
    s: S,
    row: &[u8],
    width: usize,
    out: &mut [u8],
) -> usize {
    let step = 16 * L;
    let mut x = 0;
    while x + step <= width {
        let at: [usize; L] = core::array::from_fn(|part| x + 16 * part);
        let (Some(left), Some(this), Some(right)) = (
            load_halves(s, row, at, 0),
            load_halves(s, row, at, 1),
            load_halves(s, row, at, 2),
        ) else {
            break;
        };
        if !blend::<S, L, 2>(s, [left, this, right], [1, 2], out, at.map(|it| 2 * it)) {
            break;
        }
        x += step;
    }
    x
}

/// `near` and `far` start one sample before the first. Returns how many samples are done.
#[inline(always)]
pub(crate) fn h2v2<S: Simd<L>, const L: usize>(
    s: S,
    near: &[u8],
    far: &[u8],
    width: usize,
    out: &mut [u8],
) -> usize {
    let step = 16 * L;
    let mut x = 0;
    while x + step <= width {
        let at: [usize; L] = core::array::from_fn(|part| x + 16 * part);
        let (Some(left), Some(this), Some(right)) = (
            column_sums(s, near, far, at, 0),
            column_sums(s, near, far, at, 1),
            column_sums(s, near, far, at, 2),
        ) else {
            break;
        };
        if !blend::<S, L, 4>(s, [left, this, right], [8, 7], out, at.map(|it| 2 * it)) {
            break;
        }
        x += step;
    }
    x
}
