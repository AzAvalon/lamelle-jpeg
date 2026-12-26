//! Picks the inverse DCT kernel of the instruction set at hand.

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::dispatch::align_frame;
use super::idct::{WEIGHTS_2, WEIGHTS_4, WEIGHTS_8, transform};
use super::isa::Isa;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use super::vector::Avx2;
#[cfg(target_arch = "aarch64")]
use super::vector::Neon;
use super::vector::Simd;
#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature = "sse2"
))]
use super::vector::Sse2;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use super::vector::Wasm;
use crate::coefficients::block::Block;

/// Transforms `L` blocks to `size` samples a side (8, 4 or 2), and puts those of block `i` at the
/// place `nths[i]`, if there is one. False for another size.
///
/// Each size writes its own samples. With one copy for the three sizes, the compiler may take the
/// samples through general registers, which costs up to 6 % of a decode at half the size.
#[inline(always)]
fn by_size<S: Simd<L>, const L: usize, const QUARTER: bool>(
    s: S,
    size: usize,
    blocks: [&Block; L],
    quant: &Block,
    nths: &[usize],
    out: &mut Out<'_>,
) -> bool {
    match size {
        8 => {
            let samples = transform::<S, L, 4, 11, 18, QUARTER>(s, &WEIGHTS_8, blocks, quant);
            out.put::<8>(nths, &samples);
        }
        4 => {
            let samples = transform::<S, L, 2, 12, 19, QUARTER>(s, &WEIGHTS_4, blocks, quant);
            out.put::<4>(nths, &samples);
        }
        2 => {
            let samples = transform::<S, L, 1, 13, 20, QUARTER>(s, &WEIGHTS_2, blocks, quant);
            out.put::<2>(nths, &samples);
        }
        _ => return false,
    }
    true
}

/// Where the samples go: blocks side by side, rows `stride` apart.
pub(crate) struct Out<'a> {
    samples: &'a mut [u8],
    stride: usize,
    /// The samples a side of a block.
    size: usize,
    /// How many blocks have all their rows within the samples: worked out once, as a check of the
    /// rows of each block costs 2 to 3 % of a decode at half the size.
    room: usize,
    /// Set when a block does not fit, which the code rules out.
    pub(crate) misfit: bool,
}

impl<'a> Out<'a> {
    /// `size`: the samples a side of a block.
    pub(crate) fn new(samples: &'a mut [u8], stride: usize, size: usize) -> Self {
        let room = (size.checked_sub(1))
            .and_then(|it| it.checked_mul(stride))
            .and_then(|it| samples.len().checked_sub(it))
            .map_or(0, |it| it / size);
        Self {
            samples,
            stride,
            size,
            room,
            misfit: false,
        }
    }

    /// For the 8 by 8 kernels: the first sample, the stride, and how many of `count` blocks have
    /// their 8 rows within the samples (a misfit if not all).
    #[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
    #[inline(always)]
    pub(super) fn squares_8(&mut self, count: usize) -> (*mut u8, usize, usize) {
        let room = if self.size == 8 { self.room } else { 0 };
        self.misfit |= room < count;
        (self.samples.as_mut_ptr(), self.stride, room)
    }

    /// The first `N` samples of the first `N` rows of each block, at the places `nths`.
    #[inline(always)]
    fn put<const N: usize>(&mut self, nths: &[usize], blocks: &[[[u8; 8]; 8]]) {
        for (&nth, rows) in nths.iter().zip(blocks) {
            self.put_square::<N>(nth, rows);
        }
    }

    /// Whether the `N` rows of `N` samples of block `nth` are within the samples.
    #[inline(always)]
    fn fits<const N: usize>(&self, nth: usize) -> bool {
        N == self.size && nth < self.room
    }

    #[inline(always)]
    fn put_square<const N: usize>(&mut self, nth: usize, rows: &[[u8; 8]; 8]) {
        if !self.fits::<N>(nth) {
            self.misfit = true;
            return;
        }
        let first = self.samples.as_mut_ptr().wrapping_add(nth * N);
        for (y, row) in rows.iter().take(N).enumerate() {
            let to = first.wrapping_add(y * self.stride);
            // SAFETY: row `y` of the block, `N` bytes, is within the samples (`fits`), and `row`
            // has 8 bytes, of which `N` (at most 8) are copied.
            unsafe { core::ptr::copy_nonoverlapping(row.as_ptr(), to, N) };
        }
    }

    /// Block `nth` of 8 by 8, every sample `value`.
    #[inline(always)]
    fn fill(&mut self, nth: usize, value: u8) {
        if !self.fits::<8>(nth) {
            self.misfit = true;
            return;
        }
        let first = self.samples.as_mut_ptr().wrapping_add(nth * 8);
        let row = u64::from_ne_bytes([value; 8]);
        for y in 0..8 {
            // SAFETY: row `y` of the block, 8 bytes, is within the samples (`fits`).
            unsafe {
                first
                    .wrapping_add(y * self.stride)
                    .cast::<u64>()
                    .write_unaligned(row)
            };
        }
    }
}

/// Which coefficients of a block are nonzero, for the shortcuts of the transform.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Sparsity {
    /// Only the DC coefficient.
    Flat,
    /// Only the top-left 4 by 4.
    Quarter,
    Full,
}

#[inline(always)]
#[expect(clippy::indexing_slicing, reason = "16 groups of 4, constant indices")]
pub(super) fn sparsity(block: &Block) -> Sparsity {
    // the 64 coefficients as 16 words of 4: rows of 8 are two words each
    let (groups, _) = block.0.as_chunks::<4>();
    let word = |i: usize| -> u64 {
        let [a, b, c, d] = groups[i];
        u64::from(a.cast_unsigned())
            | u64::from(b.cast_unsigned()) << 16
            | u64::from(c.cast_unsigned()) << 32
            | u64::from(d.cast_unsigned()) << 48
    };
    // rows 4 to 7, then columns 4 to 7 of rows 0 to 3
    let outside = word(8)
        | word(9)
        | word(10)
        | word(11)
        | word(12)
        | word(13)
        | word(14)
        | word(15)
        | word(1)
        | word(3)
        | word(5)
        | word(7);
    if outside != 0 {
        return Sparsity::Full;
    }
    // without the DC coefficient (the low 16 bits of word 0)
    match (word(0) >> 16) | word(2) | word(4) | word(6) {
        0 => Sparsity::Flat,
        _ => Sparsity::Quarter,
    }
}

/// The sample of a block with only a DC coefficient: its rounded mean (as the scalar code).
#[inline(always)]
pub(super) fn flat_sample(block: &Block, quant: &Block) -> u8 {
    let dc = block.0[0].wrapping_mul(quant.0[0]);
    let mean = ((i32::from(dc) + 4) >> 3) + 128;
    mean.clamp(0, 255) as u8
}

/// Up to `L` blocks waiting for a transform of their kind.
struct Pending<const L: usize> {
    blocks: [usize; L],
    count: usize,
}

impl<const L: usize> Pending<L> {
    const EMPTY: Self = Self {
        blocks: [0; L],
        count: 0,
    };

    /// Transforms the waiting blocks (the last one again, in the parts left over).
    #[inline(always)]
    fn flush<S: Simd<L>, const QUARTER: bool>(
        &mut self,
        s: S,
        size: usize,
        blocks: &[Block],
        quant: &Block,
        out: &mut Out<'_>,
    ) -> bool {
        let count = core::mem::replace(&mut self.count, 0);
        let Some(&last) = self.blocks.get(count.wrapping_sub(1)) else {
            return true;
        };
        let Some(last_block) = blocks.get(last) else {
            return false;
        };
        let refs = core::array::from_fn(|i| {
            let nth = self.blocks.get(i).filter(|_| i < count).copied();
            nth.and_then(|nth| blocks.get(nth)).unwrap_or(last_block)
        });
        let nths = self.blocks.get(..count).unwrap_or_default();
        by_size::<S, L, QUARTER>(s, size, refs, quant, nths, out)
    }

    /// Adds block `nth`; returns whether `L` are waiting.
    #[inline(always)]
    fn push(&mut self, nth: usize) -> bool {
        if let Some(slot) = self.blocks.get_mut(self.count) {
            *slot = nth;
            self.count += 1;
        }
        self.count == L
    }
}

/// Transforms `L` blocks of a kind at a time; flat blocks are written directly.
#[inline(always)]
fn transform_all<S: Simd<L>, const L: usize>(
    s: S,
    size: usize,
    blocks: &[Block],
    quant: &Block,
    out: &mut Out<'_>,
) -> bool {
    let (mut quarter, mut full) = (Pending::<L>::EMPTY, Pending::<L>::EMPTY);
    for (nth, block) in blocks.iter().enumerate() {
        let done = match sparsity(block) {
            Sparsity::Flat if size == 8 => {
                out.fill(nth, flat_sample(block, quant));
                true
            }
            Sparsity::Flat | Sparsity::Quarter => {
                !quarter.push(nth) || quarter.flush::<S, true>(s, size, blocks, quant, out)
            }
            Sparsity::Full => {
                !full.push(nth) || full.flush::<S, false>(s, size, blocks, quant, out)
            }
        };
        if !done {
            return false;
        }
    }
    quarter.flush::<S, true>(s, size, blocks, quant, out)
        && full.flush::<S, false>(s, size, blocks, quant, out)
}

/// One function for each size, never part of its caller: otherwise its code, and its speed, change
/// with what else is in the caller (the AVX-512 kernel of the feature `avx512`).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
#[inline(never)]
fn avx2<const SIZE: usize>(s: Avx2, blocks: &[Block], quant: &Block, out: &mut Out<'_>) -> bool {
    align_frame();
    transform_all(s, SIZE, blocks, quant, out)
}

/// Transforms `blocks` into `out`. False if there is no kernel for `size` or for the processor:
/// the caller then uses the scalar code.
pub(crate) fn inverse_transform(
    size: usize,
    blocks: &[Block],
    quant: &Block,
    out: &mut Out<'_>,
) -> bool {
    if !matches!(size, 2 | 4 | 8) {
        return false;
    }
    match Isa::current() {
        #[cfg(all(feature = "avx512", any(target_arch = "x86", target_arch = "x86_64")))]
        Isa::Avx512 if size == 8 && super::isa::has_avx512() => {
            // SAFETY: the processor has the AVX-512 extensions (`has_avx512`), and AVX2.
            unsafe { super::idct_avx512::transform_8(blocks, quant, out) };
            true
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        isa if isa >= Isa::Avx2 => match Avx2::detect() {
            Some(_) if size == 8 => {
                // SAFETY: the processor has AVX2 (`Avx2::detect`).
                unsafe { super::idct_avx2::transform_8(blocks, quant, out) };
                true
            }
            // SAFETY: the processor has AVX2 (`Avx2::detect`).
            Some(s) if size == 4 => unsafe { avx2::<4>(s, blocks, quant, out) },
            // SAFETY: as above.
            Some(s) => unsafe { avx2::<2>(s, blocks, quant, out) },
            None => false,
        },
        #[cfg(all(
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "sse2"
        ))]
        Isa::Sse2 => transform_all(Sse2, size, blocks, quant, out),
        #[cfg(target_arch = "aarch64")]
        Isa::Neon if size == 8 => {
            // SAFETY: NEON is part of every arm64 target.
            unsafe { super::idct_neon::transform_8(blocks, quant, out) };
            true
        }
        #[cfg(target_arch = "aarch64")]
        Isa::Neon => transform_all(Neon, size, blocks, quant, out),
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Isa::Simd128 => transform_all(Wasm, size, blocks, quant, out),
        _ => false,
    }
}
