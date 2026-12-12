//! The rows of samples of one component, and their upsampling (jdsample.c).

use super::sample::Sample;
use crate::coefficients::block::{Block, Zigzag};
use crate::slices::fill_up;
use crate::{Error, Result};

/// Rows are padded to whole groups of this many samples, for the vector kernels.
pub(super) const JPEG_PIXEL_GROUP: usize = 32;
/// The bytes that a kernel may touch past what it needs of a row.
pub(super) const JPEG_ROW_SLACK: usize = 16;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Upsampling {
    Repeat {
        h: usize,
        v: usize,
    },
    /// libjpeg's "fancy upsampling": a sample becomes 2 by 1, 1 by 2 or 2 by 2, blended with its nearest neighbors.
    BlendH2V1,
    BlendH1V2,
    BlendH2V2,
}

impl Default for Upsampling {
    fn default() -> Self {
        Self::Repeat { h: 1, v: 1 }
    }
}

/// Room for a copy of the first sample of a row.
pub(super) const LEFT_MARGIN: usize = 16;

/// The rows of a component that wait for color conversion.
pub(crate) struct Plane<S> {
    /// How many samples wide and high a block is.
    pub(super) block_size: usize,
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) upsampling: Upsampling,
    pub(super) stride: usize,
    /// Rows in a strip, which is a row of MCUs.
    pub(super) strip_height: usize,
    /// The row above `top`, then `top` and those below.
    pub(super) samples: Vec<S>,
    pub(super) top: usize,
    pub(super) upsampled: Vec<S>,
    /// The pixels do not take this component (the chroma of gray pixels from YCbCr): its blocks
    /// are not transformed, as libjpeg's `component_needed`.
    pub(super) unused: bool,
}

impl<S> Default for Plane<S> {
    fn default() -> Self {
        Self {
            block_size: 0,
            width: 0,
            height: 0,
            upsampling: Upsampling::default(),
            stride: 0,
            strip_height: 0,
            samples: Vec::new(),
            top: 0,
            upsampled: Vec::new(),
            unused: false,
        }
    }
}

impl<S> Plane<S> {
    /// Bytes of storage kept, by capacity.
    pub(crate) fn retained_bytes(&self) -> usize {
        (self.samples.capacity() + self.upsampled.capacity()).saturating_mul(size_of::<S>())
    }
}

impl<S: Sample> Plane<S> {
    /// For several strips at once.
    pub(crate) fn make_room(&mut self, strips: usize) -> Result<()> {
        let len = (1 + strips * self.strip_height) * self.stride;
        fill_up(&mut self.samples, len, S::default())
    }

    /// Where row `y` starts in `samples`.
    fn offset(&self, y: usize) -> usize {
        (y + 1 - self.top) * self.stride + LEFT_MARGIN
    }

    /// From the start of row `y` to the end of the last row.
    pub(crate) fn rows_from_mut(&mut self, y: usize) -> &mut [S] {
        let start = self.offset(y);
        self.samples.get_mut(start..).unwrap_or_default()
    }

    /// Whether the pixels do not take this component.
    pub(crate) fn is_unused(&self) -> bool {
        self.unused
    }

    /// Transforms `blocks`, the first of which is at `x` and `y`, counted in blocks.
    pub(crate) fn put(
        &mut self,
        blocks: &[Block],
        quant: &Block,
        x: usize,
        y: usize,
    ) -> Result<()> {
        if self.unused {
            return Ok(());
        }
        let (size, stride) = (self.block_size, self.stride);
        let out = self.rows_from_mut(y * size).get_mut(x * size..);
        let out = out.unwrap_or_default();
        if size > 1 {
            S::inverse_transform(blocks, quant, size, out, stride)?;
            return Ok(());
        }
        #[cfg(feature = "fuzzing")]
        crate::fuzzing::record_coefficients(blocks, quant);
        let out = out.get_mut(..blocks.len()).ok_or(Error::Internal)?;
        for (sample, block) in out.iter_mut().zip(blocks) {
            *sample = S::from_dc(i32::from(block.dc()) * i32::from(quant.dc()));
        }
        Ok(())
    }

    /// From `before` samples left of row `y` to the end of the last row.
    pub(super) fn row(&self, y: usize, before: usize) -> &[S] {
        let row = self.samples.get(self.offset(y) - before..);
        row.unwrap_or_default()
    }

    /// For 2x vertical upsampling: the two rows around row `y` of the image, the nearer first.
    fn nearest_rows(&self, y: usize, before: usize) -> [&[S]; 2] {
        let far = match y % 2 {
            0 => (y / 2).saturating_sub(1),
            _ => (y / 2 + 1).min(self.height - 1),
        };
        [self.row(y / 2, before), self.row(far, before)]
    }

    /// Repeats the first and last sample of each row, for blending.
    pub(super) fn fill_margins(&mut self) {
        if self.unused
            || !matches!(
                self.upsampling,
                Upsampling::BlendH2V1 | Upsampling::BlendH2V2
            )
        {
            return;
        }
        for row in self.samples.chunks_exact_mut(self.stride) {
            let row = row.get_mut(LEFT_MARGIN - 1..LEFT_MARGIN + self.width + 1);
            if let Some([before, first, .., last, after]) = row {
                (*before, *after) = (*first, *last);
            }
        }
    }

    pub(super) fn advance(&mut self, keep_last_row: bool) {
        if keep_last_row {
            let start = self.strip_height * self.stride;
            self.samples.copy_within(start..start + self.stride, 0);
        }
        self.top += self.strip_height;
    }

    /// For the fused upsampling and colour kernels: the chroma rows of pixel row `y`, starting one
    /// sample early (margins filled), and whether they blend two rows (2 by 2) or one (2 by 1).
    #[cfg(feature = "simd")]
    pub(super) fn chroma_rows(&self, y: usize) -> Option<([&[S]; 2], bool)> {
        match self.upsampling {
            Upsampling::BlendH2V2 => Some((self.nearest_rows(y, 1), true)),
            Upsampling::BlendH2V1 => {
                let row = self.row(y, 1);
                Some(([row, row], false))
            }
            _ => None,
        }
    }

    /// One sample for each pixel of row `y` of the image.
    #[inline(always)]
    pub(super) fn full_row(&mut self, y: usize) -> &[S] {
        match self.upsampling {
            Upsampling::Repeat { h: 1, v: 1 } => self.row(y, 0),
            Upsampling::Repeat { h: 1, v } => self.row(y / v, 0),
            _ => self.upsample(y),
        }
    }

    fn upsample(&mut self, y: usize) -> &[S] {
        fn repeat<S: Copy, const N: usize>(out: &mut [S], row: &[S]) {
            for (out, &sample) in out.as_chunks_mut::<N>().0.iter_mut().zip(row) {
                *out = [sample; N];
            }
        }
        /// `sums` yields each sample, weighted vertically, between its left and right neighbors.
        fn blend_across<S: Sample, const SHIFT: u32>(
            out: &mut [S],
            [left_bias, right_bias]: [u8; 2],
            sums: impl Iterator<Item = [S::Sum; 3]>,
        ) {
            let three = S::Sum::from(3);
            let [left_bias, right_bias] = [left_bias, right_bias].map(S::Sum::from);
            for (out, [left, this, right]) in out.as_chunks_mut().0.iter_mut().zip(sums) {
                *out = [
                    S::narrow((three * this + left + left_bias) >> SHIFT),
                    S::narrow((three * this + right + right_bias) >> SHIFT),
                ];
            }
        }
        /// Unlike `array_windows()`, this is vectorized.
        fn neighbors<S: Sample>(row: &[S]) -> impl Iterator<Item = [S::Sum; 3]> {
            let from = |x| row.iter().skip(x).map(|&sample| S::Sum::from(sample));
            let all = from(0).zip(from(1)).zip(from(2));
            all.map(|((left, this), right)| [left, this, right])
        }

        let mut out = core::mem::take(&mut self.upsampled);
        match self.upsampling {
            // `out` still has it from the row above.
            Upsampling::Repeat { v, .. } if !y.is_multiple_of(v) => {}
            Upsampling::Repeat { h, v } => {
                let row = self.row(y / v, 0).get(..self.width).unwrap_or_default();
                match h {
                    2 => repeat::<S, 2>(&mut out, row),
                    3 => repeat::<S, 3>(&mut out, row),
                    _ => repeat::<S, 4>(&mut out, row),
                }
            }
            Upsampling::BlendH2V1 => {
                let row = self.row(y, 1);
                let done = S::upsample_h2v1_vector(row, self.width, &mut out);
                let rest = out.get_mut(2 * done..).unwrap_or_default();
                blend_across::<S, 2>(rest, [1, 2], neighbors(row).skip(done));
            }
            Upsampling::BlendH1V2 => {
                let [near, far] = self.nearest_rows(y, 0);
                let (three, bias) = (S::Sum::from(3), S::Sum::from(1 + (y % 2) as u8));
                for ((out, &near), &far) in out.iter_mut().zip(near).zip(far) {
                    *out = S::narrow((three * S::Sum::from(near) + S::Sum::from(far) + bias) >> 2);
                }
            }
            Upsampling::BlendH2V2 => {
                let [near, far] = self.nearest_rows(y, 1);
                let done = S::upsample_h2v2_vector(near, far, self.width, &mut out);
                let [near, far] = [near, far].map(|row| neighbors(row).skip(done));
                let three = S::Sum::from(3);
                let sums = near
                    .zip(far)
                    .map(|([a, b, c], [d, e, f])| [three * a + d, three * b + e, three * c + f]);
                let rest = out.get_mut(2 * done..).unwrap_or_default();
                blend_across::<S, 4>(rest, [8, 7], sums);
            }
        }
        self.upsampled = out;
        &self.upsampled
    }
}
