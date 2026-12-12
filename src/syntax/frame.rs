//! The frame header (SOF): size, precision and components.

use crate::{Error, MAX_COMPONENTS, Result};

const MAX_DIMENSION: u32 = 65500;

pub(crate) fn check_size(width: u32, height: u32) -> Result<()> {
    if width.min(height) == 0 || width.max(height) > MAX_DIMENSION {
        return Err(Error::InvalidSize);
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Process {
    Sequential,
    Progressive,
    Lossless,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ColorSpace {
    Gray,
    Rgb,
    Ycc,
    Cmyk,
    Ycck,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Component {
    pub(crate) id: u8,
    /// Sampling factors, from 1 to 4.
    pub(crate) h: usize,
    pub(crate) v: usize,
    pub(crate) quant_table: u8,
}

#[derive(Clone, Copy)]
pub(crate) struct Grid {
    pub(crate) wide: usize,
    pub(crate) high: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct Frame {
    pub(crate) process: Process,
    pub(crate) is_arithmetic: bool,
    pub(crate) precision: u8,
    pub(crate) width: u16,
    pub(crate) height: u16,
    pub(super) components: [Component; MAX_COMPONENTS],
    pub(super) count: u8,
}

impl Frame {
    pub(crate) fn components(&self) -> &[Component] {
        self.components.get(..self.count.into()).unwrap_or_default()
    }

    pub(crate) fn max_h(&self) -> usize {
        self.components().iter().fold(1, |h, it| it.h.max(h))
    }

    pub(crate) fn max_v(&self) -> usize {
        self.components().iter().fold(1, |v, it| it.v.max(v))
    }

    /// How many samples wide and high a block is. In a lossless file, each sample counts as a block.
    pub(crate) fn block_size(&self) -> usize {
        match self.process {
            Process::Lossless => 1,
            _ => 8,
        }
    }

    /// In units of which an interleaved MCU has `h` by `v`.
    pub(crate) fn size_in_units(&self, h: usize, v: usize) -> Grid {
        let (width, height) = (usize::from(self.width), usize::from(self.height));
        Grid {
            wide: (width * h).div_ceil(self.max_h() * self.block_size()),
            high: (height * v).div_ceil(self.max_v() * self.block_size()),
        }
    }

    pub(crate) fn size_in_blocks(&self, component: Component) -> Grid {
        self.size_in_units(component.h, component.v)
    }

    pub(crate) fn size_in_mcus(&self) -> Grid {
        self.size_in_units(1, 1)
    }

    /// Makes a strip one row of blocks if there is one component. Only smoothing could tell.
    pub(crate) fn ignore_lone_sampling(&mut self) {
        if let (1, [component, ..]) = (self.count, &mut self.components) {
            (component.h, component.v) = (1, 1);
        }
    }
}
