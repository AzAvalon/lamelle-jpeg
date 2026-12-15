//! What the frame header and the markers before the first scan say.

use crate::options::Rect;
use crate::syntax::frame::{ColorSpace, Frame, Process};
use core::num::NonZeroU64;

/// How the coefficients or samples are coded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Coding {
    /// Baseline or extended sequential DCT.
    Sequential,
    Progressive,
    Lossless,
}

/// The colour coding of the components, as the file declares it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ColorCoding {
    Gray,
    YCbCr,
    Rgb,
    Cmyk,
    Ycck,
}

/// A JPEG image as its headers describe it, before any data is decoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct Header {
    pub width: u32,
    pub height: u32,
    /// Bits per sample: 8 or 12 for DCT, 2 to 16 for lossless.
    pub precision: u8,
    pub components: u8,
    /// Horizontal and vertical sampling factors of each component, from 1 to 4.
    pub sampling: [(u8, u8); 4],
    pub coding: Coding,
    pub arithmetic: bool,
    pub color: ColorCoding,
    /// MCUs between restart markers, 0 for none: as the last DRI segment between SOI and the
    /// first scan says. As in libjpeg, each SOI resets it: a DRI segment in the tables of
    /// [`crate::Decoder::set_tables`] does not carry over.
    pub restart_interval: u16,
    /// Whether the file has a JFIF marker (APP0), which makes three components YCbCr.
    pub jfif: bool,
    /// The colour transform of an Adobe marker (APP14), if the file has one: 0 for none (RGB or
    /// CMYK), 1 for YCbCr, 2 for YCCK.
    pub adobe_transform: Option<u8>,
}

impl Header {
    pub(crate) fn new(
        frame: &Frame,
        color: ColorSpace,
        restart_interval: u16,
        (jfif, adobe_transform): (bool, Option<u8>),
    ) -> Self {
        let mut sampling = [(0, 0); 4];
        for (to, component) in sampling.iter_mut().zip(frame.components()) {
            *to = (component.h as u8, component.v as u8);
        }
        Self {
            width: frame.width.into(),
            height: frame.height.into(),
            precision: frame.precision,
            components: frame.components().len() as u8,
            sampling,
            coding: match frame.process {
                Process::Sequential => Coding::Sequential,
                Process::Progressive => Coding::Progressive,
                Process::Lossless => Coding::Lossless,
            },
            arithmetic: frame.is_arithmetic,
            color: match color {
                ColorSpace::Gray => ColorCoding::Gray,
                ColorSpace::Ycc => ColorCoding::YCbCr,
                ColorSpace::Rgb => ColorCoding::Rgb,
                ColorSpace::Cmyk => ColorCoding::Cmyk,
                ColorSpace::Ycck => ColorCoding::Ycck,
            },
            restart_interval,
            jfif,
            adobe_transform,
        }
    }

    /// Whether the image has more than 8 bits a sample: [`crate::Decoder::decode_into`] refuses it
    /// ([`crate::Error::WrongSampleType`]) and only [`crate::Decoder::decode_into_u16`] decodes
    /// it, at full size. An image of 8 bits at most goes through either.
    pub fn is_wide(&self) -> bool {
        self.precision > 8
    }

    /// The size of component `index`, as [`crate::Decoder::decode_planes_into`] writes it: the
    /// image size times its sampling factors over the largest ones, rounded up (libjpeg's
    /// `downsampled_width` and `downsampled_height`). None if `index` is not a component, or
    /// the largest sampling factors are 0.
    pub fn plane_size(&self, index: usize) -> Option<(u32, u32)> {
        let (h, v) = *self
            .sampling
            .get(index)
            .filter(|_| index < self.components.into())?;
        let components = self.sampling.get(..self.components.into())?;
        let max_h = components.iter().map(|it| it.0).max()?;
        let max_v = components.iter().map(|it| it.1).max()?;
        let (width, height) = (self.width, self.height);
        // `f` is at most `max`: no larger than `n`.
        let size = |n: u32, f: u8, max: u8| {
            let max = NonZeroU64::new(max.into())?;
            Some((u64::from(n) * u64::from(f)).div_ceil(max.get()) as u32)
        };
        Some((size(width, h, max_h)?, size(height, v, max_v)?))
    }

    /// The size of the image decoded at `eighths / 8` (1 to 8; others are clamped), rounded up
    /// as libjpeg does. A lossless image keeps its size.
    pub fn scaled_size(&self, eighths: u8) -> (u32, u32) {
        let eighths = match self.coding {
            Coding::Lossless => 8,
            _ => u32::from(eighths.clamp(1, 8)),
        };
        // No larger than the size, so it fits.
        let scale = |n: u32| (u64::from(n) * u64::from(eighths)).div_ceil(8) as u32;
        (scale(self.width), scale(self.height))
    }

    /// The rectangle that a decode cropped to `crop` ([`crate::DecodeOptions::with_crop`]) at
    /// `eighths / 8` writes, as libjpeg-turbo's `jpeg_crop_scanline()` widens it: its left edge
    /// moved left to a multiple of the iMCU width (the scaled block width times the largest
    /// horizontal sampling factor, or the scaled block width alone for one component), its width
    /// grown by as much; the rest as `crop` has it. None if `crop` is empty or not within
    /// [`Self::scaled_size`].
    ///
    /// The rectangle depends on the header alone, not on whether the decode takes a crop: for a
    /// lossless image ([`Coding::Lossless`]) this gives the rectangle (`crop` itself, its blocks
    /// being one pixel), but a decode of it with a crop is [`crate::Error::Unsupported`].
    pub fn cropped_rect(&self, eighths: u8, crop: Rect) -> Option<Rect> {
        let (width, height) = self.scaled_size(eighths);
        let right = crop.x.checked_add(crop.width)?;
        let bottom = crop.y.checked_add(crop.height)?;
        if crop.width == 0 || crop.height == 0 || right > width || bottom > height {
            return None;
        }
        let block = match self.coding {
            Coding::Lossless => 1,
            _ => u32::from(eighths.clamp(1, 8)),
        };
        let components = self.sampling.get(..self.components.into())?;
        let max_h = match components {
            [_] => 1,
            _ => components.iter().map(|it| u32::from(it.0)).max()?.max(1),
        };
        let x = crop.x - crop.x % (block * max_h);
        Some(Rect::new(x, crop.y, right - x, crop.height))
    }
}
