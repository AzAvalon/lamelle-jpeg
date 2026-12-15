//! How to decode: the pixel format, the scale, and the colour transform.

/// The layout of the pixels written to the caller's buffer, 8 bits per sample.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PixelFormat {
    /// Red, green, blue.
    #[default]
    Rgb,
    /// Red, green, blue, and alpha 255.
    Rgba,
    /// Luminance (L): the Y of YCbCr, or computed from RGB as libjpeg does.
    Gray,
    /// Blue, green, red: [`Self::Rgb`] the other way round, as libjpeg-turbo's `JCS_EXT_BGR`.
    Bgr,
    /// Blue, green, red, and alpha 255, as libjpeg-turbo's `JCS_EXT_BGRA`.
    Bgra,
}

impl PixelFormat {
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Rgb | Self::Bgr => 3,
            Self::Rgba | Self::Bgra => 4,
            Self::Gray => 1,
        }
    }
}

/// How three (or four) components are taken: as coded in the file, or as the caller knows them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ColorTransform {
    /// As libjpeg decides: from the JFIF and Adobe markers, then the component identifiers.
    #[default]
    Auto,
    /// The components are R, G and B (C, M, Y and K): no colour transform. Aperio's RGB tiles,
    /// for example, need this when they carry no Adobe marker.
    None,
    /// The components are Y, Cb and Cr (Y, Cb, Cr and K).
    YCbCr,
}

/// The most an image may take, checked from its headers before anything is allocated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct Limits {
    /// Pixels of the frame (width times height), as its header declares them, whatever the
    /// scale or the crop ([`DecodeOptions::with_crop`]): a crop of a frame over the limit is
    /// refused too. No limit by default: the caller's buffer holds them.
    pub max_pixels: u64,
    /// Bytes that the decoder allocates for itself: the rows of samples it works on and, for
    /// progressive and other multi-scan images, the coefficients of the whole frame. 1 GiB by
    /// default. The 8-bit image that [`Decoder::decode_into_u16`](crate::Decoder::decode_into_u16)
    /// widens is not counted: it is the size of the output, half the bytes of the caller's buffer.
    pub max_memory: u64,
    /// Bytes of working memory that a [`Decoder`](crate::Decoder) keeps after an image, for the
    /// next one: the sample rows, and the coefficients of multi-scan images. A decode that
    /// leaves more than this, and a decode that fails, free it all when they end
    /// ([`Decoder::shrink`](crate::Decoder::shrink) frees it on demand). 256 MiB by default;
    /// 0 keeps nothing.
    pub max_retained: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_pixels: u64::MAX,
            max_memory: 1 << 30,
            max_retained: 256 << 20,
        }
    }
}

impl Limits {
    #[must_use]
    pub const fn with_max_pixels(mut self, pixels: u64) -> Self {
        self.max_pixels = pixels;
        self
    }

    #[must_use]
    pub const fn with_max_memory(mut self, bytes: u64) -> Self {
        self.max_memory = bytes;
        self
    }

    #[must_use]
    pub const fn with_max_retained(mut self, bytes: u64) -> Self {
        self.max_retained = bytes;
        self
    }
}

/// A rectangle of pixels of the decoded image, scaled as the decode is: what
/// [`DecodeOptions::with_crop`] asks for, and what [`Header::cropped_rect`](crate::Header::cropped_rect)
/// says is decoded.
///
/// Its four fields are all there is to a rectangle, and stay so: it is not `#[non_exhaustive]`,
/// so that it can be built with a struct literal and taken apart with a pattern.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Rect {
    /// The first column, from the left of the image.
    pub x: u32,
    /// The first row, from the top of the image.
    pub y: u32,
    /// Columns, from `x`: the rectangle ends before column `x + width`.
    pub width: u32,
    /// Rows, from `y`: the rectangle ends before row `y + height`.
    pub height: u32,
}

impl Rect {
    /// The rectangle of `width` by `height` pixels from column `x` and row `y`. Nothing is
    /// checked: an empty rectangle, or one past `u32::MAX`, is a crop that the decode refuses
    /// ([`crate::Error::InvalidCrop`]).
    pub const fn new(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }
}

/// What [`Decoder::decode_into`](crate::Decoder::decode_into) produces.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct DecodeOptions {
    pub format: PixelFormat,
    /// The image is `scale_eighths / 8` of its size, rounded up, for 1 to 8 (libjpeg's scaled
    /// decoding). A lossless image keeps its size.
    pub scale_eighths: u8,
    pub color_transform: ColorTransform,
    /// Scan data that ends early or is corrupt (a code no table has, a wrong restart marker) is
    /// an error. On by default. Off, the decoder does what libjpeg-turbo does after its warning:
    /// the rest of the image is grey, or keeps what earlier scans gave it. Arithmetic-coded data
    /// may end early: the rest decodes from zeros, as in libjpeg-turbo, which does not warn.
    pub strict: bool,
    /// The largest frame the caller expects, such as the tile size of a TIFF file: a frame
    /// header that declares more is an error ([`crate::Error::FrameTooLarge`]).
    pub max_frame: Option<(u32, u32)>,
    pub limits: Limits,
    /// Only this rectangle of the scaled image, if any: see [`Self::with_crop`].
    pub crop: Option<Rect>,
}

impl Default for DecodeOptions {
    fn default() -> Self {
        Self::new(PixelFormat::Rgb)
    }
}

impl DecodeOptions {
    /// Full size, the colour transform of the file.
    pub const fn new(format: PixelFormat) -> Self {
        Self {
            format,
            scale_eighths: 8,
            color_transform: ColorTransform::Auto,
            strict: true,
            max_frame: None,
            limits: Limits {
                max_pixels: u64::MAX,
                max_memory: 1 << 30,
                max_retained: 256 << 20,
            },
            crop: None,
        }
    }

    /// `eighths / 8` of the size, from 1 to 8.
    #[must_use]
    pub const fn with_scale(mut self, eighths: u8) -> Self {
        self.scale_eighths = eighths;
        self
    }

    #[must_use]
    pub const fn with_color_transform(mut self, transform: ColorTransform) -> Self {
        self.color_transform = transform;
        self
    }

    /// Strict (the default) or lenient decoding of scan data: see [`Self::strict`].
    #[must_use]
    pub const fn with_strict(mut self, strict: bool) -> Self {
        self.strict = strict;
        self
    }

    /// Refuses frames wider than `width` or higher than `height`.
    #[must_use]
    pub const fn with_max_frame(mut self, width: u32, height: u32) -> Self {
        self.max_frame = Some((width, height));
        self
    }

    #[must_use]
    pub const fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }

    /// Decodes only the pixels of `width` by `height` from column `x` and row `y` of the image
    /// scaled as [`Self::with_scale`] says, as libjpeg-turbo's `jpeg_crop_scanline()` and
    /// `jpeg_skip_scanlines()` do. The left edge moves left to a whole iMCU (the scaled MCU
    /// width, or the scaled block width for one component), and the width grows by as much: the
    /// right edge, the top and the height stay. [`Header::cropped_rect`](crate::Header::cropped_rect)
    /// gives that rectangle, whose rows the buffer holds (`decode_into` writes its first pixel
    /// at the start of the buffer).
    ///
    /// The pixels are those of the whole image at the same place, byte for byte, the edges too:
    /// the columns and rows next to the rectangle that chroma upsampling blends in are decoded as
    /// well. (libjpeg-turbo's own crop upsamples the rectangle as an image of its own: with
    /// chroma upsampled across, as in 4:2:0 and 4:2:2, the first column of a crop that does not
    /// start the image, and the last of one that ends on an iMCU inside it, differ from its
    /// whole image.)
    ///
    /// What the crop saves: the inverse DCT, the upsampling and the colour conversion of the
    /// blocks outside it, and everything after its last row. Huffman decoding is serial: the
    /// MCUs before the last row are decoded too, except whole restart intervals that hold no
    /// MCU of the crop, which strict decoding passes over (to the next restart marker) without
    /// decoding them. So the data of those intervals and after the last row is not checked: a
    /// crop may succeed where the whole image fails. Lenient decoding decodes every interval
    /// before the last row, and gives the pixels of the whole image whatever the data.
    ///
    /// A crop that is empty or not within the scaled image is [`crate::Error::InvalidCrop`] (one
    /// error for both).
    /// The planes ([`Decoder::decode_planes_into`](crate::Decoder::decode_planes_into)) and
    /// lossless images are not cropped ([`crate::Error::Unsupported`]).
    #[must_use]
    pub const fn with_crop(self, x: u32, y: u32, width: u32, height: u32) -> Self {
        self.with_crop_rect(Rect::new(x, y, width, height))
    }

    /// [`Self::with_crop`] of a [`Rect`], as [`Header::cropped_rect`](crate::Header::cropped_rect)
    /// takes it.
    #[must_use]
    pub const fn with_crop_rect(mut self, crop: Rect) -> Self {
        self.crop = Some(crop);
        self
    }
}
