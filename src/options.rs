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
}

impl PixelFormat {
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Rgb => 3,
            Self::Rgba => 4,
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
    /// Pixels of the frame (width times height). No limit by default: the caller's buffer
    /// holds them.
    pub max_pixels: u64,
    /// Bytes that the decoder allocates for itself: the rows of samples it works on and, for
    /// progressive and other multi-scan images, the coefficients of the whole frame. 1 GiB by
    /// default.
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
}
