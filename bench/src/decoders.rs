//! Each decoder compared, decoding into a caller's buffer of RGB (or RGBA, gray) pixels.

#[cfg(not(target_family = "wasm"))]
use turbojpeg::{Decompressor, Image, ScalingFactor};

/// The pixel layouts compared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Rgb,
    Rgba,
    Gray,
    Bgr,
    Bgra,
}

impl Format {
    pub fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Rgb | Self::Bgr => 3,
            Self::Rgba | Self::Bgra => 4,
            Self::Gray => 1,
        }
    }
}

pub type Error = Box<dyn std::error::Error + Send + Sync>;

/// A decoder that keeps its state from one tile to the next.
pub trait Decode {
    /// The size of `data` decoded at `eighths / 8`.
    fn size(&mut self, data: &[u8], eighths: u8) -> Result<(usize, usize), Error>;
    /// Decodes `data` into `out`, rows `stride` bytes apart.
    fn decode(
        &mut self,
        data: &[u8],
        format: Format,
        eighths: u8,
        out: &mut [u8],
        stride: usize,
    ) -> Result<(), Error>;
}

#[derive(Default)]
pub struct Lamelle(pub lamelle_jpeg::Decoder);

impl Decode for Lamelle {
    fn size(&mut self, data: &[u8], eighths: u8) -> Result<(usize, usize), Error> {
        let (width, height) = self.0.read_header(data)?.scaled_size(eighths);
        Ok((width as usize, height as usize))
    }

    fn decode(
        &mut self,
        data: &[u8],
        format: Format,
        eighths: u8,
        out: &mut [u8],
        stride: usize,
    ) -> Result<(), Error> {
        let format = match format {
            Format::Rgb => lamelle_jpeg::PixelFormat::Rgb,
            Format::Rgba => lamelle_jpeg::PixelFormat::Rgba,
            Format::Gray => lamelle_jpeg::PixelFormat::Gray,
            Format::Bgr => lamelle_jpeg::PixelFormat::Bgr,
            Format::Bgra => lamelle_jpeg::PixelFormat::Bgra,
        };
        let options = lamelle_jpeg::DecodeOptions::new(format).with_scale(eighths);
        self.0.decode_into(data, &options, out, stride)?;
        Ok(())
    }
}

/// libjpeg-turbo through the `turbojpeg` crate (its TurboJPEG API), as lamelle uses it.
#[cfg(not(target_family = "wasm"))]
pub struct Turbo(pub Decompressor);

#[cfg(not(target_family = "wasm"))]
impl Turbo {
    pub fn new() -> Result<Self, Error> {
        Ok(Self(Decompressor::new()?))
    }
}

#[cfg(not(target_family = "wasm"))]
impl Decode for Turbo {
    fn size(&mut self, data: &[u8], eighths: u8) -> Result<(usize, usize), Error> {
        let scaled = self
            .0
            .read_header(data)?
            .scaled(ScalingFactor::new(eighths.into(), 8));
        Ok((scaled.width, scaled.height))
    }

    fn decode(
        &mut self,
        data: &[u8],
        format: Format,
        eighths: u8,
        out: &mut [u8],
        stride: usize,
    ) -> Result<(), Error> {
        let (width, height) = self.size(data, eighths)?;
        self.0
            .set_scaling_factor(ScalingFactor::new(eighths.into(), 8))?;
        let format = match format {
            Format::Rgb => turbojpeg::PixelFormat::RGB,
            Format::Rgba => turbojpeg::PixelFormat::RGBA,
            Format::Gray => turbojpeg::PixelFormat::GRAY,
            Format::Bgr => turbojpeg::PixelFormat::BGR,
            Format::Bgra => turbojpeg::PixelFormat::BGRA,
        };
        let image = Image {
            pixels: out,
            width,
            pitch: stride,
            height,
            format,
        };
        self.0.decompress(data, image)?;
        Ok(())
    }
}

/// zune-jpeg with lamelle's options (fast, strict), RGB at full size only.
pub struct Zune;

impl Decode for Zune {
    fn size(&mut self, data: &[u8], _eighths: u8) -> Result<(usize, usize), Error> {
        let mut decoder = zune_jpeg::JpegDecoder::new(zune_core::bytestream::ZCursor::new(data));
        decoder.decode_headers()?;
        decoder.dimensions().ok_or_else(|| "no dimensions".into())
    }

    fn decode(
        &mut self,
        data: &[u8],
        format: Format,
        eighths: u8,
        out: &mut [u8],
        stride: usize,
    ) -> Result<(), Error> {
        use zune_core::{bytestream::ZCursor, colorspace::ColorSpace, options::DecoderOptions};
        if format != Format::Rgb || eighths != 8 {
            return Err("zune-jpeg: RGB at full size only".into());
        }
        let options = DecoderOptions::new_fast()
            .jpeg_set_out_colorspace(ColorSpace::RGB)
            .set_max_width(1 << 20)
            .set_max_height(1 << 20)
            .set_strict_mode(true);
        let mut decoder = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(data), options);
        decoder.decode_headers()?;
        let (width, height) = decoder.dimensions().ok_or("no dimensions")?;
        if stride != 3 * width {
            return Err("zune-jpeg: packed rows only".into());
        }
        decoder.decode_into(out.get_mut(..3 * width * height).ok_or("short buffer")?)?;
        Ok(())
    }
}

/// petunia-jpeg (MPL-2.0), RGB or gray, at full size.
pub struct Petunia;

impl Decode for Petunia {
    fn size(&mut self, data: &[u8], _eighths: u8) -> Result<(usize, usize), Error> {
        let header = petunia_jpeg::Decoder::new(data)
            .header()
            .map_err(|it| format!("{it:?}"))?;
        Ok((header.width as usize, header.height as usize))
    }

    fn decode(
        &mut self,
        data: &[u8],
        format: Format,
        eighths: u8,
        out: &mut [u8],
        stride: usize,
    ) -> Result<(), Error> {
        let color = match format {
            Format::Rgb => petunia_jpeg::Color::Rgb,
            Format::Gray => petunia_jpeg::Color::Luma,
            _ => return Err("petunia-jpeg: RGB or gray only".into()),
        };
        if eighths != 8 {
            return Err("petunia-jpeg: full size only here".into());
        }
        let options = petunia_jpeg::Options {
            color,
            ..petunia_jpeg::Options::default()
        };
        petunia_jpeg::Decoder::new(data)
            .decode_into(&options, out, stride)
            .map_err(|it| format!("{it:?}"))?;
        Ok(())
    }
}
