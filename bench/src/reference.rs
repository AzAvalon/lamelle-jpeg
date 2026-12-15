//! libjpeg-turbo through its TurboJPEG 3 functions that the `turbojpeg` crate does not wrap:
//! images of 12 and 16 bits, and the planes of the components as decoded.
#![cfg(not(target_family = "wasm"))]

use crate::decoders::{Error, Format};
use turbojpeg::raw;

/// Planes one after the other, and the width and height of each.
pub type Planes = (Vec<u8>, Vec<(usize, usize)>);

/// A TurboJPEG decompression instance.
pub struct TurboRaw(raw::tjhandle);

impl Drop for TurboRaw {
    fn drop(&mut self) {
        // SAFETY: the handle came from `tj3Init` and is destroyed once.
        unsafe { raw::tj3Destroy(self.0) };
    }
}

/// The image of a header: width, height, precision, subsampling.
struct Header(usize, usize, i32, i32);

impl TurboRaw {
    pub fn new() -> Result<Self, Error> {
        // SAFETY: no arguments but the kind of instance.
        let handle = unsafe { raw::tj3Init(raw::TJINIT_TJINIT_DECOMPRESS as i32) };
        if handle.is_null() {
            return Err("tj3Init".into());
        }
        Ok(Self(handle))
    }

    fn get(&self, param: raw::TJPARAM) -> i32 {
        // SAFETY: a live handle.
        unsafe { raw::tj3Get(self.0, param as i32) }
    }

    fn header(&mut self, data: &[u8]) -> Result<Header, Error> {
        // SAFETY: a live handle and the bytes of `data`.
        let status =
            unsafe { raw::tj3DecompressHeader(self.0, data.as_ptr(), data.len() as raw::size_t) };
        if status != 0 {
            return Err("tj3DecompressHeader".into());
        }
        let size = |param| usize::try_from(self.get(param)).unwrap_or(0);
        Ok(Header(
            size(raw::TJPARAM_TJPARAM_JPEGWIDTH),
            size(raw::TJPARAM_TJPARAM_JPEGHEIGHT),
            self.get(raw::TJPARAM_TJPARAM_PRECISION),
            self.get(raw::TJPARAM_TJPARAM_SUBSAMP),
        ))
    }

    /// The samples of an image of 9 to 16 bits (`tj3Decompress12()` or `tj3Decompress16()`),
    /// rows packed.
    pub fn decode_wide(&mut self, data: &[u8], format: Format) -> Result<Vec<u16>, Error> {
        let Header(width, height, precision, _) = self.header(data)?;
        let pixel_format = match format {
            Format::Rgb => raw::TJPF_TJPF_RGB,
            Format::Rgba => raw::TJPF_TJPF_RGBA,
            Format::Gray => raw::TJPF_TJPF_GRAY,
            Format::Bgr => raw::TJPF_TJPF_BGR,
            Format::Bgra => raw::TJPF_TJPF_BGRA,
        };
        #[allow(
            clippy::unnecessary_cast,
            reason = "the enum's type differs between targets"
        )]
        let pixel_format = pixel_format as i32;
        let pitch = width * format.bytes_per_pixel();
        let mut out = vec![0u16; pitch * height];
        let pitch = i32::try_from(pitch)?;
        let status = if precision <= 12 {
            // SAFETY: `out` holds `height` rows of `pitch` samples, which is what it writes.
            unsafe {
                raw::tj3Decompress12(
                    self.0,
                    data.as_ptr(),
                    data.len() as raw::size_t,
                    out.as_mut_ptr().cast(),
                    pitch,
                    pixel_format,
                )
            }
        } else {
            // SAFETY: as above.
            unsafe {
                raw::tj3Decompress16(
                    self.0,
                    data.as_ptr(),
                    data.len() as raw::size_t,
                    out.as_mut_ptr(),
                    pitch,
                    pixel_format,
                )
            }
        };
        if status != 0 {
            return Err(format!(
                "tj3Decompress{}: {status}",
                if precision <= 12 { 12 } else { 16 }
            )
            .into());
        }
        Ok(out)
    }

    /// The planes of an 8-bit image as decoded (`tj3DecompressToYUVPlanes8()`), rows packed,
    /// one after the other, and the width and height of each (padded to whole MCUs).
    pub fn decode_planes(&mut self, data: &[u8], components: usize) -> Result<Planes, Error> {
        let Header(width, height, _, subsamp) = self.header(data)?;
        let (width, height) = (i32::try_from(width)?, i32::try_from(height)?);
        let mut sizes = Vec::new();
        for index in 0..components as i32 {
            // SAFETY: a plain function of its arguments.
            let w = unsafe { raw::tj3YUVPlaneWidth(index, width, subsamp) };
            // SAFETY: as above.
            let h = unsafe { raw::tj3YUVPlaneHeight(index, height, subsamp) };
            if w <= 0 || h <= 0 {
                return Err("no planes for this subsampling".into());
            }
            sizes.push((w as usize, h as usize));
        }
        let mut planes: Vec<Vec<u8>> = sizes.iter().map(|&(w, h)| vec![0; w * h]).collect();
        let mut pointers: Vec<*mut u8> = planes.iter_mut().map(|it| it.as_mut_ptr()).collect();
        let mut strides: Vec<i32> = sizes.iter().map(|&(w, _)| w as i32).collect();
        // SAFETY: each plane holds the rows of the size TurboJPEG gives it, `strides` apart.
        let status = unsafe {
            raw::tj3DecompressToYUVPlanes8(
                self.0,
                data.as_ptr(),
                data.len() as raw::size_t,
                pointers.as_mut_ptr(),
                strides.as_mut_ptr(),
            )
        };
        if status != 0 {
            return Err(format!("tj3DecompressToYUVPlanes8: {status}").into());
        }
        Ok((planes.concat(), sizes))
    }
}

impl TurboRaw {
    /// libjpeg-turbo's own crop (`tj3SetCroppingRegion()`, which runs `jpeg_crop_scanline()` and
    /// `jpeg_skip_scanlines()`) of `data` at `eighths / 8`: the pixels of `width` by `height`
    /// from `x` (a multiple of the scaled iMCU width) and `y`, rows packed.
    pub fn decode_cropped(
        &mut self,
        data: &[u8],
        format: Format,
        eighths: u8,
        [x, y, width, height]: [usize; 4],
    ) -> Result<Vec<u8>, Error> {
        let pixel_format = match format {
            Format::Rgb => raw::TJPF_TJPF_RGB,
            Format::Rgba => raw::TJPF_TJPF_RGBA,
            Format::Gray => raw::TJPF_TJPF_GRAY,
            Format::Bgr => raw::TJPF_TJPF_BGR,
            Format::Bgra => raw::TJPF_TJPF_BGRA,
        };
        #[allow(
            clippy::unnecessary_cast,
            reason = "the enum's type differs between targets"
        )]
        let pixel_format = pixel_format as i32;
        self.header(data)?;
        // TurboJPEG takes its own fractions only, in lowest terms
        let common = [8, 4, 2, 1]
            .into_iter()
            .find(|it| eighths.is_multiple_of(*it));
        let common = i32::from(common.unwrap_or(1));
        let factor = raw::tjscalingfactor {
            num: i32::from(eighths) / common,
            denom: 8 / common,
        };
        let region = raw::tjregion {
            x: i32::try_from(x)?,
            y: i32::try_from(y)?,
            w: i32::try_from(width)?,
            h: i32::try_from(height)?,
        };
        // SAFETY: a live handle, and plain values.
        let status = unsafe { raw::tj3SetScalingFactor(self.0, factor) };
        // SAFETY: as above.
        let status = status | unsafe { raw::tj3SetCroppingRegion(self.0, region) };
        if status != 0 {
            return Err("tj3SetScalingFactor or tj3SetCroppingRegion".into());
        }
        let pitch = width * format.bytes_per_pixel();
        let mut out = vec![0; pitch * height];
        // SAFETY: `out` holds the `height` rows of `pitch` bytes of the region.
        let status = unsafe {
            raw::tj3Decompress8(
                self.0,
                data.as_ptr(),
                data.len() as raw::size_t,
                out.as_mut_ptr(),
                i32::try_from(pitch)?,
                pixel_format,
            )
        };
        // the next decode is whole, at full size
        let whole = raw::tjregion {
            x: 0,
            y: 0,
            w: 0,
            h: 0,
        };
        let unscaled = raw::tjscalingfactor { num: 1, denom: 1 };
        // SAFETY: a live handle, and plain values.
        unsafe { raw::tj3SetCroppingRegion(self.0, whole) };
        // SAFETY: as above.
        unsafe { raw::tj3SetScalingFactor(self.0, unscaled) };
        if status != 0 {
            return Err(format!("tj3Decompress8: {status}").into());
        }
        Ok(out)
    }
}

/// How [`Encoder::encode`] codes an image.
#[derive(Clone, Copy, Debug)]
pub struct Encoding {
    /// `TJSAMP_*`: 0 4:4:4, 1 4:2:2, 2 4:2:0, 3 gray, 4 4:4:0, 5 4:1:1.
    pub subsampling: i32,
    pub quality: i32,
    /// MCUs between restart markers, 0 for none.
    pub restart_mcus: i32,
    pub progressive: bool,
    pub arithmetic: bool,
}

/// libjpeg-turbo's encoder (`tj3Compress8()`), for test and benchmark images made on the spot.
pub struct Encoder(raw::tjhandle);

impl Drop for Encoder {
    fn drop(&mut self) {
        // SAFETY: the handle came from `tj3Init` and is destroyed once.
        unsafe { raw::tj3Destroy(self.0) };
    }
}

impl Encoder {
    pub fn new() -> Result<Self, Error> {
        // SAFETY: no arguments but the kind of instance.
        let handle = unsafe { raw::tj3Init(raw::TJINIT_TJINIT_COMPRESS as i32) };
        if handle.is_null() {
            return Err("tj3Init".into());
        }
        Ok(Self(handle))
    }

    /// The JPEG file of `rgb`, `width` by `height` pixels of 3 bytes, rows packed.
    pub fn encode(
        &mut self,
        rgb: &[u8],
        width: usize,
        height: usize,
        encoding: Encoding,
    ) -> Result<Vec<u8>, Error> {
        if rgb.len() != 3 * width * height {
            return Err("encode: not width x height RGB pixels".into());
        }
        for (param, value) in [
            (raw::TJPARAM_TJPARAM_SUBSAMP, encoding.subsampling),
            (raw::TJPARAM_TJPARAM_QUALITY, encoding.quality),
            (
                raw::TJPARAM_TJPARAM_PROGRESSIVE,
                encoding.progressive.into(),
            ),
            (raw::TJPARAM_TJPARAM_ARITHMETIC, encoding.arithmetic.into()),
            (raw::TJPARAM_TJPARAM_RESTARTBLOCKS, encoding.restart_mcus),
        ] {
            #[allow(
                clippy::unnecessary_cast,
                reason = "the enum's type differs between targets"
            )]
            // SAFETY: a live handle, and plain values.
            let status = unsafe { raw::tj3Set(self.0, param as i32, value) };
            if status != 0 {
                return Err(format!("tj3Set {param}").into());
            }
        }
        let (mut buffer, mut len): (*mut u8, raw::size_t) = (core::ptr::null_mut(), 0);
        #[allow(
            clippy::unnecessary_cast,
            reason = "the enum's type differs between targets"
        )]
        let rgb_format = raw::TJPF_TJPF_RGB as i32;
        // SAFETY: `rgb` holds `height` rows of `3 * width` bytes; TurboJPEG allocates `buffer`.
        let status = unsafe {
            raw::tj3Compress8(
                self.0,
                rgb.as_ptr(),
                i32::try_from(width)?,
                i32::try_from(3 * width)?,
                i32::try_from(height)?,
                rgb_format,
                &mut buffer,
                &mut len,
            )
        };
        let file = if status == 0 && !buffer.is_null() {
            // SAFETY: TurboJPEG wrote `len` bytes at `buffer`.
            Some(unsafe { core::slice::from_raw_parts(buffer, len as usize) }.to_vec())
        } else {
            None
        };
        // SAFETY: the buffer of tj3Compress8 (or null), freed once.
        unsafe { raw::tj3Free(buffer.cast()) };
        file.ok_or_else(|| format!("tj3Compress8: {status}").into())
    }
}

/// A picture of `width` by `height` RGB pixels with smooth gradients, sharp coloured edges and
/// noise: every chroma sample differs from its neighbours, so upsampling shows at crop edges.
pub fn picture(width: usize, height: usize, seed: u32) -> Vec<u8> {
    let mut state = seed | 1;
    let mut noise = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state >> 24) as i32 % 48 - 24
    };
    let mut rgb = Vec::with_capacity(3 * width * height);
    for y in 0..height {
        for x in 0..width {
            let stripe = if (x / 7 + y / 5) % 3 == 0 { 90 } else { 0 };
            let r = (x * 255 / width.max(1)) as i32 + stripe;
            let g = (y * 255 / height.max(1)) as i32 - stripe;
            let b = ((x ^ y) & 0xFF) as i32;
            rgb.extend([r, g, b].map(|it| (it + noise()).clamp(0, 255) as u8));
        }
    }
    rgb
}
