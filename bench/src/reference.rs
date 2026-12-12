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
