//! The segments before and between scans (jdmarker.c).

use super::frame::{ColorSpace, Component, Frame, Process, check_size};
use super::input::Input;
use super::marker::*;
use super::scan_header::{Scan, ScanComponent, ScanKind};
use super::tables::{ARITHMETIC_TABLES, Tables};
use crate::coefficients::block::{self, Zigzag};
use crate::entropy::huffman::Spec;
use crate::options::ColorTransform;
use crate::{Error, MAX_COMPONENTS, Result};

/// As many as `cjpeg -scans` can write. Chromium, Skia and libtiff stop at about as many.
const MAX_SCANS: u8 = 100;

pub(crate) struct Segments<'a> {
    pub(crate) input: Input<'a>,
    pub(crate) tables: Tables,
    scans: u8,
    has_jfif: bool,
    adobe_transform: Option<u8>,
}

impl<'a> Segments<'a> {
    /// `tables` are those defined before the data: by a table-specification stream (TIFF's
    /// JPEGTABLES), or none.
    pub(crate) fn new(bytes: &'a [u8], tables: &Tables) -> Result<Self> {
        let mut input = Input::new(bytes);
        if input.array() != [0xFF, SOI] {
            return Err(Error::InvalidSignature);
        }
        Ok(Self {
            input,
            // As at each SOI in libjpeg (`get_soi()`): no restart interval, default conditioning.
            tables: Tables {
                conditioning: Tables::EMPTY.conditioning,
                restart_interval: 0,
                ..*tables
            },
            scans: 0,
            has_jfif: false,
            adobe_transform: None,
        })
    }

    /// Reads tables and metadata as far as the next SOF, SOS or EOI marker.
    fn next_header(&mut self) -> Result<u8> {
        loop {
            match self.input.next_marker() {
                marker @ (SOF0..=SOF3 | SOF9..=SOF11 | SOS | EOI) => return Ok(marker),
                DAC => self.read_conditioning()?,
                DHT => self.read_huffman_tables()?,
                DQT => self.read_quant_tables()?,
                DRI => {
                    if self.input.u16() != 4 {
                        return Err(Error::InvalidLength);
                    }
                    self.tables.restart_interval = self.input.u16();
                }
                marker @ (APP0..=APP15 | COM | DNL) => self.read_metadata(marker)?,
                RST0..=RST7 | TEM => {}
                SOI => return Err(Error::MarkerOutOfPlace),
                _ => return Err(Error::UnknownMarker),
            }
        }
    }

    /// Reads a table-specification stream (SOI, tables, EOI: TIFF's JPEGTABLES) to its end.
    pub(crate) fn read_tables_only(mut self) -> Result<Tables> {
        match self.next_header()? {
            EOI => Ok(self.tables),
            _ => Err(Error::MarkerOutOfPlace),
        }
    }

    /// The length of the segment after its length field.
    fn read_length(&mut self) -> Result<usize> {
        usize::from(self.input.u16())
            .checked_sub(2)
            .ok_or(Error::InvalidLength)
    }

    pub(crate) fn read_frame(&mut self) -> Result<Frame> {
        let marker = self.next_header()?;
        let process = match marker {
            SOS => return Err(Error::MarkerOutOfPlace),
            EOI => return Err(Error::MissingScan),
            SOF2 | SOF10 => Process::Progressive,
            SOF3 | SOF11 => Process::Lossless,
            _ => Process::Sequential,
        };
        let length = self.read_length()?;
        let precision = self.input.byte();
        let height = self.input.u16();
        let width = self.input.u16();
        let count = self.input.byte();
        if length != 6 + 3 * usize::from(count) {
            return Err(Error::InvalidLength);
        }
        check_size(width.into(), height.into())?;
        let valid_precision = match process {
            Process::Lossless => matches!(precision, 2..=16),
            _ => matches!(precision, 8 | 12),
        };
        if !valid_precision || !matches!(count, 1 | 3 | 4) {
            return Err(Error::InvalidFrame);
        }
        let mut components = [Component::default(); MAX_COMPONENTS];
        for component in components.iter_mut().take(count.into()) {
            let [id, sampling, quant_table] = self.input.array();
            let (h, v) = (usize::from(sampling >> 4), usize::from(sampling & 15));
            if !matches!((h, v), (1..=4, 1..=4)) {
                return Err(Error::InvalidFrame);
            }
            *component = Component {
                id,
                h,
                v,
                quant_table,
            };
        }
        Ok(Frame {
            process,
            is_arithmetic: marker >= SOF9,
            precision,
            width,
            height,
            components,
            count,
        })
    }

    /// Reads as far as the data of the next scan. There is none after EOI.
    pub(crate) fn next_scan(&mut self, frame: &Frame) -> Result<Option<Scan>> {
        match self.next_header()? {
            SOS if self.scans == MAX_SCANS => Err(Error::TooManyScans),
            SOS => {
                self.scans += 1;
                self.read_scan(frame).map(Some)
            }
            EOI => Ok(None),
            _ => Err(Error::MarkerOutOfPlace),
        }
    }

    fn read_scan(&mut self, frame: &Frame) -> Result<Scan> {
        let length = self.read_length()?;
        let count = self.input.byte();
        if length != 4 + 2 * usize::from(count) || !matches!(count, 1..=4) {
            return Err(Error::InvalidLength);
        }
        let mut components = [ScanComponent::default(); MAX_COMPONENTS];
        let mut seen = 0u8;
        for (nth, component) in components.iter_mut().take(count.into()).enumerate() {
            let [id, tables] = self.input.array();
            // Starting at `nth` tells components apart that have the same id.
            let (index, _) = (0..)
                .zip(frame.components())
                .skip(nth)
                .find(|(_, candidate)| candidate.id == id)
                .filter(|(index, _)| seen >> index & 1 == 0)
                .ok_or(Error::InvalidScan)?;
            seen |= 1 << index;
            *component = ScanComponent {
                index,
                dc_table: tables >> 4,
                ac_table: tables & 15,
            };
        }
        let [ss, se, ah_al] = self.input.array();
        let (ah, al) = (ah_al >> 4, ah_al & 15);
        Ok(Scan {
            components,
            count,
            kind: match (frame.process, ss, ah) {
                (Process::Progressive, 0, 0) => ScanKind::DcFirst,
                (Process::Progressive, 0, _) => ScanKind::DcRefine,
                (Process::Progressive, _, 0) => ScanKind::AcFirst,
                (Process::Progressive, ..) => ScanKind::AcRefine,
                _ => ScanKind::Whole,
            },
            ss,
            se,
            ah,
            al,
        })
    }

    fn read_conditioning(&mut self) -> Result<()> {
        let length = self.read_length()?;
        if !length.is_multiple_of(2) {
            return Err(Error::InvalidLength);
        }
        for _ in 0..length / 2 {
            let [index, value] = self.input.array();
            if usize::from(index) < ARITHMETIC_TABLES && value & 15 > value >> 4 {
                return Err(Error::InvalidTable);
            }
            *self
                .tables
                .conditioning
                .get_mut(usize::from(index))
                .ok_or(Error::InvalidTable)? = value;
        }
        Ok(())
    }

    fn read_huffman_tables(&mut self) -> Result<()> {
        let mut left = self.read_length()?;
        while left != 0 {
            let index = self.input.byte();
            let mut spec = Spec {
                counts: self.input.array(),
                symbols: [0; 256],
            };
            let count = spec.len();
            let len = 1 + spec.counts.len() + count;
            left = left.checked_sub(len).ok_or(Error::InvalidLength)?;
            spec.symbols
                .get_mut(..count)
                .ok_or(Error::InvalidTable)?
                .fill_with(|| self.input.byte());
            let class = match index >> 4 {
                0 => &mut self.tables.dc,
                1 => &mut self.tables.ac,
                _ => return Err(Error::InvalidTable),
            };
            *class
                .get_mut(usize::from(index & 15))
                .ok_or(Error::InvalidTable)? = Some(spec);
        }
        Ok(())
    }

    fn read_quant_tables(&mut self) -> Result<()> {
        let mut left = self.read_length()?;
        while left != 0 {
            let index = self.input.byte();
            let is_wide = index >> 4 != 0;
            let len = 1 + if is_wide { 2 * 64 } else { 64 };
            left = left.checked_sub(len).ok_or(Error::InvalidLength)?;
            let table = self
                .tables
                .quant
                .get_mut(usize::from(index & 15))
                .ok_or(Error::InvalidTable)?
                .insert(block::ZERO);
            for k in 0..64 {
                *table.at_mut(k) = if is_wide {
                    self.input.u16().cast_signed()
                } else {
                    self.input.byte().into()
                };
            }
        }
        Ok(())
    }

    fn read_metadata(&mut self, marker: u8) -> Result<()> {
        // A length below 2 skips nothing.
        let length = self.read_length().unwrap_or(0);
        // A truncated segment ends the file, so what it says does not matter.
        let Some(data) = self.input.take(length) else {
            return Ok(());
        };
        match marker {
            APP0 if data.len() >= 14 && data.starts_with(&JFIF) => self.has_jfif = true,
            APP14 if data.len() >= 12 && data.starts_with(&ADOBE) => {
                self.adobe_transform = data.get(11).copied();
            }
            _ => {}
        }
        Ok(())
    }

    /// By the segments read so far (`default_decompress_parms()`), unless `transform` says.
    /// Whether a JFIF marker came before the frame, and the transform of an Adobe marker.
    pub(crate) fn color_markers(&self) -> (bool, Option<u8>) {
        (self.has_jfif, self.adobe_transform)
    }

    pub(crate) fn color_space(&self, frame: &Frame, transform: ColorTransform) -> ColorSpace {
        match (frame.components(), transform) {
            ([_, _, _], ColorTransform::None) => return ColorSpace::Rgb,
            ([_, _, _], ColorTransform::YCbCr) => return ColorSpace::Ycc,
            ([_, _, _, _], ColorTransform::None) => return ColorSpace::Cmyk,
            ([_, _, _, _], ColorTransform::YCbCr) => return ColorSpace::Ycck,
            _ => {}
        }
        match (frame.components(), self.adobe_transform) {
            ([_, _, _], _) if self.has_jfif => ColorSpace::Ycc,
            ([_, _, _], Some(0)) => ColorSpace::Rgb,
            ([_, _, _], Some(_)) => ColorSpace::Ycc,
            ([_, _, _], None) if frame.process == Process::Lossless => ColorSpace::Rgb,
            ([r, g, b], None) if [r.id, g.id, b.id] == *b"RGB" => ColorSpace::Rgb,
            ([_, _, _], None) => ColorSpace::Ycc,
            ([_, _, _, _], None | Some(0)) => ColorSpace::Cmyk,
            ([_, _, _, _], Some(_)) => ColorSpace::Ycck,
            _ => ColorSpace::Gray,
        }
    }
}
