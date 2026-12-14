use core::fmt;
use std::collections::TryReserveError;

/// Why a file could not be decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The data does not start with an SOI marker.
    InvalidSignature,
    UnknownMarker,
    MarkerOutOfPlace,
    InvalidLength,
    InvalidFrame,
    InvalidScan,
    InvalidTable,
    MissingTable,
    InvalidRestartInterval,
    InvalidCoefficient,
    MissingScan,
    TooManyScans,
    /// A valid JPEG file, or a way to decode it, that this decoder does not read: arithmetic-coded
    /// lossless (SOF11); lossless YCbCr or YCCK into pixels; CMYK or YCCK into gray pixels, or
    /// of more than 8 bits; scaled decoding of more than 8 bits, or into planes; some sampling
    /// factors.
    Unsupported,
    InvalidSize,
    InvalidBufferSize,
    /// Memory was refused.
    OutOfMemory,
    /// The Huffman-coded scan data ends before the image does (strict decoding). Arithmetic-coded
    /// data may end early ([`crate::DecodeOptions::strict`]).
    TruncatedData,
    /// The scan data holds a code that its table lacks, or a wrong restart marker (strict
    /// decoding).
    CorruptData,
    /// The frame is larger than the caller said it may be ([`crate::DecodeOptions::with_max_frame`]).
    FrameTooLarge,
    /// Decoding would take more pixels or memory than [`crate::Limits`] allow.
    LimitExceeded,
    /// The image has more than 8 bits a sample and needs [`crate::Decoder::decode_into_u16`]
    /// ([`crate::Decoder::decode_into`] and [`crate::Decoder::decode_planes_into`] give this
    /// error for it).
    WrongSampleType,
    /// For what the types allow and the code rules out.
    Internal,
    /// The crop of [`crate::DecodeOptions::with_crop`] is empty (no width or no height), or not
    /// within the scaled image: both are this error.
    InvalidCrop,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidSignature => "not a JPEG file",
            Self::UnknownMarker => "unknown marker",
            Self::MarkerOutOfPlace => "marker out of place",
            Self::InvalidLength => "invalid segment length",
            Self::InvalidFrame => "invalid frame header",
            Self::InvalidScan => "invalid scan header",
            Self::InvalidTable => "invalid table",
            Self::MissingTable => "missing table",
            Self::InvalidRestartInterval => "invalid restart interval",
            Self::InvalidCoefficient => "coefficient out of range",
            Self::MissingScan => "component without a scan",
            Self::TooManyScans => "too many scans",
            Self::Unsupported => "unsupported kind of JPEG",
            Self::InvalidSize => "invalid image size",
            Self::InvalidBufferSize => "invalid buffer size",
            Self::OutOfMemory => "out of memory",
            Self::TruncatedData => "scan data ends early",
            Self::CorruptData => "corrupt scan data",
            Self::FrameTooLarge => "frame larger than expected",
            Self::LimitExceeded => "image over the decoding limits",
            Self::WrongSampleType => "image of another sample size",
            Self::Internal => "internal error",
            Self::InvalidCrop => "crop empty or outside the image",
        })
    }
}

impl core::error::Error for Error {}

impl From<TryReserveError> for Error {
    fn from(_: TryReserveError) -> Self {
        Self::OutOfMemory
    }
}

pub type Result<T, E = Error> = core::result::Result<T, E>;
