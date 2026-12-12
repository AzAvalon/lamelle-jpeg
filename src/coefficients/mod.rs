//! Blocks of coefficients: their layout, smoothing, and the scans that fill them (jdcoefct.c).

pub(crate) mod block;
mod scans;
pub(crate) mod smoothing;

pub(crate) use scans::{FrameDecoder, Scratch};
