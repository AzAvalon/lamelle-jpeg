//! From the samples of each component to pixels (jdsample.c, jdcolor.c).

mod converter;
mod plane;
mod sample;

pub(crate) use converter::{CropPlan, Output, Target};
pub(crate) use plane::Plane;
pub(crate) use sample::Sample;
