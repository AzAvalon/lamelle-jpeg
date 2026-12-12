//! The inverse DCT: from dequantized coefficients to samples (jidctint.c, jidctred.c).

mod islow;
mod islow12;
mod lanes;
mod scaled;
mod transform;
mod weights;

pub(crate) use islow12::inverse_transform_12;
#[cfg(feature = "simd")]
pub(crate) use islow12::{flat_sample as flat_sample_12, transform as transform_12};
pub(crate) use transform::inverse_transform;
#[cfg(all(test, feature = "simd"))]
pub(crate) use transform::inverse_transform_scalar;

#[cfg(test)]
pub(crate) mod tests;
