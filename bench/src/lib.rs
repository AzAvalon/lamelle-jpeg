//! The decoders compared, and the tiles they decode: shared by the benchmark (`main.rs`) and the
//! parity tests (`tests/`).

pub mod corpus;
#[cfg(not(target_family = "wasm"))]
pub mod crop;
pub mod decoders;
#[cfg(not(target_family = "wasm"))]
pub mod reference;
#[cfg(not(target_family = "wasm"))]
pub mod wide;
