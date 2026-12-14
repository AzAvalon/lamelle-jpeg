//! A mode byte, 4 bytes for a crop, then any bytes as a JPEG stream
//! (`lamelle_jpeg::fuzzing::crop`).
#![no_main]

libfuzzer_sys::fuzz_target!(|data: &[u8]| {
    lamelle_jpeg::fuzzing::crop(data);
});
