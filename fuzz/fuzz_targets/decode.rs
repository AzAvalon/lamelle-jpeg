//! A mode byte, then any bytes as a JPEG stream (`lamelle_jpeg::fuzzing::decode`).
#![no_main]

libfuzzer_sys::fuzz_target!(|data: &[u8]| {
    lamelle_jpeg::fuzzing::decode(data);
});
