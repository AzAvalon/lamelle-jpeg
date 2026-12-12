//! A mode byte, then a JPEG stream: its headers alone (`lamelle_jpeg::fuzzing::header`).
#![no_main]

libfuzzer_sys::fuzz_target!(|data: &[u8]| {
    lamelle_jpeg::fuzzing::header(data);
});
