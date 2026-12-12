//! A mode byte, a table-specification stream and an abbreviated stream
//! (`lamelle_jpeg::fuzzing::decode_with_tables`).
#![no_main]

libfuzzer_sys::fuzz_target!(|data: &[u8]| {
    lamelle_jpeg::fuzzing::decode_with_tables(data);
});
