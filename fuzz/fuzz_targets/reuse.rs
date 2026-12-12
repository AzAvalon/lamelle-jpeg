//! A mode byte, a cap byte, a length, an image A and an image B (`lamelle_jpeg::fuzzing::reuse`):
//! a decoder that decoded A (truncated, corrupt, hostile), or was shrunk after it, gives for B
//! what a new decoder gives, and keeps no more than its cap.
#![no_main]

libfuzzer_sys::fuzz_target!(|data: &[u8]| {
    lamelle_jpeg::fuzzing::reuse(data);
});
