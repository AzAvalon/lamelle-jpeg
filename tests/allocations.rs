//! Once a decoder has decoded a tile, decoding another of the same layout allocates nothing.

mod common;

use common::{split_tables, synthetic_files};
use lamelle_jpeg::{DecodeOptions, Decoder, PixelFormat};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

struct Counting;

static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: forwards to the system allocator, and counts.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: the caller's contract, passed on.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the caller's contract, passed on.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

#[test]
fn a_second_tile_allocates_nothing() {
    for (name, data) in synthetic_files() {
        let (tables, image) = split_tables(&data);
        let mut decoder = Decoder::new();
        decoder.set_tables(&tables).unwrap();
        let (width, height) = decoder.read_header(&image).unwrap().scaled_size(8);
        let mut out = vec![0; width as usize * height as usize * 3];
        let options = DecodeOptions::new(PixelFormat::Rgb);
        decoder
            .decode_into(&image, &options, &mut out, width as usize * 3)
            .unwrap();
        let before = ALLOCATIONS.load(Ordering::Relaxed);
        decoder
            .decode_into(&image, &options, &mut out, width as usize * 3)
            .unwrap();
        assert_eq!(ALLOCATIONS.load(Ordering::Relaxed), before, "{name}");
    }
}
