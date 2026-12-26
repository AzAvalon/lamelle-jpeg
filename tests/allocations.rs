//! Once a decoder has decoded a tile, decoding another of the same layout allocates nothing.

mod common;

use common::{split_tables, synthetic_files};
use lamelle_jpeg::{DecodeOptions, Decoder, PixelFormat};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    /// Of this thread only: the test harness allocates on its own at any time.
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

struct Counting;

// SAFETY: forwards to the system allocator, and counts.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|it| it.set(it.get() + 1));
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
        let before = ALLOCATIONS.get();
        decoder
            .decode_into(&image, &options, &mut out, width as usize * 3)
            .unwrap();
        assert_eq!(ALLOCATIONS.get(), before, "{name}");
    }
}
