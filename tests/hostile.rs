//! Images made to cost memory give a clean error: nothing is allocated for what a header declares
//! before the decode is admitted (the limits, the mode, the caller's buffer, the length of the scan
//! data), and memory that the allocator refuses is an error. An 8-bit image decoded into `u16`
//! samples is refused as `decode_into` refuses it, before the 8-bit buffer it is widened from.

mod common;

use common::{patch_frame_size, restart_segments, synthetic_dir};
use lamelle_jpeg::{DecodeOptions, Decoder, Error, Limits, PixelFormat};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    /// The largest allocation of this thread since the last [`largest_allocation`].
    static LARGEST: Cell<usize> = const { Cell::new(0) };
    /// Allocations of this thread of this many bytes or more are refused ([`refusing_from`]).
    static REFUSED_FROM: Cell<usize> = const { Cell::new(usize::MAX) };
}

struct Counting;

impl Counting {
    /// Whether to refuse `layout`; if not, notes its size.
    fn refuses(layout: Layout) -> bool {
        let refused = REFUSED_FROM.try_with(|it| layout.size() >= it.get());
        if refused.unwrap_or(false) {
            return true;
        }
        let _ = LARGEST.try_with(|it| it.set(it.get().max(layout.size())));
        false
    }
}

// SAFETY: allocations are left to `System`, or refused with a null pointer, which `GlobalAlloc`
// allows.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if Self::refuses(layout) {
            return core::ptr::null_mut();
        }
        // SAFETY: the caller's promises are passed on.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if Self::refuses(layout) {
            return core::ptr::null_mut();
        }
        // SAFETY: as above.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: as above.
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// The largest allocation of `run` on this thread.
fn largest_allocation<T>(run: impl FnOnce() -> T) -> (usize, T) {
    LARGEST.set(0);
    let result = run();
    (LARGEST.get(), result)
}

/// `run`, every allocation of `bytes` or more refused on this thread.
fn refusing_from<T>(bytes: usize, run: impl FnOnce() -> T) -> T {
    REFUSED_FROM.set(bytes);
    let result = run();
    REFUSED_FROM.set(usize::MAX);
    result
}

/// A progressive 4:2:0 file whose header declares `side` by `side` pixels, its first scan cut
/// after 100 bytes of data.
fn large_frame(side: u16) -> Vec<u8> {
    let mut data = std::fs::read(synthetic_dir().join("odd-420-progressive.jpg")).unwrap();
    patch_frame_size(&mut data, side, side);
    let start = restart_segments(&data).0.len();
    [&data[..start + 100], &[0xFF, 0xD9]].concat()
}

/// Each refusal comes before anything is allocated for the frame, into 8-bit samples as into
/// `u16`: there, the 8-bit buffer to widen (16 MiB here) is not allocated either.
#[test]
fn a_refused_frame_allocates_nothing_large() {
    let data = large_frame(4096);
    let options = DecodeOptions::new(PixelFormat::Gray);
    let small = Limits::default().with_max_memory(16 << 20);
    let few = Limits::default().with_max_pixels(2048 * 2048);
    let mut narrow = vec![0u8; 4096 * 4096];
    let mut wide = vec![0u16; 4096 * 4096];
    let mut decoder = Decoder::new();
    for (options, refusal) in [
        (options, Error::TruncatedData),
        (
            options.with_strict(false).with_limits(small),
            Error::LimitExceeded,
        ),
        (options.with_limits(few), Error::LimitExceeded),
        (options.with_max_frame(512, 512), Error::FrameTooLarge),
    ] {
        let (largest, result) =
            largest_allocation(|| decoder.decode_into(&data, &options, &mut narrow, 4096));
        assert_eq!(result, Err(refusal));
        assert!(
            largest < 1 << 20,
            "decode_into, {refusal:?}: {largest} bytes"
        );
        let (largest, result) =
            largest_allocation(|| decoder.decode_into_u16(&data, &options, &mut wide, 4096));
        assert_eq!(result, Err(refusal));
        assert!(
            largest < 1 << 20,
            "decode_into_u16, {refusal:?}: {largest} bytes"
        );
    }
}

/// A frame over `max_frame` or the limit of pixels is refused for that, whatever the buffer: an
/// 8-bit frame into `u16` samples as into bytes.
#[test]
fn a_frame_over_the_limits_is_refused_before_the_buffer_is_checked() {
    let data = large_frame(4096);
    let options = DecodeOptions::new(PixelFormat::Rgb);
    let few = Limits::default().with_max_pixels(1 << 20);
    let mut decoder = Decoder::new();
    for (options, refusal) in [
        (options.with_max_frame(512, 512), Error::FrameTooLarge),
        (options.with_limits(few), Error::LimitExceeded),
        (options, Error::InvalidBufferSize),
    ] {
        assert_eq!(
            decoder.decode_into(&data, &options, &mut [], 0),
            Err(refusal)
        );
        assert_eq!(
            decoder.decode_into_u16(&data, &options, &mut [], 0),
            Err(refusal)
        );
    }
}

/// Memory that the allocator refuses is an error, not an abort: the 8-bit buffer of an image
/// decoded into `u16` samples (12 MiB here), the coefficients of a progressive frame. A decode
/// that fails keeps nothing, and the decoder decodes on.
#[test]
fn refused_memory_is_an_error() {
    let data = large_frame(2048);
    let options = DecodeOptions::new(PixelFormat::Rgb).with_strict(false);
    let stride = 3 * 2048;
    let mut narrow = vec![0u8; stride * 2048];
    let mut wide = vec![0u16; stride * 2048];
    let mut decoder = Decoder::new();
    let result = refusing_from(4 << 20, || {
        decoder.decode_into_u16(&data, &options, &mut wide, stride)
    });
    assert_eq!(result, Err(Error::OutOfMemory));
    assert_eq!(decoder.retained_bytes(), 0);
    let result = refusing_from(4 << 20, || {
        decoder.decode_into(&data, &options, &mut narrow, stride)
    });
    assert_eq!(result, Err(Error::OutOfMemory));
    assert_eq!(decoder.retained_bytes(), 0);
    let data = std::fs::read(synthetic_dir().join("pattern-420.jpg")).unwrap();
    let stride = 3 * 256;
    let options = DecodeOptions::new(PixelFormat::Rgb);
    let (mut narrow, mut wide) = (vec![0u8; stride * 192], vec![0u16; stride * 192]);
    let a = decoder.decode_into(&data, &options, &mut narrow, stride);
    let b = decoder.decode_into_u16(&data, &options, &mut wide, stride);
    assert!(a.is_ok() && a == b);
    assert!(narrow.iter().zip(&wide).all(|(&n, &w)| u16::from(n) == w));
}
