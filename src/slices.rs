//! Bounds-checked indexing the compiler can prove, and allocations that report failure.

use crate::Result;

/// `table[index % N]`, which the compiler knows to be in bounds.
#[inline(always)]
#[expect(clippy::indexing_slicing, reason = "the index is less than N")]
pub(crate) fn wrapped<T, const N: usize>(table: &[T; N], index: usize) -> &T {
    const { assert!(N.is_power_of_two()) };
    &table[index % N]
}

#[inline(always)]
#[expect(clippy::indexing_slicing, reason = "the index is less than N")]
pub(crate) fn wrapped_mut<T, const N: usize>(table: &mut [T; N], index: usize) -> &mut T {
    const { assert!(N.is_power_of_two()) };
    &mut table[index % N]
}

/// Grows `vec` to `len`. Inlined, so that filling with zeros becomes a `memset`.
#[inline(always)]
pub(crate) fn fill_up<T: Copy>(vec: &mut Vec<T>, len: usize, value: T) -> Result<()> {
    vec.try_reserve_exact(len.saturating_sub(vec.len()))?;
    vec.resize(len, value);
    Ok(())
}

/// Splits `0..len` into runs of at most `size`. Yields where each starts, and its length.
pub(crate) fn batches(len: usize, size: usize) -> impl Iterator<Item = [usize; 2]> {
    let starts = (0..len).step_by(size);
    starts.map(move |start| [start, size.min(len - start)])
}
