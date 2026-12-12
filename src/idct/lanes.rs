//! Eight 32-bit lanes with wrapping arithmetic: the compiler turns each operation into one vector
//! instruction. Wrapping, as the vector code of libjpeg-turbo does, so that no input can panic.

pub(super) type Lanes = [i32; 8];

#[inline(always)]
pub(super) fn add(mut a: Lanes, b: Lanes) -> Lanes {
    a.iter_mut()
        .zip(b)
        .for_each(|(a, b)| *a = a.wrapping_add(b));
    a
}

#[inline(always)]
pub(super) fn sub(mut a: Lanes, b: Lanes) -> Lanes {
    a.iter_mut()
        .zip(b)
        .for_each(|(a, b)| *a = a.wrapping_sub(b));
    a
}

#[inline(always)]
pub(super) fn mul(a: Lanes, factor: i32) -> Lanes {
    a.map(|x| x.wrapping_mul(factor))
}

#[inline(always)]
pub(super) fn shl(a: Lanes, shift: u32) -> Lanes {
    a.map(|x| x.wrapping_shl(shift))
}
