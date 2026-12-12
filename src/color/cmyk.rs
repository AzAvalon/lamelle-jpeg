/// `color * black / 255`, rounded. Adobe's CMYK is inverted, so this gives R, G or B, as in Skia
/// and pdf.js.
#[inline(always)]
pub(crate) fn mul_div_255(color: u8, black: u8) -> u8 {
    let product = u16::from(color) * u16::from(black) + 128;
    ((product + (product >> 8)) >> 8) as u8
}
