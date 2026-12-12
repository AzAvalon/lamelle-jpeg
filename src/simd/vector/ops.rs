/// The operations of the kernels. `L` is the number of 128-bit parts of a vector; each part
/// holds one block row, or one group of 8 pixels, of its own. Lane numbers below are within a part.
pub(crate) trait Simd<const L: usize>: Copy {
    type V: Copy;

    /// Whether [`Self::shuffle8`] and [`Self::maddubs`] are instructions (AVX2), not their
    /// emulation (SSE2).
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    const BYTE_SHUFFLE: bool = false;

    fn zero(self) -> Self::V;
    fn splat_i16(self, value: i16) -> Self::V;
    fn splat_i32(self, value: i32) -> Self::V;
    /// The same four 32-bit lanes in each part.
    fn i32x4(self, lanes: [i32; 4]) -> Self::V;
    /// `first` in the even 16-bit lanes, `second` in the odd ones: the weights of [`Self::madd`].
    fn pair(self, first: i16, second: i16) -> Self::V {
        let low = i32::from(first.cast_unsigned());
        self.splat_i32(low | i32::from(second) << 16)
    }

    fn add16(self, a: Self::V, b: Self::V) -> Self::V;
    fn sub16(self, a: Self::V, b: Self::V) -> Self::V;
    /// The low 16 bits of each product.
    fn mul16(self, a: Self::V, b: Self::V) -> Self::V;
    fn add32(self, a: Self::V, b: Self::V) -> Self::V;
    fn sub32(self, a: Self::V, b: Self::V) -> Self::V;
    /// The low 32 bits of each product of the 32-bit lanes.
    fn mul32(self, a: Self::V, b: Self::V) -> Self::V;
    /// Shift left of the 32-bit lanes.
    fn shl32<const N: i32>(self, a: Self::V) -> Self::V;
    fn or(self, a: Self::V, b: Self::V) -> Self::V;
    fn max16(self, a: Self::V, b: Self::V) -> Self::V;
    fn min16(self, a: Self::V, b: Self::V) -> Self::V;
    /// The exact products of the 16-bit lanes in 32 bits: those of lanes 0 to 3, then of lanes
    /// 4 to 7. The third vector is zero if every product fits in 16 bits (signed), not zero if
    /// one does not.
    fn mul_wide16(self, a: Self::V, b: Self::V) -> [Self::V; 3];
    /// Whether a bit of `v` is set.
    fn any(self, v: Self::V) -> bool;
    /// Logical shift right of the 16-bit lanes.
    fn shru16<const N: i32>(self, a: Self::V) -> Self::V;
    /// 8 16-bit lanes from each of `rows`, one per part.
    fn load_u16(self, rows: [&[u16; 8]; L]) -> Self::V;
    /// The 8 16-bit lanes of each part.
    fn store16(self, v: Self::V, out: [&mut [u16; 8]; L]);
    /// The bytes of each part of `v` picked by `table` (`pshufb`); an index with its top bit set
    /// gives 0. The default goes through memory (SSE2 has no byte shuffle).
    #[cfg_attr(
        any(
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        ),
        expect(
            dead_code,
            reason = "for the generic fused kernel, which arm64 does not use and WebAssembly \
                      runs on column sums"
        )
    )]
    fn shuffle8(self, v: Self::V, table: [u8; 16]) -> Self::V {
        let mut bytes = [[0u8; 16]; L];
        self.store8(v, bytes.each_mut());
        for part in &mut bytes {
            let from = *part;
            for (to, &index) in part.iter_mut().zip(&table) {
                *to = if index & 0x80 == 0 {
                    from.get(usize::from(index & 15)).copied().unwrap_or(0)
                } else {
                    0
                };
            }
        }
        self.load8(bytes.each_ref())
    }
    /// 16-bit lane `i`: `a[2i] * b[2i] + a[2i + 1] * b[2i + 1]`, `a` unsigned bytes, `b` signed
    /// (`pmaddubsw`); the callers' sums never saturate.
    #[cfg_attr(
        any(
            target_arch = "aarch64",
            all(target_arch = "wasm32", target_feature = "simd128")
        ),
        expect(
            dead_code,
            reason = "for the generic fused kernel, which arm64 does not use and WebAssembly \
                      runs on column sums"
        )
    )]
    fn maddubs(self, a: Self::V, b: Self::V) -> Self::V {
        let zero = self.zero();
        let (a_low, a_high) = (self.zip_low8(a, zero), self.zip_high8(a, zero));
        // signed bytes to 16 bits: the byte in the high half, shifted down
        let (b_low, b_high) = (
            self.shr16::<8>(self.zip_low8(zero, b)),
            self.shr16::<8>(self.zip_high8(zero, b)),
        );
        let one = self.splat_i16(1);
        let low = self.madd(self.mul16(a_low, b_low), one);
        let high = self.madd(self.mul16(a_high, b_high), one);
        self.pack32(low, high)
    }
    /// `(a * b + (1 << 14)) >> 15` of the 16-bit lanes (`pmulhrsw`), saturated. The callers never
    /// pass -32768 in both (the WebAssembly relaxed-simd form relies on it).
    #[cfg_attr(
        target_arch = "aarch64",
        expect(
            dead_code,
            reason = "for the generic colour kernels, which arm64 does not use"
        )
    )]
    fn mulhrs16(self, a: Self::V, b: Self::V) -> Self::V {
        let round = self.splat_i32(1 << 14);
        let zero = self.zero();
        let low = self.madd(self.zip_low16(a, zero), self.zip_low16(b, zero));
        let high = self.madd(self.zip_high16(a, zero), self.zip_high16(b, zero));
        let low = self.shr32::<15>(self.add32(low, round));
        let high = self.shr32::<15>(self.add32(high, round));
        self.pack32(low, high)
    }
    /// 32-bit lane `i`: `a[2i] * b[2i] + a[2i + 1] * b[2i + 1]` of the 16-bit lanes, wrapping.
    fn madd(self, a: Self::V, b: Self::V) -> Self::V;
    /// Arithmetic shift right of the 16-bit lanes.
    fn shr16<const N: i32>(self, a: Self::V) -> Self::V;
    /// Arithmetic shift right of the 32-bit lanes.
    fn shr32<const N: i32>(self, a: Self::V) -> Self::V;
    /// The 32-bit lanes of `a`, then those of `b`, saturated to 16 bits.
    fn pack32(self, a: Self::V, b: Self::V) -> Self::V;
    /// The 16-bit lanes of `a`, then those of `b`, saturated to unsigned 8 bits.
    fn pack16(self, a: Self::V, b: Self::V) -> Self::V;
    /// Interleaves the low halves of `a` and `b`, by lanes of 8, 16, 32 or 64 bits.
    fn zip_low8(self, a: Self::V, b: Self::V) -> Self::V;
    fn zip_high8(self, a: Self::V, b: Self::V) -> Self::V;
    fn zip_low16(self, a: Self::V, b: Self::V) -> Self::V;
    fn zip_high16(self, a: Self::V, b: Self::V) -> Self::V;
    fn zip_low32(self, a: Self::V, b: Self::V) -> Self::V;
    fn zip_high32(self, a: Self::V, b: Self::V) -> Self::V;
    /// The 16-bit lanes `N..N + 8` of `low` then `high` (`N` 1 or 2), per part.
    #[cfg(target_arch = "wasm32")]
    fn lanes16_from<const N: usize>(self, low: Self::V, high: Self::V) -> Self::V;
    fn zip_low64(self, a: Self::V, b: Self::V) -> Self::V;
    fn zip_high64(self, a: Self::V, b: Self::V) -> Self::V;

    /// 8 16-bit lanes from each of `rows`, one per part.
    fn load16(self, rows: [&[i16; 8]; L]) -> Self::V;
    /// 16 bytes from each of `rows`.
    fn load8(self, rows: [&[u8; 16]; L]) -> Self::V;
    /// The low 8 bytes of each part.
    fn store_low8(self, v: Self::V, out: [&mut [u8; 8]; L]);
    fn store8(self, v: Self::V, out: [&mut [u8; 16]; L]);
    /// 16 bytes at `AT` (0 or 16) of each 32.
    fn store16_in32<const AT: usize>(self, v: Self::V, out: [&mut [u8; 32]; L]);
    /// 8 pixels per part, from the 8 low bytes of `r`, `g` and `b`, to `out` at `at[part]`:
    /// exactly 24 (RGB) or 32 (RGBA, alpha 255) bytes each. False, and nothing written, if one
    /// does not fit.
    fn store_pixels_into<const BYTES: usize>(
        self,
        r: Self::V,
        g: Self::V,
        b: Self::V,
        out: &mut [u8],
        at: [usize; L],
    ) -> bool {
        if at.iter().any(|&start| {
            start
                .checked_add(8 * BYTES)
                .is_none_or(|end| end > out.len())
        }) {
            return false;
        }
        let mut pixels = [[0; 32]; L];
        if BYTES == 3 {
            self.store_rgb(r, g, b, pixels.each_mut());
        } else {
            self.store_rgba(r, g, b, pixels.each_mut());
        }
        for (&start, pixels) in at.iter().zip(&pixels) {
            let (Some(to), Some(from)) = (
                out.get_mut(start..start + 8 * BYTES),
                pixels.get(..8 * BYTES),
            ) else {
                return false;
            };
            to.copy_from_slice(from);
        }
        true
    }
    /// 8 pixels per part, from the 8 low bytes of each of `r`, `g` and `b`: 24 bytes. Bytes 24
    /// to 31 may be overwritten.
    fn store_rgb(self, r: Self::V, g: Self::V, b: Self::V, out: [&mut [u8; 32]; L]) {
        let mut rgba = [[0; 32]; L];
        self.store_rgba(r, g, b, rgba.each_mut());
        for (out, rgba) in out.into_iter().zip(&rgba) {
            let (pixels, _) = rgba.as_chunks::<4>();
            let (to, _) = out.as_chunks_mut::<3>();
            for (to, &[r, g, b, _]) in to.iter_mut().zip(pixels) {
                *to = [r, g, b];
            }
        }
    }
    /// The same with alpha 255: 32 bytes per part.
    fn store_rgba(self, r: Self::V, g: Self::V, b: Self::V, out: [&mut [u8; 32]; L]) {
        let opaque = self.splat_i16(-1);
        let red_green = self.zip_low8(r, g);
        let blue_alpha = self.zip_low8(b, opaque);
        let low = self.zip_low16(red_green, blue_alpha);
        let high = self.zip_high16(red_green, blue_alpha);
        let mut out = out;
        self.store16_in32::<0>(low, out.each_mut().map(|it| &mut **it));
        self.store16_in32::<16>(high, out);
    }
}
