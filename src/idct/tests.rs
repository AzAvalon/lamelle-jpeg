use super::weights::{BASIS_8, Basis};
use super::{islow, scaled};
use crate::coefficients::block::Block;

/// xorshift64*: reproducible blocks without a dependency.
pub(crate) struct Random(pub(crate) u64);

impl Random {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// A block with mostly small coefficients, some zero, a few as large as `limit`.
    pub(crate) fn block(&mut self, limit: i16) -> Block {
        let mut block = Block([0; 64]);
        for coef in &mut block.0 {
            let bits = self.next();
            *coef = match bits % 8 {
                0..=3 => 0,
                4..=6 => ((bits >> 8) % 64) as i16 - 32,
                _ => (((bits >> 8) % (2 * limit as u64 + 1)) as i32 - i32::from(limit)) as i16,
            };
        }
        block
    }
}

/// The butterfly and the multiplied-out weights give the same sums, so the same samples.
#[test]
fn islow_is_the_matrix_of_its_weights() {
    let mut random = Random(0x1234_5678);
    let quant = Block([1; 64]);
    let quant_large = Block(core::array::from_fn(|k| 1 + (k as i16 % 16)));
    for limit in [64, 1024, 2047, i16::MAX] {
        // Miri runs ~100x slower: fewer blocks
        for _ in 0..if cfg!(miri) { 4 } else { 20_000 } {
            let block = random.block(limit);
            for quant in [&quant, &quant_large] {
                let butterfly = islow::transform(&block, quant);
                let matrix: [[u8; 16]; 8] = scaled::transform::<8>(&BASIS_8, &block, quant);
                let matrix = matrix.map(|row| core::array::from_fn::<u8, 8, _>(|x| row[x]));
                assert_eq!(butterfly, matrix, "{:?}", block.0);
            }
        }
    }
}

/// A block with only a DC coefficient is flat at the rounded mean, at every size.
#[test]
fn a_dc_block_is_flat() {
    fn check<const N: usize>(basis: &Basis<N>) {
        let quant = Block([1; 64]);
        for dc in (-1100..1100).step_by(if cfg!(miri) { 151 } else { 1 }) {
            let mut block = Block([0; 64]);
            block.0[0] = dc;
            let expected = (((i32::from(dc) + 4) >> 3) + 128).clamp(0, 255) as u8;
            for row in scaled::transform(basis, &block, &quant) {
                assert!(row.iter().take(N).all(|&it| it == expected), "{dc}");
            }
        }
    }
    check(&super::weights::BASIS_2);
    check(&super::weights::BASIS_4);
    check(&super::weights::BASIS_5);
    check(&BASIS_8);
    check(&super::weights::BASIS_14);
}
