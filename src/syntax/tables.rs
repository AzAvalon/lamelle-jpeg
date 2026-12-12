//! The tables that DQT, DHT, DAC and DRI define.

use crate::coefficients::block::Block;
use crate::entropy::huffman::Spec;

/// How many DC tables, and how many AC tables, arithmetic coding has.
pub(crate) const ARITHMETIC_TABLES: usize = 16;

#[derive(Clone, Copy)]
pub(crate) struct Tables {
    pub(crate) quant: [Option<Block>; 4],
    pub(crate) dc: [Option<Spec>; 4],
    pub(crate) ac: [Option<Spec>; 4],
    /// For arithmetic coding: `U << 4 | L` of the DC tables, then `Kx` of the AC tables.
    pub(crate) conditioning: [u8; 2 * ARITHMETIC_TABLES],
    pub(crate) restart_interval: u16,
}

impl Tables {
    /// None defined: L = 0, U = 1 and Kx = 5 for arithmetic coding (ITU-T T.81, F.1.4.4).
    pub(crate) const EMPTY: Self = Self {
        quant: [None; 4],
        dc: [None; 4],
        ac: [None; 4],
        conditioning: {
            let mut conditioning = [5; 2 * ARITHMETIC_TABLES];
            let (dc, _) = conditioning.split_at_mut(ARITHMETIC_TABLES);
            let mut rest = dc;
            while let [first, others @ ..] = rest {
                *first = 0x10;
                rest = others;
            }
            conditioning
        },
        restart_interval: 0,
    };
}
