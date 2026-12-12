//! Huffman tables: the DHT form, and lookup tables for decoding.

use crate::entropy::bit_reader::{BITS_IN_REFILL, Bits, Window};
use crate::slices::wrapped;
use crate::{Error, MAX_COMPONENTS, Result};
use core::hint::{cold_path, select_unpredictable};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Spec {
    /// How many codes there are of 1 to 16 bits.
    pub(crate) counts: [u8; 16],
    pub(crate) symbols: [u8; 256],
}

impl Spec {
    const fn new(counts: [u8; 16], used: &[u8]) -> Self {
        let mut symbols = [0; 256];
        symbols.split_at_mut(used.len()).0.copy_from_slice(used);
        Self { counts, symbols }
    }

    pub(crate) fn len(&self) -> usize {
        self.counts.iter().map(|&count| usize::from(count)).sum()
    }

    /// For each code length: the length, its first code and its symbols.
    fn groups(&self) -> impl Iterator<Item = (u32, u32, &[u8])> {
        let (mut code, mut rest) = (0, self.symbols.as_slice());
        (1..).zip(self.counts).map(move |(length, count)| {
            let (symbols, others) = rest.split_at_checked(count.into()).unwrap_or_default();
            let first = code;
            (code, rest) = ((code + u32::from(count)) << 1, others);
            (length, first, symbols)
        })
    }
}

/// For luma, then chroma (ITU-T T.81, K.3).
pub(crate) static STANDARD_DC: [Spec; 2] = [
    Spec::new(
        [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
        &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    ),
    Spec::new(
        [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
        &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    ),
];

#[rustfmt::skip]
pub(crate) static STANDARD_AC: [Spec; 2] = [
    Spec::new([0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d], &[
        0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
        0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08, 0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
        0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
        0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
        0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
        0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
        0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
        0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
        0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
        0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
        0xf9, 0xfa,
    ]),
    Spec::new([0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77], &[
        0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
        0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0,
        0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34, 0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
        0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
        0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
        0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
        0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
        0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
        0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
        0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
        0xf9, 0xfa,
    ]),
];

/// What the symbols of a table mean.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Alphabet {
    Dc,
    Lossless,
    Ac,
    AcFirst { shift: u8 },
    AcRefine,
}

/// The [`Code::run`] of ZRL, 16 zeros, except in [`Alphabet::AcRefine`]. Both are large enough to leave any block.
pub(crate) const RUN_OF_ZRL: usize = 64;
/// The [`Code::run`] of EOB and EOBn.
pub(crate) const RUN_OF_EOB: usize = 128;

/// For lossless category 16, which has no extra bits. [`extend`] gives 32768 or -32768, the same in 16 bits.
const MASK_OF_32768: u32 = 0x8000;

/// `EXTEND` (ITU-T T.81, F.2.2.1) of the bits under `mask`.
#[inline(always)]
pub(crate) fn extend(bits: u32, mask: u32) -> i32 {
    let (bits, mask) = ((bits & mask) as i32, mask as i32);
    bits - select_unpredictable(2 * bits > mask, 0, mask)
}

/// From the low byte up: [`Self::length`], [`Self::run`] and 16 bits of [`Self::mask`].
#[derive(Clone, Copy)]
pub(crate) struct Code(u32);

impl Code {
    const NONE: Self = Self(0);

    fn new(alphabet: Alphabet, symbol: u8, code_length: u32) -> Self {
        let (high, low) = (symbol >> 4, symbol & 15);
        let (run, extra) = match (alphabet, high, low) {
            (Alphabet::Lossless, 1, 0) => return Self(code_length | MASK_OF_32768 << 16),
            (Alphabet::Dc | Alphabet::Lossless, ..) => (0, low),
            (Alphabet::AcRefine, 15, 0) => (15, 0),
            (_, 15, 0) => (RUN_OF_ZRL, 0),
            (Alphabet::Ac, _, 0) => (RUN_OF_EOB, 0),
            (_, _, 0) => (RUN_OF_EOB, high),
            (Alphabet::AcRefine, ..) => (high.into(), 1),
            _ => (high.into(), low),
        };
        Self((code_length + u32::from(extra)) | (run as u32) << 8 | ((1 << extra) - 1) << 16)
    }

    /// What [`Codes::search`] gives where no code matches: 17 bits, which no code with no extra
    /// bits has.
    #[inline(always)]
    pub(crate) fn is_no_code(self) -> bool {
        self.length() == 17 && self.mask() == 0
    }

    /// Of the code and its extra bits: at most 32.
    #[inline(always)]
    pub(crate) fn length(self) -> u32 {
        self.0 & 0xFF
    }

    /// Takes the code and its extra bits.
    #[inline(always)]
    pub(crate) fn take(self, bits: &mut Bits) -> u32 {
        bits.take_low_byte(self.0)
    }

    /// How many zeros come before the coefficient.
    #[inline(always)]
    pub(crate) fn run(self) -> usize {
        (self.0 >> 8 & 0xFF) as usize
    }

    /// Covers the extra bits, or is [`MASK_OF_32768`].
    #[inline(always)]
    pub(crate) fn mask(self) -> u32 {
        self.0 >> 16
    }

    fn extra_length(self) -> u32 {
        self.mask().trailing_ones()
    }

    /// `bits` ends with the extra bits, like the result of [`Self::take`].
    #[inline(always)]
    pub(crate) fn value(self, bits: u32) -> i32 {
        extend(bits, self.mask())
    }

    /// How many more blocks an EOBn ends.
    #[inline(always)]
    pub(crate) fn eob_run(self, bits: u32) -> usize {
        (self.mask() + (bits & self.mask())) as usize
    }
}

/// In most tables, all codes of more than 8 bits start with four ones.
const FOUR_ONES: u16 = 0xF000;

/// [`Codes::for_each_prefix`] for the last `entries.len()` indices of `bits` bits.
#[inline(always)]
fn for_each_prefix<T>(
    codes: &[Code],
    bits: u32,
    entries: &mut [T],
    mut visit: impl FnMut(Code, &mut [T]),
) {
    let mut start = entries.len().wrapping_sub(1 << bits);
    for &code in codes.iter().take_while(|code| code.length() != 0) {
        let Some(after_code) = bits.checked_sub(code.length() - code.extra_length()) else {
            return;
        };
        let end = start.wrapping_add(1 << after_code);
        if let Some(prefixed) = entries.get_mut(start..end) {
            visit(code, prefixed);
        }
        start = end;
    }
}

/// All the codes of a table.
pub(crate) struct Codes {
    /// For each length: the first 16-bit prefix that needs a longer code.
    limits: [u16; 16],
    /// For each length: what to add to a code to get its index in `codes`.
    offsets: [u16; 16],
    codes: [Code; 256],
    /// Codes of up to 8 bits by the first byte, and of up to 12 bits by the byte after [`FOUR_ONES`].
    by_byte: [[Code; 256]; 2],
    /// Where no code matches, libjpeg takes 17 bits and goes on with symbol 0.
    no_code: Code,
}

impl Codes {
    pub(crate) const NONE: Self = Self {
        limits: [0; 16],
        offsets: [0; 16],
        codes: [Code::NONE; 256],
        by_byte: [[Code::NONE; 256]; 2],
        no_code: Code::NONE,
    };

    /// To be called on [`Self::NONE`].
    pub(crate) fn fill(&mut self, spec: &Spec, alphabet: Alphabet) -> Result<()> {
        let highest = match alphabet {
            Alphabet::Dc => 15,
            Alphabet::Lossless => 16,
            _ => u8::MAX,
        };
        let mut codes = self.codes.iter_mut();
        let bounds = self.limits.iter_mut().zip(&mut self.offsets);
        for ((length, first, symbols), (limit, offset)) in spec.groups().zip(bounds) {
            let end = first + symbols.len() as u32;
            if end >= 1 << length || symbols.iter().any(|&symbol| symbol > highest) {
                return Err(Error::InvalidTable);
            }
            *limit = (end << (16 - length)) as u16;
            *offset = ((256 - codes.len()) as u16).wrapping_sub(first as u16);
            for (&symbol, code) in symbols.iter().zip(&mut codes) {
                *code = Code::new(alphabet, symbol, length);
            }
        }
        for (bits, entries) in [8, 12].into_iter().zip(&mut self.by_byte) {
            for_each_prefix(&self.codes, bits, entries, |code, entries| {
                entries.fill(code)
            });
        }
        self.no_code = Code::new(alphabet, 0, 17);
        Ok(())
    }

    /// Calls `visit` with each code that fits in an index into `entries`, and the entries whose index starts with it.
    #[inline(always)]
    pub(crate) fn for_each_prefix<T>(&self, entries: &mut [T], visit: impl FnMut(Code, &mut [T])) {
        for_each_prefix(&self.codes, entries.len().ilog2(), entries, visit);
    }

    /// `bits` has at least 16 bits, the next at its top.
    #[inline(always)]
    pub(crate) fn search(&self, bits: u64) -> Code {
        let bits = (bits >> 48) as u16;
        let ([.., up_to_15, up_to_16], [.., offset_of_16]) = (self.limits, self.offsets);
        let [by_first, by_second] = &self.by_byte;
        let code = if bits < FOUR_ONES {
            cold_path();
            *wrapped(by_first, (bits >> 8).into())
        } else {
            let of_16 = *wrapped(&self.codes, bits.wrapping_add(offset_of_16).into());
            let shorter = *wrapped(by_second, (bits >> 4 & 0xFF).into());
            select_unpredictable(bits >= up_to_15, of_16, shorter)
        };
        if code.length() != 0 && bits < up_to_16 {
            code
        } else {
            self.search_limits(bits)
        }
    }

    /// For codes of more than 8 bits.
    #[cold]
    #[inline(never)]
    fn search_limits(&self, bits: u16) -> Code {
        let bounds = self.limits[8..].iter().zip(&self.offsets[8..]);
        for (length, (&limit, &offset)) in (9..).zip(bounds) {
            if bits < limit {
                let index = (bits >> (16 - length)).wrapping_add(offset);
                return *wrapped(&self.codes, index.into());
            }
        }
        self.no_code
    }
}

const QUICK_BITS: u32 = 10;
/// Except in DC and lossless tables.
pub(crate) const MAX_QUICK_LENGTH: u32 = 15;
/// After this many, enough bits are left to look up the next code.
pub(crate) const QUICK_CODES_IN_REFILL: u32 = (BITS_IN_REFILL - QUICK_BITS) / MAX_QUICK_LENGTH;
/// After a 16-bit code, a sign and this many bits, enough are left to look up the next code.
pub(crate) const MAX_BITS_AFTER_CODE: u32 = BITS_IN_REFILL - QUICK_BITS - 17;

pub(crate) struct DecodeTable {
    /// By the next [`QUICK_BITS`]. Long codes and those that need special care are [`Code::NONE`].
    quick: [Code; 1 << QUICK_BITS],
    codes: Codes,
}

impl DecodeTable {
    const NONE: Self = Self {
        quick: [Code::NONE; 1 << QUICK_BITS],
        codes: Codes::NONE,
    };

    fn fill(&mut self, spec: &Spec, alphabet: Alphabet) -> Result<()> {
        self.codes.fill(spec, alphabet)?;
        let (longest, shift) = match alphabet {
            Alphabet::Dc | Alphabet::Lossless => (32, 0),
            Alphabet::AcFirst { shift } => (MAX_QUICK_LENGTH, shift),
            _ => (MAX_QUICK_LENGTH, 0),
        };
        self.codes
            .for_each_prefix(&mut self.quick, |code, entries| {
                // A quick coefficient has to stay nonzero in 16 bits after the shift.
                if code.length() <= longest
                    && (code.run() == RUN_OF_EOB || code.mask() << shift <= 0xFFFF)
                {
                    entries.fill(code);
                }
            });
        Ok(())
    }

    /// `bits` has at least [`QUICK_BITS`], the next at its top. A length of 0 calls for [`Self::search`].
    #[inline(always)]
    pub(crate) fn quick(&self, bits: u64) -> Code {
        *wrapped(&self.quick, (bits >> (64 - QUICK_BITS)) as usize)
    }

    /// `bits` has at least 16.
    #[inline(always)]
    pub(crate) fn search(&self, bits: u64) -> Code {
        self.codes.search(bits)
    }

    /// Refills `bits`, and leaves the code in them.
    #[inline(always)]
    pub(crate) fn next_code(&self, bits: &mut Bits, window: &Window<'_, '_>) -> Code {
        let quick = self.quick(bits.peek());
        bits.refill(window);
        if quick.length() != 0 {
            quick
        } else {
            self.search(bits.peek())
        }
    }
}

/// The most tables kept from one scan, and one image, to the next: those of a progressive image
/// (a few DC tables, and an AC table for each scan where an encoder optimized them).
const KEPT: usize = 16;

/// The tables that scans name, built once and kept across scans and images by specification and
/// alphabet.
#[derive(Default)]
pub(crate) struct DecodeTables {
    tables: Vec<DecodeTable>,
    keys: Vec<(Spec, Alphabet)>,
    by_component: [usize; MAX_COMPONENTS],
    /// Whether the scan names a table.
    is_set: bool,
}

impl DecodeTables {
    /// Bytes of storage kept, by capacity.
    pub(crate) fn retained_bytes(&self) -> usize {
        (self.tables.capacity() * size_of::<DecodeTable>())
            .saturating_add(self.keys.capacity() * size_of::<(Spec, Alphabet)>())
    }

    /// Finds or builds the tables of a scan. `numbers` has the number of a table for each
    /// component of the scan.
    pub(crate) fn prepare(
        &mut self,
        numbers: impl Iterator<Item = u8>,
        specs: &[Option<Spec>; 4],
        alphabet: Alphabet,
    ) -> Result<()> {
        let mut keys = [None; MAX_COMPONENTS];
        for (number, key) in numbers.map(usize::from).zip(&mut keys) {
            let spec = specs.get(number).and_then(Option::as_ref);
            *key = Some((*spec.ok_or(Error::MissingTable)?, alphabet));
        }
        // Room for every table of the scan, so that none is dropped while it is being set up.
        let missing = keys
            .iter()
            .flatten()
            .filter(|key| !self.keys.contains(key))
            .count();
        if self.keys.len() + missing > KEPT {
            self.keys.clear();
        }
        self.is_set = false;
        let mut first = None;
        for (key, index) in keys.iter().zip(&mut self.by_component) {
            *index = match key {
                Some(key) => match self.keys.iter().position(|it| it == key) {
                    Some(index) => index,
                    None => {
                        // Drops a table whose building failed.
                        self.tables.truncate(self.keys.len());
                        self.keys.try_reserve(1)?;
                        self.tables.try_reserve(1)?;
                        self.tables
                            .push_mut(DecodeTable::NONE)
                            .fill(&key.0, key.1)?;
                        self.keys.push(*key);
                        self.keys.len() - 1
                    }
                },
                // Not in the scan: any table of it.
                None => first.unwrap_or_default(),
            };
            first.get_or_insert(*index);
        }
        self.is_set = keys.first().is_some_and(Option::is_some);
        Ok(())
    }

    /// That of the first component of the scan.
    pub(crate) fn first(&self) -> Result<&DecodeTable> {
        let index = self.by_component.first().filter(|_| self.is_set);
        index
            .and_then(|&index| self.tables.get(index))
            .ok_or(Error::Internal)
    }

    /// For [`Slot::pick`](crate::entropy::scan::Slot::pick).
    pub(crate) fn by_component(&self) -> Result<[&DecodeTable; MAX_COMPONENTS]> {
        let mut tables = [self.first()?; MAX_COMPONENTS];
        for (to, &index) in tables.iter_mut().zip(&self.by_component) {
            *to = self.tables.get(index).ok_or(Error::Internal)?;
        }
        Ok(tables)
    }
}
