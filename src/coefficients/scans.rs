//! Runs the scans of a file, and takes their blocks to the output (jdcoefct.c).

use crate::coefficients::block::{self, Block, Zigzag};
use crate::coefficients::smoothing::{self, Accuracy, Progress};
use crate::entropy::arithmetic::Arithmetic;
use crate::entropy::bit_reader::Window;
use crate::entropy::huffman::DecodeTables;
use crate::entropy::lossless;
use crate::entropy::progressive::{self, Progressive};
use crate::entropy::scan::{EntropyDecoder, Layout, Region, Regions, Restarts};
use crate::entropy::sequential::{BATCH_ROOM, Sequential, StepTables};
use crate::output::{Output, Plane, Sample};
use crate::slices::{batches, fill_up, wrapped, wrapped_mut};
use crate::syntax::frame::{Frame, Grid, Process};
use crate::syntax::scan_header::Scan;
use crate::syntax::segments::Segments;
use crate::syntax::tables::Tables;
use crate::{Error, MAX_COMPONENTS, Result};

/// The most blocks that are decoded before they are transformed. They fit in the L1 cache.
const BATCH_LEN: usize = 96;
const _: () = assert!(BATCH_LEN < BATCH_ROOM);

/// Buffers kept from one image to the next, so that decoding a tile allocates nothing once
/// the first tile of its size has been decoded.
#[derive(Default)]
pub(crate) struct Scratch {
    pub(crate) planes: Vec<Plane<u8>>,
    /// The same for 16-bit samples.
    pub(crate) wide_planes: Vec<Plane<u16>>,
    /// The batch that sequential scans decode into: zero, except while a scan runs.
    batch: Vec<Block>,
    /// Whether `batch` may hold coefficients of a scan that stopped on an error.
    batch_is_dirty: bool,
    /// All blocks of a multi-scan image, and their nonzero masks.
    blocks: Vec<Block>,
    nonzero: Vec<u64>,
    step_tables: StepTables,
    /// Those of progressive and lossless scans.
    decode_tables: DecodeTables,
    /// The rows of differences and samples of lossless scans.
    lossless_rows: Vec<u16>,
}

impl Scratch {
    /// Bytes of storage kept, by capacity.
    pub(crate) fn retained_bytes(&self) -> usize {
        fn plane_bytes<S>(planes: &[Plane<S>]) -> usize {
            planes.iter().fold(
                planes.len().saturating_mul(size_of::<Plane<S>>()),
                |sum, plane| sum.saturating_add(plane.retained_bytes()),
            )
        }
        plane_bytes(&self.planes)
            .saturating_add(plane_bytes(&self.wide_planes))
            .saturating_add(self.batch.capacity().saturating_mul(size_of::<Block>()))
            .saturating_add(self.blocks.capacity().saturating_mul(size_of::<Block>()))
            .saturating_add(self.nonzero.capacity().saturating_mul(size_of::<u64>()))
            .saturating_add(
                self.lossless_rows
                    .capacity()
                    .saturating_mul(size_of::<u16>()),
            )
            .saturating_add(self.step_tables.retained_bytes())
            .saturating_add(self.decode_tables.retained_bytes())
    }

    /// Frees all the storage kept.
    pub(crate) fn release(&mut self) {
        *self = Self::default();
    }
}

/// Decodes the scans of one image into an [`Output`].
pub(crate) struct FrameDecoder<'a> {
    pub(crate) segments: Segments<'a>,
    pub(crate) frame: Frame,
    pub(crate) first_scan: Scan,
    /// Corrupt or truncated scan data is an error.
    pub(crate) strict: bool,
}

/// The position of a block in the image.
#[derive(Clone, Copy)]
struct Place {
    component: usize,
    x: usize,
    y: usize,
}

struct Coefficients {
    regions: Regions,
    /// These two are empty until a scan reaches its data.
    blocks: Vec<Block>,
    nonzero: Vec<u64>,
}

impl Coefficients {
    fn index(&self, Place { component, x, y }: Place) -> usize {
        let Region { start, stride } = self.regions.of(component);
        start + y * stride + x
    }

    fn blocks_from(&self, place: Place) -> &[Block] {
        self.blocks.get(self.index(place)..).unwrap_or_default()
    }

    fn blocks_from_mut(&mut self, place: Place) -> &mut [Block] {
        let index = self.index(place);
        self.blocks.get_mut(index..).unwrap_or_default()
    }

    /// Smooths the blocks on the way if there is an `accuracy` to go by.
    #[inline(never)] // So that `smoothed` is not on the stack while the scans are decoded.
    fn transform<S: Sample>(
        &self,
        frame: &Frame,
        quant: &QuantTables,
        accuracy: Option<&[Accuracy; MAX_COMPONENTS]>,
        last_strip_with_data: usize,
        output: &mut Output<'_, S>,
    ) -> Result<()> {
        let strips = frame.size_in_mcus().high;
        let mut smoothed = [block::ZERO; smoothing::BATCH_LEN];
        for strip in 0..strips {
            let components = frame.components().iter().zip(&mut output.planes);
            for (index, (component, plane)) in components.enumerate() {
                if plane.is_unused() {
                    continue;
                }
                let Grid { wide, high } = frame.size_in_blocks(*component);
                let quant = wrapped(&quant.tables, index);
                let row = |y| {
                    let row = self.blocks_from(Place {
                        component: index,
                        x: 0,
                        y,
                    });
                    row.get(..wide).unwrap_or_default()
                };
                let top = strip * component.v;
                let rows = component.v.min(high - top);
                for y in top..top + rows {
                    let Some(accuracy) = accuracy else {
                        plane.put(row(y), quant, 0, y)?;
                        continue;
                    };
                    // Like libjpeg, this takes all strips to have as many rows of blocks as this one.
                    let nth = strip * rows + y - top;
                    let (above, below) = (nth.min(2), (strips * rows - 1 - nth).min(2));
                    let around = [y - above, y - above.min(1), y, y + below.min(1), y + below];
                    let (around, is_late) = (around.map(row), strip > last_strip_with_data);
                    let accuracy = wrapped(accuracy, index);
                    for x in (0..wide).step_by(smoothed.len()) {
                        let out = accuracy.smooth(is_late, quant, &around, x, &mut smoothed);
                        plane.put(out, quant, x, y)?;
                    }
                }
            }
            output.finish_strip()?;
        }
        Ok(())
    }
}

/// Where the blocks of a sequential scan go.
enum Target<'a, 'o, S> {
    Output(&'a mut Output<'o, S>, &'a QuantTables),
    Coefficients(&'a mut Coefficients),
}

impl<S: Sample> Target<'_, '_, S> {
    fn put(&mut self, blocks: &[Block], place: Place) -> Result<()> {
        match self {
            Self::Output(output, quant) => {
                let Place { component, x, y } = place;
                let plane = output.planes.get_mut(component).ok_or(Error::Internal)?;
                plane.put(blocks, wrapped(&quant.tables, component), x, y)?;
            }
            // A repeated scan of a component only overwrites the coefficients that it codes.
            Self::Coefficients(all) => {
                for (old, new) in all.blocks_from_mut(place).iter_mut().zip(blocks) {
                    for (old, &new) in old.0.iter_mut().zip(&new.0) {
                        *old = if new != 0 { new } else { *old };
                    }
                    *old.dc_mut() = new.dc();
                }
            }
        }
        Ok(())
    }
}

/// A component keeps the table that is defined when its first scan starts.
struct QuantTables {
    tables: [Block; MAX_COMPONENTS],
    is_set: [bool; MAX_COMPONENTS],
}

impl QuantTables {
    const NONE: Self = Self {
        tables: [block::ZERO; MAX_COMPONENTS],
        is_set: [false; MAX_COMPONENTS],
    };

    fn latch(&mut self, frame: &Frame, scan: &Scan, tables: &Tables) -> Result<()> {
        for index in scan.components().iter().map(|it| usize::from(it.index)) {
            if !core::mem::replace(wrapped_mut(&mut self.is_set, index), true) {
                let component = frame.components().get(index).ok_or(Error::Internal)?;
                let table = tables.quant.get(usize::from(component.quant_table));
                *wrapped_mut(&mut self.tables, index) =
                    table.copied().flatten().ok_or(Error::MissingTable)?;
            }
        }
        Ok(())
    }
}

impl FrameDecoder<'_> {
    /// Decodes into `output`. The caller has checked that the frame is supported.
    pub(crate) fn decode<S: Sample>(
        mut self,
        output: &mut Output<'_, S>,
        scratch: &mut Scratch,
    ) -> Result<()> {
        let is_lossless = self.frame.process == Process::Lossless;
        let is_only_scan = self.frame.process != Process::Progressive
            && self.first_scan.components().len() == self.frame.components().len();
        match (is_lossless, is_only_scan) {
            (true, _) => self.decode_lossless(output, is_only_scan, scratch)?,
            (false, true) => self.decode_only_scan(output, scratch)?,
            (false, false) => self.decode_scans(output, scratch)?,
        }
        if is_only_scan && self.segments.next_scan(&self.frame)?.is_some() {
            return Err(Error::MarkerOutOfPlace);
        }
        if !output.is_complete() {
            return Err(Error::Internal);
        }
        Ok(())
    }

    // This and the next two are not inlined, so that only one at a time has its buffers on the stack.
    #[inline(never)]
    fn decode_lossless<S: Sample>(
        &mut self,
        output: &mut Output<'_, S>,
        is_only_scan: bool,
        scratch: &mut Scratch,
    ) -> Result<()> {
        let mut missing = (1 << self.frame.components().len()) - 1;
        let mut scan = self.first_scan;
        loop {
            let layout = Layout::new(&self.frame, &scan)?;
            let (segments, precision) = (&mut self.segments, self.frame.precision);
            let strict = self.strict;
            lossless::decode_scan(
                segments,
                precision,
                &scan,
                &layout,
                output,
                is_only_scan,
                strict,
                (&mut scratch.decode_tables, &mut scratch.lossless_rows),
            )?;
            if is_only_scan {
                return Ok(());
            }
            for component in scan.components() {
                missing &= !(1 << component.index);
            }
            match self.segments.next_scan(&self.frame)? {
                Some(next) => scan = next,
                None if missing != 0 => return Err(Error::MissingScan),
                None => return output.convert_strips(self.frame.size_in_mcus().high),
            }
        }
    }

    #[inline(never)]
    fn decode_sequential<S: Sample>(
        &mut self,
        scan: &Scan,
        mut target: Target<'_, '_, S>,
        batch_room: &mut Vec<Block>,
        step_tables: &mut StepTables,
    ) -> Result<()> {
        let layout = Layout::new(&self.frame, scan)?;
        let batch = (BATCH_LEN / layout.blocks_in_mcu).min(layout.mcus.wide);
        let parts = layout.parts().iter();
        let regions = Regions::new(parts.map(|it| [it.index, batch * it.h, it.v]));
        fill_up(batch_room, BATCH_ROOM, block::ZERO)?;
        let blocks = batch_room;
        let slots = layout.slots(&regions);

        let Segments { input, tables, .. } = &mut self.segments;
        let mut restarts = Restarts::new(tables.restart_interval.into());
        let has_restarts = tables.restart_interval != 0;
        let step_tables = if self.frame.is_arithmetic {
            None
        } else {
            step_tables.prepare(tables, scan, input.len_left())?;
            Some(&*step_tables)
        };
        let window = &mut Window::new(input);
        let (mut huffman, mut arithmetic);
        let decoder: &mut dyn EntropyDecoder = if let Some(tables) = step_tables {
            let tables = tables.by_component()?;
            huffman = Sequential::new(window, tables, slots.as_slice(), regions.len, has_restarts);
            &mut huffman
        } else {
            arithmetic = Arithmetic::new(window, tables, scan, &mut []);
            &mut arithmetic
        };
        if let Target::Coefficients(all) = &mut target {
            fill_up(&mut all.blocks, all.regions.len, block::ZERO)?;
        }

        for mcu_row in 0..layout.mcus.high {
            for [first, count] in batches(layout.mcus.wide, batch) {
                if matches!(target, Target::Coefficients(_))
                    && !decoder.has_data()
                    && (decoder.is_over() || restarts.skip(count))
                {
                    decoder.check(self.strict)?;
                    continue;
                }
                let rows = || {
                    layout.parts().iter().flat_map(|part| {
                        let Region { start, stride } = regions.of(part.index);
                        (0..part.v).map(move |y| {
                            let place = Place {
                                component: part.index,
                                x: first * part.h,
                                y: mcu_row * part.v + y,
                            };
                            let start = start + y * stride;
                            (start..start + count * part.h, place)
                        })
                    })
                };
                // `put` always takes the DC, so the blocks that the data does not reach need the old one.
                if let Target::Coefficients(all) = &mut target {
                    for (row, place) in rows() {
                        let row = blocks.get_mut(row).ok_or(Error::Internal)?;
                        for (new, old) in row.iter_mut().zip(all.blocks_from(place)) {
                            *new.dc_mut() = old.dc();
                        }
                    }
                }
                decoder.decode_with_restarts(
                    &mut restarts,
                    blocks,
                    slots.as_slice(),
                    0..count,
                    self.strict,
                )?;
                for (row, place) in rows() {
                    target.put(blocks.get(row).ok_or(Error::Internal)?, place)?;
                }
                let used = blocks.get_mut(..regions.len);
                used.unwrap_or_default().fill(block::ZERO);
            }
            if let Target::Output(output, _) = &mut target {
                output.finish_strip()?;
            }
        }
        Ok(())
    }

    /// Returns the last strip that the scan had data for.
    #[inline(never)]
    fn decode_progressive(
        &mut self,
        scan: &Scan,
        all: &mut Coefficients,
        decode_tables: &mut DecodeTables,
    ) -> Result<usize> {
        let layout = Layout::new(&self.frame, scan)?;
        let Segments { input, tables, .. } = &mut self.segments;
        let mut restarts = Restarts::new(tables.restart_interval.into());
        let huffman_tables = if self.frame.is_arithmetic {
            None
        } else {
            progressive::prepare_tables(scan, tables, decode_tables)?;
            Some(&*decode_tables)
        };
        fill_up(&mut all.blocks, all.regions.len, block::ZERO)?;
        fill_up(&mut all.nonzero, all.regions.len, 0)?;

        let window = &mut Window::new(input);
        let (mut huffman, mut arithmetic);
        let decoder: &mut dyn EntropyDecoder = if let Some(tables) = huffman_tables {
            huffman = Progressive::new(window, tables, scan, &mut all.nonzero);
            &mut huffman
        } else {
            arithmetic = Arithmetic::new(window, tables, scan, &mut all.nonzero);
            &mut arithmetic
        };

        let (mut slots, mut last_row_with_data) = (layout.slots(&all.regions), 0);
        for mcu_row in 0..layout.mcus.high {
            let mcus = 0..layout.mcus.wide;
            if decoder.decode_with_restarts(
                &mut restarts,
                &mut all.blocks,
                slots.as_slice(),
                mcus,
                self.strict,
            )? {
                last_row_with_data = mcu_row;
            } else if decoder.is_over() {
                break;
            }
            slots.move_down();
        }
        Ok(last_row_with_data / layout.rows_in_strip)
    }

    fn decode_only_scan<S: Sample>(
        &mut self,
        output: &mut Output<'_, S>,
        scratch: &mut Scratch,
    ) -> Result<()> {
        let scan = self.first_scan;
        let mut quant = QuantTables::NONE;
        quant.latch(&self.frame, &scan, &self.segments.tables)?;
        let target = Target::Output(output, &quant);
        self.run_sequential(&scan, target, scratch)
    }

    /// [`Self::decode_sequential`] with the scratch batch, which it leaves zero unless it fails.
    fn run_sequential<S: Sample>(
        &mut self,
        scan: &Scan,
        target: Target<'_, '_, S>,
        scratch: &mut Scratch,
    ) -> Result<()> {
        if core::mem::replace(&mut scratch.batch_is_dirty, true) {
            scratch.batch.fill(block::ZERO);
        }
        let Scratch {
            batch, step_tables, ..
        } = scratch;
        self.decode_sequential(scan, target, batch, step_tables)?;
        scratch.batch_is_dirty = false;
        Ok(())
    }

    fn decode_scans<S: Sample>(
        &mut self,
        output: &mut Output<'_, S>,
        scratch: &mut Scratch,
    ) -> Result<()> {
        let frame = self.frame;
        let mcus = frame.size_in_mcus();
        let components = frame.components().iter().enumerate();
        let mut all = Coefficients {
            regions: Regions::new(
                components.map(|(index, it)| [index, mcus.wide * it.h, mcus.high * it.v]),
            ),
            blocks: core::mem::take(&mut scratch.blocks),
            nonzero: core::mem::take(&mut scratch.nonzero),
        };
        all.blocks.clear();
        all.nonzero.clear();
        let result = self.run_scans(output, scratch, &mut all);
        (scratch.blocks, scratch.nonzero) = (all.blocks, all.nonzero);
        result
    }

    fn run_scans<S: Sample>(
        &mut self,
        output: &mut Output<'_, S>,
        scratch: &mut Scratch,
        all: &mut Coefficients,
    ) -> Result<()> {
        let frame = self.frame;

        let (mut quant, mut progress) = (QuantTables::NONE, Progress::NONE);
        let mut last_strip_with_data = 0;
        let mut next = Some(self.first_scan);
        while let Some(scan) = next {
            quant.latch(&frame, &scan, &self.segments.tables)?;
            if frame.process == Process::Progressive {
                progress.add(&scan);
                last_strip_with_data =
                    self.decode_progressive(&scan, all, &mut scratch.decode_tables)?;
            } else {
                self.run_sequential(&scan, Target::<'_, '_, S>::Coefficients(all), scratch)?;
            }
            next = self.segments.next_scan(&frame)?;
        }

        let used_tables = quant.tables.get(..frame.components().len());
        let accuracy = progress.accuracy(used_tables.unwrap_or_default());
        all.transform(
            &frame,
            &quant,
            accuracy.as_ref(),
            last_strip_with_data,
            output,
        )
    }
}
