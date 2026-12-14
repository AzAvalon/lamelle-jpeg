//! Runs the scans of a file, and takes their blocks to the output (jdcoefct.c).

use crate::coefficients::block::{self, Block, Zigzag};
use crate::coefficients::smoothing::{self, Accuracy, Progress};
use crate::entropy::arithmetic::Arithmetic;
use crate::entropy::bit_reader::Window;
use crate::entropy::huffman::DecodeTables;
use crate::entropy::lossless;
use crate::entropy::progressive::{self, Progressive};
use crate::entropy::scan::{EntropyDecoder, Layout, Region, Regions, Restarts, Slot};
use crate::entropy::sequential::{BATCH_ROOM, Sequential, StepTables};
use crate::output::{CropPlan, Output, Plane, Sample};
use crate::slices::{batches, fill_up, wrapped, wrapped_mut};
use crate::syntax::frame::{Frame, Grid, Process};
use crate::syntax::scan_header::Scan;
use crate::syntax::segments::Segments;
use crate::syntax::tables::Tables;
use crate::{Error, MAX_COMPONENTS, Result};
use core::ops::Range;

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
        // a crop takes the blocks of some MCU columns in some strips
        let (mcu_columns, first_strip, end_strip) = match output.crop_plan() {
            Some(plan) => (plan.mcu_columns.clone(), plan.first_strip, plan.end_strip),
            None => (0..frame.size_in_mcus().wide, 0, strips),
        };
        for strip in 0..end_strip.min(strips) {
            if strip < first_strip {
                output.finish_strip()?;
                continue;
            }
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
                let first = (mcu_columns.start * component.h).min(wide);
                let end = (mcu_columns.end * component.h).min(wide);
                let top = strip * component.v;
                let rows = component.v.min(high - top);
                for y in top..top + rows {
                    let Some(accuracy) = accuracy else {
                        let blocks = row(y).get(first..end).unwrap_or_default();
                        plane.put(blocks, quant, first, y)?;
                        continue;
                    };
                    // Like libjpeg, this takes all strips to have as many rows of blocks as this one.
                    let nth = strip * rows + y - top;
                    let (above, below) = (nth.min(2), (strips * rows - 1 - nth).min(2));
                    let around = [y - above, y - above.min(1), y, y + below.min(1), y + below];
                    let (around, is_late) = (around.map(row), strip > last_strip_with_data);
                    let accuracy = wrapped(accuracy, index);
                    for x in (first..end).step_by(smoothed.len()) {
                        let out = accuracy.smooth(is_late, quant, &around, x, &mut smoothed);
                        let out = out.get(..end - x).unwrap_or(out);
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

/// Decodes MCUs of a sequential scan into the batch, for their blocks ([`Self::decode`]) or for
/// the state of the decoder alone ([`Self::over`]).
struct Pass<'p> {
    restarts: &'p mut Restarts,
    blocks: &'p mut [Block],
    slots: &'p [Slot],
    /// The most MCUs of a batch, and the blocks they take.
    batch: usize,
    used: usize,
    strict: bool,
    /// Whether [`Self::over`] passes over the rest of an interval without decoding it.
    skips_intervals: bool,
    /// MCUs after the MCUs of the last [`Self::over`] that it passed over already.
    ahead: usize,
}

impl Pass<'_> {
    /// Decodes `mcus` (a batch at most) into the batch, from its first MCU.
    fn decode(&mut self, decoder: &mut dyn EntropyDecoder, mcus: Range<usize>) -> Result<bool> {
        let Self {
            restarts,
            blocks,
            slots,
            strict,
            ..
        } = self;
        decoder.decode_with_restarts(restarts, blocks, slots, mcus, *strict)
    }

    /// Zeros the blocks of the batch.
    fn clear(&mut self) {
        let used = self.blocks.get_mut(..self.used);
        used.unwrap_or_default().fill(block::ZERO);
    }

    /// The MCUs `mcus` of a row, which nothing takes: decoded for the state of the decoder
    /// (Huffman coding is serial), and dropped. With `skips_intervals`, the rest of each restart
    /// interval that ends before the next MCU that is taken, `gap` MCUs from the first of `mcus`
    /// (rows later, maybe), is not decoded: the next restart goes to its marker.
    fn over(
        &mut self,
        decoder: &mut dyn EntropyDecoder,
        mut mcus: Range<usize>,
        mut gap: usize,
    ) -> Result<()> {
        let passed = self.ahead.min(mcus.len());
        let gap_after = gap.saturating_sub(passed);
        (self.ahead, mcus.start, gap) = (self.ahead - passed, mcus.start + passed, gap_after);
        while !mcus.is_empty() && !decoder.is_over() {
            if self.skips_intervals {
                if let Some(number) = self.restarts.take_due() {
                    decoder.check(self.strict)?;
                    decoder.restart(number);
                }
                let left = self.restarts.left();
                if left <= gap {
                    self.restarts.advance(left);
                    let here = left.min(mcus.len());
                    (self.ahead, mcus.start, gap) = (left - here, mcus.start + here, gap - left);
                    continue;
                }
            }
            let count = mcus.len().min(self.batch);
            self.decode(decoder, 0..count)?;
            self.clear();
            mcus.start += count;
            gap = gap.saturating_sub(count);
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
        // A crop may stop before the end of the scan: what follows is not read.
        let is_cropped = output.crop_plan().is_some();
        if is_only_scan && !is_cropped && self.segments.next_scan(&self.frame)?.is_some() {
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
        // A crop (only the scan of an image decoded straight to its output has one) takes the
        // blocks of some MCUs of some rows; strict decoding passes over whole restart intervals
        // without them (`DecodeOptions::with_crop`).
        let crop = match &target {
            Target::Output(output, _) => output.crop_plan().cloned(),
            Target::Coefficients(_) => None,
        };
        let skips_intervals = crop.is_some() && has_restarts && self.strict;
        let mcu_rows = crop.as_ref().map_or(layout.mcus.high, |it| it.end_strip);
        let mut pass = Pass {
            restarts: &mut restarts,
            blocks: &mut *blocks,
            slots: slots.as_slice(),
            batch,
            used: regions.len,
            strict: self.strict,
            skips_intervals,
            ahead: 0,
        };
        // MCUs from MCU `column` of row `row` to the next that the crop takes
        let wide = layout.mcus.wide;
        let gap = |row: usize, column: usize| {
            let Some(CropPlan {
                mcu_columns,
                first_strip,
                ..
            }) = &crop
            else {
                return 0;
            };
            let next = match mcu_columns.start {
                first if row < *first_strip => first_strip * wide + first,
                first if column < first => row * wide + first,
                first if column >= mcu_columns.end => (row + 1) * wide + first,
                _ => row * wide + column,
            };
            next - (row * wide + column)
        };

        for mcu_row in 0..mcu_rows.min(layout.mcus.high) {
            let keep = match &crop {
                None => 0..layout.mcus.wide,
                Some(CropPlan { first_strip, .. }) if mcu_row < *first_strip => 0..0,
                Some(plan) => plan.mcu_columns.clone(),
            };
            // after the crop, the rest of its last row is not needed
            let is_last = crop.is_some() && mcu_row + 1 == mcu_rows;
            for [first, count] in batches(layout.mcus.wide, batch) {
                let span = first..first + count;
                // the MCUs of the batch that the output takes (none: an empty range at its end)
                let from = keep.start.clamp(span.start, span.end);
                let kept = from..keep.end.clamp(from, span.end);
                if is_last && kept.is_empty() && span.start >= keep.end {
                    break;
                }
                if matches!(target, Target::Coefficients(_))
                    && !decoder.has_data()
                    && (decoder.is_over() || pass.restarts.skip(count))
                {
                    decoder.check(self.strict)?;
                    continue;
                }
                // `kept` of the MCUs are taken, decoded into the batch from its MCU `at`.
                let at = if skips_intervals {
                    0
                } else {
                    kept.start - span.start
                };
                let len = kept.len();
                let rows = || {
                    layout.parts().iter().flat_map(|part| {
                        let Region { start, stride } = regions.of(part.index);
                        (0..part.v).map(move |y| {
                            let place = Place {
                                component: part.index,
                                x: from * part.h,
                                y: mcu_row * part.v + y,
                            };
                            let start = start + y * stride + at * part.h;
                            (start..start + len * part.h, place)
                        })
                    })
                };
                // `put` always takes the DC, so the blocks that the data does not reach need the old one.
                if let Target::Coefficients(all) = &mut target {
                    for (row, place) in rows() {
                        let row = pass.blocks.get_mut(row).ok_or(Error::Internal)?;
                        for (new, old) in row.iter_mut().zip(all.blocks_from(place)) {
                            *new.dc_mut() = old.dc();
                        }
                    }
                }
                if skips_intervals {
                    pass.over(decoder, span.start..kept.start, gap(mcu_row, span.start))?;
                    if !kept.is_empty() {
                        pass.decode(decoder, 0..kept.len())?;
                    }
                } else if !kept.is_empty() || crop.is_none() {
                    // the batches of the whole image, whatever the crop
                    pass.decode(decoder, 0..count)?;
                } else {
                    pass.over(decoder, span.clone(), 0)?;
                    continue;
                }
                for (row, place) in rows() {
                    target.put(pass.blocks.get(row).ok_or(Error::Internal)?, place)?;
                }
                pass.clear();
                if skips_intervals && !(is_last && kept.end >= keep.end) {
                    pass.over(decoder, kept.end..span.end, gap(mcu_row, kept.end))?;
                }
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
