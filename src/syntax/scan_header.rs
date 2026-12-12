//! The scan header (SOS): components, tables and spectral selection.

use crate::MAX_COMPONENTS;

#[derive(Clone, Copy, Default)]
pub(crate) struct ScanComponent {
    /// In [`Frame::components`].
    pub(crate) index: u8,
    pub(crate) dc_table: u8,
    pub(crate) ac_table: u8,
}

#[derive(Clone, Copy)]
pub(crate) enum ScanKind {
    /// A sequential or lossless scan.
    Whole,
    DcFirst,
    DcRefine,
    AcFirst,
    AcRefine,
}

#[derive(Clone, Copy)]
pub(crate) struct Scan {
    pub(super) components: [ScanComponent; MAX_COMPONENTS],
    pub(super) count: u8,
    pub(crate) kind: ScanKind,
    /// The first coefficient in zigzag order, or the predictor of a lossless scan.
    pub(crate) ss: u8,
    /// The last coefficient.
    pub(crate) se: u8,
    /// What `al` was in the scan that this one refines, or 0.
    pub(crate) ah: u8,
    /// How many low bits the scan leaves out.
    pub(crate) al: u8,
}

impl Scan {
    pub(crate) fn components(&self) -> &[ScanComponent] {
        self.components.get(..self.count.into()).unwrap_or_default()
    }
}
