//! The instruction set the kernels use: the best the processor has, chosen once, at most what
//! `LAMELLE_JPEG_SIMD` allows, for tests: `scalar` on any processor, `sse2` on one with AVX2. Any
//! other value leaves the best.

use std::sync::OnceLock;

/// Ordered from the least to the most capable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Isa {
    Scalar,
    Sse2,
    Avx2,
    Neon,
    Simd128,
}

impl Isa {
    fn named(name: &str) -> Option<Self> {
        Some(match name {
            "scalar" => Self::Scalar,
            "sse2" => Self::Sse2,
            "avx2" => Self::Avx2,
            "neon" => Self::Neon,
            "simd128" => Self::Simd128,
            _ => return None,
        })
    }

    /// The best that the processor has.
    fn best() -> Self {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::is_x86_feature_detected!("avx2") {
            return Self::Avx2;
        }
        #[cfg(all(
            any(target_arch = "x86", target_arch = "x86_64"),
            target_feature = "sse2"
        ))]
        return Self::Sse2;
        #[cfg(target_arch = "aarch64")]
        return Self::Neon;
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        return Self::Simd128;
        #[allow(unreachable_code, reason = "reached on targets without vector kernels")]
        Self::Scalar
    }

    pub(crate) fn current() -> Self {
        #[cfg(feature = "fuzzing")]
        if let Some(isa) = OVERRIDE.get() {
            return isa.min(Self::detected());
        }
        Self::detected()
    }

    /// The instruction set of this process, chosen once.
    fn detected() -> Self {
        static CURRENT: OnceLock<Isa> = OnceLock::new();
        *CURRENT.get_or_init(|| {
            let best = Self::best();
            let cap = std::env::var("LAMELLE_JPEG_SIMD").ok();
            // `scalar` anywhere, `sse2` below AVX2; the name of another family is no cap (the
            // order of the variants is not an order across families: `sse2` is below `neon`).
            match cap.as_deref().and_then(Self::named) {
                Some(Self::Scalar) => Self::Scalar,
                Some(Self::Sse2) if best == Self::Avx2 => Self::Sse2,
                _ => best,
            }
        })
    }
}

#[cfg(feature = "fuzzing")]
std::thread_local! {
    /// For the fuzz targets: the instruction set of this thread, at most the processor's.
    static OVERRIDE: core::cell::Cell<Option<Isa>> = const { core::cell::Cell::new(None) };
}

/// For the fuzz targets: every instruction set this processor runs, by name.
#[cfg(feature = "fuzzing")]
pub(crate) fn available() -> Vec<&'static str> {
    let best = Isa::detected();
    [
        ("scalar", Isa::Scalar),
        ("sse2", Isa::Sse2),
        ("avx2", Isa::Avx2),
        ("neon", Isa::Neon),
        ("simd128", Isa::Simd128),
    ]
    .into_iter()
    .filter(|&(_, isa)| {
        isa == Isa::Scalar || isa == best || (isa == Isa::Sse2 && best == Isa::Avx2)
    })
    .map(|(name, _)| name)
    .collect()
}

/// For the fuzz targets: runs `run` with the instruction set `name` on this thread.
#[cfg(feature = "fuzzing")]
pub(crate) fn with<T>(name: &str, run: impl FnOnce() -> T) -> T {
    OVERRIDE.set(Isa::named(name));
    let result = run();
    OVERRIDE.set(None);
    result
}
