// Shared by index.html and commit.html (copied from lamelle's bench pages): the runs of bench.yml, on
// develop and on each release (data/index.json, data/runs/<commit>.json, written by bench/ci/pages.py)
// and the metrics of lamelle-jpeg-bench's summary rows.

// The metrics the pages show, in this order: [label, direction] (+1 higher is better, -1 lower
// is better). Every other number of the records stays in summary.json and in the job summary.
// Open time is left out on purpose: a viewer or a tiling job opens a slide once, and the
// reads that follow are what a user waits for (bench/README.md).
export const METRICS = {
  mpx_per_s: ["Mpx/s", +1],
  ms_per_tile: ["ms per tile", -1],
  x_vs_libjpeg_turbo: ["× libjpeg-turbo (speed)", +1],
  rss_peak_mib: ["peak memory (MiB)", -1],
};

// The codec of the rows: our decoder, its scalar code, the others in tile order, its rate, its
// metrics, and the check of its output (`pixels` against libjpeg-turbo). The pages keep a codec
// filter, with this one codec.
export const CODECS = {
  jpeg: {
    label: "JPEG", ours: "lamelle-jpeg", scalar: "lamelle-jpeg-scalar", speed: "mpx_per_s",
    others: ["libjpeg-turbo", "libjpeg-turbo-c", "zune-jpeg", "petunia-jpeg", "bun-jpeg"],
    metrics: ["mpx_per_s", "ms_per_tile", "x_vs_libjpeg_turbo", "rss_peak_mib"],
    check: "pixels", against: "libjpeg-turbo",
  },
};

/** The codec of a row: a key of CODECS. */
export const codecOf = () => "jpeg";

// The decoders, in legend order, each with its fixed colour (a variable of bench.css, the only
// place colours are set): {id, label, lib, storage, variant, colour}.
export const SERIES = [
  // AVX2 on x86-64 (its AVX-512 is a series of its own, of the runs whose processor has it), NEON on arm64
  { id: "lamelle-jpeg", label: "lamelle-jpeg", lib: "lamelle-jpeg", storage: "mem", variant: "simd", colour: "--lamelle" },
  { id: "lamelle-jpeg-avx512", label: "lamelle-jpeg, AVX-512", lib: "lamelle-jpeg", storage: "mem", variant: "avx512", colour: "--lamelle-avx512" },
  { id: "lamelle-jpeg-relaxed", label: "lamelle-jpeg, relaxed-simd", lib: "lamelle-jpeg", storage: "mem", variant: "relaxed", colour: "--lamelle-relaxed" },
  { id: "lamelle-jpeg-scalar", label: "lamelle-jpeg, scalar", lib: "lamelle-jpeg", storage: "mem", variant: "scalar", colour: "--lamelle-scalar" },
  { id: "libjpeg-turbo", label: "libjpeg-turbo (turbojpeg crate)", lib: "libjpeg-turbo", storage: "mem", variant: "plain", colour: "--turbo" },
  { id: "libjpeg-turbo-c", label: "libjpeg-turbo 3.2 (C)", lib: "libjpeg-turbo-c", storage: "mem", variant: "plain", colour: "--turbo-c" },
  { id: "zune-jpeg", label: "zune-jpeg", lib: "zune-jpeg", storage: "mem", variant: "plain", colour: "--zune" },
  { id: "petunia-jpeg", label: "petunia-jpeg", lib: "petunia-jpeg", storage: "mem", variant: "plain", colour: "--petunia" },
  { id: "bun-jpeg", label: "Bun + Highway (reference)", lib: "bun-jpeg", storage: "mem", variant: "plain", colour: "--bun" },
];

/** The series of a row (lib, storage, variant), or undefined. */
export const seriesOf = (row) =>
  SERIES.find((s) => s.lib === row.lib && s.storage === row.storage && s.variant === (row.variant || "plain"));

/** What a row ran on: the processor, and the instruction set if the decoder says it. */
export const machineOf = (row) => [row?.cpu, row?.level === "-" ? "" : row?.level].filter(Boolean).join(", ");

/** The colour of a series, from bench.css. */
export const colour = (s) => getComputedStyle(document.documentElement).getPropertyValue(s.colour).trim();

/** The legend: a key per series of `series` (fixed order kept). */
export function legend(series) {
  return SERIES.filter((s) => series.includes(s)).map((s) =>
    el("span", { class: "key" }, el("i", { style: `background: var(${s.colour})` }), s.label));
}

// what identifies a measurement, as lamelle-bench's report (lib first)
export const KEY = ["lib", "slide", "scenario", "storage", "variant", "threads", "pass"];

// where the runs are: data/ (the site, GitHub runners only), or ?data=<dir>/ for a local copy of
// it. The reference run of BENCH.md (bench/results/) is never shown here.
export const DATA = new URLSearchParams(location.search).get("data") ?? "data/";

async function getJSON(path) {
  const r = await fetch(path, { cache: "no-cache" });
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  return r.json();
}

/** The stored runs, oldest first: {sha, ref, date, message, run, file}. */
export const loadIndex = () => getJSON(`${DATA}index.json`);

const runs = new Map();
/** One run: {commit, run, meta, rows, verify}; fetched once. */
export function loadRun(entry) {
  if (!runs.has(entry.sha)) runs.set(entry.sha, getJSON(`${DATA}${entry.file}`).then(expand));
  return runs.get(entry.sha);
}

/** A run stored as columns + values as rows of objects; null values left out. */
function expand(run) {
  if (run.rows || !run.columns) return run;
  const rows = run.values.map((v) => {
    const row = { status: "ok" };
    run.columns.forEach((c, i) => {
      if (v[i] !== null) row[c] = v[i];
    });
    return row;
  });
  return { ...run, rows };
}

/** The value of `key` in a row as text ("" when absent): what the filters compare. */
export const text = (row, key) => String(row[key] ?? "");

/** Distinct values of `key` in `rows` ("" when absent), numbers in numeric order. */
export function distinct(rows, key) {
  const vals = [...new Set(rows.map((r) => r[key] ?? ""))];
  return vals.sort((a, b) => (typeof a === "number" && typeof b === "number" ? a - b : String(a).localeCompare(String(b))));
}

/** Replaces the options of a <select>, keeping its value when it is still one of them. */
export function setOptions(select, values, labels = {}) {
  const keep = select.value;
  select.replaceChildren(
    ...values.map((v) => {
      const o = document.createElement("option");
      o.value = String(v);
      o.textContent = labels[v] ?? String(v);
      return o;
    }),
  );
  if (values.map(String).includes(keep)) select.value = keep;
}

export function fmt(v) {
  if (v === null || v === undefined || Number.isNaN(v)) return "–";
  if (Math.abs(v) >= 100) return v.toFixed(0);
  if (Math.abs(v) >= 10) return v.toFixed(1);
  return v.toFixed(2);
}

/** How many times better our decoder is than another library on `metric` (> 1: ours better). */
export function advantage(metric, ours, theirs) {
  const dir = METRICS[metric]?.[1] ?? 0;
  if (!dir || !ours || !theirs) return null;
  return dir > 0 ? ours / theirs : theirs / ours;
}

export const short = (sha) => sha.slice(0, 7);

export function el(tag, attrs = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v);
  }
  e.append(...children);
  return e;
}
