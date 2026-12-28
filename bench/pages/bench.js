// Shared by index.html and commit.html (copied from lamelle's bench pages): the runs of bench.yml, on
// develop and on each release (data/index.json, data/runs/<commit>.json, written by bench/ci/pages.py)
// and the metrics of lamelle-jpeg-bench's summary rows.

// What each corpus holds (bench/README.md, BENCH.md), shown with its name.
export const CORPORA = {
  "svs": "Aperio tiles, 256 x 256, 4:4:4",
  "philips": "Philips tiles, 512 x 512, 4:2:0",
  "ndpi": "Hamamatsu strips, 4096 x 256, with restart intervals",
  "bif": "Ventana tiles, 1024 x 1360",
  "rgb": "the svs and philips tiles marked as RGB-coded",
  "gray": "the philips tiles made grayscale",
  "progressive": "the philips tiles made progressive",
};

// The metrics the pages show, in this order: [label, direction] (+1 higher is better, -1 lower
// is better). Every other number of the records stays in summary.json and in the job summary.
// Open time is left out on purpose: a viewer or a tiling job opens a slide once, and the
// reads that follow are what a user waits for (bench/README.md).
export const METRICS = {
  mpx_per_s: ["Mpx/s", +1],
  ms_per_tile: ["ms per tile", -1],
  rss_peak_mib: ["peak memory (MiB)", -1],
};

// What is particular to this decoder: our series, the others in tile order, the rate, the
// metrics shown, and the check of the output (`pixels` against libjpeg-turbo).
export const REPO = {
  name: "lamelle-jpeg",
  ours: "lamelle-jpeg",
  speed: "mpx_per_s",
  others: ["libjpeg-turbo", "libjpeg-turbo-c", "zune-jpeg", "petunia-jpeg", "bun-jpeg"],
  metrics: ["mpx_per_s", "ms_per_tile", "rss_peak_mib"],
  check: "pixels",
  against: "libjpeg-turbo",
  // what the pages open relative to (where it is measured)
  baseline: "libjpeg-turbo",
  // the names under which a run records a decoder's version, when not the decoder's own
  versionsOf: { "libjpeg-turbo": ["turbojpeg", "libjpeg-turbo (C)"], "libjpeg-turbo-c": [] },
  avx512: true,
};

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

// How the runs are made (bench.yml, the Makefile and the bench crate), as the pages say it.
// What changes from run to run comes from the run's data.
const SETUP = {
  order: "in the same order each round",
  threads: "All decoding runs on that one CPU.",
  input: "Every file of a corpus is read into memory before the timed passes: no disk and no network is measured.",
  output: "Each tile decoded to 8-bit RGB at full size, into one buffer the caller owns and reuses.",
  numbers: "Mpx/s: the corpus's megapixels divided by the median pass time. ms per tile: that time divided by the tiles. Relative to a decoder: times better than it, on the same corpus, output, platform, threads and pass of the same run; its time per file divided by the decoder's (the same for the speed and the time), or its peak memory divided by the decoder's. 1 is that decoder, above 1 is better. No ratio where it has no row or failed, or where one of the two did not decode every file. Peak memory: the peak resident memory of the measuring process (not recorded on WebAssembly).",
  check: "Before timing, every decoder's pixels are compared with libjpeg-turbo's: lamelle-jpeg must be byte-identical or the run fails.",
  limits: "Speed of repeated decoding, on one CPU, of data already in memory: not opening or reading a slide, not decoding on several threads. The runners are shared and their processor changes from run to run: compare the decoders inside one run, not the raw values of one run with another. A value relative to a decoder of the same run removes most of that difference, not all of it (processors do not speed up every decoder alike), and a new version of that decoder can move every ratio. libjpeg-turbo is built from source by the turbojpeg crate's build, without the Rust flags above.",
};

// What a row ran on. A scenario ends with the processor family: "rgb x86_64", "1/4 wasm32".
export const PLATFORMS = {
  x86_64: {
    label: "x86-64", family: "x86-64",
    runner: "GitHub-hosted ubuntu-26.04 runner, 4 vCPUs (GitHub's standard runner for public repositories)",
    build: "-C target-cpu=x86-64-v3 (AVX2), so the compiler also vectorises the scalar code",
  },
  aarch64: {
    label: "Arm (aarch64)", family: "arm64",
    runner: "GitHub-hosted ubuntu-26.04-arm runner, 4 vCPUs (GitHub's standard runner for public repositories)",
    build: "-C target-feature=+lse,+rdm,+crc,+rcpc,+fp16,+dotprod",
  },
  wasm32: {
    label: "WebAssembly (wasm32)", family: "wasm",
    runner: "GitHub-hosted ubuntu-26.04 (x86-64) runner, 4 vCPUs (GitHub's standard runner for public repositories); WebAssembly run by Node.js, not by a browser",
    build: "one wasm32-wasip1 build per variant, with the target features of the compiler line",
  },
};

export const platformOf = (row) => String(row?.scenario ?? "").split(" ").pop();

/** The scale of a row's scenario ("1/4"), "" for a scenario without one. */
export const scaleOf = (row) => {
  const first = String(row?.scenario ?? "").split(" ")[0];
  return first.startsWith("1/") ? first : "";
};

// Arm processors are recorded as the "CPU part" of /proc/cpuinfo
const ARM_PARTS = {
  "0xd0c": "Neoverse N1", "0xd40": "Neoverse V1", "0xd49": "Neoverse N2",
  "0xd4f": "Neoverse V2", "0xd84": "Neoverse V3", "0xd8e": "Neoverse N3",
};

const processor = (id) =>
  !id || id === "unknown" ? "not recorded" : ARM_PARTS[id] ? `Arm ${ARM_PARTS[id]} (part ${id})` : id;

/** The processor of a row: its own, else its runner's (runs record it per runner). */
export const cpuOf = (run, row) =>
  processor(row?.cpu ?? run.meta?.[PLATFORMS[platformOf(row)]?.family]?.cpu);

/** The instruction set a row says it used, "" when not recorded. */
export const levelOf = (row) => (row?.level && row.level !== "-" ? row.level : "");

/** What a row ran on, as tooltip lines and table cells. */
export const machineOf = (run, row) =>
  row ? [cpuOf(run, row), levelOf(row)].filter(Boolean).join(", ") : "";

/**
 * Why a run has no AVX-512 rows: "cpu" when the recorded processor is known to lack AVX-512,
 * "unknown" otherwise, "" when it has the rows or none are due. The level of a row proves nothing
 * here: the default row is capped at AVX2.
 */
export function avx512Missing(run) {
  if (!REPO.avx512) return "";
  const ours = run.rows.filter((r) => r.lib === REPO.ours && platformOf(r) === "x86_64");
  if (!ours.length || ours.some((r) => r.variant === "avx512")) return "";
  // AMD EPYC 7001 to 7003 (Zen to Zen 3) have no AVX-512
  return /AMD EPYC 7[0-9A-Z]{3}\b/.test(cpuOf(run, ours[0])) ? "cpu" : "unknown";
}

export const NO_AVX512 =
  `AVX-512 not measured: this runner's processor does not have the AVX-512 instructions ${REPO.name} uses.`;

export const avx512Note = (run) =>
  ({ cpu: NO_AVX512, unknown: "AVX-512 not measured in this run." })[avx512Missing(run)] ?? "";

/** A scenario or platform as shown: "x86-64", as the processor family is written. */
export const shown = (scenario) => String(scenario).replace("x86_64", "x86-64");

/** An address from the data, only if it is an https one. */
export const link = (url) => (/^https:\/\//i.test(url ?? "") ? url : undefined);

/**
 * Whether a row's decoder did not decode every file: then `files` says how many it did ("" when
 * not recorded), and its ratios mean nothing.
 */
export function partial(row) {
  if (!row || row.status !== "ok") return null;
  const failed = /([1-9]\d*)(?: of \d+)? (?:refused|not decoded)/.exec(row[REPO.check] ?? "")?.[1];
  const decoded = row.decoded ?? (failed ? row.tiles - Number(failed) : undefined);
  return decoded !== undefined && decoded < row.tiles ? { files: `${decoded} of ${row.tiles} files` } : null;
}

/** The series of a row (lib, storage, variant), or undefined. */
export const seriesOf = (row) =>
  SERIES.find((s) => s.lib === row.lib && s.storage === row.storage && s.variant === (row.variant || "plain"));

/** The colour of a series, from bench.css. */
export const colour = (s) => getComputedStyle(document.documentElement).getPropertyValue(s.colour).trim();

/** The legend: a key per series of `series` (fixed order kept). */
export function legend(series) {
  return SERIES.filter((s) => series.includes(s)).map((s) =>
    el("span", { class: "key" }, el("i", { style: `background: var(${s.colour})` }), s.label));
}

/**
 * The threads and pass of a row. The runs have one of each; if a run ever has several, the pages
 * keep them apart and name them.
 */
export const kindOf = (row) => `${row.threads ?? 1}|${row.pass ?? "warm"}`;

export function kindLabel(kind) {
  const [threads, pass] = kind.split("|");
  return `${threads} thread${threads === "1" ? "" : "s"}, ${pass}`;
}

// what identifies a measurement, as the bench's report (lib first)
export const KEY = ["lib", "slide", "scenario", "storage", "variant", "threads", "pass"];

// where the runs are: data/ (the site, GitHub runners only), or ?data=<dir>/ for a local copy of
// it, a relative path of this site only. The reference run of BENCH.md (bench/results/) is never
// shown here.
const asked = new URLSearchParams(location.search).get("data") ?? "";
export const DATA = /^[\w.-]+(\/[\w.-]+)*\/?$/.test(asked) ? asked.replace(/\/?$/, "/") : "data/";

async function getJSON(path) {
  const r = await fetch(path, { cache: "no-cache" });
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  return r.json();
}

/** The stored runs, oldest first: {sha, ref, date, message, run, file}. */
export const loadIndex = () => getJSON(`${DATA}index.json`);

const runs = new Map();
/** One run: {commit, run, meta, rows, verify, versions}; fetched once. */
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

/**
 * setOptions, then the choice: the address's (`data-want`, used once), else the one kept from the
 * last render, else `preferred`.
 */
export function choose(select, values, preferred, labels = {}) {
  const strings = values.map(String);
  const kept = select.options.length > 0 && strings.includes(select.value) ? select.value : undefined;
  setOptions(select, values, labels);
  const want = select.dataset.want;
  delete select.dataset.want;
  const value = [want, kept, preferred].find((v) => v !== undefined && strings.includes(v));
  if (value !== undefined) select.value = value;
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

// Values relative to a decoder of the same run (the pages' "Relative to"): dividing by a decoder
// measured on the same runner takes out most of what the runner's processor adds.

/** The choice that shows the values as measured; a name of no decoder. */
export const RAW = "raw";

export const labelOf = (id) => SERIES.find((s) => s.id === id)?.label ?? id;

/** The choices of an address: an old link to the ratio metric opens the speed, relative. */
export function choicesOf(params) {
  const old = params.get("metric") === `x_vs_${REPO.against.replaceAll("-", "_")}`;
  return {
    metric: old ? REPO.speed : params.get("metric"),
    rel: params.get("rel") ?? (old ? REPO.against : null),
  };
}

/**
 * The choice of a page that was given none: REPO.baseline where it has rows for every output of
 * `rows`, else the first of REPO.others that does, else one that has rows for some of them.
 */
function automatic(rows) {
  const outputs = [...new Set(rows.map((r) => r.scenario))];
  const measured = (id) => (output) => rows.some((r) => r.scenario === output && seriesOf(r)?.id === id);
  const ids = [REPO.baseline, ...REPO.others];
  return ids.find((id) => outputs.every(measured(id))) ?? ids.find((id) => outputs.some(measured(id))) ??
    REPO.baseline;
}

/**
 * Fills the "Relative to" <select>: raw values and the decoders of REPO.others that `rows` have.
 * A choice of the address or of the reader (kept in data-chosen) stays, even without a row: the
 * page then says why there is no ratio. Until then the choice follows `shown`, the rows of the
 * outputs on the page.
 */
export function chooseRelative(select, rows, shown) {
  const want = select.dataset.want;
  delete select.dataset.want;
  if (want === RAW || REPO.others.includes(want)) select.dataset.chosen = want;
  select.onchange = () => { select.dataset.chosen = select.value; };
  const rel = select.dataset.chosen ?? automatic(shown);
  const ids = REPO.others.filter((id) => id === rel || rows.some((r) => seriesOf(r)?.id === id));
  setOptions(select, [RAW, ...ids],
    Object.fromEntries([[RAW, "raw values"], ...ids.map((id) => [id, labelOf(id)])]));
  select.value = rel;
}

/** What an address or a link keeps of the <select>: the choice made, not the automatic one. */
export const keptRelative = (select) => (select.dataset.chosen ? { rel: select.dataset.chosen } : {});

/** Why the page is not relative to REPO.baseline, "" when it is or the choice was made. */
export const otherBaseline = (select) => (select.dataset.chosen || select.value === REPO.baseline ? ""
  : ` ${labelOf(REPO.baseline)} is not measured for every output shown, so the page opens relative to ${labelOf(select.value)}.`);

/**
 * `row` of `run` against the decoder `rel` on `metric`, as times better (above 1: faster, or less
 * memory), so that 1 is `rel` itself. Only against the row of `rel` with the same corpus,
 * scenario (output and platform), threads and pass: {x, base}, or {x: null, why}.
 */
export function relative(run, row, metric, rel) {
  const base = run.rows.find((r) => r.slide === row.slide && r.scenario === row.scenario &&
    kindOf(r) === kindOf(row) && seriesOf(r)?.id === rel);
  const no = (why) => ({ x: null, base, why });
  if (!base) return no(`${labelOf(rel)} not measured`);
  if (base.status !== "ok") return no(`${labelOf(rel)} failed`);
  if (partial(base)) return no(`${labelOf(rel)} did not decode every file`);
  if (partial(row)) return no(`${labelOf(seriesOf(row)?.id)} did not decode every file`);
  // speed and time per file make the same ratio, and the time is stored with more digits
  const key = metric === "rss_peak_mib" ? metric : "ms_per_tile";
  if (!row[key] || !base[key]) return no(`${METRICS[metric][0]} not recorded`);
  return { x: base[key] / row[key], base };
}

/** The title of a value axis. */
export const axisOf = (metric, rel) => (rel === RAW
  ? METRICS[metric][0]
  : [`times better than ${labelOf(rel).replace(/ \(.*/, "")}`, "(higher is better)"]);

/** The two measured values behind a ratio, as a tooltip line. */
export const rawText = (metric, rel, row, base) =>
  `${METRICS[metric][0]}: ${fmt(row?.[metric])}; ${labelOf(rel)}: ${fmt(base?.[metric])}`;

/** The version of a decoder a run records, "" when it records none. */
export const versionOf = (run, id) => (REPO.versionsOf[id] ?? [id])
  .filter((name) => run.versions?.[name]).map((name) => `${name} ${run.versions[name]}`).join(", ");

export const short = (sha) => sha.slice(0, 7);

export function el(tag, attrs = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (v !== undefined) e.setAttribute(k, v);
  }
  e.append(...children);
  return e;
}

/**
 * The measurement setup of a run, for the platforms shown, in `box`: a short summary, and all of it
 * folded. `note` replaces the run's own AVX-512 note.
 */
export function showSetup(box, run, platforms, which, note) {
  const rowsOn = (p) => run.rows.filter((r) => platformOf(r) === p);
  const metaOn = (p) => run.meta?.[PLATFORMS[p]?.family] ?? {};
  const name = (p) => PLATFORMS[p]?.label ?? p;
  // one value when the platforms shown agree, else one line per platform
  const per = (of) => {
    const values = platforms.map(of);
    return values.every((v) => v === values[0])
      ? values[0]
      : el("ul", {}, ...platforms.map((p, i) => el("li", {}, `${name(p)}: `, values[i])));
  };
  // the same in one line of text
  const inline = (of) => {
    const values = platforms.map(of);
    return values.every((v) => v === values[0])
      ? values[0]
      : platforms.map((p, i) => `${name(p)}: ${values[i]}`).join("; ");
  };
  const processorOn = (p) => cpuOf(run, rowsOn(p)[0]);

  const levels = (p) => {
    const seen = new Map();
    for (const r of rowsOn(p)) if (levelOf(r) && seriesOf(r)) seen.set(seriesOf(r), levelOf(r));
    if (!seen.size) return "not recorded";
    const list = SERIES.filter((s) => seen.has(s)).map((s) => `${s.label}: ${seen.get(s)}`).join("; ");
    const capped = p === "x86_64" && REPO.avx512
      ? ". The default row is capped at AVX2; AVX-512 has a row of its own, when the processor has it" : "";
    return `${list}${capped}. The other decoders choose their own, not recorded.`;
  };
  const versions = Object.entries(run.versions ?? {});
  const rounds = (p) => {
    const { rounds: n, reps } = metaOn(p);
    if (!n || !reps) return "not recorded";
    return `${n} rounds, each decoder once per round (${SETUP.order}). A measurement is a process of its own: ` +
      `${SETUP.warmup ?? ""}2 warm-up passes, then ${reps} timed passes over the corpus. ` +
      `The value is the median of the ${n} rounds of the median pass.`;
  };

  const avx512 = note ?? (platforms.includes("x86_64") ? avx512Note(run) : "");
  const caveat = REPO.caveat?.(run) ?? "";
  const summary = [
    el("p", {}, which, ` Processor: ${inline(processorOn)} (GitHub-hosted runner, shared; ` +
      "the processor changes from run to run)."),
    el("p", {}, `One CPU. ${inline((p) => metaOn(p).flags?.split(", ")[0] ?? "Compiler not recorded")}. ` +
      `${inline((p) => (metaOn(p).rounds ? `Median of ${metaOn(p).rounds} rounds` : "Rounds not recorded"))}.`),
    ...[avx512, caveat].filter(Boolean).map((text) => el("p", { class: "note" }, text)),
  ];

  const lines = [
    ["Runner", per((p) => `${PLATFORMS[p]?.runner ?? "not recorded"}. A shared machine.`)],
    ["Processor", per((p) => `${processorOn(p)}. It changes from run to run.`)],
    ["CPU and threads", `Pinned to one CPU (taskset, CPU 1). ${SETUP.threads}`],
    ["Instruction set", per((p) => `${p === "x86_64" && avx512Note(run) ? `${avx512Note(run)} ` : ""}${SETUP.levels ?? levels(p)}`)],
    ["Compiler and flags", per((p) => metaOn(p).flags ?? "not recorded")],
    ["Build", per((p) => `Release profile, one codegen unit, thin LTO; ${PLATFORMS[p]?.build ?? ""}.`)],
    ["Input", SETUP.input],
    ["Output", SETUP.output],
    ["Rounds and passes", per(rounds)],
    ["The numbers", SETUP.numbers],
    ["Pixel check", SETUP.check],
    ["Other decoders", versions.length ? versions.map(([n, v]) => `${n} ${v}`).join(", ") : "Versions not recorded."],
    ["What the numbers do not say", SETUP.limits],
  ];
  const open = box.querySelector("details")?.open;
  const details = el("details", {}, el("summary", {}, "Measurement setup, all details"),
    el("table", {}, el("tbody", {}, ...lines.map(([what, text]) =>
      el("tr", {}, el("th", { scope: "row" }, what), el("td", {}, text))))),
    el("p", { class: "muted" }, "More in ",
      el("a", { href: `https://github.com/AzAvalon/${REPO.name}/blob/develop/bench/README.md` }, "bench/README.md"), "."));
  details.open = Boolean(open);
  box.replaceChildren(el("h2", {}, "Measurement setup"), ...summary, details);
}
