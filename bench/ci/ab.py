#!/usr/bin/env python3
"""A/B report of a pull request's decoder against its base, from the results.jsonl of `make
bench-self` / `make bench-self-wasm` (bench.yml's `self` jobs and its `report` job): both builds run
as externals of one `run`, on the same runner, one after the other in an A B B A order within each
round, so a ratio never crosses two machines. Adapted from lamelle's bench/ci/ab.py.

usage:
  ab.py DIR [DIR ...] [--expected arm64,x86-64,wasm] [--run-url URL] [--sha SHA] [--json OUT]
      DIR: an output directory of a self run (its results.jsonl), or a directory of the downloaded
      artifacts `extra-<run>-<attempt>-bench-self-<runner>/` (the latest attempt of each runner).
      Prints the report (Markdown) on stdout, MARKER first; --json writes every cell's numbers.

A row's `variant` is `<side>-<kernel>[.N]`: side base or pr, kernel simd (AVX2 on x86-64), avx512
(only the runners that have it), scalar or relaxed, and
`.N` the second, reversed pass of the round. A cell is a corpus, a scenario (which names the
processor family) and a kernel; its numbers are the throughput of every round of each side:

  bound   max(FLOOR, 2 x the larger spread of the two sides), a spread being (max - min) / median
          of the rounds of a side; FLOOR 5 % (GitHub's runners are shared machines)
  flag    the ratio PR / base is past 1 +- bound, and every round of the PR is past every round of
          the base in the same direction (the ranges do not overlap)

A cell measured on the base whose runs all fail on the PR is counted apart, first, as broken by the
PR; so is a pixel difference of the PR's decoder. Report only: the exit status is 0 unless the input
is unusable. The report stays under LIMIT characters (GitHub's comment limit is 65536): the full
table is cut, with a pointer to the artifacts. Only the standard library.
"""
import json
import math
import re
import statistics
import sys
from pathlib import Path

MARKER = "<!-- lamelle-bench-ab -->"
LIMIT = 60000
FLOOR = 0.05
# rows of a table of flagged cells
SHOWN = 40
FACTOR = 2.0
SIDES = ("base", "pr")
UNITS = (("mpix", "Mpx/s"), ("mb", "MB/s"))
ARTIFACT = re.compile(r"^extra-\d+-(\d+)-bench-self-(.+)$")
VARIANT = re.compile(r"^(base|pr)-(.+?)(?:\.\d+)?$")
NOTE = ("GitHub's runners are shared machines and noisy: only the ratios of one job (both builds run "
        "one after the other on the same runner) mean something; a number of one job is never "
        "compared with another job's.")


def latest_attempts(root):
    """Runner -> its artifact directory, of the latest attempt (a re-run of the failed jobs leaves
    the others' artifacts of attempt 1)."""
    best = {}
    for d in Path(root).iterdir():
        m = ARTIFACT.match(d.name)
        if d.is_dir() and m and (d / "results.jsonl").is_file():
            attempt, runner = int(m.group(1)), m.group(2)
            if runner not in best or attempt > best[runner][0]:
                best[runner] = (attempt, d)
    return {r: d for r, (_, d) in best.items()}


def records(files):
    out = []
    for path in files:
        for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            m = VARIANT.match(str(r.get("variant", ""))) if isinstance(r, dict) else None
            if m:
                r["side"], r["kernel"] = m.group(1), m.group(2)
                out.append(r)
    return out


def amount(r):
    """(amount per pass, unit): the megapixels or the megabytes a pass decodes."""
    for k, unit in UNITS:
        if isinstance(r.get(k), (int, float)):
            return r[k], unit
    return None, "?"


def judge(base, pr):
    """{base, pr, ratio, bound, verdict} of the throughputs of the rounds; verdict None, "worse"
    or "better"."""
    mb, mp = statistics.median(base), statistics.median(pr)
    spread = lambda v, m: (max(v) - min(v)) / m if m else 0.0
    bound = max(FLOOR, FACTOR * max(spread(base, mb), spread(pr, mp)))
    ratio = mp / mb if mb else math.nan
    verdict = None
    if mb:
        if ratio > 1 + bound and min(pr) > max(base):
            verdict = "better"
        elif ratio < 1 - bound and max(pr) < min(base):
            verdict = "worse"
    return {"base": mb, "pr": mp, "ratio": ratio, "bound": bound, "verdict": verdict}


def analyse(rs):
    by_cell = {}
    for r in rs:
        k = (str(r.get("slide", "")), str(r.get("scenario", "")), r["kernel"])
        by_cell.setdefault(k, {s: [] for s in SIDES})[r["side"]].append(r)
    cells, missing, pixels = {}, [], []
    for k, sides in sorted(by_cell.items()):
        ok = {s: [r for r in sides[s] if r.get("status") == "ok" and r.get("rounds_ms")] for s in SIDES}
        if not ok["base"] or not ok["pr"]:
            why = "; ".join(f"{s}: no result" for s in SIDES if not ok[s])
            missing.append((k, why, bool(ok["base"])))
            continue
        amt, unit = amount(ok["base"][0])
        if not amt:
            continue
        v = {s: [amt / ms * 1e3 for r in ok[s] for ms in r["rounds_ms"] if ms > 0] for s in SIDES}
        cell = judge(v["base"], v["pr"])
        cell.update(unit=unit, rounds=(len(v["base"]), len(v["pr"])))
        cells[k] = cell
        check = lambda r: str(r.get("pixels", r.get("bytes", "")))
        bad = {check(r) for r in ok["pr"] if not check(r).startswith(("identical", "same"))}
        if bad:
            pixels.append((k, "; ".join(sorted(bad))))
    return cells, missing, pixels


def fmt(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    return f"{v:.0f}" if abs(v) >= 100 else f"{v:.1f}" if abs(v) >= 10 else f"{v:.2f}"


def label(k):
    return " | ".join(k)


def machines(rs):
    """What the runs were on: scenario -> its processors."""
    out = {}
    for r in rs:
        if r.get("cpu"):
            out.setdefault(str(r.get("scenario", "")), set()).add(str(r["cpu"]))
    return out


def markdown(cells, missing, pixels, absent=(), sha="", run_url="", name="decoder", cpus=None):
    out = [MARKER, f"## Benchmark: this pull request against its base ({name})", ""]
    ctx = ([f"commit `{sha[:12]}`"] if sha else []) + ([f"[the run]({run_url})"] if run_url else [])
    if ctx:
        out += [", ".join(ctx), ""]
    out += [f"> {NOTE}", ""]
    if cpus:
        out += ["Processors: " + "; ".join(f"{k}: {', '.join(sorted(v))}" for k, v in sorted(cpus.items())) + ".", ""]
    for r in absent:
        out += [f"**{r}: no result** (the job failed or was cancelled: see the run); this report covers the others.", ""]
    ratios = [c["ratio"] for c in cells.values() if c["ratio"] > 0]
    worse = [(k, c) for k, c in cells.items() if c["verdict"] == "worse"]
    better = [(k, c) for k, c in cells.items() if c["verdict"] == "better"]
    broken = [(k, why) for k, why, base_ok in missing if base_ok]
    other = [(k, why) for k, why, base_ok in missing if not base_ok]
    if ratios:
        g = math.exp(sum(math.log(x) for x in ratios) / len(ratios))
        out.append(f"Throughput, geometric mean over {len(ratios)} cells: **{g:.3f}×** the base "
                   "(> 1: the pull request is faster).")
    out.append(f"Past the noise bound: **{len(worse)} slower**, {len(better)} faster"
               + (f"; {len(other)} cells not measured on either side." if other else "."))
    out.append("")
    if broken or pixels:
        out += ["### Broken by the pull request", "", "| cell | why |", "|---|---|"]
        out += [f"| {label(k)} | {why[:160]} |" for k, why in broken]
        out += [f"| {label(k)} | output differs from the reference: {why[:140]} |" for k, why in pixels]
        out.append("")
    for title, rows in (("Slower than the base", worse), ("Faster than the base", better)):
        if rows:
            out += [f"### {title}", "", "| corpus | scenario | kernel | base | PR | PR ÷ base | bound |",
                    "|---|---|---|--:|--:|--:|--:|"]
            size = lambda f: abs(math.log(f[1]["ratio"])) if f[1]["ratio"] > 0 else math.inf
            out += [f"| {' | '.join(k)} | {fmt(c['base'])} | {fmt(c['pr'])} {c['unit']} | "
                    f"**{c['ratio']:.3f}** | ±{c['bound'] * 100:.0f} % |"
                    for k, c in sorted(rows, key=size, reverse=True)[:SHOWN]]
            if len(rows) > SHOWN:
                out += ["", f"{len(rows) - SHOWN} more: see the full table."]
            out.append("")
    if not (worse or better or broken or pixels):
        out += ["No cell is past its noise bound.", ""]
    if other:
        out += ["### Not measured on the base", "", "| cell | why |", "|---|---|"]
        out += [f"| {label(k)} | {why[:160]} |" for k, why in other]
        out.append("")
    head = "\n".join(out)
    table = ["<details><summary>Every cell (PR ÷ base; * past the noise bound)</summary>", "",
             "| corpus | scenario | kernel | base | PR | PR ÷ base | rounds |", "|---|---|---|--:|--:|--:|--:|"]
    rows = [f"| {' | '.join(k)} | {fmt(c['base'])} | {fmt(c['pr'])} {c['unit']} | "
            f"{c['ratio']:.3f}{'*' if c['verdict'] else ''} | {c['rounds'][0]}+{c['rounds'][1]} |"
            for k, c in sorted(cells.items())]
    tail = ["", "</details>", ""]
    room = LIMIT - len(head) - sum(len(x) + 1 for x in table + tail) - 300
    kept = []
    for row in rows:
        room -= len(row) + 1
        if room < 0:
            kept.append(f"| … {len(rows) - len(kept)} more cells: see results.jsonl in the run's artifacts | | | | | | |")
            break
        kept.append(row)
    return (head + "\n" + "\n".join(table + kept + tail))[:LIMIT]


def main(argv):
    dirs, out_json, expected, run_url, sha = [], None, [], "", ""
    it = iter(argv)
    for a in it:
        if a == "--json":
            out_json = next(it, None) or sys.exit("ab.py: --json OUT")
        elif a == "--expected":
            expected = [x for x in (next(it, "")).split(",") if x]
        elif a == "--run-url":
            run_url = next(it, "")
        elif a == "--sha":
            sha = next(it, "")
        else:
            dirs.append(a)
    if not dirs:
        sys.exit(__doc__)
    files, found = [], set()
    for d in dirs:
        if (Path(d) / "results.jsonl").is_file():
            files.append(Path(d) / "results.jsonl")
        elif Path(d).is_dir():
            for runner, p in sorted(latest_attempts(d).items()):
                files.append(p / "results.jsonl")
                found.add(runner)
    absent = [r for r in expected if r not in found]
    rs = records(files)
    name = next((str(r["lib"]) for r in rs if r.get("lib")), "decoder")
    if not rs and not absent:
        sys.exit("ab.py: no record of sides base and pr")
    cells, missing, pixels = analyse(rs)
    sys.stdout.write(markdown(cells, missing, pixels, absent, sha, run_url, name, machines(rs)) + "\n")
    if out_json:
        with open(out_json, "w") as f:
            json.dump({"cells": [{"cell": list(k), **c} for k, c in cells.items()],
                       "missing": [{"cell": list(k), "why": w, "fails_on_pr": b} for k, w, b in missing]}, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
