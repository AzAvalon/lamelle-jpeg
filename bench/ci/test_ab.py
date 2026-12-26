"""Tests of ab.py (`make rules` runs them)."""

import json
import tempfile
import unittest
from pathlib import Path

import ab


def row(variant, rounds, slide="svs", **kw):
    r = {"lib": "lamelle-jpeg", "decoder": f"lamelle-jpeg@{variant}", "slide": slide,
         "scenario": "rgb x86_64", "variant": variant, "status": "ok", "mpix": 20.0,
         "rounds_ms": rounds, "pixels": "identical"}
    r.update(kw)
    return r


def write(path, rows):
    Path(path).mkdir(parents=True, exist_ok=True)
    (Path(path) / "results.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")


class Judge(unittest.TestCase):
    def test_noise_is_not_flagged(self):
        self.assertIsNone(ab.judge([1000, 1010, 990], [985, 1005, 995])["verdict"])

    def test_clear_slowdown_and_speedup(self):
        self.assertEqual(ab.judge([1000, 1010, 990], [800, 810, 790])["verdict"], "worse")
        self.assertEqual(ab.judge([800, 810, 790], [1000, 1010, 990])["verdict"], "better")

    def test_overlapping_ranges_are_not_flagged(self):
        self.assertIsNone(ab.judge([1000, 1000, 600], [800, 800, 1100])["verdict"])


class Report(unittest.TestCase):
    def test_sides_variants_and_second_pass_are_merged(self):
        with tempfile.TemporaryDirectory() as d:
            write(d, [row("base-simd", [25.0, 25.1]), row("base-simd.2", [25.0]),
                      row("pr-simd", [20.0, 20.1]), row("pr-simd.2", [20.0]),
                      row("lamelle", [1.0])])
            cells, missing, pixels = ab.analyse(ab.records([Path(d) / "results.jsonl"]))
        (k, c), = cells.items()
        self.assertEqual(k, ("svs", "rgb x86_64", "simd"))
        self.assertEqual(c["rounds"], (3, 3))
        self.assertEqual(c["verdict"], "better")
        self.assertEqual((missing, pixels), ([], []))

    def test_avx512_is_a_kernel_of_its_own_and_the_processors_are_named(self):
        with tempfile.TemporaryDirectory() as d:
            write(d, [row("base-simd", [20.0], cpu="A"), row("pr-simd", [20.0], cpu="A"),
                      row("base-avx512", [10.0], cpu="A"), row("pr-avx512", [10.0], cpu="A"),
                      row("base-simd", [30.0], scenario="rgb aarch64", cpu="B"),
                      row("pr-simd", [30.0], scenario="rgb aarch64", cpu="B")])
            rs = ab.records([Path(d) / "results.jsonl"])
        cells, missing, pixels = ab.analyse(rs)
        self.assertEqual(sorted(k[1:] for k in cells),
                         [("rgb aarch64", "simd"), ("rgb x86_64", "avx512"), ("rgb x86_64", "simd")])
        self.assertEqual({c["ratio"] for c in cells.values()}, {1.0})
        self.assertEqual((missing, pixels), ([], []))
        text = ab.markdown(cells, missing, pixels, cpus=ab.machines(rs))
        self.assertIn("Processors: rgb aarch64: B; rgb x86_64: A.", text)

    def test_broken_pixels_and_missing_runner(self):
        with tempfile.TemporaryDirectory() as d:
            write(Path(d) / "extra-5-1-bench-self-arm64",
                  [row("base-simd", [20.0, 20.1]), row("pr-simd", [20.0, 20.1], pixels="3 of 9 differ"),
                   row("base-scalar", [40.0]), row("pr-scalar", [], status="failed")])
            found = ab.latest_attempts(d)
            self.assertEqual(sorted(found), ["arm64"])
            cells, missing, pixels = ab.analyse(ab.records([found["arm64"] / "results.jsonl"]))
            text = ab.markdown(cells, missing, pixels, absent=["x86-64"], sha="a" * 40)
        self.assertTrue(text.startswith(ab.MARKER))
        self.assertIn("x86-64: no result", text)
        self.assertIn("Broken by the pull request", text)
        self.assertIn("3 of 9 differ", text)
        self.assertIn("pr: no result", text)

    def test_latest_attempt_wins(self):
        with tempfile.TemporaryDirectory() as d:
            for n in ("extra-5-1-bench-self-arm64", "extra-5-2-bench-self-arm64"):
                write(Path(d) / n, [row("base-simd", [1.0])])
            self.assertEqual(ab.latest_attempts(d)["arm64"].name, "extra-5-2-bench-self-arm64")

    def test_report_stays_under_the_limit(self):
        rows = []
        for i in range(3000):
            rows += [row("base-simd", [20.0, 20.1], slide=f"c{i}" * 8), row("pr-simd", [19.0, 19.1], slide=f"c{i}" * 8)]
        with tempfile.TemporaryDirectory() as d:
            write(d, rows)
            cells, missing, pixels = ab.analyse(ab.records([Path(d) / "results.jsonl"]))
        text = ab.markdown(cells, missing, pixels)
        self.assertLess(len(text), 65536)
        self.assertIn("more cells", text)


if __name__ == "__main__":
    unittest.main()
