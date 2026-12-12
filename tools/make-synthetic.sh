#!/bin/bash
# Writes the synthetic test files of lamelle-jpeg (tests/data/synthetic) from
# two generated pictures, with libjpeg-turbo's cjpeg and jpegtran, then their golden hashes
# (golden.txt: the FNV-1a 64 of djpeg's output, per file, format and scale).
# Usage: tools/make-synthetic.sh <libjpeg-turbo build dir with cjpeg-static, djpeg-static, jpegtran-static>
set -euo pipefail
LJT=$1
OUT=$(dirname "$0")/../tests/data/synthetic
WORK=$(mktemp -d "${TMPDIR:-$HOME}/synthetic.XXXX")
trap 'rm -rf "$WORK"' EXIT
python3 "$(dirname "$0")/synthetic_pictures.py" "$WORK"
cj() { "$LJT/cjpeg-static" "$@"; }
for pic in pattern odd; do
  src=$WORK/$pic.ppm
  cj -quality 90 -sample 1x1 "$src" > "$OUT/$pic-444.jpg"
  cj -quality 85 -sample 2x2 "$src" > "$OUT/$pic-420.jpg"
  cj -quality 85 -sample 2x1 "$src" > "$OUT/$pic-422.jpg"
  cj -quality 85 -sample 1x2 "$src" > "$OUT/$pic-440.jpg"
  cj -quality 85 -sample 4x1 "$src" > "$OUT/$pic-411.jpg"
  cj -quality 75 -sample 2x2 -progressive "$src" > "$OUT/$pic-420-progressive.jpg"
  cj -quality 75 -sample 1x1 -arithmetic "$src" > "$OUT/$pic-444-arithmetic.jpg"
  cj -quality 75 -sample 2x2 -progressive -arithmetic "$src" > "$OUT/$pic-420-progressive-arithmetic.jpg"
  cj -quality 80 -sample 2x2 -restart 1B "$src" > "$OUT/$pic-420-restart-every-mcu.jpg"
  cj -quality 80 -sample 1x1 -restart 1 "$src" > "$OUT/$pic-444-restart-every-row.jpg"
  cj -quality 95 -rgb "$src" > "$OUT/$pic-rgb.jpg"
  cj -quality 90 -grayscale "$src" > "$OUT/$pic-gray.jpg"
  cj -quality 90 -grayscale -progressive "$src" > "$OUT/$pic-gray-progressive.jpg"
  cj -quality 30 -sample 2x2 -optimize "$src" > "$OUT/$pic-420-q30-optimized.jpg"
  cj -quality 100 -sample 1x1 "$src" > "$OUT/$pic-444-q100.jpg"
  cj -lossless 1 "$src" > "$OUT/$pic-lossless-1.jpg"
  cj -lossless 7 -grayscale "$src" > "$OUT/$pic-gray-lossless-7.jpg"
  # The first scans only of a progressive file: block smoothing estimates the rest.
  "$LJT/jpegtran-static" -copy none "$OUT/$pic-420-progressive.jpg" > "$WORK/full.jpg"
  python3 "$(dirname "$0")/synthetic_pictures.py" --truncate-scans 3 "$WORK/full.jpg" "$OUT/$pic-420-progressive-3-scans.jpg"
done
python3 "$(dirname "$0")/synthetic_pictures.py" --golden "$LJT/djpeg-static" "$OUT" > "$OUT/golden.txt"
