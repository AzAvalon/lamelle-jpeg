#!/bin/bash
# Writes the test files of more than 8 bits a sample, and the lossless files of 2 to 8 bits
# (tests/data/wide), from a generated 16-bit picture, with libjpeg-turbo's
# cjpeg, then their golden hashes (golden.txt: the FNV-1a 64 of djpeg's output, samples as
# little-endian u16 above 8 bits).
# Usage: tools/make-wide.sh <libjpeg-turbo build dir with cjpeg-static and djpeg-static>
set -euo pipefail
LJT=$1
OUT=$(dirname "$0")/../tests/data/wide
WORK=$(mktemp -d "${TMPDIR:-$HOME}/wide.XXXX")
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$OUT"
rm -f "$OUT"/*.jpg
python3 "$(dirname "$0")/synthetic_pictures.py" --deep "$WORK"
cj() { "$LJT/cjpeg-static" "$@"; }
deep=$WORK/deep.ppm
small=$WORK/small.ppm
# 12-bit DCT: every upsampling, progressive, arithmetic, restarts, RGB-coded, gray
p12() { cj -precision 12 "$@"; }
p12 -quality 90 -sample 1x1 "$deep" > "$OUT/dct12-444.jpg"
p12 -quality 85 -sample 2x2 "$deep" > "$OUT/dct12-420.jpg"
p12 -quality 85 -sample 2x1 "$deep" > "$OUT/dct12-422.jpg"
p12 -quality 85 -sample 1x2 "$deep" > "$OUT/dct12-440.jpg"
p12 -quality 85 -sample 4x1 "$deep" > "$OUT/dct12-411.jpg"
p12 -quality 75 -sample 2x2 -progressive "$deep" > "$OUT/dct12-420-progressive.jpg"
p12 -quality 75 -sample 1x1 -arithmetic "$deep" > "$OUT/dct12-444-arithmetic.jpg"
p12 -quality 75 -sample 2x2 -progressive -arithmetic "$deep" > "$OUT/dct12-420-progressive-arithmetic.jpg"
p12 -quality 80 -sample 2x2 -restart 1B "$deep" > "$OUT/dct12-420-restart-every-mcu.jpg"
p12 -quality 100 -sample 1x1 "$deep" > "$OUT/dct12-444-q100.jpg"
p12 -quality 95 -rgb "$deep" > "$OUT/dct12-rgb.jpg"
p12 -quality 90 -grayscale "$deep" > "$OUT/dct12-gray.jpg"
p12 -quality 90 -grayscale -progressive "$deep" > "$OUT/dct12-gray-progressive.jpg"
# Lossless: every precision with a predictor each, all predictors at 8, 12 and 16 bits, point
# transforms, restarts, gray
for p in $(seq 2 16); do
  psv=$(( (p % 7) + 1 ))
  cj -precision "$p" -lossless "$psv" "$small" > "$OUT/lossless-p$p-psv$psv.jpg"
done
for p in 8 12 16; do
  for psv in 1 2 3 4 5 6 7; do
    [ -e "$OUT/lossless-p$p-psv$psv.jpg" ] || cj -precision "$p" -lossless "$psv" "$small" > "$OUT/lossless-p$p-psv$psv.jpg"
  done
done
cj -precision 16 -lossless 1,3 "$small" > "$OUT/lossless-p16-psv1-pt3.jpg"
cj -precision 12 -lossless 6,2 "$small" > "$OUT/lossless-p12-psv6-pt2.jpg"
cj -precision 7 -lossless 4,1 "$small" > "$OUT/lossless-p7-psv4-pt1.jpg"
cj -precision 16 -lossless 7 -restart 2 "$small" > "$OUT/lossless-p16-psv7-restart.jpg"
cj -precision 12 -lossless 1 -grayscale "$small" > "$OUT/lossless-p12-gray.jpg"
cj -precision 16 -lossless 5 -grayscale "$small" > "$OUT/lossless-p16-gray.jpg"
python3 "$(dirname "$0")/synthetic_pictures.py" --golden-wide "$LJT/djpeg-static" "$OUT" > "$OUT/golden.txt"
