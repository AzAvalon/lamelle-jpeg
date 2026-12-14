#!/bin/bash
# Writes the test files of crops passing over restart intervals (tests/data/crop): a picture
# 1001 x 50, wider than a batch of MCUs several times over (63 MCUs of 4:2:0, 126 of 4:4:4 and of
# gray), coded with libjpeg-turbo's cjpeg with restart intervals of 3, 7 and two rows and one
# MCU, so that intervals cross the batches and the rows.
# Usage: tools/make-crop.sh <libjpeg-turbo build dir with cjpeg-static>
set -euo pipefail
LJT=$1
OUT=$(dirname "$0")/../tests/data/crop
WORK=$(mktemp -d "${TMPDIR:-$HOME}/crop.XXXX")
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$OUT"
rm -f "$OUT"/*.jpg
python3 "$(dirname "$0")/synthetic_pictures.py" --wide "$WORK"
cj() { "$LJT/cjpeg-static" "$@"; }
src=$WORK/wide.ppm
cj -quality 80 -sample 2x2 -restart 3B "$src" > "$OUT/wide-420-restart-3.jpg"
cj -quality 80 -sample 2x2 -restart 7B "$src" > "$OUT/wide-420-restart-7.jpg"
cj -quality 80 -sample 2x2 -restart 127B "$src" > "$OUT/wide-420-restart-127.jpg"
cj -quality 80 -sample 1x1 -restart 7B "$src" > "$OUT/wide-444-restart-7.jpg"
cj -quality 80 -grayscale -restart 253B "$src" > "$OUT/wide-gray-restart-253.jpg"
