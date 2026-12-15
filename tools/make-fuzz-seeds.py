"""Writes the fuzz seeds of lamelle-jpeg from its synthetic test files (up to 64 KiB each), in
the layout of each target (fuzz/README.md).

  python3 tools/make-fuzz-seeds.py
"""
import os
import struct

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SYNTHETIC = os.path.join(ROOT, "tests", "data", "synthetic")
WIDE = os.path.join(ROOT, "tests", "data", "wide")
SEEDS = os.path.join(ROOT, "fuzz", "seeds")


def split_tables(data):
    tables, image, at = bytearray(b"\xff\xd8"), bytearray(b"\xff\xd8"), 2
    while at + 4 <= len(data):
        marker, length = data[at + 1], struct.unpack(">H", data[at + 2:at + 4])[0]
        if marker == 0xDA:
            image += data[at:]
            break
        (tables if marker in (0xC4, 0xDB) else image).extend(data[at:at + 2 + length])
        at += 2 + length
    return bytes(tables + b"\xff\xd9"), bytes(image)


def write(target, name, seed):
    os.makedirs(os.path.join(SEEDS, target), exist_ok=True)
    open(os.path.join(SEEDS, target, name), "wb").write(seed)


for name in sorted(os.listdir(SYNTHETIC)):
    if not name.endswith(".jpg"):
        continue
    data = open(os.path.join(SYNTHETIC, name), "rb").read()
    if len(data) > 65536 - 8:
        continue
    stem = name[:-4]
    # RGB at full size, and gray at 3/8 with RGB-coded components.
    for mode, suffix in ((0x1C, "rgb"), (0x2A, "gray-3-8")):
        # `differential` takes the seeds of `decode` (same layout).
        open(os.path.join(SEEDS, "decode", "%s-%s" % (stem, suffix)), "wb").write(bytes([mode]) + data)
    tables, image = split_tables(data)
    seed = bytes([0x1C]) + struct.pack("<H", len(tables)) + tables + image
    open(os.path.join(SEEDS, "tables", stem), "wb").write(seed)
    write("header", stem, bytes([0x1C]) + data)
    if stem.startswith("odd-"):
        # the planes of the components (colour transform 3)
        write("decode", "%s-planes" % stem, bytes([0x7C]) + data)
    # crops: the middle in RGB at full size, the right and bottom edges in gray at 3/8
    write("crop", "%s-rgb" % stem, bytes([0x1C, 85, 85, 85, 85]) + data)
    write("crop", "%s-gray-3-8" % stem, bytes([0x2A, 200, 160, 255, 255]) + data)

# 12-bit and lossless files: RGB strict, and gray lenient (mode bit 7) for every other one.
for nth, name in enumerate(sorted(n for n in os.listdir(WIDE) if n.endswith(".jpg"))):
    data = open(os.path.join(WIDE, name), "rb").read()
    stem = name[:-4]
    write("decode", "%s-rgb" % stem, bytes([0x1C]) + data)
    if nth % 2:
        write("decode", "%s-gray-lenient" % stem, bytes([0x9E]) + data)
    write("header", stem, bytes([0x1C]) + data)
