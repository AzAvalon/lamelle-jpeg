"""The pictures of tools/make-synthetic.sh, and its helpers.

  synthetic_pictures.py <dir>                          writes pattern.ppm and odd.ppm
  synthetic_pictures.py --truncate-scans N <in> <out>  keeps the first N scans of a progressive file
  synthetic_pictures.py --golden <djpeg> <dir>         prints the golden hashes of every file
  synthetic_pictures.py --deep <dir>                    writes deep.ppm and small.ppm, 16 bits a sample
  synthetic_pictures.py --golden-wide <djpeg> <dir>     the golden hashes of the files of more
                                                        than 8 bits (samples little-endian)
  synthetic_pictures.py --wide <dir>                    writes wide.ppm, 1001 x 50 (tools/make-crop.sh)
"""
import math
import os
import subprocess
import sys


def picture(width, height, seed):
    """Gradients, sharp edges, fine lines and noise: every kind of block."""
    state = seed
    rows = bytearray()
    for y in range(height):
        for x in range(width):
            state = (state * 1103515245 + 12345) & 0x7FFFFFFF
            noise = (state >> 16) % 23 - 11
            r = int(127 + 120 * math.sin(x / 17.0) * math.cos(y / 23.0))
            g = (x * 255) // max(1, width - 1)
            b = 230 if (x // 16 + y // 16) % 2 else 25
            if (x + y) % 7 == 0:
                g = 255 - g
            if x > width * 2 // 3 and y > height // 2:
                r, g, b = r + noise * 4, g + noise * 4, b + noise * 4
            rows += bytes(max(0, min(255, v)) for v in (r, g, b))
    return rows


def write_ppm(path, width, height, pixels):
    with open(path, "wb") as f:
        f.write(b"P6\n%d %d\n255\n" % (width, height))
        f.write(pixels)


def write_deep_ppm(path, width, height, seed):
    """The picture with 16-bit samples: its 8 bits, and noise in the low 8 bits."""
    pixels, state = picture(width, height, seed), seed
    deep = bytearray()
    for v in pixels:
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        deep += ((v << 8) | (state >> 16) & 0xFF).to_bytes(2, "big")
    with open(path, "wb") as f:
        f.write(b"P6\n%d %d\n65535\n" % (width, height))
        f.write(deep)


def truncate_scans(src, dst, keep):
    """Copies `src` up to the SOS marker of scan `keep + 1`, then ends it with EOI."""
    data = open(src, "rb").read()
    scans, i = 0, 2
    while i < len(data) - 1:
        if data[i] != 0xFF or data[i + 1] in (0x00, 0xFF) or 0xD0 <= data[i + 1] <= 0xD7:
            i += 1
            continue
        if data[i + 1] == 0xDA:
            scans += 1
            if scans == keep + 1:
                break
        if data[i + 1] in (0xD8, 0xD9):
            i += 2
            continue
        length = data[i + 2] << 8 | data[i + 3]
        i += 2 + length if data[i + 1] != 0xDA else 2 + length
    open(dst, "wb").write(data[:i] + b"\xff\xd9")


def fnv(data):
    h = 0xCBF29CE484222325
    for byte in data:
        h = ((h ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def pnm_pixels(data):
    """The pixels of a binary PPM or PGM, after its header."""
    fields, i = [], 0
    while len(fields) < 4:
        while data[i:i + 1].isspace():
            i += 1
        j = i
        while not data[j:j + 1].isspace():
            j += 1
        fields.append(data[i:j])
        i = j
    return data[i + 1:]


def golden(djpeg, directory):
    print("# file format eighths fnv1a64 (libjpeg-turbo's djpeg; tools/make-synthetic.sh)")
    for name in sorted(os.listdir(directory)):
        if not name.endswith(".jpg"):
            continue
        path = os.path.join(directory, name)
        lossless = "lossless" in name
        for fmt, flag in (("rgb", "-rgb"), ("gray", "-grayscale")):
            for eighths in ([8] if lossless else range(1, 9)):
                cmd = [djpeg, flag, "-pnm", path]
                if eighths != 8:
                    cmd[1:1] = ["-scale", "%d/8" % eighths]
                run = subprocess.run(cmd, capture_output=True)
                if run.returncode != 0:
                    continue
                print("%s %s %d %016x" % (name, fmt, eighths, fnv(pnm_pixels(run.stdout))))

def golden_wide(djpeg, directory):
    print("# file format eighths fnv1a64 of u16 LE samples (libjpeg-turbo's djpeg; tools/make-wide.sh)")
    for name in sorted(os.listdir(directory)):
        if not name.endswith(".jpg"):
            continue
        path = os.path.join(directory, name)
        for fmt, flag in (("rgb", "-rgb"), ("gray", "-grayscale")):
            run = subprocess.run([djpeg, flag, "-pnm", path], capture_output=True)
            if run.returncode != 0:
                continue
            header = run.stdout[:64].split()
            pixels = pnm_pixels(run.stdout)
            if int(header[3]) > 255:
                # big-endian 16-bit samples, hashed little-endian as the decoder gives them
                pixels = bytes(b for i in range(0, len(pixels), 2) for b in (pixels[i + 1], pixels[i]))
            print("%s %s 8 %016x" % (name, fmt, fnv(pixels)))


if __name__ == "__main__":
    if sys.argv[1] == "--truncate-scans":
        truncate_scans(sys.argv[3], sys.argv[4], int(sys.argv[2]))
    elif sys.argv[1] == "--golden":
        golden(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "--golden-wide":
        golden_wide(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "--deep":
        write_deep_ppm(os.path.join(sys.argv[2], "deep.ppm"), 67, 45, 11)
        write_deep_ppm(os.path.join(sys.argv[2], "small.ppm"), 29, 19, 5)
    elif sys.argv[1] == "--wide":
        write_ppm(os.path.join(sys.argv[2], "wide.ppm"), 1001, 50, picture(1001, 50, 13))
    else:
        write_ppm(os.path.join(sys.argv[1], "pattern.ppm"), 256, 192, picture(256, 192, 7))
        write_ppm(os.path.join(sys.argv[1], "odd.ppm"), 67, 45, picture(67, 45, 11))
