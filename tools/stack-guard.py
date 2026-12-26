#!/usr/bin/env python3
"""Fails if a 32- or 64-byte vector may cross a cache line, hence a page, on the stack.

    stack-guard.py [--avx512] FILE [FUNCTIONS]

FILE is an x86-64 library (.rlib) or program, FUNCTIONS a regular expression of the functions to
check (all by default). With `--avx512`, it also fails if no function has 64-byte vectors: FILE then
lacks the AVX-512 kernels. Reads the instructions only, nothing is run or timed.

The ABI aligns the stack to 16 bytes. A function that keeps wider vectors there must align its
frame itself (`and $-32,%rsp`), or the place of these vectors depends on what the callers and the
libraries put on the stack before: at some places, a vector crosses a page and each access to it
costs many cycles. Vectors read through a pointer to the stack (`lea`) are not seen.
"""

import re
import subprocess
import sys

WIDTH = {"xmm": 16, "ymm": 32, "zmm": 64}


BYTES = {"b": 1, "w": 2, "d": 4, "q": 8}


def width(op, args):
    """Bytes that an instruction with a memory operand reads or writes, as far as it matters:
    16 stands for 16 or less."""
    if "{1to" in args or re.match(r"v?p?broadcast(?![fi]\d)", op):
        return 16
    if part := re.match(r"v(?:insert|extract|broadcast)[fi](\d+)(?:x(\d))?", op):
        return int(part[1]) * int(part[2] or 1) // 8
    size = max((WIDTH[it] for it in re.findall(r"%([xyz]mm)\d", args)), default=0)
    # from lanes of one size to another (vpmovzxbw, vpmovwb), the memory has the smaller ones
    if part := re.match(r"vpmov(?:[sz]x|us|s)?([bwdq])([bwdq])$", op):
        lanes = [BYTES[it] for it in part.groups()]
        size = size * min(lanes) // max(lanes)
    return size


NUMBER = r"(-?)(?:0x([0-9a-f]+))?"


def faults(code):
    """The accesses of a function to its stack that may cross a cache line."""
    # the registers that point to the stack: `at` more than a multiple of `aligned`
    known = {"rsp": (16, 8)}
    found = []
    for op, args in code:
        aligned, at = known["rsp"]
        if op == "push":
            known["rsp"] = aligned, at - 8
        elif op in ("sub", "add") and (size := re.fullmatch(r"\$0x([0-9a-f]+),%rsp", args)):
            known["rsp"] = aligned, at + int(size[1], 16) * (1 if op == "add" else -1)
        elif op == "and" and (mask := re.fullmatch(r"\$0x(f{9,}[0-9a-f]+),%rsp", args)):
            known["rsp"] = 2**64 - int(mask[1], 16), 0
        elif op == "mov" and args == "%rsp,%rbp":
            known["rbp"] = known["rsp"]
        elif op == "lea" and (place := re.fullmatch(NUMBER + r"\(%rsp\),%rbp", args)):
            known["rbp"] = aligned, at + int(place[1] + (place[2] or "0"), 16)
        elif op.startswith(("mov", "lea", "xor")) and args.endswith(",%rbp"):
            known.pop("rbp", None)  # not a frame pointer (a `pop` ends one path, others follow)
        elif not op.startswith(("lea", "nop")) and (
            place := re.search(NUMBER + r"\(%(rsp|rbp)[,)]", args)
        ):
            size = width(op, args)
            if size > 16 and place[3] in known:
                aligned, at = known[place[3]]
                if aligned < size or (at + int(place[1] + (place[2] or "0"), 16)) % size:
                    found.append(f"{op} {args}")
    return found


def main():
    args = [it for it in sys.argv[1:] if it != "--avx512"]
    path, only = args[0], re.compile(args[1] if len(args) > 1 else "")
    # No check of the exit status: a .rlib also has metadata, which objdump does not know.
    listing = subprocess.run(
        ["objdump", "-d", "--no-show-raw-insn", path], stdout=subprocess.PIPE, text=True
    ).stdout
    functions = {}
    for line in listing.splitlines():
        if name := re.match(r"[0-9a-f]+ <(.*)>:$", line):
            code = functions.setdefault(name[1], []) if only.search(name[1]) else []
        elif parts := re.match(r"\s+[0-9a-f]+:\t(\S+)\s*([^#]*)", line):
            code.append((parts[1], parts[2].strip()))
    wide = {name: code for name, code in functions.items() if any("%ymm" in a or "%zmm" in a for _, a in code)}
    if not wide:
        sys.exit(f"{path}: no function with 32-byte vectors, nothing was checked")
    if "--avx512" in sys.argv and not any("%zmm" in a for code in wide.values() for _, a in code):
        sys.exit(f"{path}: no function with 64-byte vectors, the AVX-512 kernels were not checked")
    bad = {name: found for name, code in wide.items() if (found := faults(code))}
    for name, found in bad.items():
        print(f"{name}: {len(found)} unaligned vector accesses to the stack, first: {found[0]}")
    print(f"{path}: {len(wide)} functions with 32- or 64-byte vectors, {len(bad)} may cross a cache line")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
