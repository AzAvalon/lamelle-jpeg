"""Tests of stack-guard.py (`make rules` runs them)."""

import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("guard", Path(__file__).with_name("stack-guard.py"))
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


def faults(*code):
    return guard.faults([tuple(line.split(maxsplit=1)) for line in code])


class Faults(unittest.TestCase):
    def test_an_aligned_frame(self):
        frame = ["push %rbp", "mov %rsp,%rbp", "and $0xffffffffffffffc0,%rsp", "sub $0x80,%rsp"]
        self.assertEqual(faults(*frame, "vmovdqa64 %zmm0,0x40(%rsp)", "vmovdqa %ymm0,0x20(%rsp)"), [])
        self.assertEqual(len(faults(*frame, "vmovdqu64 %zmm0,0x20(%rsp)")), 1)

    def test_a_frame_that_nothing_aligns(self):
        self.assertEqual(len(faults("sub $0x48,%rsp", "vmovups %ymm0,0x20(%rsp)")), 1)
        self.assertEqual(faults("sub $0x48,%rsp", "vmovaps %xmm0,0x20(%rsp)"), [])

    def test_through_the_frame_pointer(self):
        frame = ["push %rbp", "mov %rsp,%rbp", "sub $0x40,%rsp"]
        self.assertEqual(len(faults(*frame, "vmovups %ymm0,-0x20(%rbp)")), 1)
        # it keeps the place from before the alignment
        aligned = [*frame, "and $0xffffffffffffffe0,%rsp"]
        self.assertEqual(len(faults(*aligned, "vmovups %ymm0,-0x20(%rbp)")), 1)

    def test_rbp_as_any_other_register(self):
        self.assertEqual(faults("push %rbp", "mov %rdi,%rbp", "vmovups %ymm0,-0x20(%rbp)"), [])


class Width(unittest.TestCase):
    def test_lanes_of_two_sizes(self):
        self.assertEqual(guard.width("vpmovzxbw", "0x20(%rsp),%zmm1"), 32)
        self.assertEqual(guard.width("vpmovwb", "%zmm1,0x20(%rsp)"), 32)
        self.assertEqual(guard.width("vpmovuswb", "%zmm1,0x20(%rsp)"), 32)
        self.assertEqual(guard.width("vpmovzxbd", "0x20(%rsp),%zmm1"), 16)
        self.assertEqual(guard.width("vpmovzxbw", "0x20(%rsp),%ymm1"), 16)

    def test_a_part_or_one_lane(self):
        self.assertEqual(guard.width("vbroadcasti64x4", "0x20(%rsp),%zmm1"), 32)
        self.assertEqual(guard.width("vbroadcasti128", "0x20(%rsp),%ymm1"), 16)
        self.assertEqual(guard.width("vextracti128", "$0x1,%ymm1,0x20(%rsp)"), 16)
        self.assertEqual(guard.width("vpbroadcastd", "0x20(%rsp),%zmm1"), 16)
        self.assertEqual(guard.width("vpaddd", "0x20(%rsp){1to16},%zmm1,%zmm2"), 16)


if __name__ == "__main__":
    unittest.main()
