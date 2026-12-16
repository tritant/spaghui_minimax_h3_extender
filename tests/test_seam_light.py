"""Run directly on CPU with python tests/test_seam_light.py."""
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("seam_light", ROOT / "seam_light.py")
light = importlib.util.module_from_spec(spec)
spec.loader.exec_module(light)


class SeamLightTests(unittest.TestCase):
    def setUp(self):
        y, x = torch.meshgrid(torch.arange(96), torch.arange(144), indexing="ij")
        self.base = (.45 + .07 * torch.cos(x / 4) + .05 * torch.sin(y / 3))
        self.base = self.base.unsqueeze(-1).repeat(1, 1, 3)
        self.prev = self.base.repeat(4, 1, 1, 1)
        self.cur = self.base.repeat(18, 1, 1, 1)

    def test_opposite_spikes_with_matching_global_means(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            p, v = self.prev.to(dtype), self.cur.to(dtype)
            p0 = p.clone()
            for k, shift in enumerate((8, 6, 3, -2, -1)):
                v[k, :, :72] += shift / 255
                v[k, :, 72:] -= shift / 255
            ref = v.clone()
            self.assertIs(light.stabilize_seam(p, v), v)
            self.assertTrue(torch.equal(p, p0))
            self.assertTrue(torch.equal(v[12:], ref[12:]))
            self.assertLess(float((v[:5] - p[-1]).abs().mean()),
                            .3 * float((ref[:5] - p[-1]).abs().mean()))
            self.assertTrue(torch.isfinite(v).all())

    def test_opposite_tint_and_alpha(self):
        v = torch.cat([self.cur, torch.rand_like(self.cur[..., :1])], -1)
        before = v.clone()
        v[0, ..., 0] += .02
        v[0, ..., 2] -= .02
        light.stabilize_seam(self.prev, v)
        self.assertTrue(torch.equal(v[..., 3], before[..., 3]))
        self.assertLess(float((v[0] - before[0]).abs().mean()), .002)

    def test_clean_pan(self):
        p = torch.stack([self.base.roll(i, 1) for i in range(-4, 0)])
        v = torch.stack([self.base.roll(i, 1) for i in range(18)])
        original = v.clone()
        light.stabilize_seam(p, v)
        self.assertTrue(torch.equal(v, original))

    def test_clean_seam_short_input_ramp_and_cut(self):
        for v in (self.cur, self.cur[:0], self.cur[:12] + .02, self.cur + .35,
                  self.cur + torch.arange(1, 19)[:, None, None, None] * .01):
            original = v.clone()
            light.stabilize_seam(self.prev, v)
            self.assertTrue(torch.equal(v, original))

    def test_missing_opencv_preserves_global_result(self):
        v = self.cur.clone()
        v[0] += .025
        original = v.clone()
        with patch.dict(sys.modules, {"cv2": None}), self.assertLogs("seam_light", level="WARNING"):
            light.stabilize_seam(self.prev, v)
        self.assertTrue(torch.equal(v, original))


if __name__ == "__main__":
    unittest.main()
