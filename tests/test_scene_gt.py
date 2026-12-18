import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from rolls.common import read_json
from rolls.data.transforms import Grid
from rolls.multiframe.rays import traversed
from tools.download import trainval_archives
from tools.multiframe_fixture import create
from tools.render_scene_gt import project, run


class SceneExport(unittest.TestCase):
    def test_shard_names(self):
        self.assertEqual(list(trainval_archives([2], True)), [
            "v1.0-trainval_meta.tgz", "v1.0-trainval02_blobs_lidar.tgz", "v1.0-trainval02_blobs_radar.tgz"])
        self.assertEqual(list(trainval_archives([10], False))[-1], "v1.0-trainval10_keyframes.tgz")

    def test_projection(self):
        grid = np.array([[[255, 255], [0, 255]], [[5, 2], [3, 0]]], np.uint8)
        np.testing.assert_array_equal(project(grid), [[3, 2], [0, 6]])

    @unittest.skipUnless(os.getenv("ROLLS_RAY_LIB"), "optional C++ backend")
    def test_native_rays_equal_numpy(self):
        rng = np.random.default_rng(194)
        grid = Grid([-3, -1, -2], [26, 17, 10], .4)
        for _ in range(12):
            o = rng.uniform(-4, 4, 3)
            rays = rng.normal(0, 5, (430, 3))
            fast = traversed(o, rays, grid)
            with patch.dict(os.environ, ROLLS_RAY_LIB=""):
                np.testing.assert_array_equal(fast, traversed(o, rays, grid))

    @unittest.skipUnless(importlib.util.find_spec("nuscenes"), "install requirements-multiframe.txt")
    def test_round_trip(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            create(root)
            cmd = [sys.executable, "-m", "tools.scene_gt", "--root", str(root), "--segroot", str(root),
                   "--out", str(root/"export")]
            subprocess.run(cmd, check=True, capture_output=True)
            run(root/"export", root/"views")
            result = read_json(root/"views/report.json")
            self.assertEqual(result["totals"]["targets"], 3)
            self.assertEqual(result["totals"]["sources"], 5)
            self.assertTrue((root/"views/scene-0001/002.png").is_file())
            check = subprocess.run(cmd+["--radius", "0"], capture_output=True, text=True)
            self.assertNotEqual(check.returncode, 0)
            self.assertIn("Different inputs", check.stderr)
            path = root/"export/scene-0001/scene-0001.npz"
            path.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "Corrupt archive"):
                run(root/"export", root/"other")
