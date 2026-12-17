import unittest

import numpy as np

from rolls.eval.paired import scene_comparison


def record(a, b):
    return dict(scene_sc={"A": {"matrix": a}, "B": {"matrix": b}}, val_hash="val", frames=2,
                metrics={"full": {"threshold": {"matrix": (np.array(a) + b).tolist()}}})


class SceneTests(unittest.TestCase):
    def test_pool_counts_and_pair_indices(self):
        a = record([[10, 0], [8, 2]], [[10, 0], [0, 1]])
        b = record([[10, 0], [0, 10]], [[10, 0], [1, 0]])
        r = scene_comparison(a, b, draws=500)
        self.assertAlmostEqual(r["delta"], 7 / 11)
        self.assertEqual((r["improved"], r["declined"]), (1, 1))
        np.testing.assert_allclose(r["interval95"], [-1, .8])
        self.assertEqual(scene_comparison(a, a)["interval95"], [0, 0])
        self.assertEqual(r, scene_comparison(a, b, draws=500))

    def test_skip_empty_union(self):
        a = record([[1, 0], [0, 0]], [[0, 0], [1, 0]])
        b = record([[1, 0], [0, 0]], [[0, 0], [0, 1]])
        r = scene_comparison(a, b, draws=200)
        self.assertIsNone(r["by_scene"]["A"])
        self.assertEqual(r["undefined"], 1)
        self.assertLess(r["valid_draws"], 200)
        self.assertEqual(r["interval95"], [1, 1])

    def test_reject_mixed_evidence(self):
        a = record([[10, 0], [8, 2]], [[10, 0], [0, 1]])
        b = record([[10, 0], [0, 1]], [[10, 0], [8, 2]])
        with self.assertRaises(ValueError):
            scene_comparison(a, b)
        with self.assertRaises(ValueError):
            scene_comparison(a, dict(a, val_hash="other"))
        bad = record([[10, 0], [8, 2]], [[10, 0], [0, 1]])
        bad["scene_sc"]["A"]["matrix"][0] = [9, 1]
        with self.assertRaises(ValueError):
            scene_comparison(a, bad)
