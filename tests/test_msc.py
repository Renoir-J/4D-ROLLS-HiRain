import hashlib
import struct
import tempfile
import unittest
from pathlib import Path

import lzf
import numpy as np

from rolls.data.pcd import pcd
from rolls.data.transforms import Grid
from rolls.msc.deskew import groups, apply_poses, load, POSE
from rolls.msc.match import nearest
from rolls.msc.motion import Trajectory, CoverageError
from rolls.supervision.rays import pairs


class MSCTest(unittest.TestCase):
    def test_midpoint_limits_and_tie(self):
        m = 1_000_000
        lid = [(0, 'a'), (100*m, 'b'), (200*m, 'c'), (300*m, 'd')]
        rad = [(0, 'old'), (20*m, 'w'), (140*m, 'x'), (160*m, 'y'),
               (280*m, 'z'), (380*m+1, 'out')]
        result = list(nearest(lid, rad))
        self.assertEqual([(l, r, diff) for l, r, _, _, diff in result],
                         [('a','w',-30*m), ('b','x',-10*m), ('c','z',30*m)])

    def test_lzf_field_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp)/'test.pcd'
            data = np.ones(48, '<f4').tobytes() + np.arange(16, dtype='<u4').tobytes()
            body = lzf.compress(data)
            f.write_bytes(b'FIELDS x extra t\nSIZE 4 4 4\nTYPE F F U\nCOUNT 1 2 1\n'
                          b'POINTS 16\nDATA binary_compressed\n'
                          + struct.pack('<II', len(body), len(data)) + body)
            np.testing.assert_equal(pcd(f)['t'], np.arange(16))
            f.write_bytes(f.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                pcd(f)

    def test_reference_pose_and_bad_wheel(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            imu, wheel = [], []
            start = 1680409351000000000
            for j in range(15):
                prefix = f'{j} 1680409351 {j*10000000}'
                imu.append(f'{prefix} 0 0 0 0 0 0 0 0 0 {(-1)**j}')
                wheel.append(f'{prefix} {500 if j==13 else 10}')
            (root/'IMU.txt').write_text('\n'.join(imu))
            for side in ('LEFT','RIGHT'):
                (root/f'WHEEL_{side}.txt').write_text('\n'.join(wheel))
            tr = Trajectory(root, np.eye(4))
            mat = tr.relative(start, np.array([0, 45_000_000, 100_000_000], 'u4'),
                              start+40_000_000)
            np.testing.assert_allclose(mat[:, 0, 3], [-.4, .05, .6], atol=1e-9)
            for bad in [start-1, start+135_000_000]:
                with self.assertRaises(CoverageError):
                    tr.pose(np.array([start, bad]))

    def test_column_group_fallback_and_integrity(self):
        t = np.tile(np.arange(1024, dtype='<u4'), 128)
        zero = np.zeros(len(t), dtype='f4')
        fields = dict(x=zero+1, y=zero, z=zero, t=t, range=np.ones_like(t))
        fields['range'][1] = 0
        fields['x'][5] = np.nan
        for scattered in (False, True):
            if scattered:
                t[1024] = 7
            stamps, idx = groups(fields)
            self.assertEqual(idx is not None, scattered)
            poses = np.zeros(len(stamps), dtype=POSE)
            poses['ns'] = stamps
            poses['matrix'][:, :, :3] = [[0,-1,0],[1,0,0],[0,0,1]]
            poses['matrix'][:, 0, 3] = stamps
            with tempfile.TemporaryDirectory() as tmp:
                raw = poses.tobytes()
                (Path(tmp)/'poses').write_bytes(b'header'+raw)
                rec = dict(msc_poses=dict(path='poses', offset=6, sha256=hashlib.sha256(raw).hexdigest()))
                xyz, origins, keep = load(Path(tmp), rec, fields)
                np.testing.assert_equal(origins[:, 0], t[keep])
                np.testing.assert_equal(xyz[:, 0], t[keep])
                np.testing.assert_equal(xyz[:, 1], 1)
                self.assertEqual(len(xyz), len(t)-2)
                rec['msc_poses']['offset'] = 0
                with self.assertRaises(ValueError):
                    load(Path(tmp), rec, fields)

    def test_origin_drives_ray_direction(self):
        x = np.array([[2., 2., 2.], [3., 3., 3.]])
        o = np.array([[2., 1., 2.], [3., 3., 4.]])
        q, _ = pairs(x, o, Grid([0]*3, [100]*3, .05), .1)
        np.testing.assert_allclose(q[:,1]-q[:,0], [[0,.2,0],[0,0,-.2]], atol=1e-6)
        with self.assertRaises(ValueError):
            pairs(x, o[:1], Grid([0]*3, [100]*3, .05), .1)
