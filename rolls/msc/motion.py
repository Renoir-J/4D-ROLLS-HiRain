"""MSC motion primitives. T_ab maps coordinates from b into a."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.integrate import cumulative_trapezoid


def calibration(folder):
    def matrix(sensor):
        text = (folder / f'CALIBRATION_CAMERA_{sensor}.txt').read_text()
        if sensor == 'IMU':
            lines = text.split('T_ci:  (imu0 to cam0):')[1].strip().splitlines()[:4]
            m = np.loadtxt([s.replace('[', '').replace(']', '') for s in lines])
        else:
            lines = text.splitlines()
            m = np.eye(4)
            m[:3, :3] = np.loadtxt(lines[4:7])
            m[:3, 3] = np.fromstring(lines[10], sep=' ')
        r = m[:3, :3]
        if (not np.isfinite(m).all() or not np.allclose(r.T @ r, np.eye(3), atol=1e-5)
                or np.linalg.det(r) < 0 or not np.allclose(m[3], [0, 0, 0, 1])):
            raise ValueError(f'Invalid {sensor} extrinsic in {folder}')
        return m

    cl, ci, cr = map(matrix, ('LIDAR', 'IMU', 'RADAR'))
    # MSC PCD forward is +Z. Resolve the rear-facing planar calibration
    # branch while preserving a proper rotation and the x-z plane projection.
    flipped = cr[2, 2] < -0.9 and cr[2, 3] < 0 and cr[0, 0] < -0.9
    if flipped:
        cr[:3, [0, 2, 3]] *= -1
    il, lr = np.linalg.solve(ci, cl), np.linalg.solve(cl, cr)
    if lr[0, 2] < .9 or lr[0, 3] < 0 or lr[2, 3] > 0 or il[0, 0] < .9:
        raise ValueError(f'Unexpected MSC coordinate axes in {folder}')
    return il, lr, bool(flipped)


def nav(path):
    a = np.loadtxt(path)
    t = a[:, 1].astype(np.int64) * 10**9 + a[:, 2].astype(np.int64)
    if len(t) < 2 or np.any(np.diff(t) <= 0) or not np.isfinite(a).all():
        raise ValueError(f'Invalid navigation stream {path}')
    return t, a[:, 3:]


class CoverageError(ValueError):
    pass


class Trajectory:
    def __init__(self, folder, il):
        t, imu = nav(folder / 'IMU.txt')
        self.il = il
        self.t = t
        speeds = []
        bad = np.diff(t) > 50_000_000
        for side in ('LEFT', 'RIGHT'):
            tw, w = nav(folder / f'WHEEL_{side}.txt')
            # Interpolate only within the common time support. Reject scans
            # spanning a dropout or implausible wheel speed, even at an edge.
            v = w[:, 0]
            j = np.searchsorted(tw, t).clip(1, len(tw)-1)
            invalid = (t < tw[0]) | (t > tw[-1]) | (tw[j] - tw[j-1] > 50_000_000)
            invalid |= (np.abs(v[j]) > 40) | (np.abs(v[j-1]) > 40)
            bad |= invalid[:-1] | invalid[1:]
            speeds.append(np.interp(t - t[0], tw - t[0], v))
        self.errors = np.r_[0, np.cumsum(bad)]
        self.q = Rotation.from_quat(imu[:, 6:10]).as_quat()
        direction = Rotation.from_quat(self.q).as_matrix()[:, :, 0]
        self.pos = cumulative_trapezoid(direction * np.mean(speeds, axis=0)[:, None],
                                        (t - t[0]) * 1e-9, axis=0, initial=0)

    def pose(self, times):
        if times.min() < self.t[0] or times.max() > self.t[-1]:
            raise CoverageError('navigation boundary')
        lo = np.searchsorted(self.t, times.min(), side='right') - 1
        hi = np.searchsorted(self.t, times.max())
        if self.errors[hi] != self.errors[lo]:
            raise CoverageError('navigation gap or wheel outlier')
        j = np.searchsorted(self.t, times).clip(1, len(self.t)-1)
        a = ((times-self.t[j-1]) / (self.t[j]-self.t[j-1]))[:, None]
        q0, q1 = self.q[j-1], self.q[j]
        q1[np.sum(q0*q1, axis=1) < 0] *= -1
        r = Rotation.from_quat((1-a)*q0 + a*q1).as_matrix()
        p = (1-a)*self.pos[j-1] + a*self.pos[j]
        return r @ self.il[:3, :3], p + r @ self.il[:3, 3]

    def relative(self, start, offsets, target):
        # Cast uint32 before adding epoch ns. The last pose is the Radar time.
        times = np.r_[offsets.astype(np.int64)+start, np.int64(target)]
        r, p = self.pose(times)
        inv = np.linalg.inv(r[-1])
        return np.concatenate((inv @ r[:-1], ((p[:-1]-p[-1]) @ inv.T)[:, :, None]), axis=2)
