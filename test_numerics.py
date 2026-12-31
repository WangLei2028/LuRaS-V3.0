"""Data-free regression checks. Run from the source directory after build.sh."""

import unittest
import numpy as np
from base import grid
from positions import layout
from transfer import partitions
from native import operator
from deblend import fit_increments
from model import estimate
from updc3sb import Operator
from restore import rlseq


class NumericalTests(unittest.TestCase):
    def test_partition_conservation(self):
        for tag, points in layout.items():
            xy = np.asarray(points, dtype=float)

            def total(split):
                op, _ = operator(
                    partitions(tag, xy, split), np.eye(2), np.array([23.0, 23.0])
                )
                return op.reshape(len(xy), -1, 47**2).sum(axis=1)

            np.testing.assert_allclose(total(1), total(2), atol=1.0e-10, rtol=0.0)

    def test_signed_changes(self):
        xy = np.asarray(layout["fold"], float)
        sky = grid(47).reshape(2, -1)

        def psf(x):
            return np.exp(-0.5 * np.sum(x * x, axis=0) / 1.4**2) / (2 * np.pi * 1.4**2)

        response = psf(sky[:, None] - xy.T[:, :, None]).T
        template = 35 + response @ np.array([2e4, 2e4, 7e3, 5e3])
        delta = np.array([-80.0, 80.0, 17.0, -3.0])
        observed = template + response @ delta
        star = (np.eye(2), np.zeros(2), np.eye(2))
        frame = (
            np.eye(2),
            np.array([23.0, 23.0]),
            observed,
            sky,
            observed + 2,
            star,
            psf,
            template,
        )
        result = fit_increments(frame, xy, partitions("fold", xy, 2), 0)
        np.testing.assert_allclose(result["W"], delta, atol=1.0e-8, rtol=0.0)
        self.assertGreater(np.linalg.eigvalsh(result["WC"]).min(), 0)

    def test_anchor_gauge(self):
        rng = np.random.default_rng(21)
        a = dict(
            ids=np.arange(5),
            F=rng.normal(size=(5, 2)),
            W=rng.normal(size=(20, 2)),
            WC=np.tile(np.eye(2), (20, 1, 1)),
            factor=np.ones(20),
            tm=np.arange(20),
            vid=np.arange(20),
            xy=np.eye(2),
        )
        shifted = dict(a, W=a["W"] + np.array([3.0, -4.0]))
        np.testing.assert_allclose(
            estimate(a)["flux"], estimate(shifted)["flux"], atol=1.0e-13
        )

    def test_rl_backfill(self):
        sci = np.zeros((9, 9))
        sci[3, 3] = -4.0
        _, image, _ = next(rlseq(sci, np.ones((1, 1)), 1.0, [1]))
        np.testing.assert_allclose(image, sci, atol=2.0e-8, rtol=0.0)

    def test_detector_adjoint(self):
        p = grid(151).reshape(2, -1, 1) + (np.arange(10) - 4.5) / 10
        r2 = p[0, :, :, None] ** 2 + p[1, :, None, :] ** 2
        prof = ((1 + r2 / 3.0**2) ** (-3.5)).mean((1, 2)).reshape(151, 151)
        phases = np.array([[u, v] for u in (49.6, 49.72) for v in (49.6, 49.72)])
        z = dict(
            P=np.stack([prof / prof.sum()] * 4),
            ctr=phases,
            X=np.ones((4, 100, 100)),
            A=np.stack([np.eye(2)] * 4),
            sig=np.array([1.0, 1.1, 1.0, 1.1]),
        )
        op = Operator(z, 3, 14)
        obs = op.obs + np.repeat(3 * op.sig, op.counts)
        delta = 3 * (op.sig - op.sig.min())
        x = op.drizzle(obs)
        expected, error = op.check(x, obs, delta)
        self.assertLess(error, 1.0e-8)
        op.iterate(x, obs, delta, 1)
        np.testing.assert_allclose(x, expected, rtol=1.0e-10, atol=1.0e-11)


if __name__ == "__main__":
    unittest.main(verbosity=2)
