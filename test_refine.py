"""Data-free V3 checks for orthogonality, flux conservation and the layout bank."""

import unittest
import numpy as np
from contrast import modes, modify, gls
from masks import bank
from positions import layout


class DifferentialTests(unittest.TestCase):
    def test_mode_update(self):
        rng = np.random.default_rng(64)
        for tag in ("fold", "cusp"):
            W, sky, defs, group, rect = bank(tag, np.array(layout[tag], float))
            self.assertEqual(len(defs), 102)
            Q = modes(group)
            old = rng.normal(size=(36, 4))
            target = rng.normal(size=(36, Q.shape[1]))
            result = modify(old, target, Q)
            np.testing.assert_allclose(result.sum(1), old.sum(1), atol=1e-12)
            np.testing.assert_allclose(result.mean(0), old.mean(0), atol=1e-12)
            np.testing.assert_allclose(
                (result - result.mean(0)) @ Q, target - target.mean(0), atol=1e-12
            )

    def test_signed_apertures(self):
        P = np.eye(4)
        E = np.array([-2.0, 3.0, 0.0, 7.0])
        T = np.array([1.0, 1.0, 4.0, 5.0])
        x, c, n, err = gls(np.column_stack([P, E, T]), np.eye(4))
        self.assertEqual(n, 2)
        np.testing.assert_allclose(x, E - T, atol=1.0e-12)


if __name__ == "__main__":
    unittest.main()
