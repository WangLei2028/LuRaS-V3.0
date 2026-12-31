"""Sufficient statistics for all fits. Rank by PSF peak only, in one independent visit tree."""

import numpy as np
from scipy.ndimage import spline_filter, map_coordinates
from base import grid
from scipy.linalg import cho_factor, cho_solve


def prepare(z, k):
    xy = z["xy"]
    n = len(xy)
    center = np.median(z["centers"], axis=0)
    # 0.5 pixel sky grid spanning the image, integrating static light per sky cell
    pts = grid(53).reshape(2, -1).T / 2
    pts = pts[np.linalg.norm(pts, axis=1) < 13.25]
    m = len(pts)
    H = np.zeros((3 * n + m + 1, 3 * n + m + 1))
    hw = []
    for i in range(k):
        c = spline_filter(z["psf"][i])
        sky = z["sky"][i]
        good = np.sum(sky**2, axis=1) < 11.5**2
        s = sky[good]

        def ps(x):
            return map_coordinates(
                c,
                ((s[:, None] - x[None]) * 4 + 108).transpose(2, 0, 1)[::-1],
                prefilter=False,
            )

        P = ps(xy)
        f = z["df"][i]
        y = z["data"][i, good] - P @ f
        grad = [
            (ps(xy + e) - ps(xy - e)) / 0.01 * (z["mu"] + f)[None, :]
            for e in np.eye(2) * 0.005
        ]
        M = np.column_stack([P, *grad, ps(pts), y]) / z["err"][i, good, None]
        # profile over one residual sky level per exposure
        w = 1 / z["err"][i, good]
        M -= np.outer(w, (w @ M) / (w @ w))
        hw.append(M)
    a = np.vstack(hw)
    H = a.T @ a
    return dict(H=H, pts=pts, center=center, xy=xy, mu=z["mu"], count=len(a), n=n)
