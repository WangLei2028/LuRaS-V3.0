"""Reproject fixed subapertures to each detector and fit signed changes. No truth inputs."""

from pilot import *

from apertures import group
from scipy.linalg import cho_solve, cho_factor


def partitions(tag, xy, split):
    w = sectors(
        SimpleNamespace(n=153, cat={tag + "_rl": xy}), tag, np.zeros((1, 2)), 3
    )[0][0]
    ap = aperture(w, 3)
    if split == 1:
        return ap
    w, sky = ap
    # split the quadrants along their local axes, with every original area preserved
    g = group(tag, xy)
    rows = []
    for i, b in enumerate(w):
        if g and i // 4 in g["ids"]:
            u, v = np.array([g["ex"], g["eu"]]) @ sky
        else:
            u, v = sky
        ok = b > 1e-14

        def div(x):
            return np.searchsorted(
                np.linspace(x[ok].min(), x[ok].max(), split + 1)[1:-1], x, side="right"
            )

        sel = div(u) * split + div(v)
        rows.extend(
            b * (sel == j) for j in range(split**2) if b[sel == j].sum() > 0.000001
        )
    assert np.max(abs(np.sum(rows, 0) - w.sum(0))) < 1e-9
    return np.stack(rows), sky


def visit_frames(z, st, B):
    s = 3
    pix = grid(n).reshape(2, -1)
    g = grid(80 * s + 1) / s
    L = next_fast_len(160 * s + 1, real=True)
    U = rfftn(B, (L, L))
    sl0 = slice(120, 361)
    for i in range(len(z["vid"])):
        A = z["A"][i]
        c = z["ctr"][i] - 50 + m
        Y = z["X"][i, sl, sl].ravel()
        p = PSF(z["P"][i])
        sky = np.linalg.inv(A) @ (pix - (c - m)[:, None])
        var = z["sig"][i] ** 2 + z["factors"][i] * np.maximum(0, Y)
        star = stars(z, st, i, p)
        K = p(np.einsum("ij,jab->iab", A, g))
        T = irfftn(U * rfftn(K, (L, L)), (L, L))[sl0, sl0]
        t = map_coordinates(
            spline_filter(T), sky[::-1] * s + 120, order=3, prefilter=False
        )
        yield A, c, Y, sky, var, star, p, t
