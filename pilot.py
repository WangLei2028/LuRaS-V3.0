"""Native-seeing pilot for the cusp counterimage fit."""

from native import *
from restore import commit
from scipy.fft import next_fast_len, rfftn, irfftn


def prepare_frames(z, st, v, s, tag):
    if s == 2:
        ap = aperture(v["W"], 1)
    else:
        M, e = sectors(
            SimpleNamespace(n=153, cat={tag + "_rl": v["xy"]}), tag, np.zeros((1, 2)), 3
        )
        assert e < 1.0e-8 and np.max(abs(M[0].sum(1) / 9 - v["W"].sum(1))) < 1.0e-8
        ap = aperture(M[0], 3)
    pix = grid(n).reshape(2, -1)
    g = grid(80 * s + 1) / s
    L = next_fast_len(160 * s + 1, real=True)
    frames = []
    for i in range(len(z["vid"])):
        A = z["A"][i]
        c = z["ctr"][i] - 50 + m
        Y = z["X"][i, sl, sl]
        p = PSF(z["P"][i])
        sky = np.linalg.inv(A) @ (pix - (c - m)[:, None])
        var = z["sig"][i] ** 2 + z["factors"][i] * np.maximum(0, Y.ravel())
        op, cs = operator(ap, A, c)
        star = stars(z, st, i, p)
        K = p(np.einsum("ij,jab->iab", A, g))
        frames.append(
            (rfftn(K, (L, L)), spline_filter(K, order=3), sky, op, star, Y, var)
        )
    return frames


def solve(B, s, v, frames):
    L = next_fast_len(160 * s + 1, real=True)
    p = 40 * s
    sl0 = slice(p, p + 80 * s + 1)
    U = rfftn(B, (L, L))
    fits = []
    for H, kernel, sky, op, star, Y, var in frames:
        T = irfftn(U * H, (L, L))[sl0, sl0]
        fits.append(
            evaluate(
                (spline_filter(T, order=3), kernel, 1.0),
                s,
                sky,
                v["xy"],
                None,
                op,
                star,
                Y,
                var,
            )
        )
    q = {
        k: np.stack([f[k] for f in fits])
        for k in ("df", "zero", "err", "du", "cond", "last", "minap")
    }
    for field in ("df", "zero"):
        q[field + "_I"] = np.median(v["F"] - q[field][v["ids"]], axis=0)
    assert (
        all(np.isfinite(value).all() for value in q.values()) and (q["err"] > 0).all()
    )
    return q
