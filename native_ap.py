import numpy as np
from apertures import group, masks, slices, boundary


def disk(x, y, r=3.0):
    """Area in rectangle (0,0) to (x,y) in one quadrant of a disk."""
    a = np.minimum(np.maximum(x, 0.0), r)
    b = np.minimum(np.maximum(y, 0.0), r)
    c = np.minimum(a, np.sqrt(r * r - b * b))

    def f(q):
        return 0.5 * (q * np.sqrt(r * r - q * q) + r * r * np.arcsin(q / r))

    return c * b + f(a) - f(c)


def sectors(q, t, sh, scale=1):
    xy = q.cat[t + "_rl"] * scale
    g = group(t, xy)
    n = q.n
    weights = np.empty((len(sh), len(xy), 4, n * n))
    v = np.arange(n + 1) - n / 2
    for j, pt in enumerate(xy):
        if g and j in g["ids"]:
            continue
        x, y = (pt + sh).T
        a = v[None, None, :] - x[:, None, None]
        b = v[None, :, None] - y[:, None, None]
        for k, (l, h) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
            w = (
                l
                * h
                * np.diff(np.diff(disk(l * a, h * b, 3.0 * scale), axis=1), axis=2)
            )
            weights[:, j, k] = w.reshape(len(sh), -1)
    if g:
        a, b, e = boundary(g, 3.25 * scale)
        edges = np.sort(np.r_[e, (e[1:] + e[:-1]) * 0.5])
        for k, sign in enumerate([-1, 1]):
            # Cut each existing rectangle halfway along the long axis and in height.
            f = dict(
                g,
                c=g["c"] + sign * (b / 2) * g["eu"],
                ids=np.arange(2 * len(g["ids"])),
                span=2 * (a - b / 2),
            )
            import apertures

            if not hasattr(slices, "lib"):
                slices(n, sh, g, 3.25 * scale)
            w = np.zeros((len(sh), len(f["ids"]), n * n))
            tmp = np.zeros_like(w)
            slices.lib.slab(
                n,
                len(sh),
                len(f["ids"]),
                *f["c"],
                *f["ex"],
                a,
                b / 2,
                edges,
                np.ascontiguousarray(sh),
                tmp,
                w,
            )
            weights[:, g["ids"], 2 * k : 2 * k + 2] = w.reshape(len(sh), -1, 2, n * n)
    ref = masks(n, sh, xy, g, 3.25 * scale, "rectangle", 3.0 * scale)
    err = np.max(abs(weights.sum(2) - ref))
    assert err < 1e-9 and weights.min() > -1e-10
    return weights.reshape(len(sh), -1, n * n), err
