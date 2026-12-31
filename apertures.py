"""Fixed sky apertures, in native pixel units and ROI-relative coordinates."""

from pathlib import Path
import ctypes as ct
from itertools import combinations
import numpy as np
from scipy.spatial.distance import pdist, squareform
from photutils.geometry import circular_overlap_grid

ROOT = Path(__file__).resolve().parent


def group(tag, xy):
    k = {"fold": 2, "cusp": 3}.get(tag, 0)
    if not k:
        return None
    # Smallest sum of pair distances, then use the farthest two of that group as endpoints.
    ids = np.array(
        min(combinations(range(len(xy)), k), key=lambda ii: pdist(xy[list(ii)]).sum())
    )
    pts = xy[ids]
    i, j = np.unravel_index(np.argmax(squareform(pdist(pts))), (k, k))
    vec = pts[j] - pts[i]
    vec /= np.linalg.norm(vec)
    perp = np.array([-vec[1], vec[0]])
    ax = pts @ vec
    tr = pts @ perp
    cx = (ax.max() + ax.min()) / 2
    cy = (tr.max() + tr.min()) / 2
    return dict(
        ids=ids[ax.argsort()],
        c=cx * vec + cy * perp,
        ex=vec,
        eu=perp,
        x=np.sort(ax) - cx,
        span=np.ptp(ax),
        spread=np.ptp(tr),
    )


def boundary(g, r, equal=False):
    # Midpoint cuts are fixed even if the outer margin changes.
    a = g["span"] / 2 + r
    b = r
    x = g["x"]
    edges = np.r_[-a, (x[:-1] + x[1:]) / 2, a]
    if equal:
        edges = np.linspace(-a, a, len(x) + 1)
    return a, b, edges


def slices(n, sh, g, r, equal=False, scale=1):
    a, b, edges = boundary(g, r, equal)
    nd = len(sh)
    k = len(g["ids"])
    ell = np.zeros((nd, k, n * n))
    rec = np.zeros_like(ell)
    if not hasattr(slices, "lib"):
        lib = ct.CDLL(str(ROOT / "overlap.so"))
        db = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        lib.slab.argtypes = [ct.c_int] * 3 + [ct.c_double] * 6 + [db] * 4
        lib.slab.restype = None
        slices.lib = lib
    slices.lib.slab(
        n,
        nd,
        k,
        *(scale * g["c"]),
        *g["ex"],
        scale * a,
        scale * b,
        scale * edges,
        np.ascontiguousarray(sh * scale, dtype=float),
        ell,
        rec,
    )
    z = edges / a

    def part(q):
        return np.arcsin(q) + q * np.sqrt(1 - q * q)

    area = a * b * np.diff(part(z))
    area_r = 2 * b * np.diff(edges)
    for w, target in ((ell, area), (rec, area_r)):
        assert w.min() > -2e-12 and w.max() < 1 + 2e-12
        assert np.max(abs(w.sum(2) - target * scale**2)) < 1e-9, (
            "Aperture truncated or invalid"
        )
    return ell, rec, area


def circles(n, sh, xy, radii, scale=1):
    out = np.empty((len(sh), len(xy), n * n))
    lo = -n * 0.5
    hi = n * 0.5
    radii = np.broadcast_to(radii, (len(xy),))
    for i, (x, y) in enumerate(xy):
        for t, (dx, dy) in enumerate(sh):
            a = scale * (x + dx)
            b = scale * (y + dy)
            out[t, i] = circular_overlap_grid(
                lo - a, hi - a, lo - b, hi - b, n, n, radii[i] * scale, 1, 1
            ).ravel()
    assert np.max(abs(out.sum(2) - np.pi * (radii * scale) ** 2)) < 1e-9
    return out


def masks(n, sh, xy, g, r, shape="ellipse", isolated=None, scale=1):
    rad = np.full(len(xy), r if isolated is None else isolated, dtype=float)
    if g is not None:
        rad[g["ids"]] = r
    c = circles(n, sh, xy, rad, scale)
    if g is not None and shape != "round":
        ell, rec, area = slices(n, sh, g, r, shape == "thirds", scale)
        if shape == "equal_area":
            w = circles(n, sh, xy[g["ids"]], np.sqrt(area / np.pi), scale)
        else:
            w = {"ellipse": ell, "rectangle": rec, "thirds": ell}[shape]
        c[:, g["ids"]] = w
    return c
