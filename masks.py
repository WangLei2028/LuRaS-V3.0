"""Sky-fixed ellipse sectors for a close pair or triplet. Units are native pixels."""

import numpy as np, ctypes as ct
from pathlib import Path
from types import SimpleNamespace
from scipy.sparse import csr_matrix
from scipy.interpolate import BSpline
from scipy.ndimage import spline_filter1d
from apertures import group
from native_ap import sectors
from transfer import partitions
from base import grid

N = 153
db = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
lib = ct.CDLL(str(Path(__file__).with_name("areas.so")))
lib.strips.argtypes = [ct.c_int] * 3 + [ct.c_double] * 8 + [db] * 4
lib.strips.restype = None


def halves(g, a, b, edges):
    edges = np.ascontiguousarray(edges) * 3
    vals = []
    for l, h in [(-3 * b, 0.0), (0.0, 3 * b)]:
        e = np.zeros((len(edges) - 1, N * N))
        r = np.zeros_like(e)
        lib.strips(
            N,
            1,
            len(e),
            *(g["c"] * 3),
            *g["ex"],
            3 * a,
            3 * b,
            l,
            h,
            edges,
            np.zeros((1, 2)),
            e,
            r,
        )
        vals.append(e / 9)
    v = np.stack(vals)
    assert abs(v.sum() - np.pi * a * b) < 1.0e-8 and v.min() > -1.0e-10
    return v


def expand(ap):
    w, xy = ap
    pix = np.rint(xy * 3 + 76).astype(int)
    q = np.zeros((len(w), N * N))
    q[:, pix[1] * N + pix[0]] = w
    return q


def on_grid(w, u, v, nx):
    # Same second bisection rule as the production pipeline, with optional additional axial slices.
    out = []
    for b in w:
        ok = b > 1.0e-14

        def div(x, n):
            return np.searchsorted(
                np.linspace(x[ok].min(), x[ok].max(), n + 1)[1:-1], x, side="right"
            )

        ind = div(u, nx) * 2 + div(v, 2)
        out.extend(b * (ind == j) for j in range(2 * nx) if b[ind == j].sum() > 1.0e-6)
    assert np.max(abs(np.sum(out, 0) - w.sum(0))) < 1.0e-9
    return np.stack(out)


def geometry(tag, xy):
    g = group(tag, xy)
    ga = np.sqrt(4 / np.pi)
    a = (g["span"] / 2 + 3.25) * ga
    b = 3.25 * ga

    # For a triplet widen by a constant padding in both directions to avoid excessive axial reach.
    def axes(r):
        return (a * r if tag == "fold" else a + b * (r - 1), b * r)

    return g, a, b, axes


def bank(tag, xy):
    g, a, b, axes = geometry(tag, xy)
    sky = grid(N).reshape(2, -1) / 3
    u, v = np.stack([g["ex"], g["eu"]]) @ sky
    z = sky - g["c"][:, None]
    angle = np.arctan2((g["eu"] @ z) / b, (g["ex"] @ z) / a)
    sect = np.floor((angle + np.pi) * 16 / (2 * np.pi)).astype(int) % 16
    rect = expand(partitions(tag, xy, 2))
    other = rect[[k for k in range(len(rect)) if k // 16 not in g["ids"]]]
    block = []
    defs = []
    off = 0

    def stack(rows):
        nonlocal off
        block.append(csr_matrix(rows))
        h = np.arange(off, off + len(rows))
        off += len(rows)
        return h

    rects = stack(rect)
    for f in [0.82, 1.0, 1.18]:
        ax, by = axes(f)
        cut = (g["x"][:-1] + g["x"][1:]) / 2
        e = np.r_[-ax, cut, ax]
        assert np.all(np.diff(e) > 0)
        h = halves(g, ax, by, np.sort(np.r_[e, (e[1:] + e[:-1]) / 2]))
        w = (
            h.transpose(1, 0, 2)
            .reshape(len(g["ids"]), 2, 2, -1)
            .transpose(0, 2, 1, 3)
            .reshape(-1, N * N)
        )
        core = {}
        for nx in [2, 3]:
            full = np.vstack([on_grid(w, u, v, nx), other])
            core[nx] = stack(full)
        prev = w.sum(0)
        ell = []
        radii = np.r_[f, 1.5, 2.0, 2.5, 3.0]
        for left, right in zip(radii[:-1], radii[1:]):
            for r in [(left + right) / 2, right]:
                ax, by = axes(r)
                contour = halves(g, ax, by, [-ax, 0.0, ax]).sum((0, 1))
                diff = contour - prev
                assert (
                    diff.min() > -1.0e-9
                    and abs(diff.sum() + prev.sum() - np.pi * ax * by) < 1.0e-8
                )
                ell.append(stack(np.stack([diff * (sect == i) for i in range(16)])))
                prev = contour
        for nx in core:
            defs.append((f, nx * 2, f, 0, 0, core[nx], np.array([], int), 1))
            for k, r in enumerate(radii[1:], 1):
                for fine in (1, 2):
                    for ntheta in (8, 16):
                        ind = np.array(ell[: 2 * k]).reshape(
                            k * fine, 2 // fine, ntheta, 16 // ntheta
                        )
                        idx = ind.transpose(0, 2, 1, 3).ravel()
                        defs.append(
                            (
                                f,
                                nx * 2,
                                r,
                                k * fine,
                                ntheta,
                                core[nx],
                                idx,
                                2 // fine * (16 // ntheta),
                            )
                        )
    from scipy.sparse import vstack

    W = vstack(block, format="csr")
    sel = np.flatnonzero(np.asarray(abs(W).max(axis=0).toarray()).ravel() > 1.0e-13)
    return W[:, sel], sky[:, sel], defs, g, rects


def projector(pts, n):
    assert pts.min() > 2 and pts.max() < n - 3, (n, pts.min(), pts.max())
    x, y = [BSpline.design_matrix(v, np.arange(-3, n + 3), 5) for v in pts]
    m = len(pts[0])
    data = (x.data.reshape(m, 1, 6) * y.data.reshape(m, 6, 1)).ravel()
    ind = (x.indices.reshape(m, 1, 6) + n * y.indices.reshape(m, 6, 1)).ravel()
    return csr_matrix((data, ind, np.arange(0, m * 36 + 1, 36)), shape=(m, n * n))


def projected(W, s, A, c, n, pref):
    mat = projector(A @ s + c[:, None], n)
    t = (W @ mat).toarray().reshape(-1, n, n)
    return (pref.T @ t @ pref).reshape(len(t), -1) * abs(np.linalg.det(A))
