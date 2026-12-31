"""Unsmoothed visits with forward-projected RL3SB reference and fixed sky apertures."""

from base import *
from native_ap import sectors
from types import SimpleNamespace
from scipy.signal import fftconvolve
from scipy.interpolate import BSpline
from scipy.ndimage import spline_filter, spline_filter1d
from scipy.sparse import csr_matrix
from functools import lru_cache
import argparse

n = 47
m = n // 2
sl = slice(50 - m, 51 + m)
pref = spline_filter1d(np.eye(n), order=5, axis=0)


def read(p):
    return dict(np.load(p, allow_pickle=False))


def basis(x):
    # Interior, centered cardinal B-splines on detector pixels.
    assert x.min() > 3 and x.max() < n - 4
    return BSpline.design_matrix(x, np.arange(-3, n + 3), 5).toarray()


def aperture(W, f):
    sel = np.flatnonzero(np.abs(W).max(axis=0) > 1.0e-12)
    y, x = np.unravel_index(sel, (51 * f, 51 * f))
    return W[:, sel] / (f * f), np.array([x, y]) / f - (51 * f - 1) / (2 * f)


def operator(ap, A, c):
    # Adjoint: integral after quintic WCS reprojection, expressed in raw pixels.
    w, sky = ap
    coords = A @ sky + c[:, None]
    x = basis(coords[0])
    y = basis(coords[1])
    coeff = np.stack([y.T @ (x * v[:, None]) for v in w])
    return ((pref.T @ coeff @ pref) * abs(np.linalg.det(A))).reshape(len(w), -1), coords


def check(op, coords, ap, A, Y):
    ref = ap[0] @ sample(Y, coords, 5) * abs(np.linalg.det(A))
    return float(np.max(abs(op @ Y.ravel() - ref)) / max(abs(ref).max(), 1.0))


class PSF:
    def __init__(self, P):
        # Pixel response is included in the supplied ePSF. Do not integrate over a second native pixel.
        self.p = P
        d = grid(35)
        rr = (d * d).sum(0).ravel()
        y = P[58:93, 58:93].ravel()
        peak = P[75, 75]

        def err(q):
            return q[0] * (1 + rr / q[1] ** 2) ** (-q[2]) - y / peak

        sol = least_squares(
            err,
            [1.0, np.sqrt(1 / peak), 3.0],
            bounds=([0, 0.01, 0.1], [3, 200, 200]),
            ftol=1.0e-12,
        )
        assert sol.success
        self.am, self.alpha, self.beta = sol.x
        self.am *= peak
        self.fwhm = 2 * self.alpha * np.sqrt(2 ** (1 / self.beta) - 1)
        xx = grid(151)
        res = P - self.profile(xx)
        self.reserr = np.linalg.norm(res) / np.linalg.norm(P)
        self.C = spline_filter(res, order=5)

    def profile(self, xy):
        return self.am * (1 + (xy[0] ** 2 + xy[1] ** 2) / self.alpha**2) ** (-self.beta)

    def __call__(self, xy):
        return self.profile(xy) + map_coordinates(
            self.C, xy[::-1] + 75, order=5, prefilter=False
        )


def stars(z, st, i, p):
    # Field stars share the same displacement in tangent-plane native pixel units.
    ids = np.flatnonzero(st["keep"][i])
    g = grid(15)
    pix = st["pix"][i, ids] - 19
    xy = g[:, None] - pix.T[:, :, None, None]
    mat = st["mat"][i, ids]
    inv = np.linalg.inv(mat)
    sky = np.einsum("kij,jkxy->ikxy", mat, xy)
    u, v = sky
    weights = np.stack(
        [
            np.clip(0.5 + a * u, 0, 1) * np.clip(0.5 + b * v, 0, 1)
            for a in [-1, 1]
            for b in [-1, 1]
        ],
        1,
    )
    weights *= (
        np.clip(4.5 - abs(u), 0, 1)[:, None] * np.clip(4.5 - abs(v), 0, 1)[:, None]
    )
    weights = weights.reshape(len(ids), 4, -1)

    def integ(im):
        return np.einsum("kij,kj->ki", weights, im.reshape(len(ids), -1))

    D = st["cuts"][i, ids, 12:27, 12:27].astype(float)
    obs = integ(D)
    j = integ(p(xy))
    f = (obs * j).sum(1) / (j * j).sum(1)
    res = obs - f[:, None] * j
    G = []
    h = 0.004
    for ax in range(2):
        b = inv[:, :, ax].T[:, :, None, None] * h
        G.append(integ(p(xy - b) - p(xy + b)) / (2 * h))
    G = np.stack(G, 2) * f[:, None, None]
    L = (
        G
        - j[:, :, None]
        * ((j[:, :, None] * G).sum(1) / (j * j).sum(1)[:, None])[:, None, :]
    )
    U = np.einsum("kij,kil->kjl", L, weights).transpose(1, 0, 2).reshape(2, -1)
    var = z["sig"][i] ** 2 + z["factors"][i] * np.maximum(0, D.ravel())
    L = L.reshape(-1, 2)
    return L.T @ L, L.T @ res.ravel(), (U * var) @ U.T


def evaluate(coef, s, sky, xy, uv, op, star, Y, var):
    # Each matrix column follows exactly the same detector & sky sampling as T.
    template, kernel, mass = coef
    S, b, V = star
    obs = op @ Y.ravel()
    inv = np.repeat(sky[:, None], len(xy) + 1, axis=1) * s + 40 * s
    inv[:, 1:] -= xy.T[:, :, None] * s

    def model(u):
        r = inv - s * u[:, None, None]
        v = map_coordinates(template, r[::-1, 0], order=3, prefilter=False)
        g = map_coordinates(kernel, r[::-1, 1:], order=3, prefilter=False)
        return op @ np.vstack((v, g)).T

    def box(u, x):
        b = model(u)
        return b[:, 0] + b[:, 1:] @ x

    u = np.zeros(2)
    h = 0.004
    best = 0
    for it in range(7):
        design = model(u)
        t = design[:, 0]
        P = design[:, 1:]
        if np.min(obs) <= 0 or np.min(t) <= 0:
            raise ValueError(("nonpositive aperture", obs.min(), t.min()))
        y = t * np.expm1(np.log(obs) - np.log(t))
        R = np.linalg.solve(P.T @ P, P.T)
        df = R @ y
        if it == 0:
            zero = df.copy()
            A0 = P
        G = np.column_stack(
            [
                (box(u + step, df) - box(u - step, df)) / (2 * h)
                for step in np.eye(2) * h
            ]
        )
        L = G - P @ (R @ G)
        normal = L.T @ L + S
        du = np.linalg.solve(normal, L.T @ (y - P @ df) + b - S @ u)
        if np.max(abs(du)) < 1.0e-6 or it == 6:
            break
        u += du
    Z = R @ G @ np.linalg.inv(normal)
    U = (R - Z @ L.T) @ op
    cov = (U * var) @ U.T + Z @ V @ Z.T
    return dict(
        df=df,
        zero=zero,
        du=u,
        err=np.sqrt(cov.diagonal()),
        cond=np.linalg.cond(P),
        last=np.linalg.norm(du),
        mass=mass,
        minap=min(t.min(), obs.min()),
        sampleP=A0,
        formal_cov=cov,
    )
