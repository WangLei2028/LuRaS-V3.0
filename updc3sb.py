"""Multi-epoch UPDC, a per-frame noise pedestal and signed output backfill.
Units of latent image: signal per native tangent-plane pixel. Input has background removed.
No input truth/positions used in reconstruction. Output is flux per fine pixel.
"""

import numpy as np, ctypes as ct, sys, time, argparse
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix
from scipy.fft import rfft2, irfft2
from pathlib import Path
from restore import commit

lib = ct.CDLL(str(Path(__file__).with_name("updc_kernel.so")))
I = ct.c_int
FA = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
IA = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
lib.detector_weights.argtypes = [I, I, FA, FA, IA, IA, IA, FA, I]
lib.iterate.argtypes = [I, I, IA, IA, IA, FA, FA, FA, FA, FA, FA, I, FA]


def lattice(n):
    y, x = np.indices((n, n), dtype=float) - n // 2
    return np.array([x, y])


def optical(ps):
    # Round0 supplied PSF integrates 10x10 subpixels, use the same forward average
    # in fitting. This avoids integrating the detector response twice.
    t = lattice(15).reshape(2, -1)
    a = t[:, :, None] + (np.arange(10) - 4.5) / 10
    r2 = a[0, :, :, None] ** 2 + a[1, :, None, :] ** 2
    y = ps[68:83, 68:83].ravel()
    peak = y.max()

    def fun(q):
        return q[0] * np.mean((1 + r2 / q[1] ** 2) ** (-q[2]), axis=(1, 2)) - y / peak

    z = least_squares(
        fun,
        [1.0, 3.0, 3.0],
        bounds=([0.0, 0.01, 0.01], [5.0, 100.0, 100.0]),
        ftol=1e-13,
        xtol=1e-13,
        gtol=1e-13,
    )
    rel = np.linalg.norm(z.fun) * peak / np.linalg.norm(y)
    assert z.success and rel < 1.0e-6, (rel, z.x)
    return z.x[1], z.x[2], rel


class Operator:
    def __init__(self, z, s=3, side=50):
        self.n = n = s * side
        self.s = s
        self.dim = len(z["P"])
        g = lattice(n).reshape(2, -1) / s
        coords = lattice(100).reshape(2, -1)
        rows = [np.array([0], np.int32)]
        ind = []
        wt = []
        bounds = [0]
        obs = []
        sig = []
        K = []
        pixerr = []
        det = []
        for k, (A, p, c) in enumerate(zip(z["A"], z["P"], z["ctr"])):
            alpha, beta, rel = optical(p)
            pre = (1 + ((A @ g) ** 2).sum(0) / alpha**2) ** (-beta)
            h = np.fft.ifftshift(pre.reshape(n, n))
            h /= h.sum()
            # Symmetric periodic extension at the cutout boundary, K*1 = 1.
            K.append(rfft2(h).real.copy())
            pixerr.append(rel)
            J = np.ascontiguousarray(s * np.linalg.inv(A))
            X = np.ascontiguousarray((J @ (coords + 50 - c[:, None])).T + n // 2)
            valid = np.empty(10000, np.int32)
            row = np.empty(10001, np.int32)
            pi = np.empty(400000, np.int32)
            w = np.empty(len(pi), float)
            count = lib.detector_weights(n, len(X), X, J, valid, row, pi, w, len(w))
            assert count > 0 and (np.diff(row[: count + 1]) > 0).all()
            ind.append(pi[: row[count]].copy())
            wt.append(w[: row[count]].copy())
            rows.append(row[1 : count + 1] + rows[-1][-1])
            bounds.append(bounds[-1] + count)
            # Surface brightness is common after division by projected detector pixel area.
            jac = abs(np.linalg.det(A))
            det.append(jac)
            obs.append(z["X"][k].ravel()[valid[:count]] * jac)
            sig.append(z["sig"][k] * jac)
        self.K = np.ascontiguousarray(K)
        self.obs = np.concatenate(obs)
        self.sig = np.array(sig)
        self.det = np.array(det)
        self.psferr = np.max(pixerr)
        self.bounds = np.array(bounds, np.int32)
        self.row = np.concatenate(rows)
        self.ind = np.concatenate(ind)
        self.wt = np.concatenate(wt)
        self.W = csr_matrix((self.wt, self.ind, self.row), shape=(len(self.obs), n * n))
        self.rowerr = np.max(abs(self.W @ np.ones(n * n) - 1))
        assert self.rowerr < 1e-10 and self.ind.min() >= 0 and self.ind.max() < n * n
        self.counts = np.diff(self.bounds)
        self.cover = self.W.T @ np.ones(len(self.obs))
        assert self.cover.min() > 0
        self.den = np.zeros((n, n))

    def drizzle(self, x):
        return (self.W.T @ x / self.cover).reshape(self.n, self.n)

    def check(self, x, A, delta):
        # Independent double-precision matrix/FFT path for one forward/adjoint update.
        n = self.n
        fx = rfft2(x)
        fwd = []
        rhs = np.zeros_like(x)
        den = np.zeros_like(x)
        inj = np.random.default_rng(75).standard_normal(len(A))
        adj = np.zeros_like(x)
        for k, H in enumerate(self.K):
            part = slice(*self.bounds[k : k + 2])
            w = self.W[part]
            y = w @ irfft2(fx * H, s=x.shape).ravel()
            fwd.append(y)

            def back(v):
                return irfft2(rfft2((w.T @ v).reshape(n, n)) * H, s=x.shape)

            rhs += back(A[part] / (y + delta[k]))
            den += back(np.ones(len(y)))
            adj += back(inj[part])
        test = abs(np.sum(x * adj) - np.concatenate(fwd) @ inj) / max(
            abs(np.sum(x * adj)), 1.0
        )
        return x * (rhs / den), test

    def iterate(self, x, A, delta, nstep):
        q = np.zeros(2)
        code = lib.iterate(
            self.n,
            self.dim,
            self.bounds,
            self.row,
            self.ind,
            self.wt,
            self.K,
            A,
            delta,
            x,
            self.den,
            nstep,
            q,
        )
        if code:
            raise ArithmeticError(code)
        return q
