"""Sky-fixed differential modes for the fold and cusp configurations."""

import numpy as np
from masks import bank, projected, geometry, spline_filter1d, grid
from scipy.linalg import cho_factor, cho_solve
from scipy.fft import rfftn, irfftn, next_fast_len
from scipy.ndimage import map_coordinates, spline_filter
from native import PSF, read
from collections import defaultdict
import time


def modes(g):
    order = g["ids"]
    K = len(order)
    T = (
        np.array([[-1, 1]]) / np.sqrt(2.0)
        if K == 2
        else np.stack(
            [np.array([-1, 0, 1]) / np.sqrt(2.0), np.array([1, -2, 1]) / np.sqrt(6.0)]
        )
    )
    Q = np.zeros((4, K - 1))
    Q[order] = T.T
    assert np.allclose(Q.T @ Q, np.eye(K - 1)) and np.allclose(Q.sum(0), 0)
    return Q


def frames(n, z, B, R, xy):
    # Same transfer as visit_frames. Extra surrounding pixels when needed for the outermost ellipses.
    L = next_fast_len(481, real=True)
    U = rfftn(B, (L, L))
    off = n // 2
    sl = slice(50 - off, 51 + off)
    G = grid(241) / 3
    pix = grid(n).reshape(2, -1)
    for i, A in enumerate(R):
        c = z["ctr"][i] - 50 + off
        Y = z["X"][i, sl, sl].ravel()
        p = PSF(z["P"][i])
        sky = np.linalg.inv(A) @ (pix - (c - off)[:, None])
        var = z["sig"][i] ** 2 + z["factors"][i] * np.maximum(0, Y)
        K = p(np.einsum("ij,jab->iab", A, G))
        T = irfftn(U * rfftn(K, (L, L)), (L, L))[120:361, 120:361]
        t = map_coordinates(
            spline_filter(T), sky[::-1] * 3 + 120, order=3, prefilter=False
        )
        P = p(np.einsum("ij,jab->iab", A, sky[:, None] - xy.T[:, :, None])).T
        yield A, c, np.column_stack([P, Y, t]), var, p.fwhm


def gls(H, C):
    d = H[:, 4] - H[:, 5]
    ok = (H[:, 4] > 0) & (H[:, 5] > 0)
    d[ok] = H[ok, 5] * np.expm1(np.log(H[ok, 4]) - np.log(H[ok, 5]))
    sig = np.sqrt(C.diagonal())
    D = H[:, :4] / sig[:, None]
    W = cho_solve(
        cho_factor((C / sig[:, None]) / sig[None, :], check_finite=False),
        D,
        check_finite=False,
    )
    V = np.linalg.inv(D.T @ W)
    L = V @ W.T
    return L @ (d / sig), V, (~ok).sum(), np.max(abs(L @ D - np.eye(4)))


def series(B, z, xy, R, tag):
    W, s, defs, g, rect = bank(tag, xy)
    Q = modes(g)
    reach = max(np.abs(A @ s + (c - 50)[:, None]).max() for A, c in zip(R, z["ctr"]))
    n = 47
    assert reach < 21, reach
    pref = spline_filter1d(np.eye(n), order=5, axis=0)
    covs = []
    data = []
    rec = []
    problems = []
    fwhm = []
    pv = []
    pix = []
    error = 0
    # Ordered, non-overlapping blocks of basis rows. Compute the full covariance inside each block.
    blocks = []
    for f in sorted(set(k[0] for k in defs)):
        desc = [k for k in defs if k[0] == f]
        start = min(k[5][0] for k in desc)
        end = max(k[6].max() for k in desc if len(k[6])) + 1
        block = []
        for k in desc:
            idx = np.r_[k[5], k[6]] - start
            block.append((idx, len(k[5]), k[7]))
        blocks.append((slice(start, end), block))
    print("design", tag, n, reach, W.shape, len(defs), flush=True)
    mid = n // 2
    field = (
        np.arange(n * n).reshape(n, n)[mid - 15 : mid + 16, mid - 15 : mid + 16].ravel()
    )
    for i, (A, c, H, var, f) in enumerate(frames(n, z, B, R, xy)):
        fwhm.append(f)
        O = projected(W, s, A, c, n, pref)
        V = O @ H
        if reach >= 19:
            exact = W @ map_coordinates(
                H[:, 4].reshape(n, n), (A @ s + c[:, None])[::-1], order=5
            )
            assert np.max(abs(V[:, 4] - exact)) < 1.0e-6
        r = O[rect]
        ref = gls(V[rect], (r * var) @ r.T)
        rec.append(ref[0] / z["factors"][i])
        obs = H[field]
        P = obs[:, :4]
        M = P.T / var[field]
        C = np.linalg.inv(M @ P)
        pix.append(C @ (M @ (obs[:, 4] - obs[:, 5])) / z["factors"][i])
        pv.append(np.diag(Q.T @ C @ Q) / z["factors"][i] ** 2)
        vs = []
        ds = []
        bads = []
        for sl, block in blocks:
            o = O[sl]
            G = (o * var) @ o.T
            h = V[sl]
            for idx, k, m in block:
                a = h[idx]
                b = G[np.ix_(idx, idx)]
                if m > 1:
                    a = np.vstack([a[:k], a[k:].reshape(-1, m, 6).sum(1)])
                    b = np.vstack([b[:k], b[k:].reshape(-1, m, len(idx)).sum(1)])
                    b = np.column_stack(
                        [b[:, :k], b[:, k:].reshape(len(a), -1, m).sum(2)]
                    )
                df, C, bad, unit = gls(a, b)
                error = max(error, unit)
                ds.append(df / z["factors"][i])
                vs.append(np.diag(Q.T @ C @ Q) / z["factors"][i] ** 2)
                bads.append(bad)
        covs.append(vs)
        data.append(ds)
        problems.append(bads)
    va = np.array(covs)
    assert va.min() > 0 and np.isfinite(va).all() and error < 1.0e-7
    vals = np.stack(data)
    par = np.array([k[:5] for k in defs])
    assert np.isfinite(vals).all() and vals.shape[:2] == (len(z["vid"]), len(defs))
    md = va.mean(0)
    opt = md.argmin(0)
    # Optional simpler solution. Smallest number of channels within 0.5 percent of minimum predicted RMS.
    size = np.array([len(k[5]) + len(k[6]) // k[7] for k in defs])
    simple = []
    for u in md.T:
        allowed = np.flatnonzero(u <= u.min() * 1.005**2)
        simple.append(min(allowed, key=lambda j: (size[j], u[j])))
    return dict(
        rec=np.stack(rec),
        trial=vals,
        pix=pix,
        vars=va,
        ideal=pv,
        choice=opt,
        compact=simple,
        nrows=size,
        params=par,
        group=g["ids"],
        Q=Q,
        checks=error,
        bads=problems,
        seeing=fwhm,
        n=n,
        reach=reach,
    )


def modify(orig, inc, Q):
    # Average in physical flux units. The nonmember images, each source mean and per-date
    # group total are retained. Orthogonal differential coordinates do not depend on truth.
    m = inc - orig @ Q
    shift = (m - m.mean(0)) @ Q.T
    out = orig + shift
    assert (
        np.max(abs(shift.sum(1))) < 1.0e-7
        and np.max(abs(out.mean(0) - orig.mean(0))) < 1.0e-7
    )
    return out
