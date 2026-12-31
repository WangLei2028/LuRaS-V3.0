"""Imaging-only fits. Signed point fluxes and extended light. Delta light curves are fixed."""

import numpy as np
from base import grid
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from scipy.optimize import least_squares, minimize_scalar


def inv(H):
    return cho_solve(
        cho_factor(H, check_finite=False), np.eye(len(H)), check_finite=False
    )


def unpack(z, prior=0.05):
    n = int(z["n"])
    pts = z["pts"]
    inds = np.r_[np.arange(3 * n), len(z["H"]) - 1, np.arange(3 * n, len(z["H"]) - 1)]
    H = z["H"][np.ix_(inds, inds)].copy()
    # Position derivative columns only absorb local centering errors in the absolute fit.
    H[n : 3 * n, n : 3 * n] += np.eye(2 * n) / prior**2
    return n, pts, H


def lens(pts, c):
    dx, dy, u, v = c
    a, b = np.array([u, v]) / np.sqrt(1 + u * u + v * v)
    x, y = (pts - [dx, dy]).T
    r = ((1 - a) * x * x + (1 + a) * y * y - 2 * b * x * y) / (1 - a * a - b * b)
    g = np.exp(-r[:, None] / (2 * np.array([0.39, 0.77, 1.5, 2.95, 5.8]) ** 2))
    return g / g.sum(0)


def smallfit(M, h):
    # arbitrary set of spatial components after the point-flux and gradient columns
    q = h + 1
    inds = np.r_[np.arange(h), np.arange(q, len(M)), h]
    m = M[np.ix_(inds, inds)]
    V = inv(m[:-1, :-1])
    b = m[-1, :-1]
    a = V @ b
    return a, V, m[-1, -1] - a @ b


def smooth(z, prior=0.05, width=1.1, regular=None, start=None):
    n, x, H = unpack(z, prior)
    q = 3 * n + 1
    c0 = np.r_[z["center"], 0.0, 0.0] if start is None else start
    nodes = (
        grid(21).reshape(2, -1).T * 1.2
        if start is None
        else grid(25).reshape(2, -1).T * 1.0
    )
    nodes = nodes[np.linalg.norm(nodes, axis=1) < 11.9]
    W = np.exp(-cdist(x, nodes, "sqeuclidean") / (2 * width**2))
    W /= W.sum(0)
    B = H[:, q:] @ W
    A = W.T @ B[q:]

    def project(M, C):
        return M[:q, :q] - B[:q] @ C @ B[:q].T

    def inner(c, C):
        L = lens(x, c)
        M = np.zeros((q + 5, q + 5))
        M[:q, :q] = H[:q, :q]
        S = H[:, q:] @ L
        M[:q, q:] = S[:q]
        M[q:, :q] = S[:q].T
        M[q:, q:] = L.T @ S[q:]
        D = np.vstack((B[:q], L.T @ B[q:]))
        return M - D @ C @ D.T

    # optimize the variance of a smooth residual field by marginal likelihood, no truth
    L = lens(x, c0)
    S = H[:, q:] @ L
    T = np.block([[H[:q, :q], S[:q]], [S[:q].T, L.T @ S[q:]]])
    D = np.vstack([B[:q], L.T @ B[q:]])

    def evidence(w):
        C = A + np.eye(len(A)) * np.exp(-2 * w)
        a = cho_factor(C)
        m = T - D @ cho_solve(a, D.T)
        return (
            smallfit(m, q - 1)[2] + 2 * np.log(a[0].diagonal()).sum() + 2 * len(A) * w
        )

    sigma = (
        regular
        if regular
        else np.exp(
            minimize_scalar(
                evidence, bounds=(np.log(1.0), np.log(1.0e6)), method="bounded"
            ).x
        )
    )
    C = inv(A + np.eye(len(A)) / sigma**2)
    from scipy.optimize import minimize

    def fun(c):
        a, V, dev = smallfit(inner(c, C), q - 1)
        return dev + np.sum(((c - c0) / [0.65, 0.65, 1.0, 1.0]) ** 2)

    def grad(c):
        return np.array(
            [(fun(c + e) - fun(c - e)) / 0.0006 for e in np.eye(4) * 0.0003]
        )

    opt = minimize(
        fun, c0, jac=grad, method="BFGS", options=dict(gtol=0.02, maxiter=30)
    )
    a, V, dev = smallfit(inner(opt.x, C), q - 1)
    M = inner(opt.x, C)
    J = H[:, q:] @ lens(x, opt.x)
    beta = C @ (B[q - 1] - B[: q - 1].T @ a[: q - 1] - (W.T @ J[q:]) @ a[q - 1 :])
    static = W @ beta + lens(x, opt.x) @ a[q - 1 :]
    # Empirical marginal criterion; profile over the 5 compact foreground amplitudes
    dc = np.linalg.slogdet(A * sigma**2 + np.eye(len(A)))[1]
    obj = fun(opt.x) + dc
    return dict(
        obj=obj,
        success=opt.success,
        grad=np.linalg.norm(opt.jac),
        static=static,
        mu=a[:n],
        shift=a[n : 3 * n].reshape(2, n).T,
        err=np.sqrt(np.diag(V)[:n]),
        center=opt.x,
        reg=sigma,
        dev=dev,
    )
