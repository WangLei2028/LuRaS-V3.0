"""Multi-visit static scene fit near the isolated image, no truth or other systems."""

from transfer import *
from scipy.ndimage import gaussian_filter


def dataset(z, v, k):
    centers = np.median(v["params"][:, 8:10], 0)
    xy = v["xy"]
    visits = np.argsort(-z["P"].max((1, 2)))[:k]
    points = []
    wt = []
    target = []
    kern = []
    trace = []
    # localized detector pixels. Exclude the bright triplet cores from the local model.
    step = 1.25
    nodes = grid(17).reshape(2, -1).T * step
    nodes = nodes[np.linalg.norm(nodes, axis=1) < 9.9] + xy[0]
    gg = grid(151) / 3
    for i in visits:
        A = z["A"][i]
        p = PSF(z["P"][i])
        sky = (
            np.linalg.inv(A) @ (grid(31).reshape(2, -1) + 50 - z["ctr"][i, :, None])
        ).T
        mask = (np.linalg.norm(sky - xy[0], axis=1) < 6.7) & (
            cdist(sky, xy[1:]).min(1) > 3.7
        )
        sky = sky[mask]
        y = z["X"][i, 35:66, 35:66].ravel()[mask]
        Y = (
            y
            - p((A @ (sky[:, None] - xy[None, 1:]).reshape(-1, 2).T)).reshape(-1, 3)
            @ np.median(v["F"], 0)[1:]
        )
        # wings of the other three images are refined below
        sig = np.sqrt(z["sig"][i] ** 2 + z["factors"][i] * np.maximum(y, 0))
        target.extend(y)
        wt.extend(1 / sig)
        points.append(sky)
        K = p(np.einsum("ij,jab->iab", A, gg))
        kern.append(K)
        trace.append(i)

    def evalks(w):
        return [spline_filter(gaussian_filter(K, 3 * w) if w else K) for K in kern]

    def model(coef, x):
        return np.vstack(
            [
                map_coordinates(
                    C,
                    ((p[:, None] - np.atleast_2d(x)).transpose(2, 0, 1) * 3 + 75)[::-1],
                    prefilter=False,
                )
                for p, C in zip(points, coef)
            ]
        )

    PS = evalks(0)
    lens = [PS, evalks(0.65), evalks(1.45)]
    # Masked triplet wings are projected with the fit's initial individual fluxes.
    idx = np.repeat(np.arange(k), [len(a) for a in points])
    H = np.eye(k)[idx]
    return locals()


def fit(ds, width, scale, mode, df):
    v = ds["v"]
    xy = v["xy"]
    k = ds["k"]
    H = ds["H"]
    ids = ds["visits"]
    L = ds["model"]
    weights = np.asarray(ds["wt"])
    PS = ds["PS"]
    lens = ds["lens"]
    C = ds["centers"].copy()
    X = xy[0].copy()
    trip = L(PS, xy[1:])
    fv = df[ids] + np.median(v["F"] - df[v["ids"]], 0)
    y = np.array(ds["target"]) - (trip * fv[ds["idx"], 1:]).sum(1)
    if mode == "fixed":
        fix = True
    else:
        fix = False
    arc = L(ds["evalks"](width), ds["nodes"])
    J = np.column_stack((arc, H))
    prior = np.r_[np.full(arc.shape[1], 1 / scale), np.full(k, 1 / 12.0)]
    # Schur elimination of extended light and sky with signed, regularized coefficients
    J = J * weights[:, None]
    chol = cho_factor(J.T @ J + np.diag(prior**2))

    def res(a):
        return a - J @ cho_solve(chol, J.T @ a)

    step = 0.003
    for it in range(10):
        P = L(PS, X) * H
        G = np.hstack([L(a, C) for a in lens])
        M = np.column_stack((P, G)) * weights[:, None]
        W = res(M).T
        f = np.linalg.solve(W @ M, W @ (y * weights))
        if fix:
            break
        grad = []
        for e in np.eye(2) * step:
            grad.append(((L(PS, X + e) - L(PS, X - e)) * H) @ f[:k] / (2 * step))
        for e in np.eye(2) * step:
            grad.append(
                np.hstack([L(a, C + e) - L(a, C - e) for a in lens])
                @ f[k:]
                / (2 * step)
            )
        U = np.column_stack(grad) * weights[:, None]
        D = U - M @ np.linalg.solve(W @ M, W @ U)
        R = res(D).T
        # center weak high-order nuisance modes about the galaxy fit and initial astrometry
        reg = np.diag([1 / 0.35**2] * 2 + [1 / 0.65**2] * 2)
        shift = np.linalg.solve(
            R @ D + reg,
            R @ (y * weights - M @ f) - reg @ np.r_[X - xy[0], C - ds["centers"]],
        )
        if np.linalg.norm(shift) < 2e-5 or it == 9:
            break
        shift /= max(1, np.linalg.norm(shift) / 0.25)
        X += shift[:2]
        C += shift[2:]
    return np.r_[
        X, C, f[:k], f[k:], np.linalg.norm(res(y * weights - M @ f)) / np.sqrt(len(y))
    ]
