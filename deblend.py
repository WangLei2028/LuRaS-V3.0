from transfer import *


def fit_increments(fr, xy, ap, i, inj=False):
    A, c, Y, sky, var, (S, b, V), p, t = fr
    op = operator(ap, A, c)[0]
    sel = np.flatnonzero(abs(op).max(0) > 1e-11)
    O = op[:, sel]
    P = p(np.einsum("ij,jab->iab", A, sky[:, None] - xy.T[:, :, None])).T
    df = np.linalg.lstsq(O @ P[sel], O @ (Y - t)[sel], rcond=None)[0]
    # Derivatives in tangent plane. Shift entire predicted scene, including static background
    # Use native B-spline derivatives only for shift update.
    mod = t + P @ df
    from scipy.ndimage import spline_filter, map_coordinates

    M = spline_filter(mod.reshape(n, n), order=5)
    pix = grid(n).reshape(2, -1)[:, sel] + m

    def sample(step):
        return map_coordinates(
            M, (pix - (A @ step)[:, None])[::-1], order=5, prefilter=False
        )

    G = np.column_stack([(sample(u) - sample(-u)) / 0.008 for u in np.eye(2) * 0.004])
    D = O @ P[sel]
    G = O @ G
    obs = O @ Y[sel]
    T = O @ t[sel]
    y = obs - T
    pos = (obs > 0) & (T > 0)
    y[pos] = T[pos] * np.expm1(np.log(obs[pos]) - np.log(T[pos]))
    # Per-sector variance, full propagation of correlations
    cov = (O * var[sel]) @ O.T
    # independent stellar displacement normal equations and their covariance
    inv = np.linalg.inv(S)
    ss = inv @ V @ inv.T
    bb = inv @ b
    res = {"star": bb, "starC": ss, "bad": (~pos).sum()}
    for key, W in [("O", np.eye(len(y))), ("W", np.linalg.inv(cov))]:
        R = np.linalg.solve(D.T @ W @ D, D.T @ W)
        L = G - D @ (R @ G)
        C = R @ cov @ R.T
        res[key] = R @ y
        res[key + "C"] = C
        if key == "O":
            continue
        N = L.T @ W @ L
        z = L.T @ W @ y
        J = R @ G
        res.update(N=N, z=z, J=J)
        if inj:
            # Differential mode injection into the actual native cutout at frozen variance.
            test = P[sel, 0] - P[sel, 1]
            dy = O @ (Y[sel] + test * 2000) - obs
            res["injection"] = (R @ dy - J @ np.linalg.solve(N, L.T @ W @ dy)) / 2000
    return res
