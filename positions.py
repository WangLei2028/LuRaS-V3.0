"""Image-only positions. Initial pattern directions estimated visually from the round0 images, never true_lc."""

from base import *
from scipy.ndimage import spline_filter
from scipy.signal import fftconvolve
from scipy.special import expit
from scipy.optimize import nnls
from reconstruct import peaks

# Rough sky-frame search windows in the common WCS (west,north). Row order denotes spatial slots only.
layout = {
    "fold": [[-5, 0.9], [-4.9, -0.95], [2, 3.2], [2.5, -5.1]],
    "cross": [[-4.2, 2.65], [-4.05, -2.65], [3.4, -4.35], [2.75, 3.35]],
    "cusp": [[-2.15, -2.0], [1.9, 5.5], [4.6, 3.9], [5.5, 1.8]],
    "double": [[2, -5.6], [2, 3.1]],
}


def init(tag, scale, im):
    # Independent peak detection on selected image; split blended peaks with the known multiplicity.
    prior = np.array(layout[tag]) * scale
    peak = peaks(im, 30, 2, 14)
    seed = prior.copy()
    used = set()
    for i, x in enumerate(prior):
        if len(peak) == 0:
            continue
        rad = min(1.5, 0.46 * np.partition(np.linalg.norm(prior - x, axis=1), 1)[1])
        ok = np.where(np.linalg.norm(peak[:, :2] - x, axis=1) < rad)[0]
        if len(ok):
            seed[i] = peak[ok[0], :2]
            used.add(ok[0])
    return seed, prior


def starprofile(st, b):
    # Fit continuous radial basis to high-S/N stars with subpixel sampling.
    k = st["keep"][b]
    D = st["cuts"][b, k, 11:28, 11:28]
    xy = st["pix"][b, k] - 19
    gg = grid(17)[None] - xy[:, :, None, None]
    r = np.sqrt((gg**2).sum(1)).ravel()
    w = np.array([0.30, 0.48, 0.61, 0.79, 1.1, 1.6, 2.4, 3.6, 5.0])

    def G(r):
        return np.exp(-0.5 * (r[:, None] / w) ** 2) / (2 * np.pi * w**2)

    f = (D / st["flux"][b, k, None, None]).ravel()
    C = nnls(G(r), f)[0]
    C /= C.sum()
    return w, C


def fitpos(tag, scale, im, z, r, st, classic, lens_psf=False):
    seed, prior = init(tag, scale, im)
    n = len(seed)
    b = int(r["best"])
    if classic:
        w, C = starprofile(st, b)
        grid0 = grid(33) + 50 - z["ctr"][b, :, None, None]
        ij = np.einsum("ij,jkl->ikl", np.linalg.inv(z["A"][b]), grid0).reshape(2, -1).T
        y = z["X"][b, 34:67, 34:67].ravel()

        def ps(q):
            rr = cdist(ij, q, "sqeuclidean")
            return sum(
                k * np.exp(-0.5 * rr / a**2) / (2 * np.pi * a * a)
                for a, k in zip(w, C)
                if k > 1e-7
            )

        ws = np.array([0.9, 1.7, 3.5, 6.5])
        margin = 1.25
    else:
        # RL3SB reference in a PSF-forward representation; joint subpixel fit, not raw epoch fitting.
        B = r["B"]
        K = r["K"]
        fp = spline_filter(K)
        ij = grid(61).reshape(2, -1).T / 2
        y = fftconvolve(B, K, mode="same")[50:111, 50:111].ravel() * 4

        def ps(q):
            return (
                map_coordinates(
                    fp,
                    (2 * (ij[:, None, :] - q) + 28).transpose(2, 0, 1)[::-1],
                    prefilter=False,
                    order=3,
                )
                * 4
            )

        ws = np.array([1.25, 2.0, 3.6, 6.5])
        margin = 1.0
    if lens_psf:
        # Diagnostic only. Intrinsic Gaussian light profiles are blurred before comparing
        # with B*K. Use a padded uniform grid with a twofold sampling.
        assert not classic
        lensgrid = grid(117).reshape(2, -1).T / 2
        ws = np.array([0.55, 1.4, 3.2, 6.3])
    # Keep the static lens center distinct from the counterimage.
    cent = np.array([-1.05, 0.12]) if tag == "cusp" else np.array([0.46, 0.14])
    cent *= scale

    def parts(par):
        xy = par[: 2 * n].reshape(n, 2)
        cx, cy, ax, ay = par[2 * n : 2 * n + 4]
        x, y0 = ((lensgrid if lens_psf else ij) - [cx, cy]).T
        a, b = np.array([ax, ay]) / np.sqrt(1 + ax * ax + ay * ay)
        rr = ((1 - a) * x * x + (1 + a) * y0 * y0 - 2 * b * x * y0) / (
            1 - a * a - b * b
        )
        gal = np.exp(-0.5 * rr[:, None] / ws**2) / (2 * np.pi * ws**2)
        if lens_psf:
            gal = fftconvolve(
                gal.reshape(117, 117, 4), K[:, :, None], axes=(0, 1), mode="valid"
            ).reshape(-1, 4)
        return np.column_stack([ps(xy), gal, np.ones(len(y))])

    param = np.r_[seed.ravel(), cent, 0, 0]
    M = parts(param)
    f = nnls(M[:, :-1], y)[0]
    # Bound only static initial fluxes / position search; signed epochal changes are free.
    lo = np.r_[
        np.maximum(seed - 0.95, prior - margin).ravel(),
        cent - 0.9,
        -0.9,
        -0.9,
        np.zeros(n + 4),
        -180.0,
    ]
    hi = np.r_[
        np.minimum(seed + 0.95, prior + margin).ravel(),
        cent + 0.9,
        0.9,
        0.9,
        np.full(n + 4, 1e7),
        180.0,
    ]
    x = np.r_[param, np.maximum(f, 200.0), 0.0]

    def fun(x):
        return parts(x) @ x[-n - 5 :] - y

    x = np.clip(x, lo + 1e-6, hi - 1e-6)
    result = least_squares(
        fun, x, bounds=(lo, hi), x_scale="jac", max_nfev=160, ftol=1e-9
    )
    p = result.x
    model = parts(p)
    xy = p[: 2 * n].reshape(n, 2)
    I = p[-n - 5 : -5]
    dist = cdist(xy, xy) + np.eye(n) * 100
    return (
        xy,
        I,
        p,
        dict(
            rms=float(np.std(fun(p))),
            minsep=dist.min(),
            converged=bool(result.success),
            atbound=bool(np.any(abs(result.active_mask[: 2 * n]))),
            mins=I.min(),
            cond=np.linalg.cond(model[:, :n]),
        ),
    )
