import sys, os, numpy as np, csv, json, time, traceback
from pathlib import Path
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import map_coordinates, maximum_filter, gaussian_filter, shift
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist


def dump(p, v):
    p.write_text(json.dumps(v, indent=1, default=lambda x: x.item()))


def write(p, rows):
    with p.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def grid(n):
    y, x = np.indices((n, n), dtype=float) - (n - 1) * 0.5
    return np.array([x, y])


def sample(im, xy, order=3):
    return map_coordinates(im, xy[::-1], order=order, mode="constant", cval=0.0)


def project(im, c, A, n, scale=1, order=3):
    return sample(
        im, np.einsum("ij,jkl->ikl", A, grid(n) / scale) + c[:, None, None], order
    )


def robust(x):
    v = np.median(x)
    a = 1.4826 * np.median(abs(x - v))
    return v, a


def sky(d):
    y, x = np.indices(d.shape)
    r = np.hypot(x - 49.5, y - 49.5)
    u = d[(r > 26) & np.isfinite(d)]
    med, s = robust(u)
    for _ in range(3):
        sel = u[np.abs(u - med) < 3 * s]
        med = sel.mean()
        s = sel.std()
    return med, s


def wcs(h):
    w = WCS(h)
    cen = (np.array([h["NAXIS1"], h["NAXIS2"]]) - 1) / 2
    z = w.all_pix2world([cen, cen + [1, 0], cen + [0, 1]], 0)
    J = ((z[1:] - z[0]) * np.array([-np.cos(z[0, 1] * np.pi / 180), 1]) * 18000).T
    return cen, z[0], J


def fitctr(img, psf):
    # estimate center of the central object, fit the provided PSF with local offset
    ny, nx = img.shape
    xy = np.array([nx // 2, ny // 2])
    D = img[xy[1] - 7 : xy[1] + 8, xy[0] - 7 : xy[0] + 8]
    sky, sig = robust(img)
    D = D - sky
    g = grid(15)
    from scipy.ndimage import spline_filter

    p = spline_filter(psf[55:96, 55:96])

    def model(q):
        a, b, f, s = q
        profile = map_coordinates(
            p,
            (g + 20 - np.array([a, b])[:, None, None])[::-1],
            order=3,
            prefilter=False,
        )
        return (f * profile + s - D).ravel()

    fit = least_squares(model, [-0.5, -0.5, D.sum(), 0.0], x_scale="jac", max_nfev=20)
    a, b, f, s = fit.x
    return np.r_[xy + [a, b], f, np.std(fit.fun) / sig, sig]
