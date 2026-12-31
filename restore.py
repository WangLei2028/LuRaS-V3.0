"""Band-limited coaddition and Richardson-Lucy restoration."""

from reconstruct import *
from scipy.fft import rfftn, irfftn, next_fast_len
import argparse


def commit(f, **k):
    tmp = f.with_suffix(".part.npz")
    np.savez(tmp, **k)
    tmp.replace(f)


def idrive(stack, ctr, A, s, points):
    n = 80 * s + 1
    Y = stack[:, 18:83, 18:83].astype(float)
    N = len(Y)
    maps = (
        np.einsum(
            "tij,tjkl->tikl",
            np.linalg.inv(A),
            grid(65)[None] + 50 - ctr[:, :, None, None],
        )
        * s
        + n // 2
    )
    maps = np.ascontiguousarray(np.moveaxis(maps, 1, -1))
    weight = (np.hypot(*grid(65)) < 37).astype(np.float32)
    opts = (
        dict(iscale=1.0, pixel_scale_ratio=1 / s)
        if "iscale" in signature(Drizzle.add_image).parameters
        else dict(scale=1.0)
    )
    fr = np.hypot(fftfreq(n)[:, None], rfftfreq(n)) * s
    taper = 0.5 + 0.5 * np.cos(np.pi * np.clip((fr - 0.66) / 0.16, 0, 1))
    im = np.zeros((n, n))
    res = Y.copy()
    snap = {}
    for k in range(1, max(points) + 1):
        dr = Drizzle(kernel="square", out_shape=(n, n))
        for i in range(N):
            dr.add_image(
                res[i],
                exptime=1.0,
                pixmap=maps[i],
                weight_map=weight,
                pixfrac=0.8,
                **opts,
            )
        a = np.where(dr.out_wht > 0, dr.out_img, 0.0)
        im += irfft2(rfft2(a) * taper, s=(n, n))
        if k in points:
            snap[k] = im / s**2
        if k < max(points):
            res = Y - sample(im, maps.transpose(3, 0, 1, 2))
    return snap


def rlseq(sci, K, sigma, points, x=None, start=0):
    # Identical linear, zero-padded 'same' convolutions; cache the PSF spectra.
    shift = 3 * sigma
    Z = sci + shift
    NN = np.where(Z < 1e-8, Z, 0.0)
    A = np.maximum(Z, 1.0e-8)
    if x is None:
        x = A.copy()
    n = len(x)
    b = len(K) // 2
    m = next_fast_len(n + 2 * b, real=True)
    shape = (m, m)
    h = rfftn(K, shape)
    ht = rfftn(K[::-1, ::-1], shape)

    def cv(v, ps):
        return irfftn(rfftn(v, shape) * ps, shape)[b : b + n, b : b + n]

    den = cv(np.ones_like(A), ht)
    for r in range(start + 1, max(points) + 1):
        v = cv(x, h)
        assert v.min() > 0 and np.isfinite(v).all(), r
        x *= np.maximum(0.0, cv(A / v, ht)) / den
        if r in points:
            yield r, x - shift - abs(NN), x
