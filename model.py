import json, sys, time, argparse
from pathlib import Path
import numpy as np
from restore import idrive, rlseq, commit, robust, grid, sample
from pilot import solve, prepare_frames, read

from positions import fitpos
from base import project
from native_ap import sectors
from types import SimpleNamespace


def five(z, st, tag, scale):
    ids = np.argsort(-z["P"].max((1, 2)))[:5]
    pts = []
    fs = []
    flag = []
    params = []
    for i in ids:
        im = project(z["X"][i], z["ctr"][i], z["A"][i], 161, 2) / 4
        xy, I, par, q = fitpos(tag, scale, im, z, dict(best=i), st, True)
        if not q["converged"]:
            raise RuntimeError("nonconverged single-frame fit")
        params.append(par)
        pts.append(xy)
        fs.append(I)
        flag.append(q["atbound"])
    xy = np.median(pts, axis=0)
    W, _ = sectors(SimpleNamespace(n=51, cat={tag + "_rl": xy}), tag, np.zeros((1, 2)))
    return dict(
        params=np.array(params),
        ids=ids,
        xy=xy,
        W=W[0],
        F=np.array(fs),
        anchor_bounds=np.array(flag),
    )


def new_reference(z, s, i, k):
    ctr, A = z["ctr"], z["A"]
    ps = np.array(
        [
            sample(p, grid(100) + 75 + 49.5 - u[:, None, None])
            for p, u in zip(z["P"], ctr)
        ]
    )
    sci = idrive(z["X"], ctr, A, s, [i])[i]
    ker = idrive(ps, ctr, A, s, [i])[i]
    rad = np.hypot(*grid(80 * s + 1)) / s
    K = np.maximum(ker, 0) * np.clip((14 - rad) / 3, 0, 1)
    K = K[26 * s : 54 * s + 1, 26 * s : 54 * s + 1]
    K /= K.sum()
    sig = robust(sci[(rad > 19) & (rad < 27)])[1]
    return next(rlseq(sci, K, sig, [k]))[1]


def new_updc(z, s, k):
    from updc3sb import Operator

    op = Operator(z, s, 50)
    bg = 3 * op.sig
    B = bg.min()
    corr = op.obs + np.repeat(bg, op.counts)
    NN = op.drizzle(np.abs(np.where(corr < 1e-8, corr, 0.0)))
    A = np.maximum(1e-8, corr)
    x = op.drizzle(A)
    op.iterate(x, A, bg - B, k)
    X = (x - B - NN) / (s * s)
    result = np.zeros((80 * s + 1, 80 * s + 1))
    off = 40 * s - len(X) // 2
    result[off : off + len(X), off : off + len(X)] = X
    return result


def estimate(a):
    df = a["W"]
    I = np.median(a["F"] - df[a["ids"]], axis=0)
    if "scene" in a:
        ids = a["sids"]
        I[0] = np.mean(a["scene"][4 : 4 + len(ids)] - df[ids, 0])
    err = np.sqrt(np.diagonal(a["WC"], axis1=1, axis2=2))
    return dict(
        df=df,
        I=I,
        err=err,
        xy=a["xy"],
        flux=(df + I) / a["factor"][:, None],
        tm=a["tm"],
        vid=a["vid"],
    )
