"""V3 refinement in spatial slots. No score table or input light curve is used."""

import numpy as np
import contrast, normal, baseline
from base import grid
from native import PSF


def refine(z, v, R, B, u, tag):
    """Preserve the V2 group sum in the contrast step. Fit the zero point last."""
    if len(z["vid"]) < 24 or np.ptp(z["factors"]) != 0:
        raise ValueError("Need 24 or more visits and a common photometric scale")
    diagnostics = {}
    xy = u["xy"]
    f = u["flux"]
    n = len(xy)
    if tag in ("fold", "cusp"):
        q = contrast.series(B, z, xy, R, tag)
        O = q["Q"]
        trial = q["trial"] @ O
        f = contrast.modify(
            f, np.column_stack([trial[:, j, k] for k, j in enumerate(q["choice"])]), O
        )
        diagnostics.update(
            mode_basis=O, layouts=q["params"][q["choice"]], group=q["group"]
        )
    ids = np.argsort(-z["P"].max((1, 2)))[:24]
    sky = []
    kerns = []
    g = grid(217) / 4
    for i in ids:
        sky.append((R[i].T @ (grid(29).reshape(2, -1) + 50 - z["ctr"][i, :, None])).T)
        kerns.append(PSF(z["P"][i])(np.einsum("ij,jab->iab", R[i], g)))
    data = z["X"][ids, 36:65, 36:65].reshape(len(ids), -1)
    factor = z["factors"][0]
    mu = (f * factor).mean(0)
    state = dict(
        xy=xy,
        sky=np.array(sky),
        mu=mu,
        df=(f * factor)[ids] - mu,
        data=data,
        err=np.sqrt(z["sig"][ids, None] ** 2 + factor * np.maximum(0, data)),
        psf=np.array(kerns),
        centers=v["params"][:, 2 * n : 2 * n + 2],
    )
    mat = normal.prepare(state, 24)
    c = baseline.smooth(mat)["center"]
    best = min(
        [
            dict(width=h, **baseline.smooth(mat, width=h, start=c))
            for h in [0.7, 0.9, 1.1, 1.35, 1.65]
        ],
        key=lambda a: a["obj"],
    )

    delta = (best["mu"] - mu) / factor
    flux = f + delta
    if not np.isfinite(flux).all():
        raise ArithmeticError("Nonfinite V3 flux")
    if not best["success"]:
        import warnings

        warnings.warn(
            "Baseline optimization did not converge. Inspect baseline_gradient."
        )
    return dict(
        flux=flux,
        tm=u["tm"],
        vid=u["vid"],
        xy=xy,
        factor=z["factors"],
        v2_flux=u["flux"],
        contrast_flux=f,
        baseline_shift=delta,
        baseline_converged=best["success"],
        baseline_gradient=best["grad"],
        baseline_visits=ids,
        baseline_width=best["width"],
        **diagnostics,
    )
