"""LuRaS V3.0: lensed quasar photometry in spatial slot order."""

__version__ = "3.0.0"
import argparse
from pathlib import Path
import numpy as np
from astropy.io import fits
from model import (
    five,
    estimate,
    new_updc,
    new_reference,
    read,
    solve,
    prepare_frames,
    commit,
)
from transfer import partitions, visit_frames
from deblend import fit_increments
from counterimage import dataset, fit


def rotation(folder, visits):
    headers = [fits.getheader(folder / str(int(v)) / "0.fits") for v in visits]
    if not np.array_equal(visits, [h["VISIT"] for h in headers]):
        raise ValueError("Inconsistent exposure identifiers")
    pc = (
        np.array(
            [[[-h["PC1_1"], -h["PC1_2"]], [h["PC2_1"], h["PC2_2"]]] for h in headers]
        )
        * 18000
    )
    u, _, vt = np.linalg.svd(np.linalg.inv(pc))
    r = u @ vt
    if np.any(abs(np.linalg.det(r) - 1) > 1e-9):
        raise ValueError("Unexpected parity")
    return r


def reference(z, route="updc", steps=5000, cache=None):
    if cache is None:
        return (
            new_updc(z, 3, steps) if route == "updc" else new_reference(z, 3, 2, steps)
        )
    b = np.load(cache, allow_pickle=False)
    if route == "updc" and b.shape == (150, 150):
        out = np.zeros((241, 241))
        out[45:195, 45:195] = b
        b = out
    if b.shape != (241, 241) or not np.isfinite(b).all():
        raise ValueError("Invalid reference")
    return b


def measure(z, stars, anchors, tag, ref, rot):
    """Apply the LuRaS V2 estimator. Centers are in native tangent-plane pixels."""
    z = dict(z, A=rot)
    pos = anchors["xy"].copy()
    a = dict(
        ids=anchors["ids"],
        F=anchors["F"],
        tm=z["tm"],
        vid=z["vid"],
        factor=z["factors"],
    )
    if tag == "cusp":
        # The broad-aperture joint shift solution only supplies triplet wings.
        pilot = solve(ref, 3, anchors, prepare_frames(z, stars, anchors, 3, tag))
        ds = dataset(z, anchors, 16)
        scene = fit(ds, 1.25, 3000, "free", pilot["df"])
        pos[0] = scene[:2]
        a.update(scene=scene, sids=ds["visits"])
    ap = partitions(tag, pos, 2)
    rows = [
        fit_increments(fr, pos, ap, j)
        for j, fr in enumerate(visit_frames(z, stars, ref))
    ]
    a.update(
        xy=pos, W=np.stack([r["W"] for r in rows]), WC=np.stack([r["WC"] for r in rows])
    )
    q = estimate(a)
    q.update(
        cov_cal=a["WC"],
        star_shift=np.array([r["star"] for r in rows]),
        n_nonpositive=np.array([r["bad"] for r in rows]),
        factor=z["factors"],
        anchor_ids=a["ids"],
    )
    if "scene" in a:
        q.update(scene=scene, scene_ids=a["sids"])
    if not np.isfinite(q["flux"]).all() or not (q["err"] > 0).all():
        raise ArithmeticError("Invalid photometry")
    return q


def inputs(folder, cache, tag, scale):
    z = read(cache / "obs.npz")
    stars = read(cache / "stars.npz")
    return z, stars, five(z, stars, tag, scale), rotation(folder, z["vid"])


def write(directory, q):
    directory.mkdir(exist_ok=True, parents=True)
    commit(directory / "model.npz", **q)
    n = q["flux"].shape[1]
    cols = ["time", "visit"] + [f"flux_{i}" for i in range(n)]
    np.savetxt(
        directory / "slots.csv",
        np.column_stack([q["tm"], q["vid"], q["flux"]]),
        delimiter=",",
        comments="",
        header=",".join(cols),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    if not __debug__:
        p.error("Run without -O to keep all numerical safeguards enabled")
    p.add_argument("visits", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--calibrated", type=Path, help="Precomputed obs.npz and stars.npz directory"
    )
    p.add_argument(
        "--geometry", required=True, choices=["fold", "cross", "cusp", "double"]
    )
    p.add_argument("--scale", required=True, type=float, choices=[0.75, 1.0, 1.5])
    p.add_argument("--route", choices=["rl", "updc"], default="updc")
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--reference", type=Path)
    args = p.parse_args()
    if not args.visits.is_dir():
        p.error("Visit directory not found")
    if args.steps <= 0:
        p.error("steps must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    cache = args.calibrated
    if cache is None:
        from prepare import start, collect

        cache = args.output / "input"
        start(args.visits, cache)
        collect(args.visits, cache)
    z, st, v, R = inputs(args.visits, cache, args.geometry, args.scale)
    if len(z["vid"]) < 24:
        p.error("V3 requires at least 24 usable visits")
    if np.ptp(z["factors"]) != 0:
        p.error("V3 requires a common calibration factor across visits")
    B = reference(z, args.route, args.steps, args.reference)
    np.save(args.output / "reference.npy", B)
    from refine import refine

    initial = measure(z, st, v, args.geometry, B, R)
    write(args.output, refine(z, v, R, B, initial, args.geometry))


if __name__ == "__main__":
    main()
