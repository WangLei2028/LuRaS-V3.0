from base import *


def start(p, d):
    d.mkdir(parents=True, exist_ok=True)
    if (d / "obs.npz").exists():
        return
    data = []
    bad = []
    stars = []
    for path in sorted(k for k in p.iterdir() if k.is_dir() and k.name.isdigit()):
        try:
            img, h = fits.getdata(path / "0.fits", header=True)
            ps = fits.getdata(path / "psf.fits").astype(float)
            assert img.shape == (100, 100) and np.isfinite(img).all(), str(img.shape)
            assert ps.shape == (151, 151) and np.isfinite(ps).all() and ps.sum() > 0, (
                str(ps.shape)
            )
            med, sig = sky(img)
            assert sig > 0
            c, z, J = wcs(h)
            ps /= ps.sum()
            data.append(
                (
                    h["MJD"],
                    int(path.name),
                    img - med,
                    ps,
                    med,
                    sig,
                    c,
                    z,
                    J,
                    h["MAGZPT"],
                )
            )
        except Exception as e:
            bad.append((path.name, str(e)))
    data.sort(key=lambda x: x[0])
    tm, vid, X, P, bg, sig, C, Z, J, zp = map(np.array, zip(*data))
    mid = np.median(Z, axis=0)
    A = np.linalg.inv(J)
    ctr = C + np.einsum(
        "tij,tj->ti", A, (mid - Z) * [-np.cos(np.deg2rad(mid[1])), 1] * 18000
    )
    r = np.hypot(*grid(151))
    width = np.sqrt(4 * (P > P.max((1, 2))[:, None, None] / 2).sum((1, 2)) / np.pi)
    factors = 10 ** (0.4 * (32.15 - zp))
    np.savez(
        d / "obs.npz",
        tm=tm,
        vid=vid,
        X=X * factors[:, None, None],
        P=P,
        bg=bg,
        sig=sig * factors,
        C=C,
        Z=Z,
        A=A,
        ctr=ctr,
        zp=zp,
        mid=mid,
        width=width,
        factors=factors,
    )
    dump(d / "issues.json", bad)
    print(
        p,
        len(data),
        bad[:3],
        np.ptp(ctr, axis=0),
        np.percentile(width, [0, 50, 100]),
        np.unique(zp)[:4],
    )


from base import *


# Measure independent positions and local sky levels from star stamps.
def entry(file, ps):
    a, h = fits.getdata(file, header=True)
    if min(a.shape) < 50 or not np.isfinite(a).all():
        return
    ny, nx = a.shape
    c, z, M = wcs(h)
    xc, yc = c
    # truncated stamps use WCS but center unknown. Keep full size for robust reference stars.
    if nx != 100 or ny != 100:
        return
    cut = a[31:70, 31:70]
    yy, xx = np.indices(cut.shape)
    v = cut[np.hypot(xx - 19, yy - 19) > 12]
    sky0, sig = robust(v)
    if sig <= 0 or (cut[17:22, 17:22].max() - sky0) < 7 * sig:
        return
    r = fitctr(a, ps)
    if np.linalg.norm(r[:2] - c) > 2 or r[2] <= 0:
        return
    return cut - sky0, r, c, z, M


def collect(p, d):
    fn = d / "stars.npz"
    if fn.exists():
        return
    z = np.load(d / "obs.npz")
    P = z["P"]
    vid = z["vid"]
    n = len(vid)
    sc = z["factors"]
    stars = sorted(
        set(
            int(f.stem)
            for j in vid[:15]
            for f in (p / str(j)).glob("*.fits")
            if f.stem.isdigit() and int(f.stem) > 0
        )
    )
    loc = np.full((n, len(stars), 5), np.nan)
    cent = np.full((n, len(stars), 2), np.nan)
    world = cent.copy()
    mat = np.full((n, len(stars), 2, 2), np.nan)
    cuts = np.zeros((n, len(stars), 39, 39), np.float32)
    for i, v in enumerate(vid):
        for j, k in enumerate(stars):
            f = p / str(v) / f"{k}.fits"
            if not f.exists():
                continue
            try:
                t = entry(f, P[i])
                if t is None:
                    continue
                a, r, c, u, m = t
                cuts[i, j] = a * sc[i]
                loc[i, j] = r
                cent[i, j] = c
                world[i, j] = u
                mat[i, j] = m
            except (ValueError, OSError, KeyError):
                continue
    mid = np.nanmedian(world, 0)
    offset = (
        (world - mid)
        * np.stack([-np.cos(np.deg2rad(mid[:, 1])), np.ones(len(mid))], 1)
        * 18000
    )
    pos = offset + np.einsum("nsij,nsj->nsi", mat, loc[:, :, :2] - cent)
    residual = pos - np.nanmedian(pos, 0)
    good = (
        (np.abs(residual).max(2) < 0.15)
        & (loc[:, :, 2] > 12000)
        & (loc[:, :, 3] < 4)
        & (np.nanmedian(loc[:, :, 3], 0) < 2.5)
    )
    flux = loc[:, :, 2] * sc[:, None]
    avg = np.nanmedian(flux, 0)
    good &= abs(flux / avg - 1) < 0.08
    select = (good.sum(0) >= 30) & (
        np.nanstd(np.where(good, flux / avg, np.nan), axis=0) < 0.03
    )
    good &= select
    ref = np.nanmean(np.where(good[:, :, None], pos, np.nan), 0)
    pix = np.einsum("nsij,nsj->nsi", np.linalg.inv(mat), ref - offset) + cent - 31
    bright = np.argsort(-np.nan_to_num(avg, nan=-1.0))
    # Maximum of 16 bright, stable, well-centred field stars per visit
    keep = np.zeros_like(good)
    for i in range(n):
        keep[i, bright[good[i, bright]][:16]] = True
    dump(
        d / "star_meta.json",
        dict(
            n=len(stars), usable=int(select.sum()), nst=keep.sum(1).tolist(), ids=stars
        ),
    )
    print(
        p,
        len(stars),
        select.sum(),
        np.percentile(keep.sum(1), [0, 50, 100]),
        np.nanmedian(np.where(good, flux / avg, np.nan)),
    )
    np.savez(
        fn,
        cuts=cuts,
        loc=loc,
        pix=pix,
        mat=mat,
        bright=bright,
        keep=keep,
        ids=stars,
        flux=flux,
        avg=avg,
    )
