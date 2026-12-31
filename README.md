# LuRaS V3.0 · Differential modes and joint flux baselines

**Luminosity Ratio Sensing (LuRaS)** measures individual light curves of strongly lensed quasars from multi-epoch images with different point-spread functions (PSFs).

V3 builds on the V2 estimator. It replaces the differential variability of close groups using elliptical apertures, then fits the mean point-source fluxes jointly with the extended lens and host light.

[Companion implementation · LuRaS V2.0](https://github.com/WangLei2028/LuRaS-V2.0) · [Interactive light curves](#interactive-light-curves)

## Method

1. Apply sky subtraction and photometric scaling. Fit positions and initial fluxes using the five visits with the highest normalized PSF peaks.
2. Make one 3× reference from all usable visits. The default is 5,000 UPDC updates. The alternative uses two total iDrizzle passes and 5,000 Richardson–Lucy (RL) updates. Both routes use the three-sigma pedestal and negative-tail backfill.
3. Transfer the scene to each detector at native seeing. For folds and cusps, split the central rectangle at the projected midpoints of the close images. Use disks for separated images.
4. Measure the observation and prediction through identical sky partitions. Convert the aperture log ratios into signed differences. Solve jointly with the PSF response matrix and aperture covariance.
5. Anchor the fitted changes on the sharp visits. For cusp A use a local fit on 16 visits with a pilot estimate of the bright triplet wings.
6. For folds and cusps, test 102 fixed layouts per group. Choose one per orthonormal contrast by minimizing mean predicted variance. Replacing these modes preserves each visit’s group sum and each light curve’s mean at this stage.
7. Holding the centered variations fixed, estimate the point-source means, positional nuisance terms and extended light on the 24 sharpest visits. Select one of five smooth-component widths using the pixel fit and a marginal penalty. Each output curve receives one constant offset.

## Installation and numerical checks

Use Python 3.13 for the reference dependency set. Install a C99 compiler and the double-precision FFTW3 development package (for example, `libfftw3-dev` on Debian or Ubuntu). Run from this repository’s root in a Bash shell.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-tested.txt
bash build.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -v
python luras.py --version
```

The tests need no survey data. The build uses `pkg-config` when available. Set `FFTW_PREFIX` to a custom prefix containing `include/fftw3.h` and `lib/` if necessary. Use standard Python mode with assertions enabled. The original measurements used the versions pinned in `requirements-tested.txt`. The unpinned requirements are provided for other environments.

## Run on LTDE Round 0

See [Neira et al. (2025), The Lens Time Delay Experiment](https://arxiv.org/abs/2504.16249) for the simulations. Set `LTDE_ROOT` to your Round 0 directory. Each system has numeric visit directories containing `0.fits` (science), `psf.fits` and numbered stellar stamps. Host and deflector factors in the path select files only.

```bash
export LTDE_ROOT=/path/to/round0
python luras.py "$LTDE_ROOT/fold/10/050/050" run_updc --geometry fold --scale 1
python luras.py "$LTDE_ROOT/fold/10/050/050" run_rl --geometry fold --scale 1 --route rl --calibrated run_updc/input
```

Use new output directories. To reuse a matching reference pass `--reference run_updc/reference.npy` with the correct route. This skips restoration. The reference must use the same field, normalization and sky grid. The CLI also accepts a 150 × 150 UPDC core. Use `--steps` only when changing the restoration depth intentionally.

| Argument | Values |
| --- | --- |
| `--geometry` | `double`, `cross`, `fold`, `cusp` |
| `--scale` | 0.75, 1 or 1.5 for folders 07, 10 or 15 |
| `--route` | `updc` (default) or `rl` |
| `--steps` | 5000 by default |

## Products and limitations

- `slots.csv` contains time, visit ID and fluxes in input ADU for spatial slots numbered from zero.
- `reference.npy` stores calibrated flux per fine cell. UPDC uses a central 150 × 150 window padded for transfer.
- `input/` contains the calibrated data and stellar measurements unless `--calibrated` supplied them. Review `issues.json` for skipped visits.
- `model.npz` contains the flux array, positions `xy`, calibration `factor`, times `tm` and visit IDs `vid`. The arrays `v2_flux`, `contrast_flux` and `baseline_shift` expose the successive estimates. Reported flux is `contrast_flux + baseline_shift`. Check `baseline_converged`, `baseline_gradient`, `baseline_width` and `baseline_visits` before interpretation. Close groups include `group`, `mode_basis` and `layouts` (core scale, axial bins, outer scale, rings, sectors).

V3 does not propagate the full covariance through layout selection and the joint fit. Its CSV omits error bars. The joint baseline assumes at least 24 usable visits and a common photometric factor as in Round 0.

The Round 0 adapter assumes 100 × 100 science cutouts, 151 × 151 supplied PSFs, 0.2 arcsec per pixel and the experiment’s PC conventions. Field-star selection requires at least 30 good visits per selected star. The search windows in `positions.py` use known geometry and scale. Other instruments require independent validation of astrometry, sampling, PSFs, masks and calibration.

The solver needs no injected positions or light curves. It writes in spatial order. Simulation identities in the viewer use an earlier truth-assisted mapping. Round 0 served for both development and evaluation. For V1, some archived offsets used the injected light curves, so the viewer omits absolute V1 scores. No results here establish independent time-delay accuracy.

### Release checks

We replayed the measurement stage on one Double, Cross, Fold and Cusp system each (radius scale 1, host and lens factors 0.5). With stored calibrated inputs and matching 5,000-step references for each reconstruction route, all 2,968 flux values agreed exactly with the corresponding archived results in the original environment. This check covers the eight selected runs. It does not test every case or guarantee identical floating-point results on other platforms.

## Citation and license

See [CITATION.cff](CITATION.cff) for the software authors and version. The original LuRaS source code is distributed under the [MIT License](LICENSE). Third-party dependencies retain their licenses. The UPDC backend links to a separately installed [FFTW3](https://fftw.org/doc/License-and-Copyright.html). This repository does not distribute compiled binaries.

## Interactive light curves

**[Explore all 108 systems and nine methods](https://wanglei2028.github.io/LuRaS-V3.0/)** · [Download the standalone HTML](https://raw.githubusercontent.com/WangLei2028/LuRaS-V3.0/main/docs/index.html)

Choose a lens configuration and image or pair, compare V1, V2, V3 and the subtraction methods, or inspect the full sample. The Appendix C buttons open seven illustrative cases selected for high relative V3 gains. Each system has 106 matched visits. Save a plot as SVG or export its measurements as CSV. To run offline, open [docs/index.html](docs/index.html) from a local clone.

The viewer embeds the comparison measurements and injected fluxes from the [LTDE Round 0 simulations](https://arxiv.org/abs/2504.16249). The code license does not grant rights to the embedded LTDE data. Please credit the experiment and follow the original data terms.
