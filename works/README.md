# Research notebooks and tools

We use this directory to explore the TDE simulations, check our analysis choices,
and develop results for papers. The notebooks keep the scientific reasoning close
to the figures; the Python tools handle calculations that we need to repeat across
snapshots or runs.

We use notebook prefixes to track maturity. We start each new notebook at `0.1`
and reserve `1.0` for results that we consider finished, or close enough to use in
a paper. We choose when to change that version ourselves. A short exploration can
answer its question and remain at `0.1`; it does not need to become a larger study.

For a quick calculation, roughly less than ten minutes, we usually work in an
existing exploratory notebook. For expensive or repeated work, we extend the
closest suitable command-line tool before adding another script. We keep the
calculations and physical assumptions visible, and save large figure collections
outside notebooks so that we can still open them comfortably over a remote
connection.

We run the tools from the repository root, using our analysis environment
(`richanalysis` on our cluster). For example:

```bash
python works/shock-tde/shock-zoom-caches.py --help
```

Each script opens with a guide to its scientific purpose, input files, output
files, usage and loading examples. We document array shapes, column or key
meanings, units and plotting orientation there, so that we can use a saved result
without reconstructing the calculation from its source. We follow the same
Sphinx/reStructuredText convention as `richio`; helper modules explain how to
call their Python interfaces.

For the loading examples in an interactive Python session at the repository
root, we also put the local packages on the import path:

```bash
PYTHONPATH="$PWD/dev:$PWD/richio" python
```

This lets Python find the `dev` package that applies our plotting style, rather
than the outer source directory of the same name.

We save analysis data and figures under `data/processed/<StudyName>`, retain movie
frames in explicit output directories, and keep plotting configuration under
`.cache/matplotlib`. Our default simulation paths refer to our cluster; the script
guides describe their inputs and available path overrides. When we change a
selection or an input dataset, we choose a new output directory or explicitly
recompute the affected products. Each guide explains which results the tool
reuses when we run it again.

## Shock and dissipation studies

We use these tools to locate dissipation and compare energy budgets across the
three black-hole masses. We keep spatially selected power, shock-finder estimates
and bound-orbital-energy changes distinct because they answer different questions.

| Tool in `shock-tde/` | Question or product |
|---|---|
| [E-t.py](shock-tde/E-t.py) | All-cell orbital, kinetic, gravitational, gas and radiation energy budgets. |
| [Ediss-t.py](shock-tde/Ediss-t.py) | Regional dissipation powers; `--regions standard` or `--regions nozzle-split`. |
| [Rdiss-t.py](shock-tde/Rdiss-t.py) | Dissipation-weighted radius and mean radial direction. |
| [epsilondiss-t.py](shock-tde/epsilondiss-t.py) | Regional power per unit selected mass. |
| [plot-Ediss-t-four-regions.py](shock-tde/plot-Ediss-t-four-regions.py) | Rates and cumulative energy fractions from nozzle-split tables. |
| [SS24-circularization-t.py](shock-tde/SS24-circularization-t.py) | Bound orbital-energy and fallback tables; `--merge-input` combines shards. |
| [regional-circularization-t.py](shock-tde/regional-circularization-t.py) | Regional dissipation divided by fallback circularization power. |
| [nozzle-dissipation-all.py](shock-tde/nozzle-dissipation-all.py) | Internal/kinetic energy and heating-rate proxies within a configurable nozzle wedge. |
| [nozzle-zoom-slices.py](shock-tde/nozzle-zoom-slices.py) | Cached XY physical-field slices and figures. |
| [nozzle-yz-slices.py](shock-tde/nozzle-yz-slices.py) | Cached vertical physical-field and diagnostic slices and figures. |
| [shock-finder-ediss-selection.py](shock-tde/shock-finder-ediss-selection.py) | Shock detector on chosen snapshots; writes surface-cell results. |
| [shock-location-slices.py](shock-tde/shock-location-slices.py) | Histograms and locations of detected shock surfaces. |
| [shock-zoom-caches.py](shock-tde/shock-zoom-caches.py) | Small physical/Mach/geometry NPZ products for presentation notebooks; produces no figures. |
| [trace-cell-histories.py](shock-tde/trace-cell-histories.py) | Contiguous cell-ID census and compact thermodynamic histories, with optional thermal ranking. |
| [pw-orbit-nozzle-slice-test.py](shock-tde/pw-orbit-nozzle-slice-test.py) | Ballistic orbit overlays on existing cached nozzle slices. |

In [the orbital-energy notebook](shock-tde/0.1-orbital-energy-spread.ipynb), we
compare stellar-mass distributions in specific orbital energy at `0.2` and `0.5`
fallback times for the `1e4` and `1e5` runs. We normalize energy by the frozen-in
spread and transform the bound distributions into Keplerian fallback estimates.
These estimates describe the instantaneous energy distributions, rather than a
measured fallback flux. Four figures remain embedded in the notebook, with mass
accounting and snapshot metadata printed beside the calculations.
At these epochs, the interval `-10 < epsilon/Delta_epsilon < 5` contains more
than 99.95% of the selected stellar mass; the low-mass energy tails grow with time.

In [the cell-history notebook](shock-tde/0.1-track-cell-histories.ipynb), we
compare six thermodynamic shapes after surveying all 15,077,536 archived `1e4`
histories. The examples show dense and dilute cooling, the warm branch, and
different reheating sequences against a random background of 100,000 catalogue
histories. We mark turns with their saved times and BH-frame positions, then compare specific
energies, gas entropy, gas/radiation temperatures, height, cell mass, and x(t).
The sign of the stored BH-frame x velocity sets the x(t) line style; persistent
mesh IDs and changing cell masses do not by themselves establish fluid-parcel
histories or identify a heating mechanism.

We also compare a hot nozzle approach, a short resolved departure, and a hot
outgoing start near `1.88 r_p` that lasts another fallback time. The original
nozzle catalogue chiefly follows the approach; it does not supply a sustained
downstream passage. Shared point names connect the thermodynamic tracks, time
series, and orbital plots. The outgoing start does not establish its preceding
pericentre crossing.

We choose between the standard and nozzle-split regions through `Ediss-t.py`,
and combine SS24 time-series shards through the same tool that produces them:

```bash
# Sample the nozzle-split dissipation in ten snapshots.
python works/shock-tde/Ediss-t.py --mode 1 --regions nozzle-split --npoints 10

# Combine existing shards; replace these example filenames with your own.
python works/shock-tde/SS24-circularization-t.py \
    --merge-input data/processed/SS24-circularization-t/shard-a.txt \
    --merge-input data/processed/SS24-circularization-t/shard-b.txt \
    --timeseries-file data/processed/SS24-circularization-t/combined.txt \
    --require-contiguous
```

We can merge any number of shards that share the SS24 column schema. The tool
checks for conflicting snapshot duplicates and requires `--overwrite` before
replacing an existing destination. To include an earlier checkpoint, we pass it
as another `--merge-input`.

For shock zooms, we first run `shock-finder-ediss-selection.py` to identify the
surface cells. We then use the shock-finder dissipation-analysis notebook to
estimate their individual powers. `shock-zoom-caches.py` brings these results
together with small field grids that we can load in the presentation notebooks.
Its opening guide lists every output key and shows how to load and plot the
arrays; `--list-only` shows the four cases we currently use.

For [thermodynamic trajectories](shock-tde/0.1-track-cell-histories.ipynb), we
choose persistent IDs before ranking their late reheating and dissipation.
In the `1e4` run, 2,712 stellar candidates survive every snapshot from 0 through
151, spanning 5.80 days. We retain six distinct paths with late reheating factors
of about 23–68. Their ID list, small history tables and selection metadata are
in `data/processed/ThermodynamicTracks/1e4/`; the notebook reads those tables
directly and retains the figures as embedded outputs. These paths follow
persistent mesh cells; mass exchange means they are not exact fluid-parcel tracks.
Their BH-frame x–y projections show an outward excursion to 2.63–2.79 AU
(44–47 pericentre radii), followed by a return inward. At snapshot 151 their
three-dimensional radii are 0.10–1.12 AU. We correct snapshots 0–20 with the
simulation's moving-frame orbit and leave later BH-frame positions unchanged;
the notebook includes the full paths with a pericentre circle, and final x/y/z values.

We also retain all 15,077,536 continuous, physically valid stellar intervals lasting
at least one fallback time (2.656037932 days) within snapshots 0–151, alongside the
original six histories. The 70.1 GiB archive, ID list and metadata are
`one-tfb/{histories.h5,ids.txt,metadata.json}` below the same data directory.
The notebook plots ten of the 2,712 full-run survivors (`[::270][:10]`) and
ten of the 205 nozzle candidates (`[::20][:10]`), without additional cuts.
Full-run endpoints are circles and nozzle endpoints are squares, with matching
categorical colours in the density–temperature and x–y plots. There are no ID
legends or population background. Edit `full_run_sample` and `nozzle_sample`
to choose examples; `read_track(ID)` reads only that cell's rows and returns
arrays with physical units and BH-centred coordinates.
The data-directory README also shows direct HDF5 access. Figures stay embedded
in the notebook; no figure files are exported.

The separate `ThermodynamicTracks/1e4/nozzle/` catalogue contains 205 IDs with
at least two saved points satisfying `t > 0.5*t_fb`, three-dimensional
`r < 2*r_p`, and BH-frame `x > 0`; 44 have at least three such points.
We require a continuous valid history of at least `1.5*t_fb` (3.98 days).
`ids.txt`, `catalogue.tsv`, and `metadata.json` index the existing archive;
no histories are copied. The table
records consecutive near-point counts and time available before/after the
near-nozzle samples. This is a geometric candidate selection, not a confirmed
shock classification. Reproduce it with `trace-cell-histories.py nozzle`
using `--min-duration-tfb 1.5 --after-tfb 0.5 --radius-rp 2 --min-points 2`;
the script's opening guide gives input/output paths and loading examples.
Of these 205 cells, 166 have at least two consecutive near-nozzle samples and
12 have at least three consecutive samples. Tracking after the last near-nozzle
sample is short: 131 histories end there, and the longest continuation is
0.080 fallback times. The catalogue mainly covers approach and near-nozzle
evolution, without sustained downstream tracking.

The highlighted thermodynamic paths use a shared logarithmic colour scale for the corrected
three-dimensional BH distance. Dashed curves mark LTE radiation–gas pressure
equality, with EOS gas pressure and radiation pressure `4*sigma_SB*T**4/(3*c)`
using `unyt` constants. The setup imports the actual local `dev` package so its
plotting style is applied, including its categorical palette in the x–y plots.

## Dynamics and fallback

In [the angular-profile notebook](dynamics/0.1-all-angular-distributions.ipynb),
we compare the `1e4` high/mid/low-resolution runs near `0.308`, `1`, and
`1.5 t_fb`, adding both stream-refinement runs at the first epoch. Three
embedded four-panel figures show mass-averaged gas/radiation temperatures,
density, gas/radiation pressures, and `|vz|`. We sum native-cell `rho V`
weights in 90 uniform 2-degree azimuth bins over BH-frame `x > 0`, including
all stored radii and heights, without spatial or temporal interpolation.
Radiation quantities and velocity magnitudes are calculated before averaging.
The early stream-refined runs have substantially lower gas-temperature and
vertical-speed peaks and agree more closely with each other, while their
density peaks still differ. The later high/mid/low profiles retain differences
in density, gas temperature, and vertical speed; this first check does not
show full convergence. Actual nearest-snapshot times accompany each figure.
The separate cell-width section adds the spherical-radius cut `r < 1.5 r_p`
to `x > 0`, retaining the same angular bins, epochs, and mass weights for
the equivalent-sphere diameter `d = 2*(3*V/(4*pi))**(1/3)`, calculated per cell
before averaging. We select whole cells by their BH-frame representative
positions. Three additional single-panel figures retain widths in
solar radii. Near `phi = 0` at the early epoch the mean diameter decreases through low, mid,
high, Stream 1, and Stream 2 resolution. This checks native cell size rather
than directional cell width or stream thickness.
The final cell overlays the high-resolution run's three angular paths in
mass-averaged gas temperature and density, retaining the thermodynamic
section's unrestricted `x > 0` selection. Grey contours use
`s_gas(rho,T) + 4*a*T**3/(3*rho)` on a 250-by-250 logarithmic EOS grid.
Dark dashed contours add Rosseland specific opacity in `cm^2/g` from
`richio.opacity.rosseland_opacity` on exactly the same grid, using the STA
table's interpolation in log temperature and log density.
The entropy contours are equilibrium gas-plus-radiation references, assuming a common
temperature; the curves connect angular bins rather than track fluid parcels.
The final section loads its three snapshots independently of the earlier plots.
The later angular paths occupy much higher densities and extend to higher gas
temperatures than the early path; the contour comparison is a thermodynamic
reference, not a measurement of a parcel's entropy change.

In [the fallback-rate notebook](dynamics/0.1-fallbackrate.ipynb), we compare the
signed pericenter flux at all 620 cached snapshots with the orbital-energy
prediction at about `0.15 t_fb`, a fiducial multiple-return rate
`sum(M_b(t/n)/n)`, a capped energy-loss model, and its circularization cutoff
variant. All three original figures retain these five curves on the same
signed logarithmic axes. All multiple-return models retain the mass (`f = 1`).
The loss model removes `delta_epsilon = chi * GM/(4*r_p)` per return and uses
the arrival-time Jacobian to convert the ballistic rate. It stops losing energy
at binding `epsilon_c = GM/(4*r_p)` but keeps counting subsequent crossings at
the final period; initially deeper bins keep their original period. The model
does not include accretion.

The ballistic inputs are snapshots 34/79/104 at
`0.154531 / 0.151862 / 0.151940 t_fb` for 1e4/1e5/1e6, from
`dev.tde.ballistic_fallback(run, tfb=0.15)`, which caches them in
`data/processed/FallbackRate/energy-<run>-t0.15.txt` on first use.

We extended the 1e5 flux table with snapshots 208–250 using job `5752924`
(`sbatch jobs/submit-fallback-rate.sh 2`), which completed successfully.
All original 208 measurements are preserved. The 251-snapshot table reaches
`1.436290 t_fb`, where the measured flux is `6.70572 Msun/yr`.
The new measurements use the same nearest-cell `1024 x 2048` plane on
`y=0`, `0<x<5*r_p`, `-5*r_p<z<5*r_p`, with spacing `5*r_p/1024`
in both directions and the rectangular sum of `-rho*vy*dx*dz` over all gas.
The companion half-resolution sums differ by a median `0.69%` and at most
`2.33%` for the 43 new snapshots; every new plane has full box coverage.

The cutoff curve has its own independently fitted `chi`.
It keeps the final dissipating passage and excludes later circulation.
This is a useful precursor to a dissipation calculation: future power would
weight each crossing by `min(delta_epsilon, max(epsilon_c - epsilon_in, 0))`,
where `epsilon_in` is its incoming positive binding energy. No luminosity has
been calculated.

We fit each model's `chi` separately for each run, with equal snapshot
weights in linear rate from
`0.3 t_fb`, without amplitude or time shifts. A scan of `[0, 1]` in steps of
0.001 followed by refinement of every sampled local minimum gives capped-loss
`chi = 0.018253 / 0.065717 / 0.050971` for 1e4/1e5/1e6, with relative RMS
`2.39% / 11.96% / 14.33%`, versus `11.18% / 37.37% / 44.53%` for the fiducial
model. Shorter periods improve the agreement in all three runs. Keeping
circulation accounts for gas that still crosses the measuring plane after
circularization. The capped curves extend through `3 t_fb`. We invert the
arrival map on the original 400 cached energy-time knots plus cap-transition
knots and evaluate the piecewise Jacobian; independent inversions and finer
sampling give consistent results.

The independently fitted cutoff model gives
`chi = 0.018254 / 0.065793 / 0.485409`, with relative RMS
`2.39% / 11.93% / 13.98%`. Its 1e6 fit is influenced by the hard cutoff:
the best value places the third-return onset just beyond the final measured
time. A local minimum at `chi = 0.05140` has a similar `14.12%` residual.
The notebook prints the best candidate minima and plots each model with its
own fitted value through `3 t_fb`.

The final figure compares `chi_cut * mdot / M_b(t)` for all three masses:
solid lines use the cutoff model and dashed lines use measured pericenter flux,
with matching colors for each mass. We linearly interpolate the ballistic rate
at each numerator's time and show `t >= 0.3 t_fb`, masking undefined ratios.
Model curves extend to `3 t_fb`; measured curves stop at the last snapshot.
The final cell runs after common setup and independently reproduces the cutoff
fits from the small text tables. The ratios are dimensionless mass-flux
diagnostics; final-passage energy weighting is still needed for dissipation power.

## Cooling and resolution

In [0.1-shock-front.ipynb](cooling-checks/0.1-shock-front.ipynb), we trace one
streamline through the highest volumetric-dissipation nozzle cell in `1e5`
snapshot 173 (`0.701294 t_fb`). The five native-cell flow panels show a sharp
density rise and vertical braking near the concentrated dissipation and
pressure/temperature peaks, supporting a localized shock-front candidate.
Gas entropy falls downstream; this first inspection does not measure a
shock-normal jump. We use 961 times over +/-700 s (1.4583 s spacing),
nearest-cell midpoint tracing limited to 0.05 Rsun, and 271 distinct visited
cells, with no spatial grid or slice averaging.

In [0.1-cooling-1D-profile-t.ipynb](cooling-checks/0.1-cooling-1D-profile-t.ipynb),
we compare the native gas specific entropy on the central streamline with
`sum(rho V s) / sum(rho V)` over distinct nearest cells sampled by the slice
trajectories. This follows spatial entropy changes in each frozen snapshot;
it does not add radiation entropy. The shared `dev.tde.softened_pw_potential`
reproduces the previous cooling potential numerically, retaining its
`r_s = 2GM/c²`; `dev.tde.pw_potential` retains the simulation's rounded radius.
The five-row figure combines gas/radiation pressure, density, gas/radiation
temperature, velocity, and specific entropy on shared linear axes. We calculate
`P_rad = rho Erad / 3`, `T_rad = (rho Erad / a)**(1/4)`, and
`v_xy = sqrt(vx² + vy²)` per native cell before taking the same mass means.
The velocity panel uses separate axes for `|v_xy|` and `|vz|`; we average
the cell magnitudes before plotting. The specific-energy difference figures
retain the orbital curve and resolve it into changes in the softened PW
potential plus in-plane kinetic energy, `Phi_PW + (vx² + vy²)/2`, and the
vertical kinetic energy, `vz²/2`. Combining the large cancelling in-plane terms
keeps them from dominating the difference plot's axis limits. The same cell
mass weights, first-upstream reference, and circularization scale apply.
We display only the specific-energy differences by default; the notebook's
`cooling.SHOW_ABSOLUTE_ENERGY` switch restores the absolute-energy figures.
The nozzle geometry figure places the x-y density slice above a t-z density
surface at `(x_main(t), y_main(t), z)`, using the vertical sampling method from
`0.1-timescales.ipynb`. The lower panel follows the main trajectory and the
lowest/highest projected launch seeds, retaining their identities if they cross.
Density uses nearest native cells at the tracing times and 201 uniform heights
over at least `[-5, 5] Rsun`, expanded to contain these paths. Actual bounds
and spacings are printed; no vertical integration or averaging is applied.
In the early examples (snapshots 62, 173, and 161 for `1e4`, `1e5`, and `1e6`),
the gas and radiation temperatures track each other closely in `1e4`, while
the higher-mass runs show hotter gas peaks relative to the radiation temperature.

We checked thermodynamic consistency in `1e6` snapshots 161 and 189. Native
temperatures agree with `richio.eos.de2T(rho, sie)` to `1.1e-14` relative error,
and native pressures with `dT2p(rho, T)` to `1.2e-10` along the central paths.
We used native nearest-cell samples, 481 tracing times from -900 to +900 s
(3.75 s spacing), midpoint steps limited to 0.1 Rsun, and the same 5000 launch
points and distinct-cell `rho V` mass means; no spatial regridding is involved.
In snapshot 189, from -300 s to the mean gas-temperature peak at -138.75 s,
mean `Tgas` rises from `3.00e6` to `4.23e7` K and mean gas specific energy
from `6.15e14` to `8.51e15` erg/g. Mean `Trad` rises from `4.16e5` to `7.19e5` K.
At that peak, the mean-pressure ratio `Pgas/Prad` is 0.0425, and the gas-energy
change from the -900 s reference is only `0.00104 GM/(4 rp)`. The gas energy
therefore changes strongly in fractional terms while looking small on the
shared orbital-energy scale. Radiation-pressure dominance is not uniform:
the hottest central cell in snapshot 161 has `Pgas/Prad = 0.63`.

We check the nozzle selection and grid resolution before building a time series.
We compare emission, photon escape and vertical-flow times separately, so that a
short emission time alone does not stand in for efficient net cooling.

In `0.1-timescales-test.ipynb`, we compare direct vertical lines with nearest XY
columns on 81 streamline samples in `1e5` snapshot 200 and `1e4` snapshot 151.
For emission time and optical depth, the adaptive and dense line integrals agree
closely; XY snapping and coarse Z sampling account for the larger profile
differences. Extending the vertical
limit from 10 to 40 pericenter radii barely changes emission times, but changes
the median escape time by 0.76% and 8.45%, respectively, through the height
moment. The escape/vertical-time ordering remains unchanged on every sampled
ray. The executed notebook separates resolution, quadrature, and cutoff effects.

| Tool | Purpose |
|---|---|
| [0.1-timescales-test.ipynb](cooling-checks/0.1-timescales-test.ipynb) | Executed line-integral versus nearest-column comparison, with independent XY/Z refinement and vertical-limit tests. |
| [timescale-maps.py](cooling-checks/timescale-maps.py) | Legacy whole-plane projected timescale maps; definitions differ from the nozzle tools. |
| [nozzle-selection-validation.py](cooling-checks/nozzle-selection-validation.py) | Compare candidate nozzle selections. |
| [nozzle-wedge-validation.py](cooling-checks/nozzle-wedge-validation.py) | Check the angular wedge and cache its direction. |
| [nozzle-timescale-validation.py](cooling-checks/nozzle-timescale-validation.py) | Compare grid resolution and vertical spacing. |
| [nozzle-timescale-series.py](cooling-checks/nozzle-timescale-series.py) | Per-snapshot production caches and time-series aggregation. |
| [nozzle_timescales.py](cooling-checks/nozzle_timescales.py) | Shared physical calculations and cache/statistics API; import this module. |
| [check_nozzle_resolution.py](nozzle-resolution/check_nozzle_resolution.py) | Native-cell volume, size and mass diagnostics with JSONL output. |

## Movies and rendering checks

We retain separate rendering tools where the projection, camera treatment or
physical quantity differs. Their opening guides explain those choices and how
to read the resulting images, movies or numerical data.

| Tool in `movies/` | Purpose |
|---|---|
| [make_gif.py](movies/make_gif.py) | Simple configurable snapshot projection/slice PNGs and GIFs. |
| [render_evolution.py](movies/render_evolution.py) | One movie over a sequence of snapshots. |
| [render_evolution_multi.py](movies/render_evolution_multi.py) | Multiple fields with frame-window resume. |
| [render_wind_proj_evolution.py](movies/render_wind_proj_evolution.py) | Wind projections with gas selections. |
| [render_tde_movies.py](movies/render_tde_movies.py) | Established TDE projection/slice movie recipes. |
| [render_volume_movie.py](movies/render_volume_movie.py) | Volume-rendered movies. |
| [render_movie_mpi.py](movies/render_movie_mpi.py) | MPI-distributed snapshot rendering. |
| [render_rosseland_movie.py](movies/render_rosseland_movie.py) | Rosseland optical-depth views. |
| [scan_color_range.py](movies/scan_color_range.py) | Fixed colour-range scans across snapshots. |
| [scan_rosseland_range.py](movies/scan_rosseland_range.py) | Optical-depth colour-range scans. |
| [faceon_density.py](movies/faceon_density.py) | Shared face-on density API. |
| [movie_zoom.py](movies/movie_zoom.py), [tde_frame.py](movies/tde_frame.py) | Shared camera and reference-frame helpers. |

We use [benchmark_gridding.py](richio-development/benchmark_gridding.py) to measure
gridding performance, [test_gridding.py](richio-development/test_gridding.py) to
check nearest-neighbour results, and
[sinh-projection-convergence.py](richio-development/sinh-projection-convergence.py)
to examine how the projection changes with grid spacing and resolution.
