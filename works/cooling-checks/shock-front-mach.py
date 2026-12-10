"""Measure nozzle-shock Mach numbers for every upstream/downstream state pair.

Follow the maximum volumetric dissipation cell in 0<=x<=2rp, |y|,|z|<=rp,
r>=0.7rp. Trace in the BH frame over +/- 3*pi*tpp/2, tpp=rp/sqrt(2GMbh/rp).
Use 1440 intervals per side and nearest-cell midpoint tracing with displacement
<=0.002rp. Represent each consecutive native-cell visit by its closest approach
time. Sample native states directly with no spatial grid or averaging.

Normalize by the upstream gas EOS sound speed. Use total pressure in the
momentum jump. Compare with upstream |vz| and the jump in (|v_xy|, vz).
Walk outwards on each side to the first five consecutive native visits to
distinct cells all satisfying |Trad/Tgas-1| <= tolerance. Repeat this selection
from 0.1% to 50% on the same streamline. Also walk outwards in mirrored
trace samples (-t, +t) and take the first pair whose two visits each belong
to a qualifying five-cell window. Sample native states directly at these
times. The maps and profile use 1% for the independent reference windows.

With --mean-flow, use the alpha0.7Mdot mass-weighted cooling profile. Time
is measured relative to crossing the densest nozzle cell's radial-vertical
plane. Use 162 equal bins over +/- pi*tpp. Apply the five-consecutive rule
to bins, using <Trad>/<Tgas>-1, the EOS sound speed at the mean density and
gas pressure, and the two speed components <|vxy|> and <|vz|>. The brackets
denote native-cell mass weighting. Each mirrored pair uses its bin centers.

Input files
-----------
One RICH snapshot from dev.io.DATADIRS, chosen by run and t/tfb, number or path.
Requires position, velocity, density, gas pressure, specific radiation energy,
gas temperature and dissipation. Use mesh-generating positions for HDF5 and
cell centres of mass for extracted NPY runs.

Output files
------------
The directory beside the script with the same stem contains these files.

<run>-snap<N>-maps.png and <run>-snap<N>-profile.png
    Pair maps share a logarithmic Mach scale from 10 to the largest finite
    estimate. Grey marks invalid pairs. Open circles mark
    the 5-by-5 equilibrium pairs and the star marks the nearest such pair.
    The profile shows temperature mismatch and dissipation vs time.
<run>-snap<N>-comparison.png
    One pixel region per native visit pair on the same irregular time axes.
    The panels show M_J/M_delta_v - 1 and M_J/M_z - 1 on a common scale.
    M_z = |vz1|/cs1 uses the upstream visit in every column. The solid black
    contour marks equal Mach estimates and the dashed diagonal marks equal
    time offsets from the seed. The colour scale spans -1 to +1, with larger
    differences in the upper end colour. Grey marks undefined ratios.
<run>-snap<N>-tolerances.png and <run>-snap<N>-tolerances.txt
    Median Mach number and shaded minimum to maximum across the 25 native
    pairs at each tested tolerance. The text table gives tolerance (fraction),
    nearest and farthest selected visit times on each side [s], then valid
    pair count, minimum, median and maximum for each method (jump, delta-v).
    NaN times mean that side has no window. Statistics require all 25 values.
    The second panel shows the three estimates for the closest equal-time pair.
    The appended sym_* columns give its positive time offset [s], upstream
    and downstream native cell IDs, signed temperature mismatches, M_J,
    M_delta_v, M_J/M_delta_v - 1, M_z and M_J/M_z - 1. NaN time means no
    qualifying pair. The last four columns give the number of finite M_z
    estimates and their minimum, median and maximum in the independent
    upstream window (five distinct values for a complete two-sided selection).
<run>-snap<N>-y-symmetry.png and <run>-snap<N>-y-symmetry.txt
    At each temperature tolerance, mirror upstream samples about BH-frame
    y=0 onto the downstream path. Interpolate the downstream position and
    time linearly within a sampled segment and use the nearer endpoint's
    native cell for its Mach and temperature fields. Both visits must belong
    to qualifying five-cell windows. Choose the smallest max(|t1|, t2),
    breaking ties by total elapsed time. The table gives tolerance (fraction),
    t1 and t2 [s], signed y1, y2 and spherical r1, r2 [solar radii], native
    cell IDs, M_J, M_delta_v, M_z, and the signed specific gravitational work
    (Phi1-Phi2)/|Phi1| for the mirrored-y and equal-time selections. Missing
    selections are NaN. Both potentials use the integrated BH-frame position.
<run>-snap<N>-trajectory.png
    BH-frame xy and yz projections of the integrated path in solar radii.
    The seed at t=0 separates the upstream and downstream branches.
<run>-snap<N>.npz
    Scalar strings run/source, integer seed and floats tfb (actual snapshot
    time in fallback units), tpp_s, dt_s, max_step_rsun. For V native visits,
    cell (int) gives snapshot rows, time_s and mismatch are (V,) floats
    (signed Trad/Tgas-1), q is volumetric dissipation [erg/cm^3/s]. Integer
    arrays pre, post index visits in chronological order. selected_pre and
    selected_post index these two lists nearest-first. All indices start at 0.
    Scalars tolerance, consecutive_visits and span_tpp record the temperature
    ratio tolerance, required visit count and trace half-width in tpp units.
    mach_jump and mach_dv are dimensionless floats (len(pre), len(post)),
    upstream on axis 0. NaN in mach_jump means non-compressive in density or
    total pressure. mach_z has shape (len(pre),). No values are logged.
    trace_time_s (K,) and trace_xyz_rsun (K,3) are floating-point times [s]
    and integrated BH-frame coordinates [solar radii] at all K time samples.
    trace_cell (K,) gives the integer native cell ID at each time sample.
<run>-snap<N>-summary.txt
    Settings, cell IDs/times, estimates and warnings as readable text.
<run>-snap<N>-alpha0.7Mdot-pitpp-flow.npz
    Mean-flow inputs using cooling.load_cache. Scalar source, tfb, seed, tpp,
    nstep (per side), max_step and target identify the snapshot and selection.
    tau (s), mass_flux, and flow fields are arrays of 162 bins ordered by
    crossing time offset. Flow contains density, gas/radiation pressures and
    temperatures, and in-plane/vertical speeds. Physical units accompany each
    quantity. Empty-bin means are NaN.
<run>-snap<N>-alpha0.7Mdot-pitpp-tolerances.png and .txt
    The same two panels and table as the single-cell sweep, using zero-based
    bin indices in place of native cell IDs. M_J requires both density and
    total pressure to increase. Mean-flow plots mark undefined equal-time jumps.

Usage
-----
From the repository root in the richio environment::

    python works/cooling-checks/shock-front-mach.py --run 1e5 --snapshot 173
    python works/cooling-checks/shock-front-mach.py --run 1e5 --tfb 0.7
    python works/cooling-checks/shock-front-mach.py --run 1e4 --tfb 1 --mean-flow

The default is 1e5 at 0.7 tfb. Use --outdir for a different destination or
--overwrite to repeat a completed calculation after changing inputs.
Missing or outdated figures are redrawn from a matching archive. Edit
TOLERANCES to change the sweep without repeating the streamline integration.

Loading examples
----------------
Read the selected momentum estimates, retaining any invalid pairs::

    import numpy as np
    with np.load("works/cooling-checks/shock-front-mach/1e5-snap173.npz") as a:
        selected = a["mach_jump"][np.ix_(a["selected_pre"], a["selected_post"])]
        print(selected)
"""

import argparse
import os
import sys

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../dev"))
)
os.environ.setdefault(
    "MPLCONFIGDIR",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.cache/matplotlib")),
)
os.environ.setdefault("MPLBACKEND", "Agg")

import dev  # isort: skip
import cooling_profile_helpers as cooling
import matplotlib.pyplot as plt
import numpy as np
import unyt as u
from matplotlib.colors import SymLogNorm
from matplotlib.ticker import LogLocator
from scipy.spatial import cKDTree

import richio

TOLERANCE = 0.01
# Retain the original low tolerances and resolve the high end in one-percent steps.
TOLERANCES = np.r_[0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2, 3, 5, 7.5, 10:51] / 100
CONSECUTIVE_VISITS = 5
SPAN_TPP = 1.5 * np.pi
STEPS_PER_SIDE = 1440


def mach_estimates(rho, ptot, vxy, vz, cs1, pre, post):
    """Return compressive jump, upstream vertical and speed-jump estimates."""
    compression = 1 - rho[pre, None] / rho[post]
    dp = ptot[post] - ptot[pre, None]
    valid = (compression > 0) & (dp > 0)
    jump = np.full(dp.shape, np.nan) * u.dimensionless
    ram_scale = rho[pre, None] * cs1[:, None] ** 2 * compression
    jump[valid] = np.sqrt(dp[valid] / ram_scale[valid])
    dv = np.sqrt((vz[post] - vz[pre, None]) ** 2 + (vxy[post] - vxy[pre, None]) ** 2)
    return jump, np.abs(vz[pre]) / cs1, dv / cs1[:, None]


def equilibrium_windows(visits, cell, mismatch, tolerance=TOLERANCE, *, upstream):
    """All qualifying windows, nearest first, with indices into this side's visits."""
    order = np.arange(len(visits))
    if upstream:
        order = order[::-1]
    windows = []
    for start in range(len(order) - CONSECUTIVE_VISITS + 1):
        window = order[start : start + CONSECUTIVE_VISITS]
        ix = visits[window]
        # A later return to the excluded seed breaks a sequence of visits.
        if abs(ix[-1] - ix[0]) != CONSECUTIVE_VISITS - 1:
            continue
        if (
            np.all(np.abs(mismatch[ix]) <= tolerance)
            and np.unique(cell[ix]).size == CONSECUTIVE_VISITS
        ):
            windows.append(window)
    return np.asarray(windows, dtype=int).reshape(-1, CONSECUTIVE_VISITS)


def nearest_equilibrium(visits, cell, mismatch, tolerance=TOLERANCE, *, upstream):
    """Return only the first qualifying window for the independent selection."""
    return equilibrium_windows(visits, cell, mismatch, tolerance, upstream=upstream)[
        :1
    ].ravel()


def plot_profile(tau, mismatch, q, selected_pre, selected_post, stem):
    """Locate temperature agreement relative to the dissipation peak."""
    fig, axes = plt.subplots(
        2, 1, figsize=(6.3, 4.4), sharex=True, layout="constrained"
    )
    axes[0].plot(tau, mismatch, ".-", ms=2)
    axes[0].axhspan(-TOLERANCE, TOLERANCE, color="0.7", alpha=0.35)
    axes[0].set_yscale("symlog", linthresh=TOLERANCE)
    axes[0].set_ylabel(r"$T_{\rm rad}/T_{\rm gas}-1$")
    axes[1].plot(tau, q, ".-", ms=2)
    axes[1].set(
        xlabel=r"$t/t_{\rm pp}$", ylabel=r"$Q_{\rm diss}$ [erg cm$^{-3}$ s$^{-1}$]"
    )
    for ax, val in zip(axes, (mismatch, q)):
        ax.axvline(0, color="0.45", ls=":", lw=1)
        for ix, marker, label in (
            (selected_pre, "o", "Pre"),
            (selected_post, "s", "Post"),
        ):
            if not ix.size:
                continue
            ax.plot(
                tau[ix],
                val[ix],
                marker,
                ms=6,
                mfc="none",
                mew=1.2,
                ls="none",
                label=label,
            )
    if selected_pre.size or selected_post.size:
        axes[0].legend(ncols=2, fontsize=8)
    fig.savefig(stem + "-profile.png", dpi=160)
    plt.close(fig)


def plot_mach_maps(t1, t2, jump, mz, dv, sp, sq, stem):
    """Map all pairs and mark the five-by-five reference selection."""
    fig, axes = plt.subplots(
        1, 3, figsize=(8.5, 2.9), sharey=True, layout="constrained"
    )
    methods = (jump, mz, dv)
    vmax = max(np.max(m, where=np.isfinite(m), initial=0) for m in methods)
    norm = SymLogNorm(linthresh=10, vmin=10, vmax=max(10.01, float(vmax)))
    cmap = plt.get_cmap("viridis").with_extremes(under="#220c32", bad="0.8")
    for ax, values, title in zip(
        axes, methods, (r"$M_J$", r"$M_z$", r"$M_{\Delta v}$")
    ):
        # Mz has one estimate per upstream visit, repeated only for display.
        grid = (
            np.broadcast_to(values[:, None], jump.shape) if values.ndim == 1 else values
        )
        mesh = ax.pcolormesh(t1, t2, grid.T, shading="nearest", norm=norm, cmap=cmap)
        ax.set_title(title)
    fig.colorbar(
        mesh,
        ax=axes,
        label="Mach number",
        extend="min",
        ticks=LogLocator(subs=(1, 3)),
        format="%g",
    )
    comparison, ratio_axes = plt.subplots(
        1, 2, sharex=True, sharey=True, figsize=(7.6, 3.3), layout="constrained"
    )
    offsets = np.array([max(-t1[-1], t2[0]), min(-t1[0], t2[-1])])
    over = False
    for ax, reference, title in zip(
        ratio_axes, (dv, mz[:, None]), (r"$M_J/M_{\Delta v}-1$", r"$M_J/M_z-1$")
    ):
        difference = np.ma.masked_invalid(
            np.ma.divide(jump, np.ma.masked_invalid(reference)) - 1
        )
        ratio_mesh = ax.pcolormesh(
            t1,
            t2,
            difference.T,
            shading="nearest",
            vmin=-1,
            vmax=1,
            cmap=plt.get_cmap("RdBu_r").with_extremes(bad="0.72"),
        )
        ax.set_title(title)
        if (
            min(difference.shape) >= 2
            and difference.count()
            and difference.min() < 0 < difference.max()
        ):
            ax.contour(
                t1,
                t2,
                difference.T,
                levels=[0],
                colors="black",
                linewidths=0.7,
                corner_mask=False,
            )
        if offsets[0] < offsets[1]:
            ax.plot(-offsets, offsets, "--", color="0.2", lw=1.1, label=r"$t_1=-t_2$")
        over |= bool(np.any(difference > 1))
    if offsets[0] < offsets[1]:
        ratio_axes[0].legend(
            fontsize=9, frameon=True, facecolor="white", framealpha=0.85
        )
    comparison.colorbar(
        ratio_mesh,
        ax=ratio_axes,
        label="Fractional difference",
        extend="max" if over else "neither",
        ticks=[-1, -0.5, 0, 0.5, 1],
    )

    x, y = np.meshgrid(t1[sp], t2[sq])
    for ax in (*axes, *ratio_axes):
        ax.grid(False, which="both")
        ax.set_xlabel(r"$t_1/t_{\rm pp}$")
        if sp.size and sq.size:
            ax.scatter(
                x,
                y,
                s=12,
                facecolors="none",
                edgecolors="black" if ax in ratio_axes else "white",
                linewidths=0.6,
            )
            ax.plot(t1[sp[0]], t2[sq[0]], "*", color="orange", ms=7)
    for ax in (axes[0], ratio_axes[0]):
        ax.set_ylabel(r"$t_2/t_{\rm pp}$")
    fig.savefig(stem + "-maps.png", dpi=160)
    comparison.savefig(stem + "-comparison.png", dpi=160)
    plt.close(fig)
    plt.close(comparison)


def plot_tolerance_sweep(
    time,
    cell,
    mismatch,
    pre,
    post,
    jump,
    dv,
    mz,
    trace_time,
    trace_cell,
    stem,
    *,
    mean_flow=False,
):
    """Compare independently selected windows with the closest equal-time pair."""
    windows = np.full((len(TOLERANCES), 4), np.nan)
    counts = np.zeros((len(TOLERANCES), 3), dtype=int)
    bounds = np.full((len(TOLERANCES), 3, 3), np.nan)
    symmetric = np.full((len(TOLERANCES), 10), np.nan)
    # Number each visit in chronological order, including later returns to a cell.
    visit_at_sample = np.cumsum(np.r_[False, trace_cell[1:] != trace_cell[:-1]])
    before = visit_at_sample[trace_time < 0][::-1]
    after = visit_at_sample[trace_time > 0]
    positive_time = trace_time[trace_time > 0]
    for i, tol in enumerate(TOLERANCES):
        pre_windows = equilibrium_windows(pre, cell, mismatch, tol, upstream=True)
        post_windows = equilibrium_windows(post, cell, mismatch, tol, upstream=False)
        sp, sq = pre_windows[:1].ravel(), post_windows[:1].ravel()
        if sp.size:
            windows[i, :2] = time[pre[sp[[0, -1]]]]
        if sq.size:
            windows[i, 2:] = time[post[sq[[0, -1]]]]
        pairs = np.ix_(sp, sq)
        for j, sample in enumerate(
            (jump[pairs], dv[pairs], mz[sp] if sq.size else mz[:0])
        ):
            counts[i, j] = np.count_nonzero(np.isfinite(sample))
            if sample.size and counts[i, j] == sample.size:
                bounds[i, j] = np.min(sample), np.median(sample), np.max(sample)

        # Both masks refer to the same increasing |t| on the integration grid.
        eligible = np.isin(before, pre[pre_windows]) & np.isin(
            after, post[post_windows]
        )
        matches = np.flatnonzero(eligible)
        if matches.size:
            k = matches[0]
            v1, v2 = before[k], after[k]
            pair = np.searchsorted(pre, v1), np.searchsorted(post, v2)
            mj, mdv, mz1 = jump[pair], dv[pair], mz[pair[0]]
            symmetric[i] = (
                positive_time[k],
                cell[v1],
                cell[v2],
                mismatch[v1],
                mismatch[v2],
                mj,
                mdv,
                mj / mdv - 1 if mdv > 0 else np.nan,
                mz1,
                mj / mz1 - 1 if np.isfinite(mz1) and mz1 > 0 else np.nan,
            )

    np.savetxt(
        stem + "-tolerances.txt",
        np.column_stack(
            (
                TOLERANCES,
                windows,
                counts[:, 0],
                bounds[:, 0],
                counts[:, 1],
                bounds[:, 1],
                symmetric,
                counts[:, 2],
                bounds[:, 2],
            )
        ),
        fmt=["%.6g"]
        + ["%.3f"] * 4
        + (["%d"] + ["%.5f"] * 3) * 2
        + ["%.3f", "%.0f", "%.0f"]
        + ["%.8g"] * 7
        + ["%d"]
        + ["%.5f"] * 3,
        header=(
            "tolerance  pre_near_s pre_far_s post_near_s post_far_s  n_J M_J_min M_J_median M_J_max  n_dv M_dv_min M_dv_median M_dv_max  "
            f"sym_abs_t_s sym_pre_{'bin' if mean_flow else 'cell'} sym_post_{'bin' if mean_flow else 'cell'} sym_pre_mismatch sym_post_mismatch sym_M_J sym_M_dv sym_rel_diff "
            "sym_M_z sym_rel_diff_z n_z M_z_min M_z_median M_z_max"
        ),
    )

    fig, (independent_ax, symmetric_ax) = plt.subplots(
        2, 1, figsize=(6.1, 5.2), sharex=True, layout="constrained"
    )
    percent = 100 * TOLERANCES
    for j, (label, marker, column) in enumerate(
        ((r"$M_J$", "o", 5), (r"$M_{\Delta v}$", "s", 6), (r"$M_z$", "^", 8))
    ):
        low, med, high = bounds[:, j].T
        (line,) = independent_ax.plot(percent, med, marker=marker, ms=4, label=label)
        independent_ax.fill_between(
            percent, low, high, color=line.get_color(), alpha=0.2
        )
        symmetric_ax.plot(
            percent,
            symmetric[:, column],
            color=line.get_color(),
            marker=marker,
            ms=4,
            label=label,
        )
    for ax, missing in (
        (independent_ax, ~np.isfinite(windows).all(axis=1)),
        (symmetric_ax, ~np.isfinite(symmetric[:, 0])),
    ):
        ax.set_ylabel("Mach number")
        if np.any(missing):
            ax.plot(
                percent[missing],
                np.full(missing.sum(), 0.035),
                "x",
                color="0.4",
                markeredgewidth=1.3,
                transform=ax.get_xaxis_transform(),
                label="No qualifying pair",
            )
    independent_ax.set_title("Independent windows (25 pairs)")
    independent_ax.legend(fontsize=8, ncols=4)
    symmetric_ax.set(
        title=r"Closest pair at $t_1=-t_2$",
        xscale="log",
        xlabel=r"Tolerance on $|T_{\rm rad}/T_{\rm gas}-1|$ [%]",
    )
    if mean_flow:
        independent_ax.set_title("Independent five-bin windows (25 pairs)")
        invalid = np.isfinite(symmetric[:, 0]) & ~np.isfinite(symmetric[:, 5])
        if np.any(invalid):
            symmetric_ax.plot(
                percent[invalid],
                np.full(invalid.sum(), 0.08),
                "|",
                color="0.35",
                markeredgewidth=1.2,
                markersize=6,
                transform=symmetric_ax.get_xaxis_transform(),
                label=r"Undefined $M_J$",
            )
            symmetric_ax.legend(fontsize=8, loc="best")
    symmetric_ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    symmetric_ax.xaxis.set_major_formatter("{x:g}")
    fig.savefig(stem + "-tolerances.png", dpi=160)
    plt.close(fig)
    return symmetric[:, 0]


def mirrored_y_samples(time, xyz):
    """Intersect each upstream sample's reflected y with the downstream path."""
    mid = len(time) // 2
    y = xyz[:, 1]
    left = np.arange(mid, len(y))
    right = np.minimum(left + 1, len(y) - 1)
    target = -y[:mid, None]
    up, segment = np.nonzero(
        (target >= np.minimum(y[left], y[right]))
        & (target <= np.maximum(y[left], y[right]))
    )
    left, right = left[segment], right[segment]
    dy = y[right] - y[left]
    fraction = np.zeros(len(up))
    moving = dy != 0
    fraction[moving] = (-y[up[moving]] - y[left[moving]]) / dy[moving]
    time2 = time[left] + fraction * (time[right] - time[left])
    xyz2 = xyz[left] + fraction[:, None] * (xyz[right] - xyz[left])
    near = np.where(fraction <= 0.5, left, right)
    order = np.lexsort((time2 - time[up], np.maximum(-time[up], time2)))
    return up[order], near[order], time2[order], xyz2[order]


def plot_y_symmetry(a, equal_time, stem):
    """Check Mach estimates and endpoint gravitational work for reflected y."""
    time, cell, trace_cell = a["trace_time_s"], a["cell"], a["trace_cell"]
    pre, post, mismatch = a["pre"], a["post"], a["mismatch"]
    jump, dv, mz = a["mach_jump"], a["mach_dv"], a["mach_z"]
    xyz = a["trace_xyz_rsun"] * u.Rsun
    up, down, t2, xyz2 = mirrored_y_samples(time, xyz)
    radius = np.linalg.norm(xyz, axis=1)
    radius2 = np.linalg.norm(xyz2, axis=1)
    run = a["run"].item()
    phi = dev.tde.pw_potential(radius, run)
    phi2 = dev.tde.pw_potential(radius2, run)
    visit = np.cumsum(np.r_[False, trace_cell[1:] != trace_cell[:-1]])
    v1, v2 = visit[up], visit[down]
    rows = np.full((len(TOLERANCES), 12), np.nan)
    for i, tol in enumerate(TOLERANCES):
        pre_ok = pre[equilibrium_windows(pre, cell, mismatch, tol, upstream=True)]
        post_ok = post[equilibrium_windows(post, cell, mismatch, tol, upstream=False)]
        matches = np.flatnonzero(np.isin(v1, pre_ok) & np.isin(v2, post_ok))
        if matches.size:
            k = matches[0]
            i1 = up[k]
            pair = np.searchsorted(pre, v1[k]), np.searchsorted(post, v2[k])
            rows[i] = (
                time[i1],
                t2[k],
                xyz[i1, 1],
                xyz2[k, 1],
                radius[i1],
                radius2[k],
                cell[v1[k]],
                cell[v2[k]],
                jump[pair],
                dv[pair],
                mz[pair[0]],
                (phi[i1] - phi2[k]) / abs(phi[i1]),
            )

    time_work = np.full(len(TOLERANCES), np.nan)
    valid_time = np.isfinite(equal_time)
    post_sample = np.searchsorted(time, equal_time[valid_time])
    pre_sample = len(time) - 1 - post_sample
    time_work[valid_time] = (phi[pre_sample] - phi[post_sample]) / abs(phi[pre_sample])
    np.savetxt(
        stem + "-y-symmetry.txt",
        np.column_stack((TOLERANCES, rows, time_work)),
        fmt=["%.6g"] + ["%.6f"] * 6 + ["%.0f"] * 2 + ["%.8g"] * 5,
        header="tolerance t1_s t2_s y1_Rsun y2_Rsun r1_Rsun r2_Rsun pre_cell post_cell M_J M_dv M_z W_y_over_absPhi1 W_t_over_absPhi1",
    )

    fig, (mach_ax, work_ax) = plt.subplots(
        2, 1, sharex=True, figsize=(6, 4.7), layout="constrained"
    )
    percent = 100 * TOLERANCES
    for col, label, marker in (
        (8, r"$M_J$", "o"),
        (9, r"$M_{\Delta v}$", "s"),
        (10, r"$M_z$", "^"),
    ):
        mach_ax.plot(percent, rows[:, col], marker=marker, ms=4, label=label)
    missing = ~np.isfinite(rows[:, 0])
    if np.any(missing):
        mach_ax.plot(
            percent[missing],
            np.full(missing.sum(), 0.035),
            "x",
            mew=1.3,
            color="0.4",
            transform=mach_ax.get_xaxis_transform(),
            label="No mirrored pair",
        )
    mach_ax.set_ylabel(r"Mach at $y_1=-y_2$")
    mach_ax.legend(fontsize=8, ncols=4)
    work_ax.axhline(0, color="0.45", lw=0.8)
    work_ax.plot(percent, 100 * rows[:, 11], "o-", ms=4, label=r"$y_1=-y_2$")
    work_ax.plot(percent, 100 * time_work, "s--", ms=4, label=r"$t_1=-t_2$")
    work_ax.set(
        xscale="log",
        xlabel=r"Tolerance on $|T_{\rm rad}/T_{\rm gas}-1|$ [%]",
        ylabel=r"$(\Phi_1-\Phi_2)/|\Phi_1|$ [%]",
    )
    work_ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    work_ax.xaxis.set_major_formatter("{x:g}")
    work_ax.legend(fontsize=9)
    fig.savefig(stem + "-y-symmetry.png", dpi=160)
    plt.close(fig)


def plot_trajectory(xyz, stem):
    """Project the integrated BH-frame coordinates on the xy and yz planes."""
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.1), layout="constrained")
    mid = len(xyz) // 2
    for ax, (h, v) in zip(axes, ((0, 1), (1, 2))):
        ax.plot(xyz[: mid + 1, h], xyz[: mid + 1, v], label=r"$t<0$")
        ax.plot(xyz[mid:, h], xyz[mid:, v], label=r"$t>0$")
        ax.plot(xyz[mid, h], xyz[mid, v], "o", ms=4, color="black", label=r"$t=0$")
        ax.set(xlabel=rf"${'xyz'[h]}$ [$R_\odot$]", ylabel=rf"${'xyz'[v]}$ [$R_\odot$]")
    axes[0].set_aspect("equal", adjustable="datalim")
    axes[1].legend(fontsize=9)
    fig.savefig(stem + "-trajectory.png", dpi=160)
    plt.close(fig)


def mean_flow_sweep(run, source, stem, overwrite):
    """Build the extended alphaMdot profile and use its mass means in the jump test."""
    stem += "-alpha0.7Mdot-pitpp"
    cache = stem + "-flow.npz"
    if overwrite or not os.path.exists(cache):
        tde = dev.tde.tde_basics(run)
        tpp = np.sqrt(tde.r_p**3 / (2 * u.G * tde.Mbh)).to("s")
        span = np.pi * tpp
        # Match the crossing integrator's time and space resolution in cooling-1D-profile-t.
        original_dt = (700 / 480 if run == "1e5" else 900 / 240) * u.s
        cooling.TIME_NSTEP = int(np.ceil(span / original_dt))
        cooling.MAX_LSTEP = (0.05 if run == "1e5" else 0.1) * u.Rsun
        cooling.STEAMLINE_INT_RANGE = span
        cooling.TAU_BINS = 162
        cooling.WORKERS = int(os.environ.get("SLURM_CPUS_PER_TASK", cooling.WORKERS))
        snap = richio.load(source)
        tfb = float(dev.io.snapshot_time(snap) / tde.t_fb)
        ft, rate = dev.tde.ballistic_fallback(run)
        target = 0.7 * np.interp(tfb, ft, rate.v) * rate.units
        fields = cooling.load_fields(snap)
        seed = cooling.get_max_density_cell(fields, tde.r_p)
        tree = cKDTree(fields["position"].to_value("code_length"))
        trace = cooling.get_streamline(fields, seed, tree)
        print(
            f"{source}: seed {seed}, tracing crossings over +/-{span}, target {target}",
            flush=True,
        )
        slices = cooling.compute_alpha_mdot_profiles(
            fields,
            {"dissipation": fields["dissipation"]},
            trace,
            tde.r_p,
            seed,
            tree,
            target,
        )
        os.makedirs(os.path.dirname(stem) or ".", exist_ok=True)
        cooling.save_cache(
            cache,
            source=source,
            tfb=tfb,
            seed=seed,
            tpp=tpp,
            nstep=cooling.TIME_NSTEP,
            max_step=cooling.MAX_LSTEP,
            target=target,
            tau=slices["tau"],
            mass_flux=slices["mass_flux"],
            flow=slices["flow"],
        )
        del snap, tree, fields
    profile = cooling.load_cache(cache)
    if os.path.realpath(source) != os.path.realpath(profile["source"].item()):
        raise ValueError(f"{cache} belongs to a different snapshot.")
    time = profile["tau"].to_value("s")
    bins = np.arange(len(time))
    pre, post = bins[time < 0], bins[time > 0]
    flow = profile["flow"]
    rho, pg = flow["density"], flow["gas_pressure"]
    populated = profile["mass_flux"][pre] > 0
    cs1 = np.full(len(pre), np.nan) * u.cm / u.s
    cs1[populated] = richio.eos.dp2c(rho[pre[populated]], pg[pre[populated]])
    jump, mz, dv = mach_estimates(
        rho,
        pg + flow["radiation_pressure"],
        flow["in_plane_velocity"],
        flow["vertical_velocity"],
        cs1,
        pre,
        post,
    )
    mismatch = flow["radiation_temperature"] / flow["gas_temperature"] - 1
    plot_tolerance_sweep(
        time, bins, mismatch, pre, post, jump, dv, mz, time, bins, stem, mean_flow=True
    )
    print(f"Saved {stem}-tolerances.png", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", choices=dev.io.DATADIRS, default="1e5")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--snapshot", help="Snapshot number or file/folder path")
    choice.add_argument("--tfb", type=float, default=0.7)
    parser.add_argument(
        "--outdir", default=os.path.splitext(os.path.abspath(__file__))[0]
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--mean-flow",
        action="store_true",
        help="Use alpha0.7Mdot time-bin means over +/- pi*tpp",
    )
    args = parser.parse_args()
    if args.snapshot is None:
        source = dev.io.snapshot_at(args.run, args.tfb)
    elif args.snapshot.isdecimal():
        paths = {dev.io.snapshot_number(p): p for p in dev.io.snapshot_paths(args.run)}
        source = paths[int(args.snapshot)]
    else:
        source = os.path.abspath(args.snapshot)
    stem = os.path.join(args.outdir, f"{args.run}-snap{dev.io.snapshot_number(source)}")
    plt.style.use(dev.path)
    if args.mean_flow:
        mean_flow_sweep(args.run, source, stem, args.overwrite)
        return
    current = False
    if not args.overwrite and os.path.isfile(stem + ".npz"):
        with np.load(stem + ".npz") as saved:
            if os.path.realpath(source) != os.path.realpath(saved["source"].item()):
                parser.error(
                    "Output belongs to a different source. Use --outdir or --overwrite."
                )
            current = (
                saved.get("tolerance") == TOLERANCE
                and saved.get("consecutive_visits") == CONSECUTIVE_VISITS
                and saved.get("span_tpp") == SPAN_TPP
                and "trace_xyz_rsun" in saved
                and "trace_cell" in saved
                and len(saved["trace_time_s"]) == 2 * STEPS_PER_SIDE + 1
                and os.path.isfile(stem + "-summary.txt")
            )
    if not current:
        write_trace(args.run, source, stem)

    products = (
        "-profile.png",
        "-maps.png",
        "-comparison.png",
        "-trajectory.png",
        "-tolerances.png",
        "-tolerances.txt",
        "-y-symmetry.png",
        "-y-symmetry.txt",
    )
    input_time = max(os.path.getmtime(__file__), os.path.getmtime(stem + ".npz"))
    if any(
        not os.path.isfile(stem + s) or os.path.getmtime(stem + s) < input_time
        for s in products
    ):
        with np.load(stem + ".npz") as a:
            time = a["time_s"]
            tau = time / a["tpp_s"]
            pre, post = a["pre"], a["post"]
            sp, sq = a["selected_pre"], a["selected_post"]
            jump, dv, mz = a["mach_jump"], a["mach_dv"], a["mach_z"]
            plot_profile(tau, a["mismatch"], a["q"], pre[sp], post[sq], stem)
            plot_mach_maps(tau[pre], tau[post], jump, mz, dv, sp, sq, stem)
            equal_time = plot_tolerance_sweep(
                time,
                a["cell"],
                a["mismatch"],
                pre,
                post,
                jump,
                dv,
                mz,
                a["trace_time_s"],
                a["trace_cell"],
                stem,
            )
            plot_y_symmetry(a, equal_time, stem)
            plot_trajectory(a["trace_xyz_rsun"] * u.Rsun, stem)
    with open(stem + "-summary.txt") as result:
        print(result.read())


def write_trace(run, source, stem):
    """Trace one snapshot and save the native visits and integrated coordinates."""
    tde = dev.tde.tde_basics(run)
    tpp = np.sqrt(tde.r_p**3 / (2 * u.G * tde.Mbh)).to("s")
    span = SPAN_TPP * tpp
    cooling.STEAMLINE_INT_RANGE = span
    cooling.TIME_NSTEP = STEPS_PER_SIDE
    cooling.MAX_LSTEP = 0.002 * tde.r_p
    print(f"Tracing {source} over +/-{span}", flush=True)
    snap = richio.load(source)
    tfb = float(dev.io.snapshot_time(snap) / tde.t_fb)
    position = np.column_stack(dev.tde.bh_frame_positions(snap, run, source))
    velocity = np.column_stack(dev.tde.bh_frame_velocities(snap, run, source))
    q = snap.dissipation
    fields = {"position": position, "velocity": velocity, "dissipation": q}
    seed = cooling.get_max_dissipation_cell(fields, tde.r_p)
    tree = cKDTree(position.to_value("code_length"))
    trace = cooling.get_streamline(fields, seed, tree)
    time, cell = trace["time"], trace["indices"]
    del tree, position, fields
    velocity, q = velocity[cell], q[cell].to("erg/(cm**3*s)")
    rho, pg = snap.rho[cell], snap.pressure[cell]
    erad = rho * snap.Erad[cell]
    mismatch = (erad / cooling.A_RAD) ** 0.25 / snap.T[cell] - 1
    del snap
    pre = np.flatnonzero((time < 0 * u.s) & (cell != seed))
    post = np.flatnonzero((time > 0 * u.s) & (cell != seed))
    if not len(pre) or not len(post):
        raise ValueError(
            f"No two-sided shock test possible: {len(pre)} pre, {len(post)} post visits."
        )
    cs1 = richio.eos.dp2c(rho[pre], pg[pre])
    ptot = pg + erad / 3
    jump, mz, dv = mach_estimates(
        rho,
        ptot,
        np.linalg.norm(velocity[:, :2], axis=1),
        velocity[:, 2],
        cs1,
        pre,
        post,
    )
    sp = nearest_equilibrium(pre, cell, mismatch, upstream=True)
    sq = nearest_equilibrium(post, cell, mismatch, upstream=False)

    report = [
        f"Source {source}\nRun {run}, t/tfb={tfb:.6f}, seed cell {seed}",
        f"tpp={tpp:.3f}, span=+/-{span:.3f}, dt={span / STEPS_PER_SIDE:.4f}, max step={cooling.MAX_LSTEP.to('Rsun'):.4f}",
        f"Selection: {CONSECUTIVE_VISITS} consecutive distinct cells within {TOLERANCE:.0%} temperature agreement on each side.",
        "The estimates below use independent windows. The tolerances table also gives the closest equal-time pairs.",
        f"{len(pre)} pre x {len(post)} post visits; invalid momentum pairs: {np.isnan(jump).sum()}/{jump.size}",
    ]
    for side, ix, chosen in (("Pre", pre, sp), ("Post", post, sq)):
        count = np.count_nonzero(np.abs(mismatch[ix]) <= TOLERANCE)
        report.append(f"{side}: {count}/{ix.size} individual visits within tolerance.")
        report.append(f"{side} selected consecutive cells (nearest first):")
        for j in ix[chosen]:
            report.append(
                f"  {cell[j]:9d}  {time[j]:9.3f}  Trad/Tgas={float(1 + mismatch[j]):.6f}"
            )
        if not len(chosen):
            report.append(f"WARNING: no qualifying stretch on the {side.lower()} side.")
    if not (sp.size and sq.size):
        report.append("No two-sided consecutive equilibrium selection.")
    pairs = np.ix_(sp, sq)
    medians = []
    for label, sample in (
        ("Momentum", jump[pairs]),
        ("Vertical", mz[sp] if sq.size else mz[:0]),
        ("Velocity jump", dv[pairs]),
    ):
        good = sample[np.isfinite(sample)]
        if good.size < sample.size:
            report.append(
                f"WARNING: {sample.size - good.size}/{sample.size} invalid selected {label} estimates."
            )
        if good.size:
            low, med, high = np.min(good), np.median(good), np.max(good)
            medians.append(float(med))
            report.append(
                f"{label}: nearest={float(sample.flat[0]):.3g}, median={float(med):.3g}, range={float(low):.3g}..{float(high):.3g} (n={good.size})"
            )
            if low == 0 or high > 2 * low:
                report.append(f"WARNING: zero or greater-than-twofold {label} spread.")
        else:
            report.append(f"{label}: no valid selected estimate.")
    if len(medians) > 1 and max(medians) > 2 * min(medians):
        report.append("WARNING: method medians differ by more than a factor of two.")
    os.makedirs(os.path.dirname(stem) or ".", exist_ok=True)
    np.savez_compressed(
        stem + ".npz",
        run=run,
        source=source,
        tfb=tfb,
        seed=seed,
        tpp_s=tpp.to_value("s"),
        dt_s=(span / STEPS_PER_SIDE).to_value("s"),
        span_tpp=SPAN_TPP,
        tolerance=TOLERANCE,
        consecutive_visits=CONSECUTIVE_VISITS,
        max_step_rsun=cooling.MAX_LSTEP.to_value("Rsun"),
        trace_time_s=trace["t"].to_value("s"),
        trace_xyz_rsun=trace["grid_positions"].to_value("Rsun"),
        trace_cell=trace["grid_indices"],
        cell=cell,
        time_s=time.to_value("s"),
        mismatch=mismatch.to_value("dimensionless"),
        q=q.to_value("erg/(cm**3*s)"),
        pre=pre,
        post=post,
        selected_pre=sp,
        selected_post=sq,
        mach_jump=jump.to_value("dimensionless"),
        mach_z=mz.to_value("dimensionless"),
        mach_dv=dv.to_value("dimensionless"),
    )
    with open(stem + "-summary.txt", "w") as out:
        print(*report, sep="\n", file=out)


if __name__ == "__main__":
    main()
