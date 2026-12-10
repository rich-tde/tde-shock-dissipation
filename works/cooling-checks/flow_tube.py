# Backward flow-tube tagging vs the current forward tracing, on the same seed-plane cross-section.
#
# Cross-section: convex hull of the plane cells with rho > fraction * rho_seed
# (cooling.get_nozzle_slice_cells), projected on the plane through the seed normal to its velocity.
# - Forward (current): cooling.compute_slice_profiles with 5000 seeds in that hull; at each t,
#   mass means over unique nearest cells and Mdot = sum(rho |v| pi R_cell^2).
# - Backward: trace candidate cells to the plane; the tube is the cells crossing inside the hull,
#   tau = time since crossing; per tau bin, mass means and Mdot = sum(rho V) / dtau.
# - Ranked: tau from crossing the radial-vertical plane through the seed; per tau bin the
#   densest cells until Mdot reaches the upstream backward-tube Mdot or alpha times the
#   ballistic fallback rate.
# Outputs go to flow_tube/.

# %%
import os
import sys

sys.path.insert(0, "/home/hey4/rich_tde/works/cooling-checks")

# %%
import dev  # isort: skip
import cooling_profile_helpers as cooling
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import Delaunay, cKDTree
import unyt as u

import richio

RUN = os.environ.get("RUN", "1e5")
TFB = float(os.environ.get("TFB", 1.0))
SLICE_DENSITY_FRACTIONS = (0.55, 0.1)
FALLBACK_FRACTIONS = (0.3, 0.5, 0.7, 1.0)
CANDIDATE_DENSITY_FRACTION = 1e-3
TAU_BINS = 70
ENERGIES = ("orbital", "radiation")
OVERWRITE = False
OUTDIR = "/home/hey4/rich_tde/works/cooling-checks/flow_tube"
CACHE = os.path.join(OUTDIR, f"{RUN}-{TFB:g}tfb.npz")
CROSSINGS = os.path.join(OUTDIR, f"crossings-{RUN}-{TFB:g}tfb.npz")
CROSSING_RADIUS_MIN_RP = 0.7  # excludes the inner ring
CURTAIN_HALF_WIDTH = 0.5 * u.Rsun

TRACING = {"1e4": (240, 0.1 * u.Rsun, 900 * u.s), "1e5": (480, 0.05 * u.Rsun, 700 * u.s)}

cooling.SMOOTHING_LENGTH_RP = 0.6
cooling.TIME_NSTEP, cooling.MAX_LSTEP, cooling.STEAMLINE_INT_RANGE = TRACING[RUN[:3]]
cooling.WORKERS = int(os.environ.get("SLURM_CPUS_PER_TASK", cooling.WORKERS))


def plane_basis(normal):
    first = np.cross(normal, np.eye(3)[np.argmin(np.abs(normal))])
    first /= np.linalg.norm(first)
    return np.stack((first, np.cross(normal, first)))


def tau_bin_sum(tau, weights, edges):
    return np.histogram(tau, edges, weights=weights)[0]


# %% Compute
tde = dev.tde.tde_basics(RUN)
E_circ = u.G * tde.Mbh / (4 * tde.r_p)
if OVERWRITE or not os.path.exists(CACHE):
    snap = richio.load(dev.io.snapshot_at(RUN, TFB))
    fields = cooling.load_fields(snap)
    seed = cooling.get_max_density_cell(fields, tde.r_p)
    tree = cKDTree(fields["position"])
    streamline = cooling.get_streamline(fields, seed, tree)
    energy_fields = cooling.compute_energy_fields(fields, tde.Mbh, tde.r_p)
    r0 = fields["position"][seed]
    rho, rho0 = fields["density"], fields["density"][seed]
    mass = rho * fields["volume"]
    normal = (fields["velocity"][seed] / np.linalg.norm(fields["velocity"][seed])).v
    basis = plane_basis(normal)

    reach = 1.5 * np.max(np.abs(streamline["s"]))
    candidates = np.flatnonzero(
        (np.sum((fields["position"] - r0) ** 2, axis=1) < reach**2)
        & (rho > CANDIDATE_DENSITY_FRACTION * rho0)
    )
    crossing_time, crossing_offset = cooling.plane_crossings(
        fields, candidates, seed, tree, streamline["t"], cooling.SLICE_RADIUS_RP * tde.r_p, normal
    )
    found = np.isfinite(crossing_time)
    tagged, tau = candidates[found], -crossing_time[found]
    tagged_plane = crossing_offset[found].to_value("Rsun") @ basis.T
    print(f"{found.sum()} of {len(candidates)} candidates cross the seed plane")

    tau_edges = np.linspace(-1, 1, TAU_BINS + 1) * cooling.STEAMLINE_INT_RANGE
    results = {"t": streamline["t"], "tau": 0.5 * (tau_edges[1:] + tau_edges[:-1])}
    for fraction in SLICE_DENSITY_FRACTIONS:
        cooling.SLICE_DENSITY_FRACTION = fraction
        forward = cooling.compute_slice_profiles(
            fields, streamline, energy_fields, tde.r_p, seed, tree, Nseed=5000
        )
        plane_cells = cooling.get_nozzle_slice_cells(fields, seed, tde.r_p)
        hull = Delaunay((fields["position"][plane_cells] - r0).to_value("Rsun") @ basis.T)
        in_tube = hull.find_simplex(tagged_plane) >= 0
        tube, tube_tau = tagged[in_tube], tau[in_tube]
        bin_mass = tau_bin_sum(tube_tau, mass[tube], tau_edges)
        backward = {
            name: tau_bin_sum(
                tube_tau, mass[tube] * energy_fields[name][tube] / rho[tube], tau_edges
            )
            / bin_mass
            for name in (*ENERGIES, "dissipation")
        }
        near_cut = rho[tube] < 3 * CANDIDATE_DENSITY_FRACTION * rho0
        results[str(fraction)] = {
            "forward": {
                "mass_flux": forward["mass_flux"],
                "Ediss": forward["Ediss_specific"],
                **{name: forward["specific"][name] for name in ENERGIES},
            },
            "backward": {
                "mass_flux": bin_mass / np.diff(tau_edges),
                "Ediss": cooling.integrate_in_time(backward["dissipation"], results["tau"]),
                **{name: backward[name] for name in ENERGIES},
            },
            "plane_cells": len(plane_cells),
            "tube_cells": len(tube),
            "tube_mass_near_cut": mass[tube][near_cut].sum() / mass[tube].sum(),
        }
        print(
            f"fraction {fraction}: {len(plane_cells)} plane cells, {len(tube)} tube cells, "
            f"tube mass within 3x of the candidate cut: "
            f"{results[str(fraction)]['tube_mass_near_cut'].to_value('dimensionless'):.2e}"
        )
    cooling.save_cache(CACHE, **results)
    del snap, fields, tree, energy_fields, mass, rho

# %% Plot
cache = cooling.load_cache(CACHE)
t, tau = cache["t"].to_value("s"), cache["tau"].to_value("s")
colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
for fraction in SLICE_DENSITY_FRACTIONS:
    case = cache[str(fraction)]
    fig, (flux_ax, energy_ax) = plt.subplots(
        2, 1, figsize=(6.4, 6.4), sharex=True, layout="constrained"
    )
    for scheme, x, style in (("forward", t, "-"), ("backward", tau, "--")):
        profile = case[scheme]
        mass_flux = profile["mass_flux"].to_value("Msun/yr")
        flux_ax.plot(x, mass_flux, style, color="k", label=scheme)
        print(
            f"{fraction} {scheme:8s} Mdot {mass_flux.min():.3g}-{mass_flux.max():.3g} Msun/yr, "
            f"max/min {mass_flux.max() / mass_flux.min():.3g}"
        )
        for color, name in zip(colors, (*ENERGIES, "Ediss")):
            change = (profile[name] / E_circ).to_value("dimensionless")
            change = change - np.interp(tau[0], x, change)
            energy_ax.plot(
                x, change, style, color=color, label=name if scheme == "forward" else None
            )
            print(
                f"    d{name}/E_circ at t = -350, 0, 350, {tau[-1]:.0f}:",
                np.round(np.interp([-350, 0, 350, tau[-1]], x, change), 3),
            )
    flux_ax.set(
        ylabel=r"$\dot M\ [M_\odot\,\mathrm{yr}^{-1}]$",
        title=rf"$\rho>{fraction}\rho_0$ cross-section",
    )
    energy_ax.set(xlabel=r"$t\ [\mathrm{s}]$", ylabel=r"$\Delta\varepsilon/E_\mathrm{circ}$")
    flux_ax.legend()
    energy_ax.legend(title="solid forward, dashed backward", fontsize="small")
    fig.savefig(os.path.join(OUTDIR, f"compare-{RUN}-{TFB:g}tfb-{fraction}.png"), dpi=150)

# %% Nozzle geometry with the edge paths of each cross-section
NOZZLE_CACHE = os.path.join(OUTDIR, f"nozzle-{RUN}-{TFB:g}tfb.npz")
if OVERWRITE or not os.path.exists(NOZZLE_CACHE):
    snap = richio.load(dev.io.snapshot_at(RUN, TFB))
    fields = cooling.load_fields(snap)
    seed = cooling.get_max_density_cell(fields, tde.r_p)
    tree = cKDTree(fields["position"])
    streamline = cooling.get_streamline(fields, seed, tree)
    nozzle = {}
    for fraction in SLICE_DENSITY_FRACTIONS:
        cooling.SLICE_DENSITY_FRACTION = fraction
        nozzle[str(fraction)] = cooling.compute_nozzle_maps(
            snap, fields, streamline, tde.r_p, tree, seed
        )
    cooling.save_cache(NOZZLE_CACHE, **nozzle)
    del snap, fields, tree

nozzle = cooling.load_cache(NOZZLE_CACHE)
for fraction in SLICE_DENSITY_FRACTIONS:
    fig, _ = cooling.plot_nozzle_geometry(nozzle[str(fraction)])
    fig.savefig(os.path.join(OUTDIR, f"nozzle-{RUN}-{TFB:g}tfb-{fraction}.png"), dpi=150)

# %% Crossings of the radial-vertical plane through the seed
if OVERWRITE or not os.path.exists(CROSSINGS):
    snap = richio.load(dev.io.snapshot_at(RUN, TFB))
    fields = cooling.load_fields(snap)
    seed = cooling.get_max_density_cell(fields, tde.r_p)
    tree = cKDTree(fields["position"])
    streamline = cooling.get_streamline(fields, seed, tree)
    energy_fields = cooling.compute_energy_fields(fields, tde.Mbh, tde.r_p)
    r0, rho = fields["position"][seed], fields["density"]
    azimuthal = np.array([-r0[1].v, r0[0].v, 0.0])
    azimuthal *= np.sign(azimuthal @ fields["velocity"][seed].v) / np.linalg.norm(azimuthal)
    reach = 1.5 * np.max(np.abs(streamline["s"]))
    candidates = np.flatnonzero(
        (np.sum((fields["position"] - r0) ** 2, axis=1) < reach**2)
        & (rho > CANDIDATE_DENSITY_FRACTION * rho[seed])
    )
    crossing_time, crossing_offset = cooling.plane_crossings(
        fields,
        candidates,
        seed,
        tree,
        streamline["t"],
        cooling.SLICE_RADIUS_RP * tde.r_p,
        azimuthal,
    )
    found = np.isfinite(crossing_time)
    cells = candidates[found]
    print(f"{len(cells)} of {len(candidates)} candidates cross the radial-vertical plane")
    cooling.save_cache(
        CROSSINGS,
        seed_density=rho[seed],
        tau=-crossing_time[found],
        crossing=r0 + crossing_offset[found],
        position=fields["position"][cells],
        density=rho[cells],
        volume=fields["volume"][cells],
        specific={
            name: energy_fields[name][cells] / rho[cells] for name in (*ENERGIES, "dissipation")
        },
    )
    del snap, fields, tree, energy_fields, rho

# %% Densest cells per tau bin, up to the upstream backward-tube Mdot or the fallback rate
crossings = cooling.load_cache(CROSSINGS)
cache = cooling.load_cache(CACHE)
crossing_tau, density = crossings["tau"], crossings["density"]
mass = density * crossings["volume"]
tau_edges = np.linspace(-1, 1, TAU_BINS + 1) * cooling.STEAMLINE_INT_RANGE
tau_centers = 0.5 * (tau_edges[1:] + tau_edges[:-1])
dtau = np.diff(tau_edges)
eligible = np.linalg.norm(crossings["crossing"][:, :2], axis=1) > CROSSING_RADIUS_MIN_RP * tde.r_p
available_flux = tau_bin_sum(crossing_tau[eligible], mass[eligible], tau_edges) / dtau
print(
    f"mass crossing inside {CROSSING_RADIUS_MIN_RP} r_p (excluded): "
    f"{(mass[~eligible].sum() / mass.sum()).to_value('dimensionless'):.3f}"
)

ranked = {}
fallback_time, fallback_rate = dev.tde.ballistic_fallback(RUN)
snapshot = richio.load(dev.io.snapshot_at(RUN, TFB))
snapshot_time = (dev.io.snapshot_time(snapshot) / tde.t_fb).to_value("dimensionless")
targets = {
    str(fraction): (
        np.median(cache[str(fraction)]["backward"]["mass_flux"][cache["tau"].v < 0]),
        str(fraction),
    )
    for fraction in SLICE_DENSITY_FRACTIONS
}
fallback = np.interp(snapshot_time, fallback_time, fallback_rate.v) * fallback_rate.units
for alpha in FALLBACK_FRACTIONS:
    targets[f"alpha{alpha:g}"] = (alpha * fallback, "0.1")
for label, (target, reference) in targets.items():
    selected, threshold = cooling.select_densest(
        crossing_tau, density, mass, eligible, tau_edges, target
    )
    threshold = (threshold / crossings["seed_density"]).to_value("dimensionless")
    bin_mass = tau_bin_sum(crossing_tau[selected], mass[selected], tau_edges)
    means = {
        name: tau_bin_sum(
            crossing_tau[selected], (mass * crossings["specific"][name])[selected], tau_edges
        )
        / bin_mass
        for name in (*ENERGIES, "dissipation")
    }
    ranked[label] = {
        "reference": reference,
        "target": target.to("Msun/yr"),
        "selected": selected,
        "threshold": threshold,
        "mass_flux": bin_mass / dtau,
        "Ediss": cooling.integrate_in_time(means["dissipation"], tau_centers),
        **{name: means[name] for name in ENERGIES},
    }
    short = ranked[label]["mass_flux"] < 0.99 * target
    print(
        f"{label}: target {target.to('Msun/yr'):.3g}, {selected.sum()} cells, "
        f"{short.sum()} bins short of the target, "
        f"density threshold {np.nanmin(threshold):.3g}-{np.nanmax(threshold):.3g} rho0"
    )

# %% Ranked Mdot, density threshold and energies, against the backward hull tube
tau_s = tau_centers.to_value("s")
colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
for label, case in ranked.items():
    tube = cache[case["reference"]]["backward"]
    fig, (flux_ax, threshold_ax, energy_ax) = plt.subplots(
        3, 1, figsize=(6.4, 8.4), sharex=True, layout="constrained"
    )
    for profile, style, color, curve in (
        ({"mass_flux": available_flux}, "-", "0.6", "all crossing cells"),
        (tube, "--", "k", rf"hull tube $\rho>{case['reference']}\rho_0$"),
        (case, "-", "k", "ranked"),
    ):
        flux_ax.plot(
            tau_s, profile["mass_flux"].to_value("Msun/yr"), style, color=color, label=curve
        )
    threshold_ax.plot(tau_s, case["threshold"], color="k")
    for color, name in zip(colors, (*ENERGIES, "Ediss")):
        for profile, style in ((case, "-"), (tube, "--")):
            change = (profile[name] / E_circ).to_value("dimensionless")
            energy_ax.plot(
                tau_s, change - change[0], style, color=color, label=name if style == "-" else None
            )
            print(
                f"{label} {'ranked' if style == '-' else 'tube':6s} d{name}/E_circ at "
                f"tau = -350, 0, 350, {tau_s[-1]:.0f}:",
                np.round(np.interp([-350, 0, 350, tau_s[-1]], tau_s, change - change[0]), 3),
            )
    flux_ax.set(
        yscale="log",
        ylabel=r"$\dot M\ [M_\odot\,\mathrm{yr}^{-1}]$",
        title=rf"densest cells up to $\dot M = {case['target'].to_value('Msun/yr'):.2f}\,M_\odot\,\mathrm{{yr}}^{{-1}}$",
    )
    threshold_ax.set(yscale="log", ylabel=r"$\rho_\mathrm{min}/\rho_0$")
    energy_ax.set(xlabel=r"$\tau\ [\mathrm{s}]$", ylabel=r"$\Delta\varepsilon/E_\mathrm{circ}$")
    flux_ax.legend(fontsize="small")
    energy_ax.legend(title="solid ranked, dashed hull tube", fontsize="small")
    fig.savefig(os.path.join(OUTDIR, f"ranked-{RUN}-{TFB:g}tfb-{label}.png"), dpi=150)

# %% Energy changes for each fraction alpha of the fallback rate
fig, axes = plt.subplots(5, 1, figsize=(6.4, 11), sharex=True, layout="constrained")
axes[0].plot(tau_s, available_flux.to_value("Msun/yr"), color="0.6", label="all crossing cells")
for color, alpha in zip(colors, FALLBACK_FRACTIONS):
    case = ranked[f"alpha{alpha:g}"]
    axes[0].plot(
        tau_s, case["mass_flux"].to_value("Msun/yr"), color=color, label=rf"$\alpha={alpha:g}$"
    )
    axes[1].plot(tau_s, case["threshold"], color=color)
    for ax, name in zip(axes[2:], (*ENERGIES, "Ediss")):
        change = (case[name] / E_circ).to_value("dimensionless")
        ax.plot(tau_s, change - change[0], color=color)
axes[0].set(
    yscale="log",
    ylabel=r"$\dot M\ [M_\odot\,\mathrm{yr}^{-1}]$",
    title=rf"densest cells up to $\alpha\dot M_\mathrm{{fb}}$, {RUN} at {TFB:g} $t_\mathrm{{fb}}$",
)
axes[1].set(yscale="log", ylabel=r"$\rho_\mathrm{min}/\rho_0$")
for ax, name in zip(
    axes[2:], (r"\varepsilon_\mathrm{orb}", r"\varepsilon_\mathrm{rad}", r"E_\mathrm{diss}")
):
    ax.set(ylabel=rf"$\Delta {name}/E_\mathrm{{circ}}$")
axes[-1].set(xlabel=r"$\tau\ [\mathrm{s}]$")
axes[0].legend(fontsize="small")
fig.savefig(os.path.join(OUTDIR, f"alpha-{RUN}-{TFB:g}tfb.png"), dpi=150)

# %% Ranked cells over the nozzle maps
nozzle = cooling.load_cache(NOZZLE_CACHE)
position = crossings["position"].to_value("Rsun")
for label, case in ranked.items():
    maps = nozzle[case["reference"]]
    distance, nearest = cKDTree(maps["path"][:, :2].to_value("Rsun")).query(position[:, :2])
    on_curtain = case["selected"] & (distance < CURTAIN_HALF_WIDTH.to_value("Rsun"))
    fig, (xy_ax, sz_ax) = cooling.plot_nozzle_geometry(maps)
    overlay = dict(color="limegreen", lw=0, rasterized=True)
    xy_ax.scatter(*position[case["selected"], :2].T, s=0.3, alpha=0.15, **overlay)
    sz_ax.scatter(
        maps["s"].to_value("Rsun")[nearest[on_curtain]],
        position[on_curtain, 2],
        s=1,
        alpha=0.5,
        **overlay,
    )
    fig.suptitle(
        f"green: ranked cells ({case['target'].to_value('Msun/yr'):.2f} Msun/yr); "
        f"s-z: within {CURTAIN_HALF_WIDTH.to_value('Rsun'):g} Rsun of the curtain",
        fontsize=9,
    )
    name = f"ranked-nozzle-{RUN}-{TFB:g}tfb-{label}"
    fig.savefig(os.path.join(OUTDIR, f"{name}.png"), dpi=150)
    sz_ax.set(aspect="auto", ylim=(-1, 1))
    fig.savefig(os.path.join(OUTDIR, f"{name}-zoom.png"), dpi=150)
