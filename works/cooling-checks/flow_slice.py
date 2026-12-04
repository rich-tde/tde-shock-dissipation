# Flow integration methods, judged by how constant their mass flow rate stays.
#
# - Azimuthal: Mdot(phi) = sum(rho V v_phi / R) / dphi over x > 0, optionally in a contour.
# - Current: cooling.compute_slice_profiles, Mdot = sum(rho |v| pi R_cell^2) over unique cells.
# - Flow time: trace every contour cell to the seed plane, tau = -t_cross,
#   Mdot(tau) = sum(rho V) / dtau.
# Contours are rho > fraction * rho_seed. Outputs go to flow_slice/.

# Method	Ṁ over the traced range [Msun/yr]	max/min
# 1. Azimuthal, all x>0	2.74 – 2.84	1.04
# 1. Azimuthal, ρ > 0.01ρ₀	1.89 – 2.49	1.32
# 1. Azimuthal, ρ > 0.1ρ₀	0 – 1.68	—
# 2. Current scheme	0.66 – 2.01	3.03
# 3. Flow time, ρ > 0.01ρ₀	1.73 – 2.50	1.44
# 3. Flow time, ρ > 0.1ρ₀	0 – 1.68	—
# The verdict is simple azimuthal average is the best in terms of Mdot
# However this doesn't traslate to a good energy change as we tested,
# because it includes too many non-stream gas. And once you do density
# selection you are messing up the flow continuity.

# %%
import os
import sys

sys.path.insert(0, "/home/hey4/rich_tde/works/cooling-checks")

# %%
import dev  # isort: skip
import cooling_profile_helpers as cooling
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree
import unyt as u

import richio

RUN = "1e5"
TFB = 1.0
CONTOUR_FRACTIONS = (0.1, 0.01)
PHI_EDGES = np.linspace(-90, 90, 91) * u.degree
TAU_BINS = 70
MDOT_UNIT = "Msun/yr"
OUTDIR = "/home/hey4/rich_tde/works/cooling-checks/flow_slice"
CACHE = os.path.join(OUTDIR, f"mdot-{RUN}-{TFB:g}tfb.npz")

cooling.TIME_NSTEP = 480
cooling.MAX_LSTEP = 0.05 * u.Rsun
cooling.STEAMLINE_INT_RANGE = 700 * u.s
cooling.SMOOTHING_LENGTH_RP = 0.6
cooling.SLICE_DENSITY_FRACTION = 0.55
cooling.WORKERS = int(os.environ.get("SLURM_CPUS_PER_TASK", cooling.WORKERS))


def azimuth(position):
    return (np.arctan2(position[:, 1], position[:, 0]) * u.rad).to("degree")


def azimuthal_mdot(fields, cells):
    x, y, _ = fields["position"][cells].T
    vx, vy, _ = fields["velocity"][cells].T
    mass = fields["density"][cells] * fields["volume"][cells]
    weights = (mass * (x * vy - y * vx) / (x**2 + y**2)).to(MDOT_UNIT)
    flux = np.histogram(azimuth(fields["position"][cells]), PHI_EDGES, weights=weights)[
        0
    ]
    return flux / np.diff(PHI_EDGES.to_value("rad"))


def plane_crossing_times(fields, cells, seed, tree, times, aperture):
    """Interpolated time each path crosses the seed plane downstream; nan if not in range."""
    r0 = fields["position"][seed]
    normal = fields["velocity"][seed] / np.linalg.norm(fields["velocity"][seed])
    crossing = np.full(len(cells), np.nan) * times.units
    i0 = np.flatnonzero(times == 0).item()
    side0 = previous = None
    for i_time, position, _ in cooling.trace_streamlines(
        fields["position"][cells], times, tree, fields["velocity"], cooling.MAX_LSTEP
    ):
        side = np.sum((position - r0) * normal, axis=1)
        if i_time == i0:
            side0 = side
        else:
            step = 1 if i_time > i0 else -1
            if i_time - step == i0:
                previous = side0
            early_side, late_side = (previous, side)[::step]
            early_time, late_time = times[[i_time - step, i_time]][::step]
            in_plane = position - r0 - side[:, None] * normal
            crossed = (
                np.isnan(crossing)
                & (early_side < 0)
                & (late_side >= 0)
                & (np.linalg.norm(in_plane, axis=1) < aperture)
                & (np.sum(position * r0, axis=1) > 0)
            )
            fraction = early_side[crossed] / (early_side[crossed] - late_side[crossed])
            crossing[crossed] = early_time + fraction * (late_time - early_time)
        previous = side
    return crossing


# %% Load snapshot
tde = dev.tde.tde_basics(RUN)
path = dev.io.snapshot_at(RUN, TFB)
snap = richio.load(path)
fields = cooling.load_fields(snap)
tree = cKDTree(fields["position"])
seed = cooling.get_max_density_cell(fields, tde.r_p)
seed_density = fields["density"][seed]
streamline = cooling.get_streamline(fields, seed, tree)
central_phi = azimuth(streamline["grid_positions"])
print(
    path,
    "seed phi",
    central_phi[streamline["t"] == 0],
    "traced phi",
    central_phi[[0, -1]],
)

# %% Azimuthal
downstream = np.sign(central_phi[-1] - central_phi[0])
azimuthal = {"all": downstream * azimuthal_mdot(fields, fields["position"][:, 0] > 0)}
for fraction in CONTOUR_FRACTIONS:
    contour = (fields["position"][:, 0] > 0) & (
        fields["density"] > fraction * seed_density
    )
    azimuthal[fraction] = downstream * azimuthal_mdot(fields, contour)

# %% Current scheme
energy_fields = cooling.compute_energy_fields(fields, tde.Mbh, tde.r_p)
slices = cooling.compute_slice_profiles(
    fields, streamline, energy_fields, tde.r_p, seed, tree, Nseed=5000
)
current_mdot = slices["mass_flux"].to(MDOT_UNIT)
del energy_fields, slices

# %% Flow time in a contour
tau_edges = np.linspace(-1, 1, TAU_BINS + 1) * cooling.STEAMLINE_INT_RANGE
tau_centers = 0.5 * (tau_edges[1:] + tau_edges[:-1])
near_seed = (
    np.sum((fields["position"] - fields["position"][seed]) ** 2, axis=1)
    < (cooling.SLICE_RADIUS_RP * tde.r_p) ** 2
)
flow_time = {}
for fraction in CONTOUR_FRACTIONS:
    cells = np.flatnonzero(near_seed & (fields["density"] > fraction * seed_density))
    tau = -plane_crossing_times(
        fields, cells, seed, tree, streamline["t"], cooling.SLICE_RADIUS_RP * tde.r_p
    )
    found = np.isfinite(tau)
    print(
        f"contour {fraction}: {found.sum()} of {len(cells)} cells cross the seed plane"
    )
    mass = (fields["density"][cells] * fields["volume"][cells])[found]
    flow_time[fraction] = (
        np.histogram(tau[found], tau_edges, weights=mass)[0] / np.diff(tau_edges)
    ).to(MDOT_UNIT)

# %% Save
dev.io.save_npz_atomic(
    CACHE,
    time=streamline["t"].to_value("s"),
    central_phi=central_phi.to_value("degree"),
    tau=tau_centers.to_value("s"),
    current=current_mdot.to_value(MDOT_UNIT),
    **{
        f"azimuthal_{key}": value.to_value(MDOT_UNIT)
        for key, value in azimuthal.items()
    },
    **{
        f"flow_time_{key}": value.to_value(MDOT_UNIT)
        for key, value in flow_time.items()
    },
)

# %% Plot
cache = dev.io.load_npz(CACHE)
phi_centers = 0.5 * (PHI_EDGES[1:] + PHI_EDGES[:-1]).to_value("degree")
traced_range = np.sort(cache["central_phi"][[0, -1]])
curves = {
    "azimuthal, all x>0": (phi_centers, cache["azimuthal_all"]),
    "current scheme": (cache["central_phi"], cache["current"]),
}
for fraction in CONTOUR_FRACTIONS:
    curves[rf"azimuthal, $\rho>{fraction:g}\rho_0$"] = (
        phi_centers,
        cache[f"azimuthal_{fraction}"],
    )
    curves[rf"flow time, $\rho>{fraction:g}\rho_0$"] = (
        np.interp(cache["tau"], cache["time"], cache["central_phi"]),
        cache[f"flow_time_{fraction}"],
    )

fig, ax = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
for label, (phi, mdot) in curves.items():
    style = "--" if label.startswith("flow") else "-"
    ax.plot(phi, mdot, style, label=label)
    inside = mdot[(phi >= traced_range[0]) & (phi <= traced_range[1])]
    print(
        f"{label:28s} min {inside.min():8.3g} max {inside.max():8.3g} "
        f"max/min {inside.max() / inside.min():6.3g} negative bins {np.sum(inside < 0)}"
    )
ax.axvspan(*traced_range, color="0.92", zorder=0)
ax.set(
    xlabel=r"$\phi\ [\mathrm{deg}]$",
    ylabel=r"$\dot M\ [M_\odot\,\mathrm{yr}^{-1}]$",
    xlim=(90, -90) if cache["central_phi"][-1] < cache["central_phi"][0] else (-90, 90),
    yscale="log",
    title=f"{RUN}, {TFB:g} $t_\\mathrm{{fb}}$",
)
ax.legend(fontsize="small")
fig.savefig(os.path.join(OUTDIR, f"mdot-{RUN}-{TFB:g}tfb.png"), dpi=200)
