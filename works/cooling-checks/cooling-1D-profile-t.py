# Energy profiles along the flow

# Functions and their settings are in [cooling_profile_helpers.py](cooling_profile_helpers.py).
# Each snapshot caches to cooling-1D-profile-t/<run>-snap<N>-<method>.npz and plots from it,
# saving the figures next to it; OVERWRITE = True recomputes.
#
# `SLICE_METHOD` picks the slice mean: "azimuthal" averages all cells in 2-degree
# $\phi$ wedges, plotted against $\phi$; "tracing" follows seeds launched from the
# plane through the densest cell, plotted against time; "alphaMdot" clocks each cell by
# when its path crosses the radial-vertical plane through the densest cell and, per time
# bin, takes the densest cells until their mass flux reaches ALPHA times the ballistic
# fallback rate, plotted against that time.
# Specific entropy uses the native gas `Entropy` tracer. The slice mean is
# $\langle s\rangle_M = \sum_i (\rho_i V_i)s_i/\sum_i \rho_i V_i$;
# the central curve uses the visited cells.
# No radiation entropy is added. These are streamlines in a frozen snapshot.
#
# The five-row flow figure combines pressure, density, temperature, velocity,
# and specific entropy using the same cell selection and mass weights.
# $P_\mathrm{rad}=\rho\varepsilon_\mathrm{rad}/3$,
# $T_\mathrm{rad}=(\rho\varepsilon_\mathrm{rad}/a)^{1/4}$, and
# $|v_{xy}|=\sqrt{v_x^2+v_y^2}$ are evaluated per cell before averaging.
# Vertical speed is $|v_z|$, with the absolute value taken before averaging.
# All five panels use linear scales;
# solid curves show central cells and dashed curves show mass means.
#
# Only specific-energy differences are displayed; set
# `cooling.SHOW_ABSOLUTE_ENERGY = True` to restore the absolute-energy figures.
# Specific-energy differences retain $\varepsilon_\mathrm{orb}$ and add
# $\Phi_\mathrm{PW}+|v_{xy}|^2/2$ and $|v_z|^2/2$ as two components.
# The potential and in-plane kinetic terms are combined before differencing.
# Cell energies use the same mass weights and first upstream reference;
# all changes share the existing $GM/(4r_p)$ normalization.
#
# The geometry figure places the $z=0$ density map in $x,y$ above a vertical
# density surface sampled at $(x_\mathrm{main}(t),y_\mathrm{main}(t),z)$ against
# arc length $s$, both at true aspect, nearest-cell samples with black contours at
# the top three decades of $\rho$ and the central path.
#
# %% Import
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import unyt as u
from scipy.spatial import cKDTree

import dev
import richio

sys.path.insert(0, os.path.join("/home/hey4/rich_tde", "works", "cooling-checks"))
import cooling_profile_helpers as cooling

cooling.SHOW_ABSOLUTE_ENERGY = False
SLICE_METHOD = "alphaMdot"  # "azimuthal", "tracing" or "alphaMdot"
ALPHA = 0.7  # alphaMdot: fraction of the ballistic fallback rate
OVERWRITE = False  # recompute even when the cache exists
OUTDIR = "/home/hey4/rich_tde/works/cooling-checks/cooling-1D-profile-t"
RUN = os.environ.get("RUN", "1e5")
cooling.WORKERS = int(os.environ.get("SLURM_CPUS_PER_TASK", cooling.WORKERS))

# %%
if RUN == "1e5":
    TFBS = [0.7, 1.0, 1.5]
    cooling.SMOOTHING_LENGTH_RP = 0.6
    cooling.TIME_NSTEP = 480
    cooling.MAX_LSTEP = 0.05 * u.Rsun
    cooling.STEAMLINE_INT_RANGE = 700 * u.s
    cooling.SLICE_DENSITY_FRACTION = 0.55  # below 0.6 mess up the 0.7 tfb case

# %%
if RUN.startswith("1e4"):
    TFBS = [0.7, 1.0, 1.5, 2.2]
    cooling.TIME_NSTEP = 240
    cooling.MAX_LSTEP = 0.1 * u.Rsun
    cooling.STEAMLINE_INT_RANGE = 900 * u.s  # Stream line integral from - this to + this
    cooling.SMOOTHING_LENGTH_RP = 0.6
    cooling.SLICE_DENSITY_FRACTION = 0.1

# %%
if RUN == "1e6":
    TFBS = [0.6, 0.7, 0.9, 1.0, 1.1, 1.5]
    cooling.SMOOTHING_LENGTH_RP = 0.5  # S50
    cooling.TIME_NSTEP = 240
    cooling.MAX_LSTEP = 0.1 * u.Rsun
    cooling.STEAMLINE_INT_RANGE = 900 * u.s
    cooling.SLICE_DENSITY_FRACTION = 0.5

# %%
TFBS = [float(os.environ["TFB"])] if "TFB" in os.environ else TFBS


# %%
tde = dev.tde.tde_basics(RUN)
r_p = tde.r_p
t_fb = tde.t_fb
E_circ = u.G * tde.Mbh / (4 * r_p)
print(
    "Run:",
    RUN,
    "\nFallback time:",
    t_fb.in_units("day"),
)

# %%
for filepath in dev.io.snapshot_at(RUN, TFBS):
    snapnum = dev.io.snapshot_number(filepath)
    method = f"alpha{ALPHA:g}Mdot" if SLICE_METHOD == "alphaMdot" else SLICE_METHOD
    name = f"{RUN}-snap{snapnum}-{method}"
    cache = os.path.join(OUTDIR, f"{name}.npz")
    if OVERWRITE or not os.path.exists(cache):
        snap = richio.load(filepath)
        time = dev.io.snapshot_time(snap)
        fields = cooling.load_fields(snap)
        i_seed_cell = cooling.get_max_density_cell(fields, r_p)
        tree = cKDTree(fields["position"])
        streamline = cooling.get_streamline(fields, i_seed_cell, tree)  # one streamline
        nozzle = cooling.compute_nozzle_maps(snap, fields, streamline, r_p, tree, i_seed_cell)
        energy_fields = cooling.compute_energy_fields(fields, tde.Mbh, r_p)
        single = cooling.compute_single_cell_profiles(fields, streamline, energy_fields)

        # Flow average
        if SLICE_METHOD == "azimuthal":
            slices = cooling.compute_azimuthal_profiles(fields, energy_fields, i_seed_cell)
            slice_x, cell_x = slices["phi"], cooling.azimuth(streamline["positions"])
        elif SLICE_METHOD == "tracing":
            slices = cooling.compute_slice_profiles(
                fields, streamline, energy_fields, r_p, i_seed_cell, tree, Nseed=5000
            )
            slice_x, cell_x = streamline["t"], streamline["time"]
        elif SLICE_METHOD == "alphaMdot":
            fallback_time, fallback_rate = dev.tde.ballistic_fallback(RUN)
            fallback = np.interp(
                (time / t_fb).to_value("dimensionless"), fallback_time, fallback_rate.v
            )
            slices = cooling.compute_alpha_mdot_profiles(
                fields,
                energy_fields,
                streamline,
                r_p,
                i_seed_cell,
                tree,
                ALPHA * fallback * fallback_rate.units,
            )
            slice_x, cell_x = slices["tau"], streamline["time"]
        cooling.save_cache(
            cache,
            time=time,
            streamline=streamline,
            nozzle=nozzle,
            single=single,
            slices=slices,
            slice_x=slice_x,
            cell_x=cell_x,
        )
        del snap, fields, tree, energy_fields

    cached = cooling.load_cache(cache)
    streamline, single, slices = (
        cached["streamline"],
        cached["single"],
        cached["slices"],
    )
    slice_x, cell_x = cached["slice_x"], cached["cell_x"]
    time_in_tfb = np.asarray((cached["time"] / t_fb).to_value("dimensionless")).item()
    print(f"Snapshot {snapnum}, time = {cached['time'].in_units('day')} ({time_in_tfb:.3f} t_fb)")
    nozzle_fig, _ = cooling.plot_nozzle_geometry(cached["nozzle"])
    _, (cell_energy_fig, _) = cooling.plot_single_cell_specific_energy(streamline, single, E_circ)
    mass_flux_fig, _ = cooling.plot_slice_mass_and_flux(streamline, slice_x, slices)
    cell_flow = {**single["flow"], "entropy": single["entropy"]}
    slice_flow = {**slices["flow"], "entropy": slices["entropy"]}
    flow_fig, flow_axes = cooling.plot_flow_profiles(
        cell_x, cell_flow, label="cell", lw=1, alpha=0.7
    )
    cooling.plot_flow_profiles(slice_x, slice_flow, flow_axes, label="mass mean", ls="--", lw=1.7)
    cooling.set_flow_axis(flow_axes[-1], slice_x, streamline, distance_ax=flow_axes[0])
    _, (energy_fig, _) = cooling.plot_slice_specific_energy(streamline, slice_x, slices, E_circ)
    figures = {
        "nozzle": nozzle_fig,
        "cell-energy": cell_energy_fig,
        "mass-flux": mass_flux_fig,
        "flow": flow_fig,
        "slice-energy": energy_fig,
    }
    for figure_name, fig in figures.items():
        fig.savefig(os.path.join(OUTDIR, f"{name}-{figure_name}.png"), dpi=150)
    plt.show()

# %% Optical depth and timescales (that requires vertical integration)
# columns = cooling.compute_column_profiles(snap, fields, streamline, r_p, XY, tree)
# cooling.plot_timescales(streamline, columns, t_dyn)
# cooling.plot_optical_depth_diagnostics(streamline, columns)
# cooling.plot_height_scalings(streamline, columns, RUN, snapnum)
# cooling.plot_streamline_height(streamline)
