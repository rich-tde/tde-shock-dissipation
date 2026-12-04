# Energy profiles along the flow

# Functions and their settings are in [cooling_profile_helpers.py](cooling_profile_helpers.py).
#
# Specific entropy uses the native gas `Entropy` tracer. The slice mean is
# $\langle s\rangle_M = \sum_i (\rho_i V_i)s_i/\sum_i \rho_i V_i$ over distinct
# nearest cells at each tracing time; the central curve uses the visited cells.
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
# density surface sampled at $(x_\mathrm{main}(t),y_\mathrm{main}(t),z)$.
# The lower panel overlays the main path and paths launched at the lowest and
# highest projected seed heights. These are fixed trajectories, not time-varying
# envelopes. It uses the tracing times and 201 uniform heights over at least
# $[-5,5]R_\odot$, expanding to include the paths; actual bounds and spacings
# are printed. Both density maps use nearest-cell samples without integration.
#
# %%
import os
import sys

sys.path.insert(0, os.path.join("/home/hey4/rich_tde", "works", "cooling-checks"))

# %%
import dev  # isort: skip
import cooling_profile_helpers as cooling
import numpy as np
import unyt as u
from scipy.spatial import cKDTree

import richio

cooling.SHOW_ABSOLUTE_ENERGY = False


# [markdown]
# ## 10^5

# %%
RUN = "1e5"

cooling.TIME_NSTEP = 480
cooling.MAX_LSTEP = 0.05 * u.Rsun
cooling.STEAMLINE_INT_RANGE = 700 * u.s
cooling.SMOOTHING_LENGTH_RP = 0.6
cooling.SLICE_DENSITY_FRACTION = 0.55  # below 0.6 mess up the 0.7 tfb case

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
for filepath in dev.io.snapshot_at(RUN, [0.7, 1.0]):
    snapnum = int(os.path.splitext(os.path.basename(filepath))[0].rsplit("_", 1)[1])
    snap = richio.load(filepath)
    time_in_tfb = np.asarray((snap.time / t_fb).to_value("dimensionless")).item()
    print(
        f"Snapshot {snapnum}, time = {snap.time.in_units('day')} "
        f"({time_in_tfb:.3f} t_fb)"
    )

    fields = cooling.load_fields(snap)
    i_seed_cell = cooling.get_max_density_cell(fields, r_p)
    tree = cKDTree(fields["position"])
    streamline = cooling.get_streamline(fields, i_seed_cell, tree)  # one streamline
    cooling.plot_nozzle_geometry(snap, fields, streamline, r_p, i_seed_cell, tree)
    energy_fields = cooling.compute_energy_fields(fields, tde.Mbh, r_p)
    single = cooling.compute_single_cell_profiles(fields, streamline, energy_fields)
    # cooling.plot_single_cell_energy_density(streamline, single)
    cooling.plot_single_cell_specific_energy(streamline, single, E_circ)
    del single

    slices = cooling.compute_slice_profiles(
        fields, streamline, energy_fields, r_p, i_seed_cell, tree, Nseed=5000
    )
    cooling.plot_flow_profiles(streamline, fields, slices)
    cooling.plot_slice_specific_energy(streamline, slices, E_circ)
    cooling.plot_slice_mass_and_flux(streamline, slices)
    del slices, energy_fields, streamline, tree, fields, snap

# %%
# Calculate, plot, then release each diagnostic group before starting the next.
# columns = cooling.compute_column_profiles(snap, fields, streamline, r_p, XY, tree)
# cooling.plot_timescales(streamline, columns, t_dyn)
# cooling.plot_optical_depth_diagnostics(streamline, columns)
# cooling.plot_height_scalings(streamline, columns, RUN, snapnum)
# cooling.plot_streamline_height(streamline)

# %% 1e4
RUN = "1e4"
RSTAR, MSTAR, MBH = (
    0.47 * richio.units.lscale,
    0.5 * richio.units.mscale,
    1e4 * richio.units.mscale,
)

cooling.SMOOTHING_LENGTH_RP = 0.6
cooling.SLICE_DENSITY_FRACTION = 0.1
cooling.TIME_NSTEP = 240
cooling.MAX_LSTEP = 0.1 * u.Rsun
cooling.STEAMLINE_INT_RANGE = 900 * u.s  # Stream line integral from - this to + this

r_p = RSTAR * (MBH / MSTAR) ** (1 / 3)
E_circ = u.G * MBH / (4 * r_p)

t_fb = dev.tde.TDEBasics(MBH, MSTAR, RSTAR).t_fb
print(
    "Run:",
    RUN,
    "\nFallback time:",
    t_fb.in_units("day"),
)

for filepath in dev.io.snapshot_at(RUN, [0.7, 1.0, 1.5, 2.2]):
    snapnum = int(os.path.splitext(os.path.basename(filepath))[0].rsplit("_", 1)[1])
    snap = richio.load(filepath)
    time_in_tfb = np.asarray((snap.time / t_fb).to_value("dimensionless")).item()
    print(
        f"Snapshot {snapnum}, time = {snap.time.in_units('day')} "
        f"({time_in_tfb:.3f} t_fb)"
    )

    fields = cooling.load_fields(snap)
    i_seed_cell = cooling.get_max_density_cell(fields, r_p)
    tree = cKDTree(fields["position"])
    streamline = cooling.get_streamline(fields, i_seed_cell, tree)  # one streamline
    cooling.plot_nozzle_geometry(snap, fields, streamline, r_p, i_seed_cell, tree)
    energy_fields = cooling.compute_energy_fields(fields, MBH, r_p)
    single = cooling.compute_single_cell_profiles(fields, streamline, energy_fields)
    # cooling.plot_single_cell_energy_density(streamline, single)
    cooling.plot_single_cell_specific_energy(streamline, single, E_circ)
    del single

    slices = cooling.compute_slice_profiles(
        fields, streamline, energy_fields, r_p, i_seed_cell, tree, Nseed=5000
    )
    cooling.plot_flow_profiles(streamline, fields, slices)
    cooling.plot_slice_specific_energy(streamline, slices, E_circ)
    cooling.plot_slice_mass_and_flux(streamline, slices)
    del slices, energy_fields, streamline, tree, fields, snap

# %% 1e6

RUN = "1e6"
TFBS = [0.6, 0.7, 0.9, 1.0, 1.1, 1.5]
RSTAR, MSTAR, MBH = (
    0.47 * richio.units.lscale,
    0.5 * richio.units.mscale,
    1e6 * richio.units.mscale,
)

cooling.SMOOTHING_LENGTH_RP = 0.5  # S50
cooling.TIME_NSTEP = 240
cooling.MAX_LSTEP = 0.1 * u.Rsun
cooling.STEAMLINE_INT_RANGE = 900 * u.s
slice_density_fractions = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5]

r_p = RSTAR * (MBH / MSTAR) ** (1 / 3)
E_circ = u.G * MBH / (4 * r_p)
t_fb = dev.tde.TDEBasics(MBH, MSTAR, RSTAR).t_fb
print("Run:", RUN, "\nFallback time:", t_fb.in_units("day"))


def get_max_density_cell(
    fields: dict[str, u.unyt_array], r_p: u.unyt_quantity
) -> np.intp:
    """Return the densest native cell in the ROI outside the seed radius cut."""
    x, y, z = fields["position"].T
    r = np.sqrt(x**2 + y**2 + z**2)
    # Search 0 <= x <= 2 rp, |y| and |z| <= rp, with r >= SEED_MIN_RADIUS_RP * rp.
    candidate_cells = np.flatnonzero(
        (x >= 0 * r_p)
        & (x <= 2 * r_p)
        & (np.abs(y) <= 2 * r_p)
        & (y < 0)  # modified line
        & (np.abs(z) <= r_p)
        & (r >= cooling.SEED_MIN_RADIUS_RP * r_p)
    )
    # Choose the highest-density cell among the candidates.
    seed_cell = candidate_cells[np.argmax(fields["density"][candidate_cells])]
    return seed_cell


for k, (requested_tfb, filepath) in enumerate(zip(TFBS, dev.io.snapshot_at(RUN, TFBS))):
    cooling.SLICE_DENSITY_FRACTION = slice_density_fractions[k]

    snapnum = int(os.path.splitext(os.path.basename(filepath))[0].rsplit("_", 1)[1])
    snap = richio.load(filepath)
    time_in_tfb = np.asarray((snap.time / t_fb).to_value("dimensionless")).item()
    print(
        f"Snapshot {snapnum}, time = {snap.time.in_units('day')} "
        f"({time_in_tfb:.3f} t_fb; requested {requested_tfb:.1f} t_fb)"
    )

    fields = cooling.load_fields(snap)
    i_seed_cell = get_max_density_cell(fields, r_p)  # use modified
    tree = cKDTree(fields["position"])
    streamline = cooling.get_streamline(fields, i_seed_cell, tree)
    cooling.plot_nozzle_geometry(snap, fields, streamline, r_p, i_seed_cell, tree)

    energy_fields = cooling.compute_energy_fields(fields, MBH, r_p)
    single = cooling.compute_single_cell_profiles(fields, streamline, energy_fields)
    cooling.plot_single_cell_specific_energy(streamline, single, E_circ)
    del single

    slices = cooling.compute_slice_profiles(
        fields, streamline, energy_fields, r_p, i_seed_cell, tree, Nseed=5000
    )
    cooling.plot_flow_profiles(streamline, fields, slices)
    cooling.plot_slice_specific_energy(streamline, slices, E_circ)
    cooling.plot_slice_mass_and_flux(streamline, slices)
    del slices, energy_fields, streamline, tree, fields, snap
