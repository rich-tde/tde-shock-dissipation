"""Plot the four saved nozzle streamlines at 0.7 and 1.0 fallback times.

Use the native cells visited in each frozen BH-frame snapshot. The original
midpoint traces sampled nearest-cell velocities at 2881 times over +/-3*pi/2
pericentre times, with displacement capped at 0.002 rp. Keep the saved closest
approach time for each visit and sum segment lengths from the central sample.

Input files
-----------
``shock-front-mach/<run>-snap<N>.npz``
    Saved by ``shock-front-mach.py``. Read the HDF5 path ``source``, epoch
    ``tfb``, native rows ``cell``, visit times ``time_s`` and full trajectory
    ``trace_time_s``, ``trace_xyz_rsun`` (seconds and solar radii).

Output files
------------
``single-streamline-profiles/<run>-snap<N>-{flow,rho-T}.png``
    Log profiles of pressure, density, temperature, speed and gas entropy
    versus time in seconds and distance in solar radii. The second plot follows
    the same cells in gas temperature (K) and density (g/cm³) against gas plus
    equilibrium radiation entropy. PNG pixels are RGBA uint8 (height, width, 4)
    with the origin at top left. Existing plots are skipped unless overwritten.

Usage
-----
From the repository root in the richio environment::

    python works/cooling-checks/single-streamline-profiles.py
    python works/cooling-checks/single-streamline-profiles.py --case 1e5-snap173 --overwrite

Loading examples
----------------
View one saved figure::

    from PIL import Image
    Image.open("works/cooling-checks/single-streamline-profiles/1e5-snap173-rho-T.png").show()
"""

# %% Setup
import argparse
import os
import sys

sys.path.insert(0, "/home/hey4/rich_tde/works/cooling-checks")
sys.path.insert(0, "/home/hey4/rich_tde/dev")
os.environ.setdefault("MPLBACKEND", "Agg")

import dev
import h5py
import matplotlib.pyplot as plt
import numpy as np
import richio
import unyt as u

import cooling_profile_helpers as cooling

# %% Saved traces and output
STUDY = os.path.dirname(cooling.__file__)
CASES = ["1e4-snap62", "1e4-snap77", "1e5-snap173", "1e5-snap200"]
TRACE_DIR = os.path.join(STUDY, "shock-front-mach")
OUTDIR = os.path.join(STUDY, "single-streamline-profiles")
OVERWRITE = False
EOS_GRID_SIZE = 250
DPI = 150


# %% Read native cells in the same numeric MPI rank order as richio
def read_visit_fields(source, cells):
    """Read each native row once, then restore visit order and return visits."""
    names = (
        "Density",
        "Pressure",
        "Temperature",
        "Erad",
        "Vx",
        "Vy",
        "Vz",
        "tracers/Entropy",
    )
    unique_cells, visit_order = np.unique(cells, return_inverse=True)
    values = {name: np.empty(len(unique_cells)) for name in names}
    with h5py.File(source) as snap:
        start = 0
        ranks = (key for key in snap if key.startswith("rank"))
        for rank in sorted(ranks, key=lambda key: int(key[4:])):
            group = snap[rank]
            stop = start + len(group["Density"])
            left, right = unique_cells.searchsorted([start, stop])
            if right > left:
                rows = unique_cells[left:right] - start
                for name in names:
                    values[name][left:right] = group[name][rows]
            start = stop
    return {
        name: array[visit_order] * richio.units.get_unit(name)
        for name, array in values.items()
    }


# %% Recover signed distance and the fields along a saved trajectory
def read_streamline(name, indir):
    with np.load(os.path.join(indir, f"{name}.npz")) as saved:
        native = read_visit_fields(saved["source"].item(), saved["cell"])
        time = saved["time_s"] * u.s
        grid_time = saved["trace_time_s"] * u.s
        xyz = saved["trace_xyz_rsun"] * u.Rsun
        print(
            f"{name}   t/t_fb = {saved['tfb'].item():.6f}   {len(time)} native-cell visits"
        )

    steps = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    distance = np.concatenate(([0] * u.Rsun, np.cumsum(steps)))
    trace = {
        "time": time,
        "t": grid_time,
        "s": distance - distance[len(grid_time) // 2],
    }

    fields = {
        "density": native["Density"],
        "gas_pressure": native["Pressure"],
        "temperature": native["Temperature"],
        "erad": native["Erad"],
        "velocity": np.column_stack((native["Vx"], native["Vy"], native["Vz"])),
    }
    flow = cooling.sample_flow_fields(fields, slice(None))
    flow["entropy"] = native["tracers/Entropy"]
    return trace, flow


# %% Native flow profiles with signed distance on the upper axis
def flow_figure(trace, flow):
    fig, axes = cooling.plot_flow_profiles(trace["time"], flow)
    fig.set_size_inches(6.4, 8)
    cooling.set_flow_axis(axes[-1], trace["time"], trace, distance_ax=axes[0])
    for ax in axes:
        ax.set_yscale("log")
    return fig


# %% Density and gas temperature against equilibrium entropy contours
def rho_t_figure(flow):
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    ax.plot(flow["gas_temperature"], flow["density"].to("g/cm**3"), zorder=3)
    ax.set(
        xscale="log",
        yscale="log",
        xlabel=r"$T_{\rm gas}\ [\mathrm{K}]$",
        ylabel=r"$\rho\ [\mathrm{g\,cm^{-3}}]$",
    )

    # Only the background assumes radiation in equilibrium with the gas.
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    temperature = u.unyt_array(np.geomspace(*xlim, EOS_GRID_SIZE), "K")
    density = u.unyt_array(np.geomspace(*ylim, EOS_GRID_SIZE), "g/cm**3")
    T, rho = temperature[None, :], density[:, None]
    entropy = richio.eos.dT2s(rho, T) + 4 * cooling.A_RAD * T**3 / (3 * rho)
    contours = ax.contour(
        temperature,
        density,
        np.log10(entropy.to_value("erg/(g*K)")),
        levels=30,
        colors="0.65",
        linewidths=0.6,
    )
    ax.clabel(
        contours,
        levels=contours.levels[::3],
        fmt=lambda s: rf"$10^{{{s:.1f}}}$",
        fontsize=8,
    )
    ax.set(xlim=xlim, ylim=ylim)
    return fig


# %% Select the cases to plot
if __name__ == "__main__":
    plt.style.use(dev.path)
    parser = argparse.ArgumentParser(description="Plot the saved nozzle streamlines.")
    parser.add_argument(
        "--case",
        action="append",
        choices=CASES,
        help="Repeat to select several snapshots. Defaults to all.",
    )
    parser.add_argument(
        "--indir", default=TRACE_DIR, help="Folder containing the saved traces."
    )
    parser.add_argument("--outdir", default=OUTDIR, help="Folder for the PNG figures.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=OVERWRITE,
        help="Regenerate existing figures.",
    )
    args = parser.parse_args([] if "ipykernel" in sys.modules else None)
    os.makedirs(args.outdir, exist_ok=True)

# %% Save the two figures for each trace
if __name__ == "__main__":
    for name in args.case or CASES:
        stem = os.path.join(args.outdir, name)
        profile_path = f"{stem}-flow.png"
        rho_t_path = f"{stem}-rho-T.png"
        draw_profile = args.overwrite or not os.path.exists(profile_path)
        draw_rho_t = args.overwrite or not os.path.exists(rho_t_path)
        if not (draw_profile or draw_rho_t):
            continue

        trace, flow = read_streamline(name, args.indir)
        if draw_profile:
            fig = flow_figure(trace, flow)
            fig.savefig(profile_path, dpi=DPI)
            plt.close(fig)
        if draw_rho_t:
            fig = rho_t_figure(flow)
            fig.savefig(rho_t_path, dpi=DPI)
            plt.close(fig)
