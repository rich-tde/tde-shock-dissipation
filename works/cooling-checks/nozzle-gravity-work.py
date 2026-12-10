r"""Test how much nozzle energy conversion is supplied by vertical gravity.

Trace a frozen-snapshot streamline with ``cooling_profile_helpers``. Integrate
W_g,z = integral(g_z dz), then compare W_g,z - delta(K_z) with the orbital
energy loss. The remaining inferred in-plane loss is
-delta(K_xy + Phi) - W_g,z. Their sum is -delta(E_orb).
These are steady-flow work residuals, not measured pressure work: temporal
evolution, hydrodynamic/radiative forces and numerical stresses are not
separated. Neither residual by itself measures irreversible dissipation.

Use the analytic derivative of the same softened PW potential as the notebook,
including its exact r_s = 2GM/c^2. Native velocities are sampled at nearest
cell centres; gravity and potential are evaluated at continuous tracer
positions. There is no spatial resampling grid or averaging. Between tracing
samples the path is linear; Simpson quadrature integrates gravity along each
segment. Also compute midpoint quadrature and check sum(W_g) + delta(Phi).

``--pressure-work`` additionally measures -v.grad(P)/rho on the mean selection.
Use the snapshot's unlimited gas DpDxyz and fit radiation pressure gradients
on native cells. Fit P_neighbor-P_cell = grad(P).(CM_neighbor-CM_cell), with
inverse-distance-squared weights, using 16/32/64 neighbours selected by
mesh-point distance. Solve gas and radiation fits together; the fitted gas
result is a check against saved gradients. No spatial grid is introduced.
The main radiation estimate uses P_rad=rho*Erad/3. Also estimate a grey LP
flux-limited force with richio's Rosseland extinction and R=|grad(E)|/(alpha E),
using the limiter in RICH's Radiation/Diffusion.cpp. This is not an exact
reconstruction of the finite-volume radiation update. Gas/radiation
compression powers use -P*div(v)/rho with the native saved divV.

Input files
-----------
``dev.io.snapshot_at(run, tfb)`` or ``--snapshot PATH``
    RICH snapshot loaded with ``richio.load`` and the example script's field
    reader. Positions and velocities are corrected to the BH frame when needed.
    Select maximum volumetric dissipation (notebook) or maximum density
    (example script) using the existing helpers and their selections.
    Defaults: 1e5, 0.7 t_fb, dissipation seed, 961 tracing samples over
    +/-700 s, nearest-cell midpoint tracing with steps <=0.05 Rsun.
    Dissipation ROI: 0<=x<=2rp, |y|,|z|<=rp, r>=0.7rp. The density
    selector uses |y|<=2rp instead; its other bounds are identical.
``--mean-cache`` and ``--crossings-cache`` (optional)
    Existing ``cooling-1D-profile-t`` alphaMdot profile and ``flow_tube``
    crossing cache. Reconstruct the density-ranked selection using the same
    tau bins and alpha times the fallback rate. Only crossings outside
    cylindrical 0.7rp qualify. Bin masses and mean orbital energies must
    reproduce the profile. Average native g_z*v_z with mass weights rho V,
    then integrate in tau with the trapezoid rule (linear power between bin
    centres). These are changing selected slices, not a fixed material cohort:
    the inferred residual also includes selection/transport effects.

Output files
------------
``nozzle-gravity-work/<run>-snap<N>-<seed>-n<NSTEP>-l<STEP>-t<SPAN>.png``
    Three-panel energy/work comparison, normalized by E_circ=GM/(4rp).
    PNG contains rendered pixels, not numerical scientific arrays.
``<same-stem>.txt``
    Plain float64 table, shape (2*NSTEP+1, 16), loaded with np.loadtxt.
    Zero-based columns: 0 time [s]; 1,2,3 tracer x,y,z [Rsun]; 4 native
    cell index (integer-valued); 5 delta(Kz); 6 delta(Kxy+Phi); 7 delta(Eorb);
    8 W_g,z; 9 W_g,xy; 10 W_g,z-delta(Kz); 11 -delta(Kxy+Phi)-W_g,z;
    12 sum(W_g)+delta(Phi); 13 midpoint W_g,z; 14 native-centre orbital
    change; 15 cumulative specific dissipation. Columns 5--15 are [erg/g].
    All changes/integrals start at zero at the first sample; no logs or masks.
    Native-centre orbital energy permits comparison to the notebook's
    sampling. Dissipation uses trapezoidal time quadrature of native Q/rho
    (linear within each sampling interval), unlike the notebook's visit sums.
    Header records source, settings, normalization and final diagnostics.
``<run>-snap<N>-alpha<ALPHA>Mdot.png`` and ``.txt``
    Optional mean-selection plot and float64 table of shape (Nbin, 9).
    Columns: 0 tau [s]; 1 delta(Kz); 2 delta(Kxy+Phi); 3 delta(Eorb);
    4 integrated mean vertical gravitational power; 5 inferred vertical
    loss; 6 remaining loss; 7 cumulative dissipation (columns 1--7 erg/g);
    8 mass-mean vertical gravitational power [erg/g/s]. No logs or masks.
    All means are on native cells; no spatial grid. Power integration starts
    at the first bin centre. Header includes bin edges, width and cache paths.
``<run>-snap<N>-alpha<ALPHA>Mdot-pressure-k<K>.png`` and ``.txt``
    Optional pressure, signed mechanical power and accumulated work plot.
    Float64 table shape (Nbin, 21), read with np.loadtxt. Column 0 is tau [s].
    Columns 1--8 are mass-mean powers [erg/g/s] in this order: gas_xy,
    rad_xy, gas_z, rad_z, fit_gas_xy, limited_rad_xy, gas_compression,
    rad_compression. Columns 9--16 are their cumulative integrals [erg/g].
    Columns 17,18 are mass-mean gas/radiation pressure [erg/cm^3]; 19,20
    are delta(Eorb) and the remaining energy change -loss_xy [erg/g].
    Integrate means by trapezoids with linear power between bin centres.
    Positive mechanical work accelerates bulk motion; positive compression
    heats internal energy. There are no logarithms or masks in the tables.
    Header includes neighbour-distance percentiles and upstream/downstream
    work split at tau=0, linearly interpolating the accumulated integral.

Usage
-----
From the repository root with the richio analysis environment::

    python works/cooling-checks/nozzle-gravity-work.py --seed dissipation density
    python works/cooling-checks/nozzle-gravity-work.py --seed density --nstep 960
    python works/cooling-checks/nozzle-gravity-work.py \
        --pressure-work \
        --mean-cache \
        works/cooling-checks/cooling-1D-profile-t/1e5-snap173-alpha0.7Mdot.npz \
        --crossings-cache works/cooling-checks/flow_tube/crossings-1e5-0.7tfb.npz

``--run``, ``--tfb``, ``--snapshot``, ``--span``, ``--max-step``, ``--nstep``,
``--workers`` and ``--outdir`` select the source, tracing and destination.
Skip completed figure/table pairs unless ``--overwrite`` is given. Source
or physics changes with an existing filename require --overwrite or a new
output directory. No full-snapshot cache is written.

Loading examples
----------------
Load the table and compare vertical and total losses::

    import numpy as np
    data = np.loadtxt("works/cooling-checks/nozzle-gravity-work/"
                      "1e5-snap173-density-n480-l0.05-t700.txt")
    vertical_loss = data[-1, 10]  # erg/g; inferred, not direct pressure work
    orbital_loss = -data[-1, 7]  # erg/g
    print(vertical_loss / orbital_loss)

For the alphaMdot table, ``data[-1, 5] / -data[-1, 3]`` gives the inferred
vertical fraction of the orbital loss.
For a pressure table, ``data[:, 9] + data[:, 10]`` is the cumulative
in-plane pressure work, to compare with the remaining change ``data[:, 20]``.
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
from scipy.spatial import cKDTree

import richio


def gravity(position, mass, r_s, h):
    """Analytic acceleration of dev.tde.softened_pw_potential, including core."""
    radius = np.sqrt(np.sum(position**2, axis=-1))
    effective_radius = np.maximum(radius, h)
    return (
        -u.G
        * mass
        * position
        / (effective_radius * (effective_radius - r_s) ** 2)[..., None]
    )


def cumulative(increments):
    """Prepend a unitful zero to cumulative interval contributions."""
    return np.concatenate([0 * increments[:1], np.cumsum(increments, axis=0)])


def pressure_slopes(centers, pressure, indices, neighbors):
    """Fit anchored linear pressure differences with inverse-distance-squared weights.

    ``pressure`` has two columns (gas, radiation). Neighbours exclude self.
    Coordinates are cell centres of mass; neighbours are chosen by mesh-point
    distance. Solve in small batches at the NumPy linear-algebra boundary.
    """
    slopes = u.unyt_array(np.empty((len(indices), 3, 2)), "erg/cm**4")
    for start in range(0, len(indices), 2048):
        stop = min(start + 2048, len(indices))
        cells = indices[start:stop]
        nearby = neighbors[start:stop]
        dx = (centers[nearby] - centers[cells, None]).to_value("cm")
        distance = np.linalg.norm(dx, axis=2)
        direction = dx / distance[..., None]
        dp = (pressure[nearby] - pressure[cells, None]).to_value("erg/cm**3")
        rhs = dp / distance[..., None]
        matrix = np.einsum("nki,nkj->nij", direction, direction)
        vector = np.einsum("nki,nkf->nif", direction, rhs)
        slopes[start:stop] = u.unyt_array(np.linalg.solve(matrix, vector), slopes.units)
    return slopes


def radiation_force_factor(gradient, energy_density, extinction):
    """Grey LP flux limiter relative to the isotropic force -grad(E)/3.

    Same analytic limiter as RICH's Radiation/Diffusion.cpp. The opacity and
    fitted gradient are diagnostic estimates, not the saved radiation update.
    """
    ratio = (np.linalg.norm(gradient, axis=1) / (extinction * energy_density)).to_value(
        "dimensionless"
    )
    factor = np.empty_like(ratio)
    small = ratio < 1e-2
    factor[small] = 1 - ratio[small] ** 2 / 15 + 2 * ratio[small] ** 4 / 315
    r = ratio[~small]
    factor[~small] = 3 * (1 / np.tanh(r) - 1 / r) / r
    return factor


def plot_budget(
    time, delta_z, delta_plane, work_z, dissipated, scale, path, native_change=None
):
    """Compare orbital changes and gravitational work on a shared time axis."""
    delta_orbital = delta_z + delta_plane
    loss_z = work_z - delta_z
    loss_xy = -delta_plane - work_z
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, axes = plt.subplots(
        3, 1, figsize=(6.4, 7.2), sharex=True, constrained_layout=True
    )
    for value, label, color in [
        (delta_orbital, r"$\Delta\varepsilon_{\rm orb}$", colors[0]),
        (delta_plane, r"$\Delta(K_{xy}+\Phi)$", colors[2]),
        (delta_z, r"$\Delta K_z$", colors[9]),
    ]:
        axes[0].plot(time, value / scale, label=label, color=color)
    if native_change is not None:
        axes[0].plot(
            time,
            native_change / scale,
            ":",
            color=colors[0],
            label="Native-centre orbital",
        )
    for value, label, color in [
        (work_z, r"$W_{g,z}$", colors[1]),
        (delta_z, r"$\Delta K_z$", colors[9]),
        (loss_z, r"$W_{g,z}-\Delta K_z$", colors[3]),
    ]:
        axes[1].plot(time, value / scale, label=label, color=color)
    for value, label, color in [
        (-delta_orbital, "Total orbital loss", colors[0]),
        (loss_z, "Inferred vertical loss", colors[3]),
        (loss_xy, "Remaining loss", colors[2]),
        (dissipated, r"$\int Q_{\rm diss}/\rho\,dt$", colors[5]),
    ]:
        axes[2].plot(time, value / scale, label=label, color=color)
    for ax in axes:
        ax.axhline(0, color="0.7", lw=0.6)
        ax.axvline(0, color="0.5", ls=":", lw=0.8)
        ax.legend(fontsize=8, ncols=2)
        ax.set_ylabel(r"Energy / $[GM/(4r_p)]$")
    axes[-1].set(xlabel=r"$t\ [\mathrm{s}]$", xlim=(time[0], time[-1]))
    fig.savefig(path + ".png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", default="1e5", choices=dev.io.DATADIRS)
    parser.add_argument("--tfb", type=float, default=0.7)
    parser.add_argument("--snapshot", help="Override automatic snapshot selection")
    parser.add_argument(
        "--seed", nargs="+", choices=["dissipation", "density"], default=["dissipation"]
    )
    parser.add_argument(
        "--nstep", type=int, default=480, help="Samples per tracing branch"
    )
    parser.add_argument(
        "--span", type=float, default=700, help="Each branch duration [s]"
    )
    parser.add_argument(
        "--max-step",
        type=float,
        default=0.05,
        help="Maximum tracer displacement [Rsun]",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--mean-cache", help="Existing cooling-1D-profile-t alphaMdot cache"
    )
    parser.add_argument("--crossings-cache", help="Matching flow_tube crossings cache")
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument(
        "--pressure-work",
        action="store_true",
        help="Measure pressure work on the cached mean selection",
    )
    parser.add_argument("--neighbors", type=int, nargs="+", default=[16, 32, 64])
    parser.add_argument(
        "--outdir", default=os.path.splitext(os.path.abspath(__file__))[0]
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    plt.style.use(dev.path)

    cooling.TIME_NSTEP = args.nstep
    cooling.STEAMLINE_INT_RANGE = args.span * u.s
    cooling.MAX_LSTEP = args.max_step * u.Rsun
    cooling.WORKERS = args.workers
    tde = dev.tde.tde_basics(args.run)
    mass, r_p = tde.Mbh, tde.r_p
    r_s = 2 * u.G * mass / u.c**2
    h = dev.tde.softening_radius(args.run)
    scale = (u.G * mass / (4 * r_p)).to("erg/g")
    source = args.snapshot or dev.io.snapshot_at(args.run, args.tfb)
    number = dev.io.snapshot_number(source)
    paths = {
        seed: os.path.join(
            args.outdir,
            f"{args.run}-snap{number}-{seed}-n{args.nstep}-l{args.max_step:g}-t{args.span:g}",
        )
        for seed in args.seed
    }
    pending = {
        seed: path
        for seed, path in paths.items()
        if args.overwrite
        or not all(os.path.exists(path + ext) for ext in (".png", ".txt"))
    }
    mean_path = os.path.join(
        args.outdir, f"{args.run}-snap{number}-alpha{args.alpha:g}Mdot"
    )
    mean_pending = args.mean_cache and (
        args.overwrite
        or not all(os.path.exists(mean_path + ext) for ext in (".png", ".txt"))
    )
    pressure_pending = args.pressure_work and (
        args.overwrite
        or not all(
            os.path.exists(f"{mean_path}-pressure-k{k}{ext}")
            for k in args.neighbors
            for ext in (".png", ".txt")
        )
    )
    if args.pressure_work and not args.mean_cache:
        parser.error("--pressure-work requires --mean-cache and --crossings-cache")
    mean_pending = mean_pending or pressure_pending
    if mean_pending and not args.crossings_cache:
        parser.error("--mean-cache requires --crossings-cache")
    if not pending and not mean_pending:
        print("Figure/table pairs already exist; use --overwrite to recompute.")
        return

    print(f"Loading {source}", flush=True)
    snap = richio.load(source)
    actual_tfb = float(dev.io.snapshot_time(snap) / tde.t_fb)
    fields = cooling.load_fields(snap)
    if dev.tde.needs_frame_switch(args.run, source):
        fields["position"] = np.column_stack(
            dev.tde.bh_frame_positions(snap, args.run, source)
        )
        fields["velocity"] = np.column_stack(
            dev.tde.bh_frame_velocities(snap, args.run, source)
        )
    del snap
    print(f"Building tree for {len(fields['density'])} native cells", flush=True)
    tree = cKDTree(fields["position"].to_value("code_length"))

    for seed, path in pending.items():
        selector = (
            cooling.get_max_dissipation_cell
            if seed == "dissipation"
            else cooling.get_max_density_cell
        )
        seed_cell = selector(fields, r_p)
        print(f"Tracing {seed} seed {seed_cell}", flush=True)
        streamline = cooling.get_streamline(fields, seed_cell, tree)
        time = streamline["t"].to("s")
        position = streamline["grid_positions"]
        indices = streamline["grid_indices"]
        velocity = fields["velocity"][indices]
        radius = np.linalg.norm(position, axis=1)
        phi = dev.tde.softened_pw_potential(radius, mass, r_s, h)
        kinetic_z = velocity[:, 2] ** 2 / 2
        kinetic_xy = np.sum(velocity[:, :2] ** 2, axis=1) / 2
        delta_z = (kinetic_z - kinetic_z[0]).to("erg/g")
        plane = kinetic_xy + phi
        delta_plane = (plane - plane[0]).to("erg/g")
        delta_orbital = delta_z + delta_plane

        # Integral g_i dx_i along each straight tracer segment: Simpson rule.
        acceleration = gravity(position, mass, r_s, h)
        midpoint_acceleration = gravity(
            (position[1:] + position[:-1]) / 2, mass, r_s, h
        )
        displacement = np.diff(position, axis=0)
        work_step = (
            displacement
            * (acceleration[:-1] + 4 * midpoint_acceleration + acceleration[1:])
            / 6
        )
        work = cumulative(work_step).to("erg/g")
        work_z = work[:, 2]
        work_xy = work[:, :2].sum(axis=1)
        midpoint_z = cumulative(displacement[:, 2] * midpoint_acceleration[:, 2]).to(
            "erg/g"
        )
        closure = work.sum(axis=1) + (phi - phi[0])
        loss_z = work_z - delta_z
        loss_xy = -delta_plane - work_z

        # Compare with native-centre potential used in the original energy plot.
        native_radius = np.linalg.norm(fields["position"][indices], axis=1)
        native_orbital = (
            kinetic_xy
            + kinetic_z
            + dev.tde.softened_pw_potential(native_radius, mass, r_s, h)
        )
        native_change = (native_orbital - native_orbital[0]).to("erg/g")
        heating = fields["dissipation"][indices] / fields["density"][indices]
        dissipated = cumulative((heating[1:] + heating[:-1]) / 2 * np.diff(time)).to(
            "erg/g"
        )

        plot_budget(
            time, delta_z, delta_plane, work_z, dissipated, scale, path, native_change
        )

        summary = [
            f"Source: {source}",
            f"Run {args.run}; snapshot {number}; actual t/tfb={actual_tfb:.9g}; "
            f"seed={seed}; cell={seed_cell}",
            f"nstep={args.nstep}; dt={float(time[1] - time[0]):.9g} s; "
            f"span=+/-{args.span:g} s; max_step={args.max_step:g} Rsun",
            f"rp={r_p.to('Rsun')}; core radius={h.to('Rsun')}; "
            f"exact rs={r_s.to('Rsun')}; E_circ={scale}",
            "Native nearest-cell velocity; no spatial grid or averaging. "
            "Gravity at tracer positions; linear segments; Simpson quadrature.",
            "Residuals assume steady flow; pressure/radiation/stress work "
            "and temporal evolution are not separated.",
        ]
        for label, value in [
            ("Final orbital loss", -delta_orbital[-1]),
            ("Final native-centre orbital loss", -native_change[-1]),
            ("Final vertical gravitational work", work_z[-1]),
            ("Maximum cumulative vertical gravitational work", work_z.max()),
            ("Final vertical kinetic change", delta_z[-1]),
            ("Final inferred vertical loss", loss_z[-1]),
            ("Final inferred in-plane loss", loss_xy[-1]),
            ("Final integrated dissipation", dissipated[-1]),
            ("Maximum gravity closure error", np.max(np.abs(closure))),
            (
                "Maximum Simpson-midpoint vertical difference",
                np.max(np.abs(work_z - midpoint_z)),
            ),
            (
                "Maximum native-centre vs tracer orbital difference",
                np.max(np.abs(native_change - delta_orbital)),
            ),
        ]:
            summary.append(
                f"{label}: {float(value / scale):.9g} E_circ; {value.to('erg/g')}"
            )
        fraction = float(loss_z[-1] / -delta_orbital[-1])
        summary.append(f"Final inferred vertical fraction: {fraction:.9g}")
        summary.append(
            "Columns: t_s x_Rsun y_Rsun z_Rsun cell delta_Kz delta_KxyPhi "
            "delta_Eorb Wgz Wgxy loss_z loss_xy gravity_closure Wgz_midpoint "
            "delta_Eorb_native Ediss; energies erg/g"
        )
        table = np.column_stack(
            [
                time.to_value("s"),
                position.to_value("Rsun"),
                indices,
                *[
                    value.to_value("erg/g")
                    for value in (
                        delta_z,
                        delta_plane,
                        delta_orbital,
                        work_z,
                        work_xy,
                        loss_z,
                        loss_xy,
                        closure,
                        midpoint_z,
                        native_change,
                        dissipated,
                    )
                ],
            ]
        )
        np.savetxt(path + ".txt", table, header="\n".join(summary))
        print("\n".join(summary[:-1]), flush=True)
        print(f"Saved {path}.png and .txt", flush=True)

    if mean_pending:
        # Reconstruct the exact selection behind the user's mean-energy plot.
        cached = cooling.load_cache(args.mean_cache)
        crossings = cooling.load_cache(args.crossings_cache)
        time = cached["slices"]["tau"].to("s")
        edges = np.concatenate(
            [
                time[:1] - (time[1] - time[0]) / 2,
                (time[1:] + time[:-1]) / 2,
                time[-1:] + (time[-1] - time[-2]) / 2,
            ]
        )
        crossing_mass = crossings["density"] * crossings["volume"]
        eligible = np.linalg.norm(crossings["crossing"][:, :2], axis=1) > 0.7 * r_p
        fallback_time, fallback_rate = dev.tde.ballistic_fallback(args.run)
        target = (
            args.alpha
            * np.interp(actual_tfb, fallback_time, fallback_rate.v)
            * fallback_rate.units
        )
        selected, _ = cooling.select_densest(
            crossings["tau"],
            crossings["density"],
            crossing_mass,
            eligible,
            edges,
            target,
        )
        position = crossings["position"][selected]
        distance, indices = tree.query(
            position.to_value("code_length"), workers=args.workers
        )
        np.testing.assert_allclose(distance, 0, atol=1e-10)
        tau, weights = crossings["tau"][selected], crossing_mass[selected]
        bin_mass = np.histogram(tau, edges, weights=weights)[0]

        def mass_mean(value):
            return np.histogram(tau, edges, weights=weights * value)[0] / bin_mass

        # These checks prevent applying a stale/different crossing selection.
        np.testing.assert_allclose(
            bin_mass.to_value("g"), cached["slices"]["mass"].to_value("g"), rtol=1e-9
        )
        velocity = fields["velocity"][indices]
        phi = dev.tde.softened_pw_potential(
            np.linalg.norm(position, axis=1), mass, r_s, h
        )
        kinetic_z = mass_mean(velocity[:, 2] ** 2 / 2)
        plane = mass_mean(np.sum(velocity[:, :2] ** 2, axis=1) / 2 + phi)
        np.testing.assert_allclose(
            (kinetic_z + plane).to_value("erg/g"),
            cached["slices"]["specific"]["orbital"].to_value("erg/g"),
            rtol=1e-9,
        )
        delta_z = (kinetic_z - kinetic_z[0]).to("erg/g")
        delta_plane = (plane - plane[0]).to("erg/g")
        delta_orbital = delta_z + delta_plane
        power_z = mass_mean(gravity(position, mass, r_s, h)[:, 2] * velocity[:, 2])
        work_z = cooling.integrate_in_time(power_z, time).to("erg/g")
        coarse = np.unique(np.r_[np.arange(0, len(time), 2), len(time) - 1])
        coarse_work = cooling.integrate_in_time(power_z[coarse], time[coarse])[-1]
        loss_z = work_z - delta_z
        loss_xy = -delta_plane - work_z
        dissipated = cached["slices"]["Ediss_specific"].to("erg/g")
        plot_budget(time, delta_z, delta_plane, work_z, dissipated, scale, mean_path)
        summary = [
            f"Source: {source}; actual t/tfb={actual_tfb:.9g}; E_circ={scale}",
            f"Profile cache: {args.mean_cache}; "
            f"crossings cache: {args.crossings_cache}",
            f"alpha={args.alpha}; target={target.to('Msun/yr')}; "
            f"selected cells={selected.sum()}",
            f"Native-cell mass means (rho V); {len(time)} bins; "
            f"edges={edges[[0, -1]]}; width={edges[1] - edges[0]}",
            "Same density-ranked selection as supplied profile; "
            "bin masses and orbital means verified.",
            "Power mean=<g_z v_z>_mass; cumulative trapezoid between bin centres, "
            "linear power between centres.",
            "This is a sequence of selected slices, not a fixed material cohort; "
            "residuals include selection/transport and unsteadiness.",
        ]
        for label, value in [
            ("Final orbital loss", -delta_orbital[-1]),
            ("Final vertical gravitational work", work_z[-1]),
            ("Final vertical kinetic change", delta_z[-1]),
            ("Final inferred vertical loss", loss_z[-1]),
            ("Final remaining loss", loss_xy[-1]),
            ("Final integrated dissipation", dissipated[-1]),
            (
                "Coarsening to alternate bins changes final work by",
                coarse_work - work_z[-1],
            ),
        ]:
            summary.append(
                f"{label}: {float(value / scale):.9g} E_circ; {value.to('erg/g')}"
            )
        fraction = float(loss_z[-1] / -delta_orbital[-1])
        summary.append(f"Final inferred vertical fraction: {fraction:.9g}")
        summary.append(
            "Columns: tau_s delta_Kz delta_KxyPhi delta_Eorb Wgz loss_z "
            "loss_remaining Ediss power_z; energies erg/g, power erg/g/s"
        )
        table = np.column_stack(
            [
                time.to_value("s"),
                *[
                    value.to_value("erg/g")
                    for value in (
                        delta_z,
                        delta_plane,
                        delta_orbital,
                        work_z,
                        loss_z,
                        loss_xy,
                        dissipated,
                    )
                ],
                power_z.to_value("erg/(g*s)"),
            ]
        )
        np.savetxt(mean_path + ".txt", table, header="\n".join(summary))
        print("\n".join(summary[:-1]), flush=True)
        print(f"Saved {mean_path}.png and .txt", flush=True)

        if pressure_pending:
            print(
                "Loading native gas slopes and cell centres for pressure work",
                flush=True,
            )
            snap = richio.load(source)
            native_gas = np.column_stack(
                [snap[name][indices] for name in ("DpDx", "DpDy", "DpDz")]
            )
            divergence = snap["divV"][indices]
            centers = np.column_stack((snap.CMx, snap.CMy, snap.CMz))
            del snap
            rho = fields["density"][indices]
            pressure = np.column_stack(
                (fields["gas_pressure"], fields["density"] * fields["erad"] / 3)
            )
            extinction = richio.opacity.rosseland_alpha(
                fields["temperature"][indices], rho
            )
            distances, neighbors = tree.query(
                position.to_value("code_length"),
                k=max(args.neighbors) + 1,
                workers=args.workers,
            )
            neighbors = neighbors[:, 1:]
            colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
            pressure_mean = [mass_mean(pressure[indices, j]) for j in (0, 1)]
            for k in args.neighbors:
                print(f"Fitting pressure with {k} neighbours", flush=True)
                slopes = pressure_slopes(centers, pressure, indices, neighbors[:, :k])
                grad_rad = slopes[:, :, 1]
                limiter = radiation_force_factor(
                    3 * grad_rad, 3 * pressure[indices, 1], extinction
                )
                gas_power = -velocity * native_gas / rho[:, None]
                rad_power = -velocity * grad_rad / rho[:, None]
                fit_gas_power = -velocity * slopes[:, :, 0] / rho[:, None]
                rates = {
                    "gas_xy": mass_mean(gas_power[:, :2].sum(axis=1)),
                    "rad_xy": mass_mean(rad_power[:, :2].sum(axis=1)),
                    "gas_z": mass_mean(gas_power[:, 2]),
                    "rad_z": mass_mean(rad_power[:, 2]),
                    "fit_gas_xy": mass_mean(fit_gas_power[:, :2].sum(axis=1)),
                    "limited_rad_xy": mass_mean(limiter * rad_power[:, :2].sum(axis=1)),
                    "gas_compression": mass_mean(
                        -pressure[indices, 0] * divergence / rho
                    ),
                    "rad_compression": mass_mean(
                        -pressure[indices, 1] * divergence / rho
                    ),
                }
                works = {
                    name: cooling.integrate_in_time(rate, time).to("erg/g")
                    for name, rate in rates.items()
                }
                work_xy = works["gas_xy"] + works["rad_xy"]
                work_vertical = works["gas_z"] + works["rad_z"]
                fig, axes = plt.subplots(
                    3, 1, figsize=(6.4, 7.2), sharex=True, constrained_layout=True
                )
                for j, label in enumerate(
                    (
                        r"$\langle P_{\rm gas}\rangle_M$",
                        r"$\langle P_{\rm rad}\rangle_M$",
                    )
                ):
                    axes[0].plot(
                        time,
                        pressure_mean[j].to("erg/cm**3"),
                        color=colors[j],
                        label=label,
                    )
                axes[0].set(yscale="log", ylabel=r"Pressure [erg cm$^{-3}$]")
                for name, label, color in [
                    ("gas_xy", "Gas, in plane", colors[0]),
                    ("rad_xy", "Radiation, in plane", colors[1]),
                ]:
                    axes[1].plot(
                        time, (rates[name] / scale).to("1/s"), label=label, color=color
                    )
                axes[1].plot(
                    time,
                    ((rates["gas_z"] + rates["rad_z"]) / scale).to("1/s"),
                    label="Total, vertical",
                    color=colors[3],
                )
                axes[1].set_ylabel(r"Power / $E_{\rm circ}$ [s$^{-1}$]")
                for value, label, color, style in [
                    (work_xy, r"$W_{P,xy}$", colors[2], "-"),
                    (work_vertical, r"$W_{P,z}$", colors[3], "-"),
                    (work_xy + work_vertical, r"$W_{P,\rm total}$", colors[1], "-"),
                    (delta_orbital, r"$\Delta\varepsilon_{\rm orb}$", colors[0], "--"),
                    (-loss_xy, "Remaining energy change", colors[2], "--"),
                ]:
                    axes[2].plot(
                        time, value / scale, label=label, color=color, ls=style
                    )
                axes[2].set(
                    ylabel=r"Work / $E_{\rm circ}$",
                    xlabel=r"$\tau$ [s]",
                    xlim=(time[0], time[-1]),
                )
                for ax in axes:
                    ax.axvline(0, color="0.5", ls=":", lw=0.7)
                    ax.legend(fontsize=8, ncols=2)
                axes[1].axhline(0, color="0.5", lw=0.7)
                axes[2].axhline(0, color="0.5", lw=0.7)
                output = f"{mean_path}-pressure-k{k}"
                fig.savefig(output + ".png", dpi=180)
                plt.close(fig)
                neighbor_radii = u.unyt_array(
                    np.percentile(distances[:, k], [5, 50, 95]), position.units
                ).to("Rsun")
                mean_limiter = float(np.sum(weights * limiter) / weights.sum())
                details = summary[:7] + [
                    "Gas gradient: saved unlimited DpDxyz. Radiation: "
                    f"inverse-distance-squared linear fit, k={k}, "
                    "centres of mass, no spatial grid.",
                    f"Neighbour distance percentiles 5/50/95: {neighbor_radii}",
                    f"Mean fitted force factor (grey LP limiter): {mean_limiter:.9g}",
                    "Primary radiation force is -grad(Erad*rho)/3; grey "
                    "flux-limited estimate is a sensitivity check, "
                    "not the exact radiation update.",
                    "Positive mechanical work accelerates bulk motion; positive "
                    "compression heats internal energy. Trapezoidal quadrature "
                    "between tau centres.",
                ]
                for name, work in works.items():
                    at_zero = (
                        np.interp(0, time.to_value("s"), work.to_value("erg/g"))
                        * u.erg
                        / u.g
                    )
                    details.append(
                        f"{name}: upstream={float(at_zero / scale):.9g}, "
                        f"downstream={float((work[-1] - at_zero) / scale):.9g}, "
                        f"net={float(work[-1] / scale):.9g} E_circ"
                    )
                details.append(
                    f"Total in-plane work: {float(work_xy[-1] / scale):.9g} E_circ; "
                    f"remaining energy change: {float(-loss_xy[-1] / scale):.9g} E_circ"
                )
                details.append(
                    "Columns: tau_s; rates (erg/g/s) then cumulative works "
                    "(erg/g) in order: "
                    + " ".join(rates)
                    + "; mean_Pgas mean_Prad (erg/cm^3); "
                    "delta_Eorb remaining_energy_change (erg/g)"
                )
                table = np.column_stack(
                    [
                        time.to_value("s"),
                        *[rate.to_value("erg/(g*s)") for rate in rates.values()],
                        *[work.to_value("erg/g") for work in works.values()],
                        *[p.to_value("erg/cm**3") for p in pressure_mean],
                        delta_orbital.to_value("erg/g"),
                        (-loss_xy).to_value("erg/g"),
                    ]
                )
                np.savetxt(output + ".txt", table, header="\n".join(details))
                print("\n".join(details[7:-1]), flush=True)
                print(f"Saved {output}.png and .txt", flush=True)


if __name__ == "__main__":
    main()
