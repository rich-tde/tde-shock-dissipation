"""Orbital-plane stream evolution, adapted from Pacuraru et al., Figure 2.

https://arxiv.org/html/2608.18201v1#S2.F2

Each ray integrates gas density times stellar mass fraction across the full
snapshot depth. SUBRAYS sets the rays per pixel side. Each overview shows the
largest stellar column across the five epochs at each pixel. Insets show the
last epoch, centred on the stellar-mass centroid of cells with |ε/Δε| < 0.04.
"""

# %%
import dev
import matplotlib.pyplot as plt
import numpy as np
import richio
from matplotlib.patches import Rectangle
from unyt import cm, g

RUNS = ["1e4", "1e5", "1e6"]
EPOCHS = [0.05, 0.10, 0.15, 0.30, 0.70]
# Bounds in r_a, chosen to include the dense tail at 0.7 t_fb and the black hole.
WINDOWS = {
    "1e4": (-3.10, 0.10, -1.60, 0.35),
    "1e5": (-3.20, 0.10, -1.05, 0.30),
    "1e6": (-3.35, 0.10, -0.75, 0.32),
}
PIXELS_PER_RA = 320
SUBRAYS = {
    "1e4": (4, 4, 2, 1, 1),
    "1e5": (4, 4, 2, 1, 1),
    "1e6": (8, 8, 4, 2, 1),
}
RP_LABEL = r"r$_{\mathrm{p}}$"
TFB_LABEL = r"t$_{\mathrm{fb}}$"


def stellar_column(snap, stellar_density, x_edges, y_edges, rays_per_side=1):
    """Project onto a fixed grid of pixel edges given in the snapshot frame."""
    nx, ny = len(x_edges) - 1, len(y_edges) - 1
    x_edges = np.linspace(x_edges[0], x_edges[-1], nx * rays_per_side + 1)
    y_edges = np.linspace(y_edges[0], y_edges[-1], ny * rays_per_side + 1)
    xmin, ymin, zmin, xmax, ymax, zmax = snap.box
    # Early snapshots cover only part of the figure. Trace only rays inside their box.
    xc = (x_edges[:-1] + x_edges[1:]) / 2
    yc = (y_edges[:-1] + y_edges[1:]) / 2
    i0, i1 = np.searchsorted(xc, [xmin, xmax])
    j0, j1 = np.searchsorted(yc, [ymin, ymax])
    image = np.zeros((len(yc), len(xc))) * g / cm**2
    if i0 < i1 and j0 < j1:
        box = [x_edges[i0], y_edges[j0], zmin, x_edges[i1], y_edges[j1], zmax]
        column, _, _ = snap.project(
            stellar_density, res=(i1 - i0, j1 - j0), plane="xy", box_size=box
        )
        image[j0:j1, i0:i1] = column.T
    return image.reshape(ny, rays_per_side, nx, rays_per_side).mean(axis=(1, 3))


# %%
maps = {}
for run in RUNS:
    tde = dev.tde.tde_basics(run)
    r_p = tde.r_p
    ra_rp = tde.r_a / r_p
    xmin, xmax, ymin, ymax = WINDOWS[run]
    nx = round((xmax - xmin) * PIXELS_PER_RA)
    ny = round((ymax - ymin) * PIXELS_PER_RA)
    x_edges = np.linspace(xmin, xmax, nx + 1) * ra_rp
    y_edges = np.linspace(ymin, ymax, ny + 1) * ra_rp
    composite = np.zeros((ny, nx)) * g / cm**2
    labels = []

    for i, path in enumerate(dev.io.snapshot_at(run, EPOCHS)):
        snap = richio.load(path)
        time = dev.io.snapshot_time(snap)
        x, y = snap.cm_x, snap.cm_y
        dx = dy = 0 * r_p
        if dev.tde.needs_frame_switch(run, path):
            dx, dy, _, _ = dev.tde.star_frame_offset(run, time)
            x, y = x + dx, y + dy
        x, y = x / r_p, y / r_p
        stellar_density = snap.density * snap.star_fraction
        mass = stellar_density * snap.volume
        column = stellar_column(
            snap,
            stellar_density,
            x_edges * r_p - dx,
            y_edges * r_p - dy,
            rays_per_side=SUBRAYS[run][i],
        )
        composite = np.maximum(composite, column)
        epoch = (time / tde.t_fb).to_value("dimensionless")
        labels.append(
            (EPOCHS[i], np.average(x, weights=mass), np.average(y, weights=mass))
        )
        area = np.diff(x_edges[:2])[0] * np.diff(y_edges[:2])[0] * r_p**2
        print(
            f"{run}  snapshot {dev.io.snapshot_number(path):3d}  target {EPOCHS[i]:.2f}  t/t_fb = {epoch:.4f}  "
            f"pixel-sum mass / snapshot stellar mass = {(column.sum() * area / mass.sum()).to_value('dimensionless'):.4%}  "
            f"z bounds / r_p = {snap.box[[2, 5]] / r_p}"
        )
        if i == len(EPOCHS) - 1:
            radius = np.sqrt((x * r_p) ** 2 + (y * r_p) ** 2 + snap.cm_z**2)
            vx, vy, vz = dev.tde.bh_frame_velocities(snap, run, path)
            energy = (vx**2 + vy**2 + vz**2) / 2 + dev.tde.pw_potential(radius, run)
            parabolic = np.abs(energy / tde.energy_spread) < 0.04
            cx = np.average(x[parabolic], weights=mass[parabolic])
            cy = np.average(y[parabolic], weights=mass[parabolic])
            zx = cx + np.linspace(-4, 4, 321)
            zy = cy + np.linspace(-2, 2, 161)
            zoom = stellar_column(snap, stellar_density, zx * r_p - dx, zy * r_p - dy)
            del radius, vx, vy, vz, energy, parabolic
        del snap, x, y, mass, column, stellar_density
    maps[run] = x_edges, y_edges, composite, labels, zx, zy, zoom

# %%
# At equal physical aspect, each overview's Y/X span sets its height.
heights = [np.ptp(maps[run][1]) / np.ptp(maps[run][0]) for run in RUNS]
fig, axes = plt.subplots(
    len(RUNS), 1, figsize=(7.8, 10.6), height_ratios=heights, layout="constrained"
)
for run, ax in zip(RUNS, axes):
    x_edges, y_edges, composite, labels, zx, zy, zoom = maps[run]
    # Use the same six decades as the run showcase.
    colors = {"cmap": "inferno", "vmin": 1.5, "vmax": 7.5}
    floor = 10**1.5 * g / cm**2
    im = ax.pcolormesh(
        x_edges, y_edges, np.log10(np.maximum(composite, floor)), **colors
    )
    ax.set_aspect("equal", adjustable="box")
    ax.set_ylabel(f"Y [{RP_LABEL}]")
    ax.grid(False)
    ax.plot(0, 0, ".", color="white", ms=5)
    ax.text(
        0.025,
        0.95,
        rf"10$^{{{run[-1]}}}$ M$_{{\odot}}$",
        color="white",
        transform=ax.transAxes,
        ha="left",
        va="top",
    )

    for (epoch, x, y), fx in zip(labels, [0.93, 0.79, 0.65, 0.51, 0.32]):
        ax.annotate(
            (f"{epoch:.2f}" if epoch < 0.3 else f"{epoch:.1f}") + TFB_LABEL,
            xy=(x, y),
            xytext=(fx, 0.92),
            textcoords="axes fraction",
            ha="center",
            color="white",
            fontsize=9,
            arrowprops={"arrowstyle": "-", "color": "white", "lw": 0.65},
        )

    ax.add_patch(
        Rectangle(
            (zx[0], zy[0]),
            zx[-1] - zx[0],
            zy[-1] - zy[0],
            fill=False,
            edgecolor="white",
            linewidth=1,
        )
    )
    # Size each 2:1 inset from the common panel width.
    inset = ax.inset_axes([0.73, 0.06, 0.24, 0.12 / ax.get_data_ratio()])
    inset.pcolormesh(zx, zy, np.log10(np.maximum(zoom, floor)), **colors)
    inset.set(aspect="equal", xticks=[], yticks=[])
    inset.spines[:].set_color("white")
    bar_x = zx[0] + 0.0625 * (zx[-1] - zx[0])
    bar_y = zy[0] + 0.125 * (zy[-1] - zy[0])
    inset.plot([bar_x, bar_x + 1], [bar_y, bar_y], color="black", lw=1.5)
    inset.text(
        bar_x + 0.5,
        bar_y + 0.04 * (zy[-1] - zy[0]),
        "1 " + RP_LABEL,
        ha="center",
        color="black",
        fontsize=8,
    )
axes[-1].set_xlabel(f"X [{RP_LABEL}]")
cbar = fig.colorbar(
    im,
    ax=axes,
    orientation="horizontal",
    ticks=np.arange(1.5, 8, 1),
    shrink=0.68,
    pad=0.025,
    aspect=44,
    label=r"log$_{10}$ [$\Sigma$/(g cm$^{-2}$)]",
)
cbar.ax.grid(False, which="both")
plt.show()
