# %%
import dev
import matplotlib.pyplot as plt
import numpy as np
import richio

# %%
RUNS = ["1e4", "1e5", "1e6"]
TFBS = {"1e4": [1.0, 1.5, 2.2], "1e5": [1.0, 1.5], "1e6": [1.0]}
SHOW_DENSITY = False

tde = {run: dev.tde.tde_basics(run) for run in RUNS}
box_rp = np.array([-1.5, -0.5, 0.5, 0.5]) * (tde["1e5"].r_a / tde["1e5"].r_p)

fig, axes = plt.subplots(3, 3, sharex=True, sharey=True, figsize=(9.6, 5.4))
fig.subplots_adjust(left=0.085, right=0.985, bottom=0.12, top=0.92, wspace=0, hspace=0)
for i, run in enumerate(RUNS):
    r_p = tde[run].r_p
    axes[0, i].set_title(rf"10$^{{{run[-1]}}}$ M$_{{\odot}}$")
    for ax in axes[len(TFBS[run]) :, i]:
        ax.set_axis_off()
    for j, t_tfb in enumerate(TFBS[run]):
        ax = axes[j, i]
        if SHOW_DENSITY:
            snap = richio.load(dev.io.snapshot_at(run, t_tfb))
            box = snap.box.copy()
            box[[0, 1, 3, 4]] = box_rp * r_p
            column, x, y = snap.project(
                "density", res=(1024, 512), plane="xy", box_size=box
            )
            print(
                run,
                dev.io.snapshot_number(snap.path),
                "z bounds / r_p:",
                box[[2, 5]] / r_p,
            )
            mesh = ax.pcolormesh(
                x / r_p, y / r_p, np.log10(column).T, cmap="inferno", vmin=1.5, vmax=7.5
            )
            del snap

        ax.set(xlim=box_rp[[0, 2]], ylim=box_rp[[1, 3]], aspect="equal")
        ax.grid(False)
        bottom = j == len(TFBS[run]) - 1
        ax.tick_params(labelbottom=bottom)
        ax.text(
            0.045,
            0.93,
            f"{t_tfb:.1f}" + r"t$_{\mathrm{fb}}$",
            transform=ax.transAxes,
            ha="left",
            va="top",
            color="white" if SHOW_DENSITY else "black",
        )
        if bottom:
            ax.set_xlabel(r"X [r$_{\mathrm{p}}$]")

fig.supylabel(r"Y [r$_{\mathrm{p}}$]")
if SHOW_DENSITY:
    # Put the common density scale in the empty space below the shorter runs.
    cax = fig.add_axes([0.52, 0.24, 0.33, 0.025])
    cbar = fig.colorbar(
        mesh,
        cax=cax,
        orientation="horizontal",
        ticks=np.arange(1.5, 8, 1),
        label=r"log$_{10}$ [$\Sigma$/(g cm$^{-2}$)]",
    )
    cbar.ax.grid(False, which="both")

plt.show()

# %%
