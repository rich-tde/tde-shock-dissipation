# %%
import dev
import richio
import matplotlib.pyplot as plt

# %%
RUNS = ["1e4", "1e5"]
TFBS = {"1e4": [0.7, 1.0, 1.5, 2.2], "1e5": [0.7, 1.0, 1.5]}

fig, axes = plt.subplots(nrows=4, ncols=2, figsize=(10, 10))
for i, run in enumerate(RUNS):
    tde = dev.tde.tde_basics(run)
    r_p = tde.r_p
    r_a = tde.r_a
    box = [-1.5 * r_a, -0.5 * r_a, 0.5 * r_a, 0.5 * r_a]
    for j, t_tfb in enumerate(TFBS[run]):
        path = dev.io.snapshot_at(run, t_tfb)
        snap = richio.load(path)

        snap.plots.slice(
            data="density", res=32, ax=axes[j, i], box_size=box, cmap="inferno"
        )
        axes[j, i].grid(False)

plt.show()

# %%
