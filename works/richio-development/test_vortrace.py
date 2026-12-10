# %%
import richio
import unyt as u
import vortrace as vt
import numpy as np
import matplotlib.pyplot as plt
import dev
import time
import os

os.environ["OMP_NUM_THREADS"] = "8"

# %%
snap = richio.load(dev.io.snapshot_at("1e4", 2.2))
tde = dev.tde.tde_basics("1e4")
box = np.array([-1.5, -0.5, -0.5, 0.5, 0.5, 0.5]) * tde.r_a

# %%
t0 = time.perf_counter()
pos = np.stack([snap.X, snap.Y, snap.Z], axis=-1)
rho = snap.rho
pc = vt.ProjectionCloud(
    pos.to_value("cm"), rho.to_value("g/cm**3")
)  # take (N,3) as position
colrho_vt = pc.grid_projection(
    extent=box[[[0, 3], [1, 4]]].to_value("cm"),
    nres=512,
    bounds=box[[2, 5]].to_value("cm"),
    center=None,
)
print("Vortrace projection", time.perf_counter() - t0)

colrho_vt = colrho_vt[:-1, :-1]

# %%
t0 = time.perf_counter()
colrho_rc, xgrid, ygrid = snap.project(
    data="density",
    box_size=box,
    res=512,
    spacing=["linear", "linear", "sinh"],
    sinh_scale=0.1 * u.Rsun,
)
print("richio interpolation projection", time.perf_counter() - t0)
colrho_rc = colrho_rc.to_value("g/cm**2")

# %%
fig, ax = plt.subplots(nrows=1, ncols=3, figsize=(13, 4))
log_vt = np.log10(colrho_vt)
log_rc = np.log10(colrho_rc)
vmin = min(log_vt.min(), log_rc.min())
vmax = max(log_vt.max(), log_rc.max())

im = ax[0].imshow(log_vt, vmin=vmin, vmax=vmax)
ax[1].imshow(log_rc, vmin=vmin, vmax=vmax)
fig.colorbar(im, ax=[ax[0], ax[1]])

logdiff = np.log10(colrho_vt / colrho_rc)
vrange = np.max((np.abs(logdiff.max()), np.abs(logdiff.min())))
im2 = ax[2].imshow(logdiff, vmin=-vrange, vmax=vrange, cmap="RdBu")
fig.colorbar(im2, ax=ax[2])

ax[0].set(title="vortrace")
ax[1].set(title="richio")
ax[2].set(title="log(vortrace/richio)")

for a in ax:
    a.grid(False)

plt.show()

# %%
print(logdiff.max(), logdiff.min())
print(np.where(logdiff == logdiff.min()))
# %%
