# %%
import matplotlib.pyplot as plt
import numpy as np
import unyt as u

plt.style.use("/home/hey4/rich_tde/academic-mplstyle/nice.mplstyle")

import richio

# %%
T = 1e5 * u.K
rho = 1e-9 * u.g / u.cm**3

lmfp = lambda T, rho: 1e6 * u.cm * (T / u.K) ** 2 / (rho / u.mp * u.cm**3)

lph = lambda T, rho: richio.opacity.rosseland_alpha(T, rho) ** -1

print("Particle mean free path", lmfp(T, rho), lmfp(T, rho).to("Rsun"))
print("Photon mean free path", lph(T, rho), lph(T, rho).to("Rsun"))

# %% One temperature and density
T = np.geomspace(1e4, 1e9) * u.K
rho = np.geomspace(1e-7, 1e-10) * u.g / u.cm**3

Tgrid, rhogrid = np.meshgrid(T, rho, indexing="ij")

plt.pcolormesh(T, rho, lph(Tgrid, rhogrid).to("Rsun"), norm="log")
plt.colorbar(label=r"$l_\mathrm{ph}$")
plt.xlabel("T [K]")
plt.ylabel(r"$\rho$ [g/cm$^\text{3}$]")
plt.xscale("log")
plt.yscale("log")
plt.grid(False)

plt.show()

# %% A range
T = np.geomspace(1e4, 1e9) * u.K
rho = np.geomspace(1e-7, 1e-10) * u.g / u.cm**3

Tgrid, rhogrid = np.meshgrid(T, rho, indexing="ij")

plt.pcolormesh(T, rho, lmfp(Tgrid, rhogrid).to("Rsun"), norm="log")
plt.colorbar(label=r"$l_\mathrm{gas}$")
plt.xlabel("T [K]")
plt.ylabel(r"$\rho$ [g/cm$^\text{3}$]")
plt.xscale("log")
plt.yscale("log")
plt.grid(False)

plt.show()

# %%
T = np.geomspace(1e4, 1e9) * u.K
rho = np.geomspace(1e-7, 1e-10) * u.g / u.cm**3

Tgrid, rhogrid = np.meshgrid(T, rho, indexing="ij")

plt.pcolormesh(T, rho, lph(Tgrid, rhogrid) / lmfp(Tgrid, rhogrid), norm="log")
plt.colorbar(label=r"$l_\mathrm{ph}/l_\mathrm{gas}$")
plt.xlabel("T [K]")
plt.ylabel(r"$\rho$ [g/cm$^\text{3}$]")
plt.xscale("log")
plt.yscale("log")
plt.grid(False)

plt.show()
