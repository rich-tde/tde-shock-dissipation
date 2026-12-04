import os

import matplotlib.pyplot as plt

from dev import io, plot, rs, shocktube, tde

__all__ = ["io", "plot", "rs", "shocktube", "tde", "path"]

path = os.path.normpath(
    os.path.join(
        os.path.dirname(__file__), "..", "..", "academic-mplstyle", "nice.mplstyle"
    )
)
plt.style.use(path)
