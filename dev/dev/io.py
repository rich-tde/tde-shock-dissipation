"""Finding and reading TDE snapshots, and caching analysis results."""

from functools import cache
import glob
import os
import re
import tempfile
import warnings

import h5py
import numpy as np

TDE_DATA = "/data1/projects/pi-rossiem/TDE_data"
DATADIRS = {
    "1e4": (os.path.join(TDE_DATA, "NewSnellius/R0.47M0.5BH10000beta1S60ComptonHiRes"),),
    "1e4midres": (os.path.join(TDE_DATA, "NewSnellius/R0.47M0.5BH10000beta1S60Compton"),),
    "1e4lowres": (os.path.join(TDE_DATA, "R0.47M0.5BH10000beta1S60n1.5ComptonLowResNewAMR"),),
    "1e4streamhires": (
        os.path.join(TDE_DATA, "StreamConvergence/R0.47M0.5BH10000beta1S60n1.5ComptonHiResStream"),
    ),
    "1e4streamhires2": (
        os.path.join(TDE_DATA, "StreamConvergence/R0.47M0.5BH10000beta1S60n1.5ComptonHiResStream2"),
    ),
    "1e5": (
        os.path.join(TDE_DATA, "YujieSnellius/R0.47M0.5BH100000beta1S60n1.5ComptonHiResNewAMR"),
    ),
    "1e6": (os.path.join(TDE_DATA, "R0.47M0.5BH1e+06beta1S50n1.5ComptonMG"),),
    "ss24": (
        os.path.join(TDE_DATA, "SS24_diag/TEMPTDE"),
        os.path.join(TDE_DATA, "SS24_diag/TEMPTDE4"),
        os.path.join(TDE_DATA, "SS24_diag/TEMPTDE4_new"),
    ),
}
NPY_RUNS = ("1e4lowres", "1e4streamhires", "1e4streamhires2")


def snapshot_number(path):
    """The number ``N`` of ``snap_N.h5``, ``snap_full_N.h5`` or an NPY folder ``snap_N``."""
    return int(re.search(r"(\d+)(?:\.h5)?$", os.path.basename(os.path.normpath(path))).group(1))


def snapshot_paths(run):
    """Return snapshot paths sorted by number for a run in ``DATADIRS``.

    Runs in ``NPY_RUNS`` return NumPy folders; the other runs return HDF5 files.
    ``snap_full_N.h5`` is preferred when both versions of a snapshot exist.
    """
    snapshots = {}
    numpy_folders = run in NPY_RUNS
    for datadir in DATADIRS[run]:
        for path in glob.glob(os.path.join(datadir, "snap_*" if numpy_folders else "snap_*.h5")):
            name = os.path.basename(path)
            match = re.fullmatch(r"snap_(?:full_)?(\d+)(?:\.h5)?", name)
            if match is None or (numpy_folders and not os.path.isdir(path)):
                continue
            snapnum = int(match.group(1))
            if os.path.basename(datadir) == "TEMPTDE4" and snapnum >= 820:
                continue
            if snapnum not in snapshots or name.startswith("snap_full_"):
                snapshots[snapnum] = path
    return [snapshots[snapnum] for snapnum in sorted(snapshots)]


@cache
def _snapshot_table(run):
    """Read snapshot times once and keep them for later lookups."""
    import richio

    paths = snapshot_paths(run)
    snapnums = [snapshot_number(path) for path in paths]
    times = []
    for path in paths:
        if os.path.isdir(path):
            # NPY snapshots store elapsed time in their calibrated fallback unit.
            time = richio.load(path).tfb.to_value(richio.units.tscale)
            times.append(float(np.asarray(time).squeeze()))
        else:
            with h5py.File(path) as f:
                times.append(float(np.asarray(f["Time"]).squeeze()))
    return snapnums, paths, np.asarray(times)


def snapshot_times(run):
    """Return snapshot times as quantities in richio's code-time registry."""
    from unyt import unyt_array

    import richio

    return unyt_array(_snapshot_table(run)[2].copy(), richio.units.tscale)


def snapshot_at(run, tfb, warn_if=0.05):
    """Return the snapshot path closest to the requested ``t / t_fb``.

    A list of times returns a list of paths in the requested order. A warning
    is raised for each match farther away than ``warn_if`` fallback times.
    """

    requested_tfbs = np.atleast_1d(tfb)
    if len(requested_tfbs) == 0:
        return []

    import richio

    from dev.tde import tde_basics

    fallback_time = tde_basics(run).t_fb.to_value(richio.units.tscale)

    _, paths, times = _snapshot_table(run)
    snapshot_tfbs = times / fallback_time
    selected = []
    for requested_tfb in requested_tfbs:
        index = int(np.argmin(abs(snapshot_tfbs - requested_tfb)))
        difference = abs(snapshot_tfbs[index] - requested_tfb)

        if difference > warn_if:
            warnings.warn(
                f"Closest {run} snapshot is at {snapshot_tfbs[index]:.3f} t_fb, "
                f"which is {difference:.3f} t_fb from the requested "
                f"{requested_tfb:.3f} t_fb",
                stacklevel=2,
            )

        selected.append(paths[index])

    return selected[0] if np.ndim(tfb) == 0 else selected


def snapshot_time(snap):
    """Code time of an HDF5 or extracted NPY snapshot."""
    import richio

    if isinstance(snap, richio.data.SnapshotNPY):
        return snap.tfb.to_value(richio.units.tscale) * richio.units.tscale
    return snap.t.reshape(-1)[0]


def positions_and_time(snap):
    """Cell positions and code time for HDF5 or extracted NPY snapshots."""
    import richio

    if isinstance(snap, richio.data.SnapshotNPY):
        return snap.cm_x, snap.cm_y, snap.cm_z, snapshot_time(snap)
    return snap.X, snap.Y, snap.Z, snapshot_time(snap)


def load_npz(path, prefix=""):
    """All arrays in an ``.npz`` whose key starts with ``prefix``, prefix removed.

    Zero-dimensional arrays come back as Python scalars.
    """
    with np.load(path) as data:
        return {
            key.removeprefix(prefix): data[key].item() if data[key].ndim == 0 else data[key]
            for key in data.files
            if key.startswith(prefix)
        }


def save_npz_atomic(path, **arrays):
    """Write a compressed ``.npz`` so that readers never see a half-written file."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    stem = os.path.splitext(os.path.basename(path))[0]
    with tempfile.NamedTemporaryFile(
        dir=directory, prefix=f".{stem}.", suffix=".npz", delete=False
    ) as temporary:
        temporary_path = temporary.name
    try:
        np.savez_compressed(temporary_path, **arrays)
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)


def cache_matches(path, keys=(), **expected):
    """Whether ``path`` holds all ``keys`` and stored values close to ``expected``."""
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return False
    with np.load(path) as cached:
        return set(keys) | set(expected) <= set(cached.files) and all(
            np.shape(cached[name]) == np.shape(value) and np.allclose(cached[name], value)
            for name, value in expected.items()
        )
