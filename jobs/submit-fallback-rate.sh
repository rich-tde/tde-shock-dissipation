#!/usr/bin/env bash
#SBATCH --partition=cpu-short
#SBATCH --account=strw
#SBATCH --job-name=fallback-rate
#SBATCH --time=04:00:00
#SBATCH --output=/home/hey4/rich_tde/jobs/logs/%j_%x.out
#SBATCH --nodes=9
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G

# Usage: sbatch jobs/submit-fallback-rate.sh [mode]
# mode 1/2/3 selects one mass; omitted mode processes all three.
set -euo pipefail

export FALLBACK_MODE=${1:-0}
case "$FALLBACK_MODE" in
    0) export FALLBACK_PARTS=3 ;;
    1|2|3) export FALLBACK_PARTS=${SLURM_NTASKS} ;;
    *) echo "mode must be 1, 2, or 3" >&2; exit 1 ;;
esac

cd /home/hey4/rich_tde
export OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR=/home/hey4/rich_tde/.cache/matplotlib
export MPLBACKEND=Agg
export PYTHONPATH="/home/hey4/rich_tde/dev${PYTHONPATH:+:$PYTHONPATH}"

# One worker per node keeps the native-snapshot reads on separate network links.
srun --kill-on-bad-exit=1 bash -c '
    mode=$FALLBACK_MODE
    if [[ "$mode" == 0 ]]; then
        mode=$((SLURM_PROCID / FALLBACK_PARTS + 1))
    fi
    part=$((SLURM_PROCID % FALLBACK_PARTS))
    runs=(1e4 1e5 1e6)
    run=${runs[$((mode - 1))]}
    base=data/processed/FallbackRate
    output=$base/parts/$run-$FALLBACK_PARTS-$part
    mkdir -p "$output"
    if [[ ! -e "$output/flux-$run.txt" && -e "$base/flux-$run.txt" ]]; then
        cp "$base/flux-$run.txt" "$output/flux-$run.txt"
    fi
    /home/hey4/.conda/envs/richanalysis/bin/python -u \
        works/dynamics/fallback-rate.py --mode "$mode" \
        --part "$part" --parts "$FALLBACK_PARTS" --output-dir "$output"
'

# Publish complete tables only after every worker succeeds.
/home/hey4/.conda/envs/richanalysis/bin/python - <<'PY'
import os

import numpy as np

import dev

base = "data/processed/FallbackRate"
mode = int(os.environ["FALLBACK_MODE"])
parts = int(os.environ["FALLBACK_PARTS"])
runs = ["1e4", "1e5", "1e6"] if mode == 0 else [{1: "1e4", 2: "1e5", 3: "1e6"}[mode]]
for run in runs:
    rows = {}
    for part in range(parts):
        path = f"{base}/parts/{run}-{parts}-{part}/flux-{run}.txt"
        with open(path) as handle:
            header = "".join(
                line[2:] for line in handle if line.startswith("# ")
            ).rstrip()
        rows.update({int(row[0]): row for row in np.loadtxt(path, ndmin=2)})
    expected = {
        int(os.path.splitext(os.path.basename(path))[0].rsplit("_", 1)[1])
        for path in dev.DATAPATHS(run)
    }
    assert set(rows) == expected, f"Incomplete {run} snapshot coverage"
    output = f"{base}/flux-{run}.txt"
    np.savetxt(
        output + ".partial",
        sorted(rows.values(), key=lambda row: row[1]),
        header=header,
        fmt=["%d", "%.16e", "%.16e", "%.16e", "%.16e", "%d", "%.16e"],
    )
    os.replace(output + ".partial", output)
    print(f"Merged {run}: {len(rows)} snapshots -> {output}", flush=True)
PY
