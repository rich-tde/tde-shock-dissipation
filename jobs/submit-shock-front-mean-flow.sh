#!/usr/bin/env bash
#SBATCH --partition=gpu_strw
#SBATCH --account=gpu_strw
#SBATCH --job-name=shock-front-mean-flow
#SBATCH --array=0-3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=28G
#SBATCH --time=01:45:00
#SBATCH --output=/home/hey4/rich_tde/jobs/logs/%A_%a_%x.out

set -euo pipefail
runs=(1e4 1e4 1e5 1e5)
snapshots=(62 77 173 200)
cd /home/hey4/rich_tde
export PYTHONPATH="$PWD/dev:$PWD/richio"
export OPENBLAS_NUM_THREADS=1
/home/hey4/.conda/envs/richio/bin/python -u works/cooling-checks/shock-front-mach.py \
    --run "${runs[SLURM_ARRAY_TASK_ID]}" --snapshot "${snapshots[SLURM_ARRAY_TASK_ID]}" --mean-flow
