#!/usr/bin/env bash
#SBATCH --partition=cpu-short
#SBATCH --account=strw
#SBATCH --job-name=flow-tube-alpha
#SBATCH --array=0-1
#SBATCH --time=01:30:00
#SBATCH --output=/home/hey4/rich_tde/jobs/logs/%A_%a_%x.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G

set -euo pipefail

TFBS=(${TFBS:-0.7 1.5})
export RUN="${RUN:-1e5}"
export TFB="${TFBS[$SLURM_ARRAY_TASK_ID]}"
export MPLBACKEND=Agg
export PYTHONPATH=/zfsstore/user/hey4/rich_tde/dev:/zfsstore/user/hey4/rich_tde/richio

cd /zfsstore/user/hey4/rich_tde/works/cooling-checks
/home/hey4/.conda/envs/richio/bin/python flow_tube.py
