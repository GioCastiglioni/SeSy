#!/bin/bash
#SBATCH --job-name=SeSyCache
#SBATCH --comment="REQUIRED: override per job with sbatch --comment=<what this run is and why>"
#SBATCH --qos=regular
#SBATCH --mail-type=NONE
#SBATCH --mem=64G
#SBATCH --output=slurm_out/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=06:00:00

# Season-composite cache of a series dataset (tools/composite_cache.py), CPU only. DATASET: the raw dataset config
# (required, e.g. mtlcc); STATS_N: also print the train statistics of that many samples first (tools/gb2_stats.py).
#   DATASET=mtlcc STATS_N=1000 sbatch --account=<account> --comment="..." scripts/composite_cache.sbatch

pwd; hostname; date
source scripts/env.sh
check_comment
export CUDA_VISIBLE_DEVICES=""
if [ -z "${DATASET:-}" ]; then echo "set DATASET"; exit 1; fi
if [ -n "${STATS_N:-}" ]; then
    python tools/gb2_stats.py "$DATASET" --n "$STATS_N" || exit 1
    date
fi
python tools/composite_cache.py --dataset "$DATASET" --workers $((SLURM_CPUS_PER_TASK - 1)) || exit 1
date
