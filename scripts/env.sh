#!/bin/bash
# Shared environment for the SeSy launchers (sourced, not executed). Machine-specific settings (CONDA_ROOT,
# SESY_ENV, SESY_DATA, cache paths) go in scripts/env.local.sh, which is not tracked.
SESY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export SESY_ROOT
if [ -r "$SESY_ROOT/scripts/env.local.sh" ]; then
    source "$SESY_ROOT/scripts/env.local.sh"
fi

CONDA_ROOT=${CONDA_ROOT:-$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")}
source "$CONDA_ROOT/etc/profile.d/conda.sh"
conda activate "${SESY_ENV:-SeSy}"

export PYTHONPATH=$SESY_ROOT:${PYTHONPATH:-}
export SESY_DATA=${SESY_DATA:-$HOME/workspace/datasets}
export SESY_OUTPUT=${SESY_OUTPUT:-$SESY_ROOT/results}
export SESY_WEIGHTS=${SESY_WEIGHTS:-$HOME/workspace/models}
export NCCL_BLOCKING_WAIT=1
export NCCL_TIMEOUT=1800
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
cd "$SESY_ROOT"

# Site policy: every job needs a real --comment. Refuse to run with the placeholder.
check_comment() {
    if [ -n "${SLURM_JOB_ID:-}" ]; then
        local comment
        comment=$(squeue -h -j "$SLURM_JOB_ID" -o %k 2>/dev/null || true)
        if [[ "$comment" == *REQUIRED* ]]; then
            echo "Override the placeholder: sbatch --comment=\"<what this run is and why>\" ..." >&2
            exit 1
        fi
    fi
}
