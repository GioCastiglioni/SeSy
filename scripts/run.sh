#!/bin/bash
#SBATCH --job-name=SeSy
#SBATCH --comment="REQUIRED: override per job with sbatch --comment=<what this run is and why>"
#SBATCH --qos=regular
#SBATCH --mail-type=NONE
#SBATCH --mem=160G
#SBATCH --output=slurm_out/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=1-00:00:00
#SBATCH --gres=gpu:1

# PASTIS (season composites) runs sharing one GPU. RUNS: space-separated <gfm>:<pipeline>:<loss>[:<opt>], with gfm
# croma | terramind | dofa, pipeline ltae | sesy, loss ce | plbcl | sesy (pipeline=sesy only). opt: with
# pipeline=ltae, ft also trains the GFM (frozen for the first UNFREEZE_AT of the epochs); with pipeline=sesy, the
# fusion preset, vit_t (default) or vit_n. Every run is repeated for each lr of LRS; the lr is picked afterwards by
# validation mIoU. Run directories: RUN_ROOT/pastis_<gfm>_ltae-<loss>[-ft]_seed<seed>/lr<lr> and
# RUN_ROOT/pastis_<gfm>_sesy-<loss>-<preset>_seed<seed>/lr<lr>, logs in RUN_ROOT/logs.
# Environment (defaults): RUNS (required), LRS ("1e-4 5e-4 1e-3"), SEED (0), BATCH (8), EPOCHS (80),
# UNFREEZE_AT (0.2), PARALLEL (runs at once; all of them), RUN_ROOT ($SESY_OUTPUT), USE_WANDB (false),
# WANDB_PROJECT (SeSy), OVERRIDES (extra Hydra overrides for every run), JOB_HOURS (23.5), RESUME (1: continue the
# runs a previous job stopped; completed runs are skipped either way), DRY_RUN (1: print the commands).
#   RUNS="terramind:ltae:ce terramind:ltae:plbcl terramind:sesy:sesy terramind:sesy:sesy:vit_n" LRS=1e-4 \
#       sbatch --account=<account> --comment="..." scripts/run.sh

pwd; hostname; date
source scripts/env.sh
check_comment
[ -n "${DRY_RUN:-}" ] || nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [ -z "${RUNS:-}" ]; then echo "set RUNS (see the header of scripts/run.sh)"; exit 1; fi
read -ra SPECS <<< "$RUNS"
read -ra LR_LIST <<< "${LRS:-1e-4 5e-4 1e-3}"
SEED=${SEED:-0}
RUN_ROOT=${RUN_ROOT:-$SESY_OUTPUT}
read -ra EXTRA <<< "${OVERRIDES:-}"
N=$(( ${#SPECS[@]} * ${#LR_LIST[@]} ))
PARALLEL=${PARALLEL:-$N}
WORKERS=$(( ${SLURM_CPUS_PER_TASK:-16} / PARALLEL - 1 ))
[ "$WORKERS" -lt 2 ] && WORKERS=2
JOB_START=$(date +%s)
JOB_HOURS=${JOB_HOURS:-23.5}

budget() {  # the time left in the job, so each run stops cleanly before the wall time
    python3 -c "print(round(${JOB_HOURS} - ($(date +%s) - ${JOB_START}) / 3600 - 0.25, 2))"
}

mkdir -p "$RUN_ROOT/logs"
for spec in "${SPECS[@]}"; do
    IFS=: read -r gfm pipeline loss opt <<< "$spec"
    case $gfm in croma|terramind|dofa) ;; *) echo "unknown gfm in $spec"; exit 1 ;; esac
    case $pipeline:$loss in ltae:ce|ltae:plbcl|sesy:ce|sesy:plbcl|sesy:sesy) ;;
        *) echo "unknown pipeline:loss in $spec"; exit 1 ;; esac
    stage=(finetune=false)
    tag=$pipeline-$loss
    if [ "$pipeline" = sesy ]; then
        preset=${opt:-vit_t}
        case $preset in vit_t|vit_n) ;; *) echo "unknown fusion preset in $spec"; exit 1 ;; esac
        stage+=(model.fusion.preset=$preset)
        tag=$tag-$preset
    elif [ "$opt" = ft ]; then
        stage=(finetune=true unfreeze_at=${UNFREEZE_AT:-0.2})
        tag=$tag-ft
    elif [ -n "$opt" ]; then
        echo "unknown option in $spec"; exit 1
    fi
    group=pastis_${gfm}_${tag}_seed${SEED}
    for lr in "${LR_LIST[@]}"; do
        dir=$RUN_ROOT/$group/lr$lr
        if [ -f "$dir/test_metrics.json" ]; then echo "done: $dir"; continue; fi
        resume=()
        [ -n "${RESUME:-}" ] && resume=(resume=true)
        cmd=(python -m sesy.run gfm=$gfm pipeline=$pipeline loss=$loss "${stage[@]}" optimizer.lr=$lr seed=$SEED
             batch_size=${BATCH:-8} task.trainer.n_epochs=${EPOCHS:-80} num_workers=$WORKERS val_num_workers=$WORKERS
             exp_dir=$dir use_wandb=${USE_WANDB:-false} wandb_project=${WANDB_PROJECT:-SeSy}
             task.trainer.wandb_name=${group}_lr$lr task.trainer.time_budget_hours=$(budget) "${resume[@]}"
             "${EXTRA[@]}")
        if [ -n "${DRY_RUN:-}" ]; then echo "${cmd[*]}"; continue; fi
        while [ "$(jobs -rp | wc -l)" -ge "$PARALLEL" ]; do wait -n; done
        echo "######## started ${group}_lr$lr ($(date +%T)): $RUN_ROOT/logs/${group}_lr$lr.log"
        "${cmd[@]}" > "$RUN_ROOT/logs/${group}_lr$lr.log" 2>&1 &
    done
done
wait
date
