#!/bin/bash
#SBATCH --job-name=SeSy
#SBATCH --comment="REQUIRED: override per job with sbatch --comment=<what this run is and why>"
#SBATCH --qos=regular
#SBATCH --mail-type=NONE
#SBATCH --mem=200G
#SBATCH --output=slurm_out/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=1-00:00:00
#SBATCH --gres=gpu:1

# Season-composite runs sharing one GPU. RUNS: space-separated <gfm>:<pipeline>:<loss>[:<opt>...][@<GB>],
# with gfm croma | terramind | dofa | seamo, pipeline ltae | vit, loss ce | plbcl | sesy. Options: ft also trains the GFM;
# vit_t (default) | vit_n picks the fusion preset of pipeline=vit. @<GB>: the GPU memory of
# one run of that entry; with GPU_MEM set, a run starts only when the estimates of the running runs plus its own fit
# in GPU_MEM GB (the first pending run that fits, in RUNS order). Protocols:
#   frozen GFM (PANGAEA): multistep lr schedule (x0.1 at 60% and 90%), one run per lr of PROBE_LRS;
#   ft (OlmoEarth): GFM frozen for the first UNFREEZE_AT of the epochs, plateau schedule, one run per lr of FT_LRS.
# The lr is picked afterwards by validation mIoU. Run directories (logs in RUN_ROOT/logs):
#   RUN_ROOT/<dataset>_<gfm>_ltae-<loss>[-ft]_seed<seed>/lr<lr>, RUN_ROOT/<dataset>_<gfm>_<preset>-<loss>[-ft]_seed<seed>/lr<lr>
# Environment (defaults): RUNS (required), DATASET (pastis | mtlcc; pastis), PROBE_LRS ("1e-4 1e-3"), FT_LRS ("1e-4 5e-4 1e-3"), SEED (0), BATCH (8),
# EPOCHS (80), UNFREEZE_AT (0.2), PARALLEL (runs at once; all of them), GPU_MEM (GB; unset: no memory limit),
# RUN_ROOT ($SESY_OUTPUT), USE_WANDB (false),
# WANDB_PROJECT (SeSy), OVERRIDES (extra Hydra overrides for every run), JOB_HOURS (23.5; only
# when the SLURM time left is unavailable), RESUME (1: continue the
# runs a previous job stopped; completed runs are skipped either way), DRY_RUN (1: print the commands).
#   RUNS="terramind:ltae:ce terramind:ltae:plbcl terramind:ltae:sesy terramind:ltae:sesy:ft" \
#       sbatch --account=<account> --comment="..." scripts/run.sh

pwd; hostname; date
source scripts/env.sh
check_comment
[ -n "${DRY_RUN:-}" ] || nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [ -z "${RUNS:-}" ]; then echo "set RUNS (see the header of scripts/run.sh)"; exit 1; fi
read -ra SPECS <<< "$RUNS"
read -ra PROBE_LR_LIST <<< "${PROBE_LRS:-1e-4 1e-3}"
read -ra FT_LR_LIST <<< "${FT_LRS:-1e-4 5e-4 1e-3}"
SEED=${SEED:-0}
DATASET=${DATASET:-pastis}
case $DATASET in pastis) DATA_CFG=gb2_pastis_cached ;; mtlcc) DATA_CFG=mtlcc_cached ;;
    *) echo "unknown DATASET $DATASET"; exit 1 ;; esac
RUN_ROOT=${RUN_ROOT:-$SESY_OUTPUT}
read -ra EXTRA <<< "${OVERRIDES:-}"
JOB_START=$(date +%s)
JOB_HOURS=${JOB_HOURS:-23.5}

budget() {  # the time left in the job (from SLURM, so later time-limit changes count), so each run stops cleanly
    local left=""
    [ -n "${SLURM_JOB_ID:-}" ] && left=$(squeue -h -j "$SLURM_JOB_ID" -o %L 2>/dev/null)
    python3 - "$left" "$JOB_HOURS" "$JOB_START" <<'EOF'
import sys, time
left, hours, start = sys.argv[1].strip(), float(sys.argv[2]), float(sys.argv[3])
try:  # squeue %L: [days-][hours:]minutes:seconds
    days, _, hms = left.rpartition("-")
    parts = [int(p) for p in hms.split(":")]
    parts = [0] * (3 - len(parts)) + parts
    h = int(days or 0) * 24 + parts[0] + parts[1] / 60 + parts[2] / 3600
except ValueError:  # not under SLURM, or UNLIMITED
    h = hours - (time.time() - start) / 3600
print(round(h - 0.25, 2))
EOF
}

NAMES=() ARGS=() MEMS=()
for spec in "${SPECS[@]}"; do
    mem=0
    if [[ $spec == *@* ]]; then mem=${spec##*@}; spec=${spec%@*}; fi
    [[ $mem =~ ^[0-9]+$ ]] || { echo "the memory of $spec must be whole GB"; exit 1; }
    IFS=: read -ra f <<< "$spec"
    gfm=${f[0]} pipeline=${f[1]} loss=${f[2]} ft="" preset=vit_t
    case $gfm in croma|terramind|dofa|seamo) ;; *) echo "unknown gfm in $spec"; exit 1 ;; esac
    case $pipeline:$loss in ltae:ce|ltae:plbcl|ltae:sesy|vit:ce|vit:plbcl|vit:sesy) ;;
        *) echo "unknown pipeline:loss in $spec"; exit 1 ;; esac
    for o in "${f[@]:3}"; do
        case $o in
            ft) ft=1 ;;
            vit_t|vit_n) [ "$pipeline" = vit ] || { echo "$o needs pipeline=vit: $spec"; exit 1; }; preset=$o ;;
            *) echo "unknown option $o in $spec"; exit 1 ;;
        esac
    done
    tag=$pipeline-$loss
    stage=()
    [ "$pipeline" = vit ] && { tag=$preset-$loss; stage+=(model.fusion.preset=$preset); }
    if [ -n "$ft" ]; then
        tag=$tag-ft
        stage+=(finetune=true unfreeze_at=${UNFREEZE_AT:-0.2} lr_scheduler=plateau)
        lrs=("${FT_LR_LIST[@]}")
    else
        stage+=(finetune=false lr_scheduler=multistep)
        lrs=("${PROBE_LR_LIST[@]}")
    fi
    group=${DATASET}_${gfm}_${tag}_seed${SEED}
    for lr in "${lrs[@]}"; do
        dir=$RUN_ROOT/$group/lr$lr
        if [ -f "$dir/test_metrics.json" ]; then echo "done: $dir"; continue; fi
        NAMES+=("${group}_lr$lr")
        ARGS+=("dataset=$DATA_CFG gfm=$gfm pipeline=$pipeline loss=$loss ${stage[*]} optimizer.lr=$lr exp_dir=$dir")
        MEMS+=("$mem")
    done
done

N=${#NAMES[@]}
[ "$N" -gt 0 ] || { echo "nothing to run"; exit 0; }
PARALLEL=${PARALLEL:-$N}
WORKERS=$(( ${SLURM_CPUS_PER_TASK:-16} / (PARALLEL < N ? PARALLEL : N) - 1 ))
[ "$WORKERS" -lt 2 ] && WORKERS=2
mkdir -p "$RUN_ROOT/logs"
declare -A RUN_MEM  # pid -> GB
used_mem() {
    USED=0
    local p
    for p in $(jobs -rp); do USED=$(( USED + ${RUN_MEM[$p]:-0} )); done
}

pending=("${!NAMES[@]}")
while [ ${#pending[@]} -gt 0 ]; do
    pick=-1
    if [ -n "${DRY_RUN:-}" ]; then
        pick=0
    else
        used_mem
        n=$(jobs -rp | wc -l)
        if [ "$n" -lt "$PARALLEL" ]; then
            for j in "${!pending[@]}"; do
                i=${pending[$j]}
                if [ -z "${GPU_MEM:-}" ] || [ "$n" -eq 0 ] || [ $(( USED + MEMS[i] )) -le "$GPU_MEM" ]; then
                    pick=$j
                    break
                fi
            done
        fi
        if [ "$pick" -lt 0 ]; then wait -n; continue; fi
    fi
    i=${pending[$pick]}
    unset "pending[$pick]"
    pending=("${pending[@]}")
    name=${NAMES[$i]}
    read -ra run_args <<< "${ARGS[$i]}"
    resume=()
    [ -n "${RESUME:-}" ] && resume=(resume=true)
    cmd=(python -m sesy.run "${run_args[@]}" seed=$SEED batch_size=${BATCH:-8} task.trainer.n_epochs=${EPOCHS:-80}
         num_workers=$WORKERS val_num_workers=$WORKERS use_wandb=${USE_WANDB:-false}
         wandb_project=${WANDB_PROJECT:-SeSy} task.trainer.wandb_name=$name
         task.trainer.time_budget_hours=$(budget) "${resume[@]}" "${EXTRA[@]}")
    if [ -n "${DRY_RUN:-}" ]; then echo "${cmd[*]}"; continue; fi
    echo "######## started $name ($(date +%T), ${MEMS[$i]} GB, ${USED} GB already in use): $RUN_ROOT/logs/$name.log"
    "${cmd[@]}" > "$RUN_ROOT/logs/$name.log" 2>&1 &
    RUN_MEM[$!]=${MEMS[$i]}
done
wait
date
