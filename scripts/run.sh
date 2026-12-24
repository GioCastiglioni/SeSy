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

# Runs sharing one GPU. RUNS: space-separated <gfm>:<pipeline>:<loss>[:<opt>...][@<GB>], with gfm croma | terramind |
# dofa | seamo, pipeline ltae | vit, loss ce | mse (regression, DATASET=biomassters_series) | plbcl | sesy | plbcl_series |
# sesy_series | ssl_cmc | ssl_sesy | ssl_vader | ssl_sesymoco | ssl_cmcmoco | ssl_sesylam0 | ssl_sesylam05 | ssl_sesylam085 |
# ssl_sesylam1 (SeSy with lambda 0, 0.5, 0.85 or 1).
# Options: ft also trains the GFM; vit_t (default) | vit_n picks the fusion preset of pipeline=vit;
# init=<cmc|sesy|vader|sesymoco|cmcmoco> starts the L-TAE and UPerNet from that pretraining (LP-FT: LP_FRAC of the steps train only the
# classifier, then the decoder lr ramps up over WARMUP of the steps); lp trains only the classifier (linear probing).
# @<GB>: the GPU memory of one run of that entry; with GPU_MEM set, a run starts only when the estimates of the
# running runs plus its own fit in GPU_MEM GB (the first pending run that fits, in RUNS order). Protocols:
#   frozen GFM (PANGAEA): multistep lr schedule (x0.1 at 60% and 90%), one run per lr of PROBE_LRS;
#   ft (OlmoEarth): GFM frozen for the first UNFREEZE_AT of the epochs, plateau schedule, one run per lr of FT_LRS;
#   ssl_* (label-free pretraining on every training patch): one run, cosine schedule, PRETRAIN_LR,
#     PRETRAIN_EPOCHS x PRETRAIN_STEPS steps, no evaluation; ends with pretrained.pth.
# LABELS ("1 10"): label-scarce runs, one per label fraction (%) and draw of DRAWS (subsets/<data>_train_<pct>pct_s<draw>.json),
# EPOCHS x STEPS steps whatever the fraction. The lr is picked afterwards by validation mIoU. Run directories
# (logs in RUN_ROOT/logs):
#   RUN_ROOT/<dataset>_<gfm>_ltae-<loss>[-ft][-init<x>][-lp]_seed<seed>/lr<lr>, ..._<preset>-<loss>... (pipeline=vit);
#   LABELS: RUN_ROOT/<dataset>_<gfm>_<method>_l<pct>_d<draw>_seed<seed>/lr<lr>, method scratch | cmc | sesy | vader | sesymoco | cmcmoco (loss=ce or mse,
#     init) | random-lp | cmc-lp | sesy-lp | vader-lp | sesymoco-lp | cmcmoco-lp (lp) | <pipeline>-<loss> (other losses);
#   ssl_*: RUN_ROOT/pretrain/<dataset>_<gfm>_<cmc|sesy|vader|sesymoco|cmcmoco>_seed<seed>.
# Environment (defaults): RUNS (required), DATASET (pastis | mtlcc | pastis_series | mtlcc_series | biomassters_series;
# pastis),
# PROBE_LRS ("1e-4 1e-3"), FT_LRS ("1e-4 5e-4 1e-3"), SEED (0), BATCH (8), EPOCHS (80; 40 with LABELS),
# STEPS (steps per epoch; a pass over the data, 125 with LABELS), EVAL_EVERY (epochs between validations; 1, 4 with
# LABELS), LABELS (unset: the whole training split),
# DRAWS ("0 1 2"), SEEDS_100 ("0 1 2"; LABELS=100: every training patch, one run per seed instead of draws, the
# pretraining of init stays the one of SEED), LP_FRAC (0.1), WARMUP (0.05), PRETRAIN_LR (5e-4), PRETRAIN_EPOCHS (40), PRETRAIN_STEPS (250),
# UNFREEZE_AT (0.2), PARALLEL (runs at once; all of them), WORKERS (loader workers per run; the CPUs split among
# the runs), GPU_MEM (GB; unset: no memory limit),
# RUN_ROOT ($SESY_OUTPUT), USE_WANDB (false),
# WANDB_PROJECT (SeSy), OVERRIDES (extra Hydra overrides for every run), JOB_HOURS (23.5; only
# when the SLURM time left is unavailable), RESUME (1: continue the
# runs a previous job stopped; completed runs are skipped either way), DRY_RUN (1: print the commands).
#   RUNS="terramind:ltae:ce terramind:ltae:plbcl terramind:ltae:sesy terramind:ltae:sesy:ft" \
#       sbatch --account=<account> --comment="..." scripts/run.sh
#   DATASET=pastis_series RUNS="terramind:ltae:ssl_cmc terramind:ltae:ssl_sesy" sbatch ... scripts/run.sh
#   DATASET=pastis_series LABELS="1 10" RUNS="terramind:ltae:ce terramind:ltae:ce:init=cmc" sbatch ... scripts/run.sh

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
case $DATASET in pastis) DATA_CFG=gb2_pastis_cached SUBSET=gb2pastis ;; mtlcc) DATA_CFG=mtlcc_cached SUBSET=mtlcc ;;
    pastis_series) DATA_CFG="gb2_pastis_series temporal=series" SUBSET=gb2pastis ;;
    mtlcc_series) DATA_CFG="mtlcc_series temporal=series" SUBSET=mtlcc ;;
    biomassters_series) DATA_CFG="gb2_biomassters_series temporal=series task=regression" SUBSET=gb2biomassters ;;
    *) echo "unknown DATASET $DATASET"; exit 1 ;; esac
read -ra LABEL_LIST <<< "${LABELS:-}"
read -ra DRAW_LIST <<< "${DRAWS:-0 1 2}"
if [ ${#LABEL_LIST[@]} -gt 0 ]; then EPOCHS=${EPOCHS:-40} STEPS=${STEPS:-125} EVAL_EVERY=${EVAL_EVERY:-4}
else EPOCHS=${EPOCHS:-80}; fi
budget_args=(task.trainer.n_epochs=$EPOCHS)
[ -n "${STEPS:-}" ] && budget_args+=(task.trainer.steps_per_epoch=$STEPS)
[ -n "${EVAL_EVERY:-}" ] && budget_args+=(task.trainer.eval_interval=$EVAL_EVERY)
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
add_run() {  # name, directory, memory, Hydra overrides
    local name=$1 dir=$2 mem=$3
    shift 3
    NAMES+=("$name") ARGS+=("$* exp_dir=$dir seed=${RUN_SEED:-$SEED}") MEMS+=("$mem")
}
for spec in "${SPECS[@]}"; do
    mem=0
    if [[ $spec == *@* ]]; then mem=${spec##*@}; spec=${spec%@*}; fi
    [[ $mem =~ ^[0-9]+$ ]] || { echo "the memory of $spec must be whole GB"; exit 1; }
    IFS=: read -ra f <<< "$spec"
    gfm=${f[0]} pipeline=${f[1]} loss=${f[2]} ft="" preset=vit_t init="" lp=""
    case $gfm in croma|terramind|dofa|seamo) ;; *) echo "unknown gfm in $spec"; exit 1 ;; esac
    case $pipeline:$loss in
        ltae:ce|ltae:mse|ltae:plbcl|ltae:sesy|ltae:plbcl_series|ltae:sesy_series|ltae:ssl_cmc|ltae:ssl_sesy|ltae:ssl_vader|ltae:ssl_sesymoco|ltae:ssl_cmcmoco|ltae:ssl_sesylam0|ltae:ssl_sesylam05|ltae:ssl_sesylam085|ltae:ssl_sesylam1) ;;
        vit:ce|vit:plbcl|vit:sesy) ;;
        *) echo "unknown pipeline:loss in $spec"; exit 1 ;; esac
    for o in "${f[@]:3}"; do
        case $o in
            ft) ft=1 ;;
            vit_t|vit_n) [ "$pipeline" = vit ] || { echo "$o needs pipeline=vit: $spec"; exit 1; }; preset=$o ;;
            init=cmc|init=sesy|init=vader|init=sesymoco|init=cmcmoco|init=sesylam0|init=sesylam05|init=sesylam085|init=sesylam1) init=${o#init=} ;;
            lp) lp=1 ;;
            *) echo "unknown option $o in $spec"; exit 1 ;;
        esac
    done
    data=("dataset=$DATA_CFG")
    if [[ $DATASET == *_series ]]; then
        case $loss in ce|mse|plbcl|ssl_cmc|ssl_vader|ssl_sesymoco|ssl_cmcmoco|ssl_sesylam0|ssl_sesylam05|ssl_sesylam085|ssl_sesylam1) data+=("~dataset.composites") ;; esac
    fi
    if [[ $loss == ssl_* ]]; then
        [ -z "$ft$init$lp" ] && [ "$pipeline" = ltae ] || { echo "$spec: pretraining takes no options"; exit 1; }
        group=${DATASET}_${gfm}_${loss#ssl_}_seed${SEED}
        dir=$RUN_ROOT/pretrain/$group
        if [ -f "$dir/pretrained.pth" ]; then echo "done: $dir"; continue; fi
        add_run "pretrain_$group" "$dir" "$mem" "${data[*]}" gfm=$gfm pipeline=$pipeline loss=$loss pretrain=true \
            val=false test=false finetune=false lr_scheduler=cosine optimizer.lr=${PRETRAIN_LR:-5e-4} \
            task.trainer.n_epochs=${PRETRAIN_EPOCHS:-40} task.trainer.steps_per_epoch=${PRETRAIN_STEPS:-250}
        continue
    fi
    [ -n "$ft" ] && { [ -n "$init$lp" ] || [ "$pipeline" != ltae ]; } && { echo "$spec: ft with init/lp/vit"; exit 1; }
    [ -n "$init$lp" ] && [ "$pipeline" != ltae ] && { echo "$spec: init and lp need pipeline=ltae"; exit 1; }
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
    if [ -n "$init" ]; then
        tag=$tag-init$init
        pre=$RUN_ROOT/pretrain/${DATASET}_${gfm}_${init}_seed${SEED}/pretrained.pth
        [ -f "$pre" ] || [ -n "${DRY_RUN:-}" ] || { echo "$spec: $pre is missing (run the pretraining first)"; exit 1; }
        stage+=(init_from=$pre)
    fi
    if [ -n "$lp" ]; then
        tag=$tag-lp
        stage+=(linear_probe=1)
    elif [ -n "$init" ]; then
        stage+=(linear_probe=${LP_FRAC:-0.1} unfreeze_warmup=${WARMUP:-0.05})
    fi
    method=$tag
    if [ "$pipeline:$loss" = ltae:ce ] || [ "$pipeline:$loss" = ltae:mse ]; then
        method=${init:-scratch}
        [ -n "$lp" ] && method=${init:-random}-lp
    fi
    for lr in "${lrs[@]}"; do
        if [ ${#LABEL_LIST[@]} -eq 0 ]; then
            group=${DATASET}_${gfm}_${tag}_seed${SEED}
            dir=$RUN_ROOT/$group/lr$lr
            if [ -f "$dir/test_metrics.json" ]; then echo "done: $dir"; continue; fi
            add_run "${group}_lr$lr" "$dir" "$mem" "${data[*]}" gfm=$gfm pipeline=$pipeline loss=$loss \
                "${stage[*]}" optimizer.lr=$lr "${budget_args[*]}"
            continue
        fi
        for pct in "${LABEL_LIST[@]}"; do
            if [ "$pct" = 100 ]; then
                for RUN_SEED in ${SEEDS_100:-0 1 2}; do
                    group=${DATASET}_${gfm}_${method}_l100_d0_seed${RUN_SEED}
                    dir=$RUN_ROOT/$group/lr$lr
                    if [ -f "$dir/test_metrics.json" ]; then echo "done: $dir"; continue; fi
                    add_run "${group}_lr$lr" "$dir" "$mem" "${data[*]}" gfm=$gfm pipeline=$pipeline loss=$loss \
                        "${stage[*]}" optimizer.lr=$lr "${budget_args[*]}"
                done
                unset RUN_SEED
                continue
            fi
            for draw in "${DRAW_LIST[@]}"; do
                sub=subsets/${SUBSET}_train_${pct}pct_s${draw}.json
                [ -f "$sub" ] || { echo "missing label subset $sub (tools/label_subset.py)"; exit 1; }
                group=${DATASET}_${gfm}_${method}_l${pct}_d${draw}_seed${SEED}
                dir=$RUN_ROOT/$group/lr$lr
                if [ -f "$dir/test_metrics.json" ]; then echo "done: $dir"; continue; fi
                add_run "${group}_lr$lr" "$dir" "$mem" "${data[*]}" gfm=$gfm pipeline=$pipeline loss=$loss \
                    "${stage[*]}" optimizer.lr=$lr "${budget_args[*]}" subset.train=$sub
            done
        done
    done
done

N=${#NAMES[@]}
[ "$N" -gt 0 ] || { echo "nothing to run"; exit 0; }
PARALLEL=${PARALLEL:-$N}
if [ -z "${WORKERS:-}" ]; then
    WORKERS=$(( ${SLURM_CPUS_PER_TASK:-16} / (PARALLEL < N ? PARALLEL : N) - 1 ))
    [ "$WORKERS" -lt 2 ] && WORKERS=2
fi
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
    cmd=(python -m sesy.run "${run_args[@]}" batch_size=${BATCH:-8} num_workers=$WORKERS val_num_workers=$WORKERS use_wandb=${USE_WANDB:-false}
         wandb_project=${WANDB_PROJECT:-SeSy} task.trainer.wandb_name=$name
         task.trainer.time_budget_hours=$(budget) "${resume[@]}" "${EXTRA[@]}")
    if [ -n "${DRY_RUN:-}" ]; then echo "${cmd[*]}"; continue; fi
    echo "######## started $name ($(date +%T), ${MEMS[$i]} GB, ${USED} GB already in use): $RUN_ROOT/logs/$name.log"
    "${cmd[@]}" > "$RUN_ROOT/logs/$name.log" 2>&1 &
    RUN_MEM[$!]=${MEMS[$i]}
done
wait
date
