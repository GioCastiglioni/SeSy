#!/bin/bash
#SBATCH --job-name=SeSySmoke
#SBATCH --comment="REQUIRED: override per job with sbatch --comment=<what this run is and why>"
#SBATCH --qos=regular
#SBATCH --mail-type=NONE
#SBATCH --mem=64G
#SBATCH --output=slurm_out/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00

# Two training steps and two validation / test batches of every gfm x pipeline x loss on CPU, with the real
# weights and the composites of DATASET (default gb2_pastis_cached); the :ft combinations train the GFM from the
# first step. Outputs go to a temporary directory that is removed at the end.
#   sbatch --account=<account> --comment="..." scripts/smoke_cpu.sbatch

pwd; hostname; date
source scripts/env.sh
check_comment
export CUDA_VISIBLE_DEVICES=""
mkdir -p "$SESY_OUTPUT"
OUT=$(mktemp -d -p "$SESY_OUTPUT" smoke.XXXX) || exit 1
status=0
for gfm in ${GFMS:-croma terramind dofa seamo}; do
    for combo in ${COMBOS:-ltae:ce ltae:plbcl ltae:sesy vit:ce vit:plbcl vit:sesy ltae:sesy:ft vit:sesy:ft}; do
        IFS=: read -r pipeline loss ft <<< "$combo"
        name=${gfm}_${pipeline}_${loss}${ft:+_ft}
        stage=(finetune=false)
        [ -n "$ft" ] && stage=(finetune=true unfreeze_at=0)
        echo "######## $name ($(date +%T))"
        python -m sesy.run dataset=${DATASET:-gb2_pastis_cached} gfm=$gfm pipeline=$pipeline loss=$loss "${stage[@]}" \
            device=cpu batch_size=2 num_workers=2 \
            val_num_workers=2 task.trainer.n_epochs=1 task.trainer.steps_per_epoch=2 task.trainer.log_interval=1 \
            task.evaluator.max_steps=2 exp_dir=$OUT/$name || status=1
        tail -1 $OUT/$name/train.log 2>/dev/null
    done
done
rm -rf "$OUT"
date
exit $status
