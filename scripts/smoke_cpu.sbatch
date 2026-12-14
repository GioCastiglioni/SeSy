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
# weights and the PASTIS composites. Outputs go to a temporary directory that is removed at the end.
#   sbatch --account=<account> --comment="..." scripts/smoke_cpu.sbatch

pwd; hostname; date
source scripts/env.sh
check_comment
export CUDA_VISIBLE_DEVICES=""
OUT=$(mktemp -d -p "$SESY_OUTPUT" smoke.XXXX)
status=0
for gfm in ${GFMS:-croma terramind dofa}; do
    for combo in ltae:ce ltae:plbcl sesy:ce sesy:plbcl sesy:sesy; do
        IFS=: read -r pipeline loss <<< "$combo"
        echo "######## $gfm $pipeline $loss ($(date +%T))"
        python -m sesy.run gfm=$gfm pipeline=$pipeline loss=$loss device=cpu batch_size=2 num_workers=2 \
            val_num_workers=2 task.trainer.n_epochs=1 task.trainer.steps_per_epoch=2 task.trainer.log_interval=1 \
            task.evaluator.max_steps=2 exp_dir=$OUT/${gfm}_${pipeline}_${loss} || status=1
        tail -3 $OUT/${gfm}_${pipeline}_${loss}/train.log 2>/dev/null
    done
done
rm -rf "$OUT"
date
exit $status
