# SeSy

SeSy pretrains the temporal decoder of a frozen mono-temporal geospatial foundation model (GFM) on unlabeled
satellite image time series, for dense prediction (semantic segmentation or pixel-wise regression) with few labels. The GFM encodes every date of the series
separately, an L-TAE per GFM level aggregates the dates and a UPerNet decodes, as in the PANGAEA multi-temporal
setup. Only the L-TAE and the UPerNet are trained; the GFM stays frozen throughout.

![SeSy pipeline](docs/sesy_pipeline.png)

Training has two stages:

1. **Label-free pretraining** of the L-TAE and the UPerNet on every training patch, with a pixel-level contrastive
   loss (labels are never read). An MLP `g` projects the decoder features at 1024 pixels sampled per batch (128
   per patch). The projection head is discarded afterwards.
2. **Supervised training** with cross-entropy (MSE for regression) on a labeled subset (1%, 10% or all of the
   training patches) and a new 1×1 output layer, starting from the pretrained decoder.

## Pretraining objectives

The seasons (summer, autumn, winter, spring) are assigned from the date of each acquisition. A season view `z_s`
is the full series aggregated by the L-TAE over the dates of season `s` only; it reuses the GFM maps of the full
series, so the GFM runs once per date.

The three objectives of the paper share the augmentations and the contrastive setup. A view of the series keeps a
random half of its dates and is cropped (scale 0.2 to 1), flipped and perturbed with noise. Each term is a
one-directional InfoNCE as in MoCo: the query comes from the decoder, the key from a momentum copy of it (0.999),
and the negatives from a queue of 65,536 keys of earlier batches; τ = 0.07.

| `loss` (paper name) | Views | Terms (query, key) |
|---|---|---|
| `ssl_vader` (VADeR) | two views `x′`, `x″` of the series | `(x′, x″)`: the same scene pixel in both views |
| `ssl_cmcmoco` (CMC) | the four seasons of one view, which they share | every ordered pair of seasons `(x_s, x_t)`, s ≠ t; one queue per season |
| `ssl_sesymoco` (SeSy) | `x′`, `x″` and the four seasons of each | `(x′, x″)`, `(x″, x′)` and each view against every season of the other view, `(x′, x″_s)` and `(x″, x′_s)`: CoMM with the seasons as modalities; one queue for full views and one per season |

SeSy's loss is `1/5 [ ½ (L(x′, x″) + L(x″, x′)) + ½ Σ_s (L(x′, x″_s) + L(x″, x′_s)) ]`. Only the full views are
queries; the seasons are keys, from the momentum decoder, so the full series (the downstream input) is the one trained
to tell apart every season of the other view. A season absent from the key view drops its terms. In general the loss is
`λ · L_full + (1 − λ) · mean_s L_s` (`full_weight` in the config): `ssl_sesymoco` uses λ = 0.2 (the CoMM weights above),
and the ablations `ssl_sesylam05` and `ssl_sesylam1` use λ = 0.5 and λ = 1 (the full-view term only, in both directions;
no season is decoded). At the end of the pretraining, the BatchNorm statistics are recomputed on full series and
the decoder is saved as `pretrained.pth`, without the GFM, the projection head and the output layer.

Two earlier objectives contrast each pixel with the other sampled pixels of the batch (those of the same patch
within 4 px left out; τ = 0.1; symmetric InfoNCE, no momentum decoder): `ssl_cmc` (every pair of seasons, without
augmentation) and `ssl_sesy` (SeSy v1: the full series against each of its seasons and against an augmented view
of its four season composites, whose pixels are mapped back to their location in the series).

## Downstream methods

| Method | Decoder at the start | Training |
|---|---|---|
| Scratch | random | CE (MSE for regression) on the labeled patches |
| VADeR, CMC, SeSy (`init=vader`, `cmcmoco`, `sesymoco`) | pretrained with that objective | LP-FT: only the output layer trains for the first 10% of the steps, then the whole decoder, its lr ramped up over 5% of the steps |
| `*-lp` (Random, VADeR, CMC, SeSy) | random or pretrained, frozen | linear probing: only the 1×1 output layer trains |

All methods train for the same number of steps: 40 epochs of 125 steps, batch 8, AdamW (weight decay 0.05),
multistep schedule (×0.1 at 60% and 90%), bf16, validation every 4 epochs on the full validation split, and test
of the best checkpoint. Each configuration runs with lr 1e-4 and 1e-3. At 1% and 10% it runs on three label
draws; with all the labels, on three seeds (the pretraining is the one of seed 0). Each cell (method, label
fraction) keeps the lr with the best mean validation score over the draws or seeds (mIoU; RMSE for BioMassters),
and reports the test score, mean ± std over them.

The pretraining runs 40 epochs of 250 steps, with lr 5e-4, a cosine schedule and 5 warm-up epochs.

## Data and GFMs

| `DATASET` | Data | Target | Splits (patches) |
|---|---|---|---|
| `pastis_series` | PASTIS from GEO-Bench-2, 128 px, every S2 L2A date (38 to 63 per patch), each with its nearest S1 acquisition | 19 classes + void | GEO-Bench-2's: 1455 / 482 / 496 |
| `mtlcc_series` | MTLCC (Rußwurm & Körner 2018), S2 L1C series of 2016 with the 2016 labels, 48 px tiles | 17 classes + unknown | original code's train_fold0 / test_fold0 / eval |
| `biomassters_series` | BioMassters from GEO-Bench-2, 256 px, monthly S1 and S2 composites from September to August (S2 months more than 50% cloudy dropped) | above-ground biomass (Mg/ha), regression | GEO-Bench-2's: 4011 / 1739 / 2776 |

Series of different lengths are padded within a batch and masked: the GFM only encodes real dates, the L-TAE
ignores the padding, and its positional encoding uses the days since a reference date. Season composites (median
of S1 in dB, geometric median of S2) are only used by SeSy v1 and to draw the label subsets.

Label subsets (`subsets/<data>_train_<pct>pct_s<draw>.json`, draws 0, 1 and 2) keep the class distribution of the
training split; at 1% they hold 15 PASTIS and 50 MTLCC patches. BioMassters subsets are drawn uniformly
(`--random`; 40 patches at 1%). `tools/label_subset.py` writes them.

Supported GFMs (`gfm=`), all mono-temporal and given S2 and S1 of one date together: `terramind` (ViT-B, 224 px,
patch 16), `dofa` (ViT-B, 224 px, patch 16), `seamo` (ViT-B, 128 px, patch 8) and `croma` (ViT-B, 120 px, patch 8).
On a dataset without S1, the GFMs keep their S2 input only.

## Setup

```bash
conda env create -f environment.yml && conda activate SeSy
```

Storage roots come from `SESY_DATA`, `SESY_OUTPUT` and `SESY_WEIGHTS` (defaults in
`configs/paths/default.yaml`). Machine-specific settings for the launchers (`CONDA_ROOT`, `SESY_ENV`, paths)
go in `scripts/env.local.sh`, which is not tracked.

Data and weights (run inside a CPU job):

```bash
python tools/download_geobench2.py pastis biomassters --dest "$SESY_DATA/geobench2"
python tools/composite_cache.py --dataset gb2_pastis
# MTLCC: data_IJGI18.zip from zenodo.org/record/5712933, unzipped in $SESY_DATA
python tools/composite_cache.py --dataset mtlcc        # or: DATASET=mtlcc sbatch scripts/composite_cache.sbatch
python tools/download_weights.py terramind_base dofa_base seamo croma_base --dest "$SESY_WEIGHTS"
python tools/label_subset.py --dataset mtlcc --fraction 0.01 --seed 0   # the subsets are already in subsets/
```

## Running

`scripts/run.sh` runs several configurations on one GPU. `RUNS` lists `<gfm>:ltae:<loss>[:<option>...]` entries.

```bash
# 1. pretraining, one run per objective: RUN_ROOT/pretrain/<dataset>_<gfm>_<vader|cmcmoco|sesymoco>_seed0/pretrained.pth
DATASET=pastis_series PARALLEL=1 \
    RUNS="terramind:ltae:ssl_vader terramind:ltae:ssl_cmcmoco terramind:ltae:ssl_sesymoco" \
    sbatch --account=<account> --comment="<what this run is and why>" scripts/run.sh

# 2. downstream: every label fraction x draw x lr of each entry
DATASET=pastis_series LABELS="1 10" \
    RUNS="terramind:ltae:ce terramind:ltae:ce:init=vader terramind:ltae:ce:init=cmcmoco terramind:ltae:ce:init=sesymoco" \
    sbatch --account=<account> --comment="..." scripts/run.sh

# linear probing: lp alone uses a random decoder
DATASET=pastis_series LABELS="1 10" \
    RUNS="terramind:ltae:ce:lp terramind:ltae:ce:init=vader:lp terramind:ltae:ce:init=cmcmoco:lp terramind:ltae:ce:init=sesymoco:lp" \
    sbatch --account=<account> --comment="..." scripts/run.sh

# all the labels (three seeds), and regression on BioMassters (loss=mse)
DATASET=biomassters_series LABELS="1 10 100" \
    RUNS="terramind:ltae:mse terramind:ltae:mse:init=sesymoco terramind:ltae:mse:init=sesymoco:lp" \
    sbatch --account=<account> --comment="..." scripts/run.sh
```

Downstream runs go to `RUN_ROOT/<dataset>_<gfm>_<method>_l<pct>_d<draw>_seed<seed>/lr<lr>/`, with method
`scratch`, `vader`, `cmcmoco`, `sesymoco`, `random-lp`, `vader-lp`, `cmcmoco-lp` or `sesymoco-lp` (`cmc`, `sesy`
and their `-lp` for the in-batch objectives). Label draws use seed 0; with all the labels (`LABELS=100`), the
draw is 0 and the seed runs over `SEEDS_100` (0, 1, 2). Appending `@<GB>` to an entry and
setting `GPU_MEM` starts a run only when it fits in the GPU memory left. `RESUME=1` continues the runs a previous
job stopped, and `DRY_RUN=1` prints the commands. The header of `scripts/run.sh` lists the other options.

A single run, without the launcher:

```bash
python -m sesy.run dataset=gb2_pastis_series temporal=series '~dataset.composites' gfm=terramind pipeline=ltae loss=ssl_sesymoco \
    pretrain=true val=false test=false lr_scheduler=cosine optimizer.lr=5e-4
```

### Supervised losses on season composites

The repository also keeps the earlier supervised setting, in which the GFM encodes four season composites instead
of the series (`DATASET=pastis` or `mtlcc`). There, `loss=plbcl` adds PL-BCL to the cross-entropy and `loss=sesy`
adds a label-supervised, pixel-level CoMM over the seasons. `pipeline=vit` replaces the L-TAE by a ViT over the
season tokens, and the `ft` option also fine-tunes the GFM.

## Tests

```bash
CUDA_VISIBLE_DEVICES="" pytest tests
```

The tests use tiny random models. Tests that read the dataset from disk are skipped when it is missing.

## Layout

```
configs/    Hydra configs: gfm/, pipeline/, loss/ (ssl_* for the pretraining), dataset/, temporal/, ...
sesy/
  models/   GFM wrappers (gfm/), SeSyEncoder (sesy.py), ViT fusion, L-TAE
  decoders/ UperNet, per-date decoder with L-TAE
  losses/   label-free pretraining (ssl.py), CE, MSE, PL-BCL and supervised SeSy objectives
  data/     GEO-Bench-2 (PASTIS, BioMassters) and MTLCC readers, series with composites, seasons, label subsets, views
  engine/   trainer (LP-FT, linear probing), evaluator, checkpoints
tools/      downloads, composite cache, label subsets
subsets/    label subsets used in the paper
scripts/    SLURM launchers
```
