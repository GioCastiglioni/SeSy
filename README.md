# SeSy

SeSy pretrains the temporal decoder of a frozen mono-temporal geospatial foundation model (GFM) on unlabeled
satellite image time series, for semantic segmentation with few labels. The GFM encodes every date of the series
separately, an L-TAE per GFM level aggregates the dates and a UPerNet decodes, as in the PANGAEA multi-temporal
setup. Only the L-TAE and the UPerNet are trained; the GFM stays frozen throughout.

![SeSy pipeline](docs/sesy_pipeline.png)

Training has two stages:

1. **Label-free pretraining** of the L-TAE and the UPerNet on every training patch, with a pixel-level contrastive
   loss (labels are never read). An MLP `g` projects the decoder features; 1024 pixels are sampled per batch, at
   the same locations in every view. The projection head is discarded afterwards.
2. **Supervised training** with cross-entropy on a small labeled subset (1% or 10% of the training patches) and a
   new 1×1 classifier, starting from the pretrained decoder.

## Pretraining objectives

The seasons (summer, autumn, winter, spring) are assigned from the date of each acquisition. A season view `z_s`
is the full series aggregated by the L-TAE over the dates of season `s` only; it reuses the GFM maps of the full
series, so the GFM runs once per date.

| `loss` | Views | Positive pairs | Negatives |
|---|---|---|---|
| `ssl_sesy` (SeSy) | full series `z`, its four seasons `z_s`, and `z̃`, an augmented view (crop, flips, noise) of the four season composites | `(z, z_s)` for each season and `(z, z̃)`: CoMM with the seasons as modalities | other sampled pixels of the batch, except those of the same patch within 4 px; τ = 0.1 |
| `ssl_cmc` (CMC) | the four seasons `z_s` | every pair of seasons `(z_s, z_s')` | as SeSy |
| `ssl_vader` (VADeR) | two augmented views of the full series (crop, flips, noise, a random half of the dates each) | the same scene pixel in both views; keys from a momentum copy (0.999) of the decoder | a queue of 65,536 keys from earlier batches; τ = 0.07 |

Every term is a symmetric InfoNCE, except VADeR's, which is one-directional as in MoCo. The pixels of `z̃` are
mapped back to their location in the series before pairing. At the end of the pretraining, the BatchNorm
statistics are recomputed on full series and the decoder is saved as `pretrained.pth`, without the GFM and the
classifier.

## Downstream methods

| Method | Decoder at the start | Training |
|---|---|---|
| Scratch | random | CE on the labeled patches |
| VADeR, CMC, SeSy | pretrained with that objective | LP-FT: only the classifier trains for the first 10% of the steps, then the whole decoder, its lr ramped up over 5% of the steps |
| `*-lp` (Random, VADeR, CMC, SeSy) | random or pretrained, frozen | linear probing: only the 1×1 classifier trains |

All methods train for the same number of steps: 40 epochs of 125 steps, batch 8, AdamW (weight decay 0.05),
multistep schedule (×0.1 at 60% and 90%), bf16, validation every 4 epochs on the full validation split, and test
of the best checkpoint. Each configuration runs with lr 1e-4 and 1e-3. Each cell (method, label fraction) keeps
the lr with the best mean validation mIoU over the three label draws, and reports test mIoU, mean ± std over
those draws.

The pretraining runs 40 epochs of 250 steps, with lr 5e-4, a cosine schedule and 5 warm-up epochs.

## Data and GFMs

| `DATASET` | Data | Classes | Splits (patches) |
|---|---|---|---|
| `pastis_series` | PASTIS from GEO-Bench-2, 128 px, every S2 L2A date (38 to 63 per patch), each with its nearest S1 acquisition | 19 + void | GEO-Bench-2's: 1455 / 482 / 496 |
| `mtlcc_series` | MTLCC (Rußwurm & Körner 2018), S2 L1C series of 2016 with the 2016 labels, 48 px tiles | 17 + unknown | original code's train_fold0 / test_fold0 / eval |

Series of different lengths are padded within a batch and masked: the GFM only encodes real dates, the L-TAE
ignores the padding, and its positional encoding uses the days since a reference date. Season composites (median
of S1 in dB, geometric median of S2) are only used by SeSy's `z̃` view and to draw the label subsets.

Label subsets (`subsets/<data>_train_<pct>pct_s<draw>.json`, draws 0, 1 and 2) keep the class distribution of the
training split; at 1% they hold 15 PASTIS and 50 MTLCC patches. `tools/label_subset.py` writes them.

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
python tools/download_geobench2.py pastis --dest "$SESY_DATA/geobench2"
python tools/composite_cache.py --dataset gb2_pastis
# MTLCC: data_IJGI18.zip from zenodo.org/record/5712933, unzipped in $SESY_DATA
python tools/composite_cache.py --dataset mtlcc        # or: DATASET=mtlcc sbatch scripts/composite_cache.sbatch
python tools/download_weights.py terramind_base dofa_base seamo croma_base --dest "$SESY_WEIGHTS"
python tools/label_subset.py --dataset mtlcc --fraction 0.01 --seed 0   # the subsets are already in subsets/
```

## Running

`scripts/run.sh` runs several configurations on one GPU. `RUNS` lists `<gfm>:ltae:<loss>[:<option>...]` entries.

```bash
# 1. pretraining, one run per objective: RUN_ROOT/pretrain/<dataset>_<gfm>_<vader|cmc|sesy>_seed0/pretrained.pth
DATASET=pastis_series PARALLEL=1 \
    RUNS="terramind:ltae:ssl_sesy terramind:ltae:ssl_cmc terramind:ltae:ssl_vader" \
    sbatch --account=<account> --comment="<what this run is and why>" scripts/run.sh

# 2. downstream: every label fraction x draw x lr of each entry
DATASET=pastis_series LABELS="1 10" \
    RUNS="terramind:ltae:ce terramind:ltae:ce:init=vader terramind:ltae:ce:init=cmc terramind:ltae:ce:init=sesy" \
    sbatch --account=<account> --comment="..." scripts/run.sh

# linear probing: lp alone uses a random decoder
DATASET=pastis_series LABELS="1 10" \
    RUNS="terramind:ltae:ce:lp terramind:ltae:ce:init=vader:lp terramind:ltae:ce:init=cmc:lp terramind:ltae:ce:init=sesy:lp" \
    sbatch --account=<account> --comment="..." scripts/run.sh
```

Downstream runs go to `RUN_ROOT/<dataset>_<gfm>_<method>_l<pct>_d<draw>_seed0/lr<lr>/`, with method `scratch`,
`vader`, `cmc`, `sesy`, `random-lp`, `vader-lp`, `cmc-lp` or `sesy-lp`. Appending `@<GB>` to an entry and
setting `GPU_MEM` starts a run only when it fits in the GPU memory left. `RESUME=1` continues the runs a previous
job stopped, and `DRY_RUN=1` prints the commands. The header of `scripts/run.sh` lists the other options.

A single run, without the launcher:

```bash
python -m sesy.run dataset=gb2_pastis_series temporal=series gfm=terramind pipeline=ltae loss=ssl_sesy \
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
  losses/   label-free pretraining (ssl.py), CE, PL-BCL and supervised SeSy objectives
  data/     GEO-Bench-2 and MTLCC readers, series with composites, season assignment, label subsets, augmented views
  engine/   trainer (LP-FT, linear probing), evaluator, checkpoints
tools/      downloads, composite cache, label subsets
subsets/    label subsets used in the paper
scripts/    SLURM launchers
```
