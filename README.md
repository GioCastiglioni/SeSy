# SeSy

SeSy is a supervised downstream pipeline for multi-temporal semantic segmentation with a mono-temporal
geospatial foundation model (GFM). Seasons are treated as modalities: the GFM encodes each season composite
(S2 and S1 of the season together), an L-TAE per GFM level fuses the seasons under season masks, and the loss
adds to the cross-entropy a pixel-level, label-supervised version of CoMM in which the contrastive term is the
balanced contrastive loss of PL-BCL. The architecture is the PANGAEA multi-temporal one, the same as the
baselines; only the training objective changes. Any of the supported GFMs is used as the per-season encoder,
frozen or fine-tuned.

![SeSy pipeline](docs/sesy_pipeline.png)

Each training sample gives two views of the same season composites:

- **x⁰, segmentation view** (all seasons, no augmentation): segmented with the 1×1 classifier `W = [w_c]` and
  trained with cross-entropy. This is the only pass at test time. Its decoder features, projected by the MLP
  `g`, give the anchors: 1024 pixels, split across the five masks below (205 for each season, 204 for all
  seasons).
- **x¹, augmented view**: seen through each single-season mask (S, A, W, P) and through the full mask; the
  projected features of each mask give that mask's context (4096 pixels). Under a mask, the L-TAE only attends
  to the seasons of the mask, so the decoder gets season-specific maps built from the same GFM levels.

The pool of an anchor is the context of its mask plus one prototype per class, `p_c = h(w_c)`. Positives are the
pool entries of the anchor's class, and the denominator averages over classes, as in BCL. The single-season terms
pull the multi-temporal representation towards what each season sees alone; the full-mask term compares two
multi-temporal views, the only term that can carry synergy between seasons. Unlike CoMM, the comparison is
one-directional: only x⁰, the view that is segmented, provides anchors. Decoder features are upsampled to the
label resolution before the MLP, so every sampled pixel has its own label.

## Pipelines and losses

| `pipeline` | Temporal module | `loss` | Role |
|---|---|---|---|
| `ltae` | GFM on each season, L-TAE per pyramid level, UperNet (the PANGAEA multi-temporal setup) | `ce` | baseline |
| `ltae` | same | `plbcl` | baseline (same anchor and context sizes as `sesy`) |
| `ltae` | same, with season masks in the L-TAE | `sesy` | SeSy |
| `vit` | GFM on each season, ViT over the season tokens of the last GFM level, pyramid from its layers, UperNet | any | alternative fusion |

The `vit` fusion is a ViT-T by default (12 blocks, width 192, 3 heads); `model.fusion.preset=vit_n` gives a
smaller one with the size of OlmoEarth Nano (4 blocks, width 128, 8 heads). `finetune=true` also trains the
GFM, frozen for the first `unfreeze_at` of the epochs; the L-TAE or the ViT always train.

Supported GFMs (`gfm=`), all mono-temporal and given S2 and S1 of one season together: `croma` (ViT-B, 120 px,
patch 8), `terramind` (ViT-B, 224 px, patch 16), `dofa` (ViT-B, 224 px, patch 16) and `seamo` (ViT-B, 128 px, patch
8; pretrained on four seasons of SSL4EO-S12, the published backbone encodes one season at a time).

Datasets (`dataset=`), both as four meteorological season composites:

| Config | Data | Classes | Splits (samples) |
|---|---|---|---|
| `gb2_pastis_cached` | PASTIS from GEO-Bench-2, S2 L2A + S1, 128 px | 19 + void | GEO-Bench-2's: 1455 / 482 / 496 |
| `mtlcc_cached` | MTLCC (Russwurm & Koerner 2018, "MunichCrops"), S2 L1C 2016 with the 2016 labels, 48 px tiles | 17 + unknown | original code's train_fold0 / test_fold0 / eval |

On a dataset without S1 the GFMs keep their S2 input only (CROMA runs its optical ViT alone).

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
python tools/download_weights.py croma_base terramind_base dofa_base seamo --dest "$SESY_WEIGHTS"
```

## Training

A single run:

```bash
python -m sesy.run gfm=terramind pipeline=ltae loss=sesy lr_scheduler=multistep optimizer.lr=1e-4
python -m sesy.run gfm=terramind pipeline=ltae loss=plbcl finetune=true unfreeze_at=0.2 optimizer.lr=5e-4
```

Defaults: batch 8, 80 epochs, AdamW (weight decay 0.05), best checkpoint by validation mIoU, then test.

`scripts/run.sh` runs several configurations sharing one GPU with the two protocols:

- **frozen GFM** (PANGAEA): multistep schedule (×0.1 at 60% and 90% of the steps), learning rates `PROBE_LRS`
  (1e-4 and 1e-3);
- **fine-tuning** (`:ft`, OlmoEarth): GFM frozen for the first 20% of the epochs, plateau schedule, learning
  rates `FT_LRS` (1e-4, 5e-4 and 1e-3).

The learning rate of each configuration is selected afterwards by validation mIoU.

```bash
RUNS="terramind:ltae:ce terramind:ltae:plbcl terramind:ltae:sesy terramind:ltae:ce:ft terramind:ltae:plbcl:ft terramind:ltae:sesy:ft" \
    sbatch --account=<account> --comment="<what this run is and why>" scripts/run.sh
```

A `vit` entry such as `terramind:vit:sesy:vit_n` uses the ViT fusion with the given preset. See the header of `scripts/run.sh` for the other options
(`DATASET` = `pastis` or `mtlcc`, `PARALLEL`, `RESUME`, `DRY_RUN`, `OVERRIDES`, ...). Results go to
`$SESY_OUTPUT/<dataset>_<gfm>_ltae-<loss>[-ft]_seed<seed>/lr<lr>/` and
`$SESY_OUTPUT/<dataset>_<gfm>_<preset>-<loss>[-ft]_seed<seed>/lr<lr>/`.

## Tests

```bash
CUDA_VISIBLE_DEVICES="" pytest tests
```

The tests use tiny random models. Tests that read the dataset from disk are skipped when it is missing.

## Layout

```
configs/    Hydra configs: gfm/, pipeline/, loss/, dataset/, ...
sesy/
  models/   GFM wrappers (gfm/), SeSyEncoder (sesy.py), ViT fusion, L-TAE
  decoders/ UperNet, per-date decoder with L-TAE
  losses/   CE, PL-BCL and SeSy objectives, BCL loss
  data/     GEO-Bench-2 and MTLCC readers, TFRecord parser, season composites, augmented views
  engine/   trainer, evaluator, checkpoints
tools/      downloads and the composite cache
scripts/    SLURM launchers
```
