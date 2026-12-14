# SeSy

SeSy is a supervised downstream pipeline for multi-temporal semantic segmentation with a frozen mono-temporal
geospatial foundation model (GFM). Seasons are treated as modalities: the GFM encodes each season composite
(S2 and S1 of the season together), a ViT-T trained from scratch fuses the seasons under season masks, and the
loss adds to the cross-entropy a pixel-level, label-supervised version of CoMM in which the contrastive term is
the balanced contrastive loss of PL-BCL. No new backbone is proposed: any of the supported GFMs is used as the
per-season stem.

![SeSy pipeline](docs/sesy_pipeline.png)

Each training sample gives three views of the same season composites:

- **x⁰, segmentation view** (all seasons, no augmentation): segmented with the 1×1 classifier `W = [w_c]` and
  trained with cross-entropy. This is the only pass at test time.
- **x¹, season view** (augmented): seen through each single-season mask; its decoder features, projected by
  the MLP `g`, give the anchors (256 pixels per season, 1024 in total as in PL-BCL).
- **x², multimodal view** (augmented): seen through the full mask; its projected features give the context
  (4096 pixels).

The pool of each anchor is the context plus one prototype per class, `p_c = h(w_c)`. Positives are the pool
entries of the anchor's class, and the denominator averages over classes, as in BCL. Decoder features are
upsampled to the label resolution before the MLP, so every sampled pixel has its own label.

## Pipelines and losses

| `pipeline` | Temporal module | `loss` | Role |
|---|---|---|---|
| `ltae` | GFM on each season, L-TAE per pyramid level, UperNet (the PANGAEA multi-temporal setup) | `ce` | baseline |
| `ltae` | same | `plbcl` | baseline (same anchor and context sizes as `sesy`) |
| `sesy` | GFM on each season, ViT-T over the season tokens, pyramid from its layers, UperNet | `sesy` | SeSy |

The SeSy fusion is a ViT-T by default (12 blocks, width 192, 3 heads); `model.fusion.preset=vit_n` gives a
smaller one with the size of OlmoEarth Nano (4 blocks, width 128, 8 heads). `pipeline=sesy` also accepts
`loss=ce` and `loss=plbcl` as ablations. With `pipeline=ltae`, `finetune=true`
trains the GFM as well (frozen for the first `unfreeze_at` of the epochs). With `pipeline=sesy` the GFM is
always frozen.

Supported GFMs (`gfm=`): `croma` (ViT-B, 120 px, patch 8), `terramind` (ViT-B, 224 px, patch 16) and `dofa`
(ViT-B, 224 px, patch 16). Dataset: PASTIS from GEO-Bench-2, as four meteorological season composites.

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
python tools/download_weights.py croma_base terramind_base dofa_base --dest "$SESY_WEIGHTS"
```

## Training

A single run:

```bash
python -m sesy.run gfm=terramind pipeline=sesy loss=sesy optimizer.lr=5e-4
python -m sesy.run gfm=terramind pipeline=sesy loss=sesy model.fusion.preset=vit_n optimizer.lr=5e-4
python -m sesy.run gfm=terramind pipeline=ltae loss=plbcl optimizer.lr=1e-4
```

Defaults: batch 8, 80 epochs, AdamW, plateau scheduler, best checkpoint by validation mIoU, then test.

Several runs sharing one GPU, each repeated for every learning rate in `LRS` (the learning rate is selected
afterwards by validation mIoU):

```bash
RUNS="terramind:ltae:ce terramind:ltae:plbcl terramind:sesy:sesy terramind:sesy:sesy:vit_n" LRS="1e-4 5e-4 1e-3" \
    sbatch --account=<account> --comment="<what this run is and why>" scripts/run.sh
```

See the header of `scripts/run.sh` for the other options (`PARALLEL`, `RESUME`, `DRY_RUN`, `OVERRIDES`, ...).
Results go to `$SESY_OUTPUT/pastis_<gfm>_ltae-<loss>[-ft]_seed<seed>/lr<lr>/` and
`$SESY_OUTPUT/pastis_<gfm>_sesy-<loss>-<preset>_seed<seed>/lr<lr>/`.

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
  data/     GEO-Bench-2 reader, season composites, augmented views
  engine/   trainer, evaluator, checkpoints
tools/      downloads and the composite cache
scripts/    SLURM launchers
```
