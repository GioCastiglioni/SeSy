"""Downstream metrics (classification, multilabel, segmentation) against scikit-learn."""

import numpy as np
import pytest
import torch
from sklearn import metrics as M

from sesy.engine.evaluator import (classification_metrics, confusion_matrix, multilabel_metrics,
                                    segmentation_metrics)


def test_classification_metrics_match_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 6, 500)
    p = np.where(rng.random(500) < 0.6, y, rng.integers(0, 6, 500))
    m = classification_metrics(confusion_matrix(torch.from_numpy(p), torch.from_numpy(y), 6))
    assert m["top1"] == pytest.approx(100 * M.accuracy_score(y, p)) and m["OA"] == m["top1"]
    assert m["mAcc"] == pytest.approx(100 * M.balanced_accuracy_score(y, p))
    assert m["mF1"] == pytest.approx(100 * M.f1_score(y, p, average="macro"))
    assert m["mPrecision"] == pytest.approx(100 * M.precision_score(y, p, average="macro"))
    assert m["kappa"] == pytest.approx(100 * M.cohen_kappa_score(y, p))


def test_multilabel_metrics_match_sklearn():
    rng = np.random.default_rng(1)
    y = (rng.random((300, 7)) < 0.3).astype(int)
    s = np.clip(0.5 * y + rng.random((300, 7)) * 0.7, 0, 1).round(2)  # rounded: ties exercise the tie handling
    m = multilabel_metrics(torch.from_numpy(s), torch.from_numpy(y).float(), threshold=0.5)
    pred = (s >= 0.5).astype(int)
    assert m["mAP"] == pytest.approx(100 * M.average_precision_score(y, s, average="macro"))
    assert m["micro_mAP"] == pytest.approx(100 * M.average_precision_score(y, s, average="micro"))
    assert m["mF1"] == pytest.approx(100 * M.f1_score(y, pred, average="macro"))
    assert m["micro_F1"] == pytest.approx(100 * M.f1_score(y, pred, average="micro"))
    assert m["mPrecision"] == pytest.approx(100 * M.precision_score(y, pred, average="macro"))
    assert m["mRecall"] == pytest.approx(100 * M.recall_score(y, pred, average="macro"))
    assert m["mAUROC"] == pytest.approx(100 * M.roc_auc_score(y, s, average="macro"))
    assert m["micro_Acc"] == pytest.approx(100 * (pred == y).mean())


def test_segmentation_metrics_match_sklearn_with_ignored_class():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 5, (4, 16, 16))
    p = np.where(rng.random(y.shape) < 0.7, y, rng.integers(0, 5, y.shape))
    m = segmentation_metrics(confusion_matrix(torch.from_numpy(p), torch.from_numpy(y), 5, ignore_index=4),
                             ignore_index=4)
    keep = y.reshape(-1) != 4
    yy, pp = y.reshape(-1)[keep], p.reshape(-1)[keep]
    assert m["OA"] == pytest.approx(100 * M.accuracy_score(yy, pp))
    assert m["mIoU"] == pytest.approx(100 * M.jaccard_score(yy, pp, labels=[0, 1, 2, 3], average="macro"))
    assert m["mAcc"] == pytest.approx(100 * M.recall_score(yy, pp, labels=[0, 1, 2, 3], average="macro"))
