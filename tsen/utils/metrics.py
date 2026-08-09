"""Evaluation metrics for screening performance."""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """Compute standard screening metrics.

    Args:
        y_true: ground-truth integer labels, shape ``(N,)``.
        y_prob: class probabilities, shape ``(N, num_classes)``.

    Returns:
        Dict with ``acc``, ``auc``, ``f1``, ``sensitivity`` (recall) and
        ``specificity``. For multi-class problems, sensitivity/specificity
        are macro-averaged one-vs-rest values.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob)
    num_classes = y_prob.shape[1]
    y_pred = y_prob.argmax(axis=1)

    metrics: Dict[str, float] = {"acc": float(accuracy_score(y_true, y_pred))}

    try:
        if num_classes == 2:
            metrics["auc"] = float(roc_auc_score(y_true, y_prob[:, 1]))
        else:
            metrics["auc"] = float(roc_auc_score(y_true, y_prob, multi_class="ovr"))
    except ValueError:  # e.g. a single class present in y_true
        metrics["auc"] = float("nan")

    average = "binary" if num_classes == 2 else "macro"
    metrics["f1"] = float(f1_score(y_true, y_pred, average=average, zero_division=0))

    labels = list(range(num_classes))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    if num_classes == 2:
        tn, fp, fn, tp = cm.ravel()
        metrics["sensitivity"] = float(tp / max(tp + fn, 1))
        metrics["specificity"] = float(tn / max(tn + fp, 1))
    else:
        per_class_sens, per_class_spec = [], []
        for c in labels:
            tp = cm[c, c]
            fn = cm[c, :].sum() - tp
            fp = cm[:, c].sum() - tp
            tn = cm.sum() - tp - fn - fp
            per_class_sens.append(tp / max(tp + fn, 1))
            per_class_spec.append(tn / max(tn + fp, 1))
        metrics["sensitivity"] = float(np.mean(per_class_sens))
        metrics["specificity"] = float(np.mean(per_class_spec))

    return metrics
