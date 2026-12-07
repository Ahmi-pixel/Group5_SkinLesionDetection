"""
metrics.py - every evaluation number we report.

All functions take:
  y_true : int array (N,) of true labels 0..6
  probs  : float array (N, 7) of predicted class probabilities (rows sum to 1)

Why so many metrics? Accuracy alone is misleading on DermaMNIST: about 67% of
images are 'nv' (moles), so a model that always says 'nv' gets ~67% accuracy
while being useless. Balanced accuracy, macro F1 and melanoma recall show how
well the rare (and dangerous) classes are handled.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,           # fraction of correct predictions
    balanced_accuracy_score,  # mean of per-class recall
    f1_score,                 # harmonic mean of precision and recall
    roc_auc_score,            # area under the ROC curve
    recall_score,             # TP / (TP + FN)
    confusion_matrix,         # counts of (true, predicted) pairs
)

from src import config as C


def malignant_prob(probs):
    """P(malignant) = P(akiec) + P(bcc) + P(mel)."""
    return probs[:, C.MALIGNANT_IDX].sum(axis=1)


def is_malignant(y):
    """True where the label is akiec, bcc or mel."""
    return np.isin(y, C.MALIGNANT_IDX)


def expected_calibration_error(y_true, probs, n_bins=C.ECE_BINS):
    """ECE: average gap between confidence and accuracy, weighted by bin size.

    We put predictions into bins by their confidence (max probability). In a
    well-calibrated model, predictions made with 80% confidence are right 80%
    of the time, so the gap is 0.
    """
    conf = probs.max(axis=1)                       # confidence of the top class
    pred = probs.argmax(axis=1)                    # predicted class
    correct = (pred == y_true).astype(float)       # 1 if right, 0 if wrong
    edges = np.linspace(0.0, 1.0, n_bins + 1)      # bin boundaries 0, 1/15, ..., 1
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = (conf > lo) & (conf <= hi)        # predictions in this bin
        if in_bin.any():
            gap = abs(correct[in_bin].mean() - conf[in_bin].mean())
            ece += in_bin.mean() * gap             # weight by fraction of samples in bin
    return float(ece)


def reliability_bins(y_true, probs, n_bins=C.ECE_BINS):
    """Per-bin (mean confidence, accuracy, count), used for the reliability diagram."""
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            out.append((float(conf[m].mean()), float(correct[m].mean()), int(m.sum())))
    return out


def compute_all(y_true, probs):
    """Return a dict with every metric we report."""
    y_true = np.asarray(y_true)
    pred = probs.argmax(axis=1)                    # predicted class = highest probability

    # Malignant vs benign view: P(malignant) >= 0.5 means "see a doctor".
    y_mal = is_malignant(y_true).astype(int)
    p_mal = malignant_prob(probs)
    pred_mal = (p_mal >= 0.5).astype(int)
    tp = int(((pred_mal == 1) & (y_mal == 1)).sum())   # malignant caught
    fn = int(((pred_mal == 0) & (y_mal == 1)).sum())   # malignant missed (dangerous)
    tn = int(((pred_mal == 0) & (y_mal == 0)).sum())   # benign correctly cleared
    fp = int(((pred_mal == 1) & (y_mal == 0)).sum())   # benign flagged (false alarm)

    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        # One-vs-rest AUC for each class, averaged (same as the MedMNIST benchmark).
        "macro_auc": float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro")),
        # Recall of melanoma only: of all real melanomas, how many did we find?
        "melanoma_recall": float(recall_score(y_true, pred, labels=[C.MEL_IDX],
                                              average="macro", zero_division=0)),
        "malignant_sensitivity": tp / max(tp + fn, 1),
        "malignant_specificity": tn / max(tn + fp, 1),
        "malignant_auc": float(roc_auc_score(y_mal, p_mal)),
        "ece": expected_calibration_error(y_true, probs),
        "per_class_recall": recall_score(y_true, pred, labels=list(range(C.NUM_CLASSES)),
                                         average=None, zero_division=0).tolist(),
    }


def normalised_confusion(y_true, probs):
    """Confusion matrix where each row (true class) sums to 1."""
    cm = confusion_matrix(y_true, probs.argmax(axis=1), labels=list(range(C.NUM_CLASSES)))
    return cm / cm.sum(axis=1, keepdims=True).clip(min=1)


# Headline metrics in a fixed order, used for tables.
TABLE_KEYS = ["accuracy", "balanced_accuracy", "macro_f1", "macro_auc", "melanoma_recall",
              "malignant_sensitivity", "malignant_specificity", "malignant_auc", "ece"]
