"""Official metrics for the Odisha Energy Innovation Hackathon 2027.

- Problem 1 (demand forecasting): headline metric is WAPE.
- Problem 3a (inspection irregularity type): macro-F1.
- Problem 3b (feeder billed energy): WAPE, plus loss-% MAE in points.
- Problem 6 (complaint type / office): macro-F1; Emergency recall matters.

All functions take plain array-likes and return plain floats/dicts.
No invented numbers: every value returned here is computed from the
arrays passed in.
"""
import numpy as np
from sklearn.metrics import f1_score, recall_score


def wape(y_true, y_pred):
    """Weighted Absolute Percentage Error = sum|y - yhat| / sum|y|."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.abs(y_true).sum()
    if denom == 0:
        return float("nan")
    return float(np.abs(y_true - y_pred).sum() / denom)


def mae(y_true, y_pred):
    """Mean Absolute Error."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


def loss_pct_mae(input_kwh, billed_true_kwh, billed_pred_kwh):
    """MAE of the AT&C loss percentage, in percentage points.

    loss% = (1 - billed/input) * 100, computed per feeder-month.
    Rows with input <= 0 are skipped.
    """
    inp = np.asarray(input_kwh, dtype=float)
    bt = np.asarray(billed_true_kwh, dtype=float)
    bp = np.asarray(billed_pred_kwh, dtype=float)
    mask = inp > 0
    loss_true = (1.0 - bt[mask] / inp[mask]) * 100.0
    loss_pred = (1.0 - bp[mask] / inp[mask]) * 100.0
    return float(np.mean(np.abs(loss_true - loss_pred)))


def macro_f1(y_true, y_pred, labels=None):
    """Macro-averaged F1 (unweighted mean over classes)."""
    return float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))


def per_class_f1(y_true, y_pred, labels=None):
    """Per-class F1 as {label: f1}."""
    scores = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    labels = list(labels) if labels is not None else sorted(set(y_true) | set(y_pred))
    return {str(lbl): float(s) for lbl, s in zip(labels, scores)}


def per_class_recall(y_true, y_pred, labels=None):
    """Per-class recall as {label: recall}."""
    scores = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    labels = list(labels) if labels is not None else sorted(set(y_true) | set(y_pred))
    return {str(lbl): float(s) for lbl, s in zip(labels, scores)}


def classification_report(y_true, y_pred, labels=None):
    """One dict with accuracy, macro-F1, per-class F1 and per-class recall."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return {
        "n": int(len(y_true)),
        "accuracy": float(np.mean(y_true == y_pred)),
        "macro_f1": macro_f1(y_true, y_pred, labels=labels),
        "per_class_f1": per_class_f1(y_true, y_pred, labels=labels),
        "per_class_recall": per_class_recall(y_true, y_pred, labels=labels),
    }


def regression_report(y_true, y_pred):
    """One dict with WAPE and MAE."""
    return {
        "n": int(len(np.asarray(y_true))),
        "wape": wape(y_true, y_pred),
        "mae": mae(y_true, y_pred),
    }
