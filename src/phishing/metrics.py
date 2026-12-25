"""Binary classification metrics (positive class = phishing)."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, f1_score, log_loss,
                             matthews_corrcoef, precision_score, recall_score, roc_auc_score)


def compute_metrics(y, proba, thr: float = 0.5) -> dict:
    y = np.asarray(y)
    proba = np.asarray(proba, dtype=float)
    p_clip = np.clip(proba, 1e-7, 1.0 - 1e-7)
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, proba),
        "pr_auc": average_precision_score(y, proba),
        "brier_score": brier_score_loss(y, proba),
        "log_loss": log_loss(y, p_clip, labels=[0, 1]),
        "mcc": matthews_corrcoef(y, pred),
        "specificity": tn / max(tn + fp, 1),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
