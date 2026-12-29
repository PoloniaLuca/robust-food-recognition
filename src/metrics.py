import numpy as np
from sklearn.metrics import accuracy_score, f1_score, average_precision_score


def compute_single_label_metrics(logits: np.ndarray, targets: np.ndarray) -> dict:
    """
    Metriche Cap. 6.13.2: Top-1, Top-5, Macro-F1, Weighted-F1.
    """
    preds_top1 = np.argmax(logits, axis=1)
    top5_idx = np.argsort(logits, axis=1)[:, -5:]
    top5_acc = float(np.mean([t in row for t, row in zip(targets, top5_idx)]))

    return {
        "top1_acc": float(accuracy_score(targets, preds_top1)),
        "top5_acc": top5_acc,
        "macro_f1": float(f1_score(targets, preds_top1, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(targets, preds_top1, average="weighted", zero_division=0)),
    }


def compute_multi_label_metrics(
    logits: np.ndarray, targets: np.ndarray, threshold: float = 0.5
) -> dict:
    """
    Metriche multi-label: mAP (media AP per ingrediente), Micro-F1, Macro-F1, Sample-F1.
    """
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    preds = (probs >= threshold).astype(np.int64)

    # Calcola AP solo sugli ingredienti presenti almeno una volta nello split
    valid_cols = targets.sum(axis=0) > 0
    ap_per_class = average_precision_score(
        targets[:, valid_cols], probs[:, valid_cols], average=None
    )
    mAP = float(np.mean(ap_per_class))

    return {
        "mAP": mAP,
        "micro_f1": float(f1_score(targets, preds, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(targets, preds, average="macro", zero_division=0)),
        "samples_f1": float(f1_score(targets, preds, average="samples", zero_division=0)),
    }