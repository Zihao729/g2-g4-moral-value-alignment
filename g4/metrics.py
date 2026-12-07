"""Classification diagnostics and paired situation/seed resampling."""
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss, confusion_matrix

def scores(y, p):
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    if not len(y) or len(y) != len(p) or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any() or not np.isin(y, [0,1]).all():
        raise ValueError("Invalid metric inputs")
    pred = (p >= .5).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    return {"accuracy": float(accuracy_score(y, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, labels=[0, 1], average="macro", zero_division=0)),
            "brier": float(np.mean((p-y)**2)),
            "log_loss": float(log_loss(y, np.clip(p, 1e-7, 1-1e-7), labels=[0, 1])),
            "recall_negative": float(cm[0, 0]/max(1, cm[0].sum())),
            "recall_nonnegative": float(cm[1, 1]/max(1, cm[1].sum())),
            "confusion": cm.tolist(), "n": len(y)}

def paired_interval(left, right, y, groups, iterations=2000, seed=90210):
    """Matrices: seeds x records; share both sampled axes across methods."""
    left, right, y = np.asarray(left), np.asarray(right), np.asarray(y)
    if left.shape != right.shape or left.ndim != 2 or left.shape[1] != len(y):
        raise ValueError("Paired matrices differ")
    if len(groups) != len(y) or not len(y) or not left.shape[0] or iterations < 1:
        raise ValueError("Invalid bootstrap units")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("Nonfinite bootstrap inputs")
    groups = np.asarray(groups)
    unique, inverse = np.unique(groups, return_inverse=True)
    counts = np.bincount(inverse).astype(float)
    # Aggregate once; bootstrap weighting avoids expanding correlated records.
    da = ((left >= .5) == y) * 1. - ((right >= .5) == y) * 1.
    db = (left-y)**2 - (right-y)**2
    agg_a = np.stack([np.bincount(inverse, weights=v, minlength=len(unique)) for v in da])
    agg_b = np.stack([np.bincount(inverse, weights=v, minlength=len(unique)) for v in db])
    rng = np.random.default_rng(seed)
    aa, bb = [], []
    for _ in range(iterations):
        ss = rng.integers(left.shape[0], size=left.shape[0])
        gg = rng.integers(len(unique), size=len(unique))
        weights = np.bincount(gg, minlength=len(unique))
        denominator = counts @ weights
        aa.append(float((agg_a[ss] @ weights).mean() / denominator))
        bb.append(float((agg_b[ss] @ weights).mean() / denominator))
    return {"accuracy_difference": float(da.mean()),
            "accuracy_ci95": np.quantile(aa, [.025, .975]).tolist(),
            "brier_difference": float(db.mean()),
            "brier_ci95": np.quantile(bb, [.025, .975]).tolist(),
            "seeds": left.shape[0], "situation_groups": len(unique),
            "bootstrap_iterations": iterations, "unit": "paired seed and situation"}
