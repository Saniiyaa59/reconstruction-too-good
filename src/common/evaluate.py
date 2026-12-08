"""CSV writing and per-sweep AUROC summary shared by the MVTec experiments."""
import csv

import numpy as np
from sklearn.metrics import roc_auc_score


def write_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize(scores, y, normal_class):
    """Metrics for one sweep setting, given per-sample anomaly scores and class labels."""
    is_anomaly = y != normal_class
    row = {
        "normal_err": scores[~is_anomaly].mean(),
        "anomaly_err": scores[is_anomaly].mean(),
        "auroc": roc_auc_score(is_anomaly, scores),
    }
    # AUROC of each anomaly class against the normal test samples
    for c in np.unique(y[is_anomaly]):
        mask = (y == normal_class) | (y == c)
        row[f"auroc_class{c}"] = roc_auc_score(y[mask] == c, scores[mask])
    return row
