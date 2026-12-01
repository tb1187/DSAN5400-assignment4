import numpy as np
import matplotlib
matplotlib.use("Agg") # save to file
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score, precision_recall_curve

METRICS = {
    "precision": precision_score,
    "recall": recall_score,
    "f1": f1_score
}

def evaluate(results, metric="f1"):
    """Score match predictions with sklearn metrics.
    
    Args:
        results: iterable of (y_true, y_pred) pairs with
            values 0 or 1
        metric: string identifying scoring type
    
    Returns:
        float: the metric
    """

    key = metric.lower().replace("-", "").replace("_", "").replace("score", "")
    if key not in METRICS:
        raise ValueError(f"Unknown metric {metric!r}; choose from {sorted(METRICS)}")

    pairs = list(results)

    y_true = [int(t) for t, _ in pairs]
    y_pred = [int(p) for _, p in pairs]

    return METRICS[key](y_true, y_pred, zero_division=0)

def find_best_threshold(labels, scores, plot_path=None, title=""):
    """Pick threshold that maximizes F-1 and plot precision-recall curve vs threshold"""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    precision, recall = precision[:-1], recall[:-1]
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out = np.zeros_like(denom), where=denom > 0)
    best = int(np.argmax(f1))

    if plot_path:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(thresholds, precision, label="Precision")
        ax.plot(thresholds, recall, label="Recall")
        ax.axvline(thresholds[best], color="gray", linestyle="--",
                   label=f"Best F-1 threshold = {thresholds[best]:.3f}")
        ax.set_xlabel("Threshold")
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1.02)
        ax.set_title(title)
        ax.legend()
        fig.tight_layout()
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)

    return float(thresholds[best]), float(f1[best])