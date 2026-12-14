"""Evaluation helpers for the fraud detection project."""


import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)


def find_threshold_for_recall(y_true, y_probs, target_recall: float = 0.80)-> dict:
    """
    Find the decision threshold that reaches at least `target_recall`
        while keeping precision as high as possible.
    
        Args:
            y_true: True labels (0/1).
            y_prob: Predicted fraud probabilities. Use out-of-fold predictions
                from the TRAINING set, never test-set predictions.
            target_recall: Minimum recall to reach.
    
        Returns:
            dict with 'threshold', 'precision' and 'recall' at that point.
    """
    precision, recall, threshold = precision_recall_curve(y_true,y_probs)
    
    # precision and recall have one more entry than thresholds; drop the last
    precision, recall = precision[:-1], recall[:-1]
    reachable = np.where((recall>=target_recall))[0] # np array return arrays in tuple , so we will get the tuple [0]
    if len(reachable)==0:
        raise ValueError(f"Recall of {target_recall:.2f} is not reachable.")
    
    # thresholds are ascending and recall falls as the threshold rises,
    # so the last reachable index is the highest threshold that still hits the target
    idx = reachable[-1]
    
    return{
        "threshold" : threshold[idx],
        "precision" : precision[idx],
        "recall" : recall[idx],
    }
    


def precision_at_recalls(y_true, y_prob, targets: list) -> dict:
    """
    Best precision achievable at each recall target.
    Returns NaN for a target that is not reachable.
    """
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    result = {}
    for target in targets:
        mask = recall >= target
        result[target] = float(precision[mask].max()) if mask.any() else float("nan")
    return result

def evaluate_model(y_true, y_proba, threshold: float = 0.5) -> dict:
    """
    Evaluate fraud probabilities at a fixed threshold.

    Args:
        y_true: True labels (0/1).
        y_proba: Predicted fraud probabilities for the SAME rows as y_true.
        threshold: Probability cutoff above which a transaction is flagged.

    Returns:
        dict with precision, recall, f1, pr_auc and confusion matrix counts.
    """
    y_pred = (np.asarray(y_proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "threshold": float(threshold),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "pr_auc": average_precision_score(y_true, y_proba),
        "tp": int(tp),
        "fn": int(fn),
        "fp": int(fp),
        "tn": int(tn),
    }
