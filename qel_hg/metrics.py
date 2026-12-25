"""External evaluation only. Labels and exclusion sets never reach the model."""
import numpy as np
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score, precision_recall_curve, auc,
    f1_score, matthews_corrcoef, precision_score, recall_score, confusion_matrix, brier_score_loss)


def binary_metrics(labels, scores, threshold=.5):
    y, p = np.asarray(labels), np.asarray(scores)
    precision, recall, _ = precision_recall_curve(y, p)
    pred = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {'AUC': float(roc_auc_score(y, p)) if np.unique(y).size == 2 else None,
            'AUPR_AP': float(average_precision_score(y, p)) if y.sum() else None,
            'AUCPR': float(auc(recall, precision)) if y.sum() else None,
            'ACC': float(accuracy_score(y, pred)), 'F1': float(f1_score(y, pred, zero_division=0)),
            'MCC': float(matthews_corrcoef(y, pred)), 'Precision': float(precision_score(y, pred, zero_division=0)),
            'Recall': float(recall_score(y, pred, zero_division=0)), 'Specificity': float(tn / max(tn + fp, 1)),
            'Brier': float(brier_score_loss(y, p)), 'threshold': float(threshold),
            'positive': int(y.sum()), 'negative': int((y == 0).sum())}


def validation_threshold(labels, scores):
    """Maximize validation F1; ties favor threshold closest to .5."""
    candidates = np.unique(np.concatenate([[.5], scores]))
    best = max(candidates, key=lambda x: (f1_score(labels, scores >= x, zero_division=0), -abs(x - .5)))
    return float(best)

def best_f1_threshold(labels, scores):
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.shape != scores.shape or labels.ndim != 1 or not len(labels):
        raise ValueError('Expected aligned nonempty validation labels and scores')
    if not np.isfinite(scores).all() or not np.isin(labels, [0, 1]).all() or labels.sum() == 0:
        raise ValueError('Invalid validation labels or scores')
    order = np.argsort(-scores, kind='stable')
    ordered_scores = scores[order]
    ends = np.concatenate((np.flatnonzero(ordered_scores[:-1] != ordered_scores[1:]), [len(scores) - 1]))
    true_positives = np.cumsum(labels[order])[ends]
    f1 = 2 * true_positives / (ends + 1 + labels.sum())
    candidates = np.concatenate((ordered_scores[ends], [0.5]))
    at_half = scores >= 0.5
    half_f1 = 2 * labels[at_half].sum() / (at_half.sum() + labels.sum())
    values = np.concatenate((f1, [half_f1]))
    best = np.flatnonzero(values == values.max())
    return float(candidates[best[np.argmin(np.abs(candidates[best] - 0.5))]])

def expected_ranking(scores, cutoffs=(1, 2, 3, 5)):
    scores = np.asarray(scores)
    if scores.ndim != 2 or scores.shape[1] != 30 or not np.isfinite(scores).all():
        raise ValueError('Ranking scores must be finite [N,30]')
    positive = scores[:, :1]
    greater = (scores > positive).sum(1)
    equal = (scores == positive).sum(1)
    result = {}
    for cutoff in cutoffs:
        available = np.clip(cutoff - greater, 0, equal)
        result[f'Hit@{cutoff}'] = float(np.mean(available / equal))
        discounts = np.zeros(len(scores), dtype=np.float64)
        for position in range(1, cutoff + 1):
            discounts += ((greater < position) & (position <= greater + equal)) / np.log2(position + 1)
        result[f'NDCG@{cutoff}'] = float(np.mean(discounts / equal))
    return result

