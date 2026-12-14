"""Image-level metrics shared by the test reports."""


def binary_metrics(labels):
    tp = sum(actual and predicted for actual, predicted in labels)
    tn = sum(not actual and not predicted for actual, predicted in labels)
    fp = sum(not actual and predicted for actual, predicted in labels)
    fn = sum(actual and not predicted for actual, predicted in labels)
    return dict(
        accuracy=(tp + tn) / len(labels) if labels else None,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        f1=2 * tp / (2 * tp + fp + fn) if tp + fn else None,
        tp=tp, tn=tn, fp=fp, fn=fn, samples=len(labels),
    )


def roc_metrics(rows):
    ranked = sorted([(r['damage_score'], r['damage_targets'] > 0) for r in rows], reverse=True)
    positives = sum(actual for _, actual in ranked)
    negatives = len(ranked) - positives
    if not positives or not negatives:
        return {'auc': None, 'positives': positives, 'negatives': negatives, 'points': []}
    points = [dict(fpr=0.0, tpr=0.0, threshold=None)]
    tp = fp = 0
    for index, (score, actual) in enumerate(ranked):
        tp += int(actual)
        fp += int(not actual)
        if index == len(ranked) - 1 or ranked[index + 1][0] != score:
            points.append(dict(fpr=fp / negatives, tpr=tp / positives, threshold=score))
    auc = sum((second['fpr'] - first['fpr']) * (second['tpr'] + first['tpr']) / 2
              for first, second in zip(points, points[1:]))
    return {'auc': auc, 'positives': positives, 'negatives': negatives, 'points': points}


def confidence_sweep(rows):
    if not rows:
        return []
    labels_and_scores = [(r['damage_targets'] > 0, r['damage_score']) for r in rows]
    positives = sum(actual for actual, _ in labels_and_scores)
    negatives = len(rows) - positives
    sweep = []
    for step in range(101):
        threshold = step / 100
        metrics = binary_metrics([(actual, score >= threshold) for actual, score in labels_and_scores])
        metrics.pop('samples')
        sweep.append(dict(threshold=threshold, tpr=metrics['recall'], fpr=metrics['fp'] / negatives if negatives else None,
                          **metrics))
    return sweep


def average_precision(labels, scores):
    """Non-interpolated AP (area under the precision/recall step curve)."""
    order = sorted(range(len(labels)), key=lambda index: scores[index], reverse=True)
    positives = sum(bool(label) for label in labels)
    if not positives:
        return None
    tp = fp = 0
    previous_recall = 0.0
    area = 0.0
    index = 0
    while index < len(order):
        score = scores[order[index]]
        while index < len(order) and scores[order[index]] == score:
            tp += int(bool(labels[order[index]]))
            fp += int(not labels[order[index]])
            index += 1
        recall = tp / positives
        precision = tp / (tp + fp)
        area += precision * (recall - previous_recall)
        previous_recall = recall
    return area


def grouped_bootstrap_auc(labels, scores, sources, seed=20261212, replicates=1000):
    """Source-stratified bootstrap CI; repeated rows keep a source together."""
    import numpy as np
    groups = {}
    for index, source in enumerate(sources):
        groups.setdefault(source, []).append(index)
    if not groups:
        return None
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(replicates):
        indices = np.concatenate([
            np.asarray(group)[rng.integers(0, len(group), len(group))]
            for group in groups.values()
        ])
        auc = roc_metrics([{'damage_targets': labels[int(index)], 'damage_score': scores[int(index)]}
                           for index in indices])['auc']
        if auc is not None:
            values.append(auc)
    return np.quantile(values, [0.025, 0.975]).tolist() if values else None
