import torch


def _kmeans(centers, scores, k, max_iter):
    n = len(centers)
    k = min(int(k), n)
    if k < 1:
        raise ValueError("num_clusters must be positive")
    # 先选最高置信度框，再按最远距离补充初始中心。
    chosen = [int(scores.argmax())]
    while len(chosen) < k:
        distance = torch.cdist(
            centers, centers[chosen],
            compute_mode='donot_use_mm_for_euclid_dist').square().amin(1)
        distance[chosen] = -1
        chosen.append(int(distance.argmax()))
    means = centers[chosen].clone()
    labels = torch.full((n,), -1, dtype=torch.long, device=centers.device)
    for _ in range(max_iter):
        new_labels = torch.cdist(
            centers, means,
            compute_mode='donot_use_mm_for_euclid_dist').argmin(1)
        if torch.equal(new_labels, labels):
            break
        labels = new_labels
        for j in range(k):
            selected = centers[labels == j]
            if len(selected):
                means[j] = selected.mean(0)
    return labels


def _iou(box, boxes):
    lo = torch.maximum(box[:2], boxes[:, :2])
    hi = torch.minimum(box[2:], boxes[:, 2:])
    inter = (hi - lo).clamp(min=0).prod(1)
    area1 = (box[2:] - box[:2]).clamp(min=0).prod()
    area2 = (boxes[:, 2:] - boxes[:, :2]).clamp(min=0).prod(1)
    return inter / (area1 + area2 - inter).clamp(min=1e-12)


@torch.no_grad()
def kmnms(boxes, scores, classes, num_clusters, iou_threshold, max_iter=50):
    """输入 xyxy 坐标、置信度和类别，返回融合框、分数和类别。
    类别分别处理；簇内仅融合与当前高分种子框重叠的候选框。
    融合后的分数取组内最高置信度。
    """
    if not 0 <= iou_threshold <= 1 or max_iter < 1:
        raise ValueError("invalid threshold or max_iter")
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError("boxes must have shape (N,4)")
    if len(scores) != len(boxes) or len(classes) != len(boxes):
        raise ValueError("input lengths must match")
    if not torch.isfinite(boxes).all() or not torch.isfinite(scores).all():
        raise ValueError("inputs must be finite")
    if torch.any(scores < 0) or torch.any(boxes[:, 2:] < boxes[:, :2]):
        raise ValueError("invalid scores or box coordinates")
    outputs = []
    for category in classes.unique(sorted=True):
        ids = torch.where(classes == category)[0]
        centers = (boxes[ids, :2] + boxes[ids, 2:]) / 2
        labels = _kmeans(centers, scores[ids], num_clusters, max_iter)
        for cluster in labels.unique(sorted=True):
            active = ids[labels == cluster]
            while len(active):
                seed = active[scores[active].argmax()]
                mask = _iou(boxes[seed], boxes[active]) >= iou_threshold
                mask |= active == seed
                group = active[mask]
                weights = scores[group]
                if weights.sum() <= 0:
                    weights = torch.ones_like(weights)
                fused = (boxes[group] * weights[:, None]).sum(0) / weights.sum()
                outputs.append((fused, scores[group].max(), category))
                active = active[~mask]
    if not outputs:
        return boxes.clone(), scores.clone(), classes.clone()
    out_boxes = torch.stack([x[0] for x in outputs])
    out_scores = torch.stack([x[1] for x in outputs])
    out_classes = torch.stack([x[2] for x in outputs])
    order = out_scores.argsort(descending=True, stable=True)
    return out_boxes[order], out_scores[order], out_classes[order]
