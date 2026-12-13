"""检测损失计算（2026-12-07 补充实现）。

Lobj 由类别分数计算前景概率，以 TaskAlignedAssigner 的前景掩码为监督信号。
Lbox 为 CIoU 损失和 DFL 分别乘以各自增益后的和。
"""
import torch
import torch.nn.functional as F
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.tal import make_anchors


def objectness_auxiliary_loss(class_logits, foreground_mask):
    # 用 float32 在对数空间累加各类别的背景对数概率。
    log_background = F.logsigmoid(-class_logits.float()).sum(-1)
    probability = (-torch.expm1(log_background)).clamp(1e-7, 1-1e-7)
    targets = foreground_mask.to(probability.dtype)
    return F.binary_cross_entropy(probability, targets, reduction='mean')


class ObjAuxDynamicLoss(v8DetectionLoss):
    def __init__(self, model):
        super().__init__(model)
        self.weighting = model.dynamic_weighting

    def __call__(self, preds, batch):
        feats = preds[1] if isinstance(preds, tuple) else preds
        batch_size = feats[0].shape[0]
        pred_distri, pred_scores = torch.cat(
            [xi.view(batch_size, self.no, -1) for xi in feats], 2
        ).split((self.reg_max*4, self.nc), 1)
        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()
        dtype = pred_scores.dtype
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype)*self.stride[0]
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)
        targets = torch.cat((batch['batch_idx'].view(-1, 1), batch['cls'].view(-1, 1), batch['bboxes']), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0)
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)
        _, target_bboxes, target_scores, foreground_mask, _ = self.assigner(
            pred_scores.detach().sigmoid(), (pred_bboxes.detach()*stride_tensor).type(gt_bboxes.dtype),
            anchor_points*stride_tensor, gt_labels, gt_bboxes, mask_gt)
        normalization = target_scores.sum().clamp_min(1)
        cls = self.bce(pred_scores, target_scores.to(dtype)).sum()/normalization*self.hyp.cls
        box = pred_distri.sum()*0
        dfl = pred_distri.sum()*0
        if foreground_mask.any():
            raw_box, raw_dfl = self.bbox_loss(pred_distri, pred_bboxes, anchor_points,
                target_bboxes/stride_tensor, target_scores, normalization, foreground_mask)
            box, dfl = raw_box*self.hyp.box, raw_dfl*self.hyp.dfl
        obj = objectness_auxiliary_loss(pred_scores, foreground_mask)
        # 记录 Lobj 对分类输出的梯度范数。
        if torch.is_grad_enabled():
            gradient = torch.autograd.grad(obj, pred_scores, retain_graph=True)[0]
            self.obj_gradient_norm = gradient.detach().norm().item()
        self.foreground_count = int(foreground_mask.sum())
        self.components = torch.stack((cls, box+dfl, obj))
        total = self.weighting(cls, box+dfl, obj)*batch_size
        return total, self.components.detach()
