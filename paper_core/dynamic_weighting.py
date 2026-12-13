import torch
from torch import nn


# 动态加权损失函数：自适应平衡分类、定位、置信度三个分支的损失权重。
# 这里的分支指三项损失，置信度项与分类项共享预测输出。
def dynamic_weighted_loss(cls_loss, box_loss, obj_loss,
                          sigma1, sigma2, sigma3):
    losses = torch.stack((cls_loss, box_loss, obj_loss))
    sigmas = torch.stack((sigma1, sigma2, sigma3))
    if torch.any(sigmas <= 0):
        raise ValueError("sigma must be positive")
    return (losses / (2 * sigmas.square()) + sigmas.log()).sum()


class DynamicWeightedLoss(nn.Module):
    """学习三项损失的 log_sigma，保证对应的标准差为正。"""
    def __init__(self):
        super().__init__()
        self.log_sigma = nn.Parameter(torch.zeros(3))

    def forward(self, cls_loss, box_loss, obj_loss):
        values = torch.stack((cls_loss, box_loss, obj_loss))
        s = self.log_sigma
        return (0.5 * torch.exp(-2 * s) * values + s).sum()
