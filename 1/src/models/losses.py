import torch
import torch.nn as nn
import torch.nn.functional as F

class HuberLoss(nn.Module):
    """Huber loss for robust regression"""
    def __init__(self, delta=1.0):
        super(HuberLoss, self).__init__()
        self.delta = delta

    def forward(self, y_pred, y_true):
        residual = torch.abs(y_pred - y_true)
        condition = residual < self.delta
        loss = torch.where(condition, 
                          0.5 * residual ** 2,
                          self.delta * (residual - 0.5 * self.delta))
        return loss.mean()

class FocalMAELoss(nn.Module):
    """Focal MAE loss for focusing on hard examples"""
    def __init__(self, gamma=2.0):
        super(FocalMAELoss, self).__init__()
        self.gamma = gamma

    def forward(self, y_pred, y_true):
        ae = torch.abs(y_pred - y_true)
        weights = torch.pow(ae, self.gamma)
        loss = weights * ae
        return loss.mean()