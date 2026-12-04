"""原 640 网格的 P3 分类残差，同预算对照逐点信息与局部上下文。"""

import torch
from torch import nn
from torch.nn import functional as F


class ContextClassifier(nn.Module):
    def __init__(self, original, spatial):
        super().__init__()
        self.original = original
        self.spatial = spatial
        self.delta = nn.Conv2d(2 * original.in_channels, original.out_channels, 1)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, x):
        if self.spatial:
            contrast = x - F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
            magnitude = contrast.abs().mean(dim=1, keepdim=True)
            gate = magnitude / (x.abs().mean(dim=1, keepdim=True) + magnitude + 1e-6)
            extra = contrast * gate
        else:
            # 同样通道数和可训练参数，只允许使用单点特征及其非线性变换。
            extra = x.relu()
        return self.original(x) + self.delta(torch.cat((x, extra), dim=1))
