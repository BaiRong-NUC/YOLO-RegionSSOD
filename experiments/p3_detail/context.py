"""冻结检测器，对照 P3 局部对比和浅层网格的空间上下文重采样。"""

import torch
from torch import nn
from torch.nn import functional as F


class ContextConcat(nn.Module):
    def __init__(self, strength, source):
        super().__init__()
        self.strength = strength
        self.source = source

    def forward(self, inputs):
        coarse, fine = inputs
        # 无填充计数，边界常量区域与内部常量区域的差分都为零。
        feature = fine if self.source == 'fine' else coarse
        surround = F.avg_pool2d(feature, 3, stride=1, padding=1, count_include_pad=False)
        enhanced = feature + self.strength * (feature - surround)
        return torch.cat((coarse, enhanced) if self.source == 'fine' else (enhanced, fine), dim=1)


class DenseSpatialGrid(nn.Module):
    def __init__(self, downsample, mode):
        super().__init__()
        self.downsample = downsample
        self.mode = mode

    def forward(self, x):
        # 输入图像不变，从指定浅层开始让后续网络使用更密的网格。
        if self.mode == 'nearest':
            return self.downsample(F.interpolate(x, scale_factor=1.5, mode='nearest-exact'))
        dense = F.interpolate(x, scale_factor=1.5, mode='bilinear', align_corners=False)
        if self.mode == 'edge':
            closest = F.interpolate(x, size=dense.shape[-2:], mode='nearest-exact')
            difference = (closest - dense).abs().mean(dim=1, keepdim=True)
            magnitude = closest.abs().mean(dim=1, keepdim=True)
            gate = difference / (magnitude + difference + 1e-6)
            dense = dense + gate * (closest - dense)
        return self.downsample(dense)


CONTEXT = {'original': None, 'fine025': ('fine', 0.25), 'fine050': ('fine', 0.50),
           'coarse025': ('coarse', 0.25), 'dense': None, 'dense_edge': None, 'dense_nearest': None,
           'stem_dense': None, 'stem_edge': None, 'stem_nearest': None, 'input960': None}


def apply_context(model, arm):
    if arm in ('original', 'input960'):
        return
    layer = model.model[15]
    if len(model.model) != 24 or layer.f != [-1, 4] or type(layer).__name__ != 'Concat':
        raise ValueError('上下文实验需要原 YOLO11s 第 15 层拼接')
    if CONTEXT[arm] is None:
        index = 1 if arm.startswith('stem') else 3
        conv = model.model[index]
        mode = 'edge' if arm.endswith('edge') else 'nearest' if arm.endswith('nearest') else 'bilinear'
        replacement = DenseSpatialGrid(conv, mode)
        replacement.i, replacement.f, replacement.type = conv.i, conv.f, 'DenseSpatialGrid'
        model.model[index] = replacement
        head = model.model[23]
        # 输入坐标系仍为 640；仅预测网格变密。清除原权重可能缓存的锚点。
        head.stride = head.stride / 1.5
        head.shape = None
        return
    source, strength = CONTEXT[arm]
    replacement = ContextConcat(strength, source)
    replacement.i, replacement.f, replacement.type = layer.i, layer.f, 'ContextConcat'
    model.model[15] = replacement
