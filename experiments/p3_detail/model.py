"""复用 YOLO11s 原有层号，只替换第 15 层的无参数拼接。"""

import torch
from torch import nn
from ultralytics.nn.modules import Conv


class CoordinateAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(8, channels // 32)
        self.encode = nn.Sequential(nn.Conv2d(channels, hidden, 1), nn.BatchNorm2d(hidden), nn.Hardswish())
        self.height = nn.Conv2d(hidden, channels, 1)
        self.width = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        # 两个方向分别池化，保留行、列位置后共享一次编码。
        h, w = x.shape[-2:]
        axes = torch.cat((x.mean(3, keepdim=True), x.mean(2, keepdim=True).transpose(2, 3)), dim=2)
        row, col = self.encode(axes).split((h, w), dim=2)
        return x * self.height(row).sigmoid() * self.width(col.transpose(2, 3)).sigmoid()


class DetailConcat(nn.Module):
    def __init__(self, arm, p2_channels, fusion_channels):
        super().__init__()
        self.arm = arm
        self.channel_step = fusion_channels // p2_channels
        self.project = nn.Sequential(
            Conv(p2_channels, p2_channels, 3, 1 if arm == 'D' else 2, g=p2_channels),
            Conv(p2_channels, fusion_channels, 1),
        )
        self.attention = CoordinateAttention(fusion_channels) if arm == 'C' else nn.Identity()
        self.scale = nn.Parameter(torch.zeros(1))

    def forward(self, inputs):
        fused = torch.cat(inputs[:2], dim=1)
        # D 从原拼接的两路中等距取通道，匹配 B 的卷积参数量与输出网格计算量。
        detail = fused[:, ::self.channel_step] if self.arm == 'D' else inputs[2]
        return fused + self.scale * self.attention(self.project(detail))


def install_branch(model, arm):
    if arm == 'A':
        return model
    layers = model.model
    if arm not in ('B', 'C', 'D') or len(layers) != 24 or layers[15].f != [-1, 4] or layers[23].f != [16, 19, 22]:
        raise ValueError('需要原版 YOLO11s 第 15 层拼接与三尺度检测头')
    p2_channels = layers[2].cv2.conv.out_channels
    fusion_channels = layers[16].cv1.conv.in_channels
    if (p2_channels, fusion_channels) != (128, 512):
        raise ValueError('仅支持 YOLO11s 的 128 通道 P2 与 512 通道拼接特征')
    branch = DetailConcat(arm, p2_channels, fusion_channels)
    branch.i, branch.type = 15, 'DetailConcat-' + arm
    branch.f = [-1, 4] if arm == 'D' else [-1, 4, 2]
    branch.np = sum(p.numel() for p in branch.parameters())
    layers[15] = branch
    if arm != 'D':
        model.save = sorted(set(model.save) | {2})
    return model
