"""在 YOLO11s 第 23 层增设步长 4 的检测分支，复用原三层的解码与 NMS。"""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.nn.modules import Detect


class FineDetect(Detect):
    coarse_grid = False

    def forward(self, features):
        p3, p4, p5, p2 = features
        if self.coarse_grid:
            # 第三组在原步长 8 上增设同参数支路，控制新增训练标注和容量。
            p2 = F.avg_pool2d(p2, 2)
        elif self.pool_detail:
            # 对照保留相同通道、投影和预测位置，只消去每个 2×2 单元内部的位置差异。
            p2 = F.interpolate(F.avg_pool2d(p2, 2), size=p2.shape[-2:], mode='nearest')
        fine = F.interpolate(p3, size=p2.shape[-2:], mode='bilinear', align_corners=False)
        return super().forward([p3, p4, p5, fine + self.detail(p2)])


def install_fine_head(model, pool_detail, coarse_grid=False):
    head = model.model[-1]
    if type(head) is not Detect or head.f != [16, 19, 22] or head.stride.tolist() != [8, 16, 32]:
        raise ValueError('实验需要原版 YOLO11s 的三尺度 Detect')
    in_channels = model.model[2].cv2.conv.out_channels
    out_channels = head.cv2[0][0].conv.in_channels
    head.__class__ = FineDetect
    head.pool_detail = pool_detail
    head.coarse_grid = coarse_grid
    head.detail = nn.Conv2d(in_channels, out_channels, 1, bias=False)
    # 两组从完全相同的细网格预测开始，仅新增支路参与更新。
    nn.init.zeros_(head.detail.weight)
    head.cv2.append(deepcopy(head.cv2[0]))
    head.cv3.append(deepcopy(head.cv3[0]))
    head.nl += 1
    head.f = [*head.f, 2]
    model.save = sorted(set(model.save) | {2})
    head.stride = torch.cat((head.stride, head.stride.new_tensor([8 if coarse_grid else 4])))
    model.stride = head.stride
    head.shape = None
    return model
