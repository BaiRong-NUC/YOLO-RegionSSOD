"""保留细网格的 P3，同时在较粗网格上计算 P4、P5。"""

import torch
from torch.nn import functional as F
from ultralytics.nn.tasks import DetectionModel

from experiments.p3_detail.content_grid import content_bounds, grid_size, remap_feature


class ScaleBudgetDetector(DetectionModel):
    def predict(self, x, *args, **kwargs):
        if self.native_grid:
            sx, sy, ox, oy = 1, 1, 0, 0
        else:
            x, transform = remap_feature(x, content_bounds(x), 1, 520)
            sx, sy, ox, oy = transform[:4]
        high_h, high_w = x.shape[-2:]
        lh, lw = grid_size(high_h, high_w, 280)
        low_p3 = (lh * 4, lw * 4)
        saved = []
        for layer in self.model:
            if layer.f != -1:
                x = saved[layer.f] if isinstance(layer.f, int) else [x if j == -1 else saved[j] for j in layer.f]
            if layer.i in (5, 17):
                # 两条通往 P4 的下采样支路先回到同一粗网格。
                x = F.interpolate(x, size=low_p3, mode='bilinear', align_corners=False)
            if layer.i == 14:
                # 来自 P4 的上下文直接送回 Backbone 第 4 层所在的细网格。
                x = F.interpolate(x, size=saved[4].shape[-2:], mode='nearest')
            else:
                x = layer(x)
            saved.append(x if layer.i in self.save else None)
        decoded, raw = x
        num_p3 = (high_h // 8) * (high_w // 8)
        # P4 与 P5 共用粗网格坐标，先转换为 P3 坐标，再回到输入画布。
        coarse_scale = decoded.new_tensor([high_w / (32*lw), high_h / (32*lh)] * 2).view(1, 4, 1)
        boxes = torch.cat([decoded[:, :4, :num_p3], decoded[:, :4, num_p3:] * coarse_scale], dim=-1)
        boxes = boxes * decoded.new_tensor([sx, sy, sx, sy]).view(1, 4, 1)
        boxes[:, :2] += decoded.new_tensor([ox, oy]).view(1, 2, 1)
        return torch.cat((boxes, decoded[:, 4:]), dim=1), raw
