"""在原有方形输入内，将填充区占用的网格预算分给真实画面。"""

from functools import lru_cache
from math import ceil

import torch
from torch.nn import functional as F
from ultralytics.nn.tasks import DetectionModel

from experiments.p3_detail.spatial_sampling import attention_sample, restore_boxes


@lru_cache(maxsize=512)
def grid_size(height, width, budget):
    # 以 32×32 输入块计费，优先最大化等比例放大倍数，平局取填充少的形状。
    candidates = [(h, budget // h) for h in range(1, budget + 1)]
    h, w = max(candidates, key=lambda v: (min(v[0]/height, v[1]/width), -v[0]*v[1]))
    scale = min(h / height, w / width)
    return min(h, ceil(scale*height)), min(w, ceil(scale*width))


def input_size(arm, image):
    if arm in ('grid_native', 'mixed_native'):
        budget = 520 if arm == 'mixed_native' else 400
        return tuple(32 * n for n in grid_size(*image.shape[:2], budget))
    return 960 if arm == 'input960' else 640


def content_bounds(image):
    # 推理预处理的填充值为 114。批量输入取真实像素的并集以共用同一网格。
    # GPU 除以 255 和 Python 常量转换为 FP32 可相差一个 ULP。
    valid = ((image - 114 / 255).abs() > .5 / 255).any(dim=(0, 1))
    yy = torch.where(valid.any(dim=1))[0]
    xx = torch.where(valid.any(dim=0))[0]
    if yy.numel() == 0:
        return 0, 0, image.shape[-2], image.shape[-1]
    return torch.stack((yy[0], xx[0], yy[-1]+1, xx[-1]+1)).tolist()


def remap_feature(feature, bounds, stride, budget, strength=0):
    top, left, bottom, right = bounds
    y, x = top // stride, left // stride
    h = (bottom + stride - 1) // stride - y
    w = (right + stride - 1) // stride - x
    nh, nw = grid_size(h, w, budget)
    nh, nw = nh * 32 // stride, nw * 32 // stride
    part = feature[..., y:y+h, x:x+w]
    maps = None
    if strength:
        resized, maps = attention_sample(part, nh, nw, strength)
    else:
        resized = F.interpolate(part, size=(nh, nw), mode='bilinear', align_corners=False)
    return resized, (w / nw, h / nh, x * stride, y * stride, maps, stride)


class ContentGridDetector(DetectionModel):
    def predict(self, x, *args, **kwargs):
        bounds = content_bounds(x)
        budget = x.shape[-2] * x.shape[-1] // 1024
        saved = []
        if self.grid_stage == -1:
            x, transform = remap_feature(x, bounds, 1, budget, self.grid_strength)
        for layer in self.model:
            if layer.f != -1:
                x = saved[layer.f] if isinstance(layer.f, int) else [x if j == -1 else saved[j] for j in layer.f]
            x = layer(x)
            if layer.i == self.grid_stage:
                stride = 2 if self.grid_stage == 0 else 4
                x, transform = remap_feature(x, bounds, stride, budget, self.grid_strength)
            saved.append(x if layer.i in self.save else None)
        decoded, raw = x
        sx, sy, ox, oy, maps, stride = transform
        # 将预测框中心与宽高从矩形网格映回原方形输入，后续 NMS 走统一入口。
        if maps is not None:
            scaled = restore_boxes(decoded[:, :4], maps, stride, (ox, oy))
        else:
            scaled = decoded[:, :4] * decoded.new_tensor([sx, sy, sx, sy]).view(1, 4, 1)
            scaled[:, :2] += decoded.new_tensor([ox, oy]).view(1, 2, 1)
        return torch.cat((scaled, decoded[:, 4:]), dim=1), raw
