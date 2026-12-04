"""在 Detect 解码后、NMS 前按候选特征修正类别概率和框。"""

import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.nn.modules.head import Detect


def anchor_features(decoded, levels, spatial):
    boxes, prob = decoded[:, :4], decoded[:, 4:]
    height, width = levels[0].shape[-2:]
    size = boxes.new_tensor([width * 8, height * 8]).view(1, 2, 1)
    parts = [torch.logit(prob.clamp(1e-6, 1 - 1e-6)).clamp(-12, 6) / 6,
             boxes[:, :2] / size, (boxes[:, 2:].clamp_min(1) / 32).log() / 3]
    if spatial:
        # 在各预测层自身的二维网格内池化，边界的分母只算实际网格。
        near, offset = [], 0
        for level in levels:
            h, w = level.shape[-2:]
            grid = prob[..., offset:offset + h*w].reshape(prob.shape[0], prob.shape[1], h, w)
            near.append(F.avg_pool2d(grid, 7, 1, 3, count_include_pad=False).flatten(2))
            offset += h*w
        parts.extend([torch.cat(near, dim=2).sqrt(), prob.amax(dim=2, keepdim=True).expand_as(prob)])
    else:
        parts.extend([prob.sqrt(), prob])
    return torch.cat(parts, dim=1).transpose(1, 2)


class QualityAdapter(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(classes * 3 + 4, 64), nn.SiLU(), nn.Linear(64, classes + 4))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, features):
        return self.layers(features)


def adjusted_boxes(boxes, change):
    # 中心位移按候选宽高归一化，对宽高使用受限的对数修正。
    center, wh = boxes.split(2, dim=-1)
    return torch.cat([center + wh * .4 * change[..., :2].tanh(),
                      wh * (.55 * change[..., 2:4].tanh()).exp()], dim=-1)


class ContextQualityDetect(Detect):
    def _inference(self, x):
        decoded = super()._inference(x)
        features = anchor_features(decoded, x['feats'], self.spatial)
        change = self.adapter(features)
        boxes = adjusted_boxes(decoded[:, :4].transpose(1, 2), change).transpose(1, 2)
        scores = (x['scores'] + 3 * change[..., 4:].transpose(1, 2).tanh()).sigmoid()
        return torch.cat([boxes, scores], dim=1)
