"""按真实画面的空间纹理分配网格，并把非均匀网格中的框映回原坐标。"""

import torch
from torch.nn import functional as F


def axis_map(profile, length, strength):
    profile = F.avg_pool1d(profile[None, None], 15, 1, 7, count_include_pad=False).flatten()
    relative = ((profile + 1e-5) / (profile.mean() + 1e-5)).clamp(.5, 2)
    mass = 1 + strength * (relative - 1)
    cumulative = F.pad(mass.cumsum(0), (1, 0))
    # 目标的每个半像素对应等量质量，同时保留边界点以便精确映回检测框。
    positions = torch.linspace(0, 1, 2 * length + 1, device=profile.device) * cumulative[-1]
    start = (torch.searchsorted(cumulative.contiguous(), positions) - 1).clamp(0, len(profile) - 1)
    return start + (positions - cumulative[start]) / mass[start]


def attention_sample(feature, height, width, strength):
    local = F.avg_pool2d(feature, 5, 1, 2, count_include_pad=False)
    energy = (feature - local).abs().mean(dim=(0, 1)).float()
    yy = axis_map(energy.mean(dim=1), height, strength)
    xx = axis_map(energy.mean(dim=0), width, strength)
    y, x = torch.meshgrid(2 * yy[1::2] / feature.shape[-2] - 1,
                          2 * xx[1::2] / feature.shape[-1] - 1, indexing='ij')
    grid = torch.stack((x, y), dim=-1).expand(feature.shape[0], -1, -1, -1).to(feature.dtype)
    return F.grid_sample(feature, grid, align_corners=False, padding_mode='border'), (xx, yy)


def lookup(coordinates, mapping, stride, offset):
    # 对图外预测框延续边界段斜率，与默认线性映射的行为一致。
    position = coordinates * (2 / stride)
    segment = position.floor().long().clamp(0, len(mapping) - 2)
    source = mapping[segment] + (position - segment) * (mapping[segment + 1] - mapping[segment])
    return source * stride + offset


def restore_boxes(boxes, maps, stride, offset):
    center, wh = boxes.split(2, dim=1)
    lo, hi = center - wh / 2, center + wh / 2
    edges = []
    for j in range(2):
        edges.append((lookup(lo[:, j], maps[j], stride, offset[j]),
                      lookup(hi[:, j], maps[j], stride, offset[j])))
    return torch.stack(((edges[0][0] + edges[0][1]) / 2, (edges[1][0] + edges[1][1]) / 2,
                        edges[0][1] - edges[0][0], edges[1][1] - edges[1][0]), dim=1)
