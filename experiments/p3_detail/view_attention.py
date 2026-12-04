"""检测头网格内对齐同一整图的两个朝向，比较拼接、平均及按置信度加权。"""

import torch
from ultralytics.nn.tasks import DetectionModel


def align_mirror(decoded, levels, width):
    # 同时翻转三个网格的列顺序并把中心横坐标映回原图。
    grids = []
    offset = 0
    for level in levels:
        h, w = level.shape[-2:]
        grid = decoded[..., offset:offset + h*w].unflatten(-1, (h, w))
        grids.append(grid.flip(-1).flatten(-2))
        offset += h*w
    aligned = torch.cat(grids, dim=-1)
    aligned[:, 0] = width - aligned[:, 0]
    return aligned


class ViewDetector(DetectionModel):
    def predict(self, x, *args, **kwargs):
        # 两个朝向共用全部网络参数，一次 batch=2 等于两份视图的骨干计算。
        decoded, raw = super().predict(torch.cat((x, x.flip(-1)), dim=0), *args, **kwargs)
        direct, mirrored = decoded.chunk(2)
        aligned = align_mirror(mirrored, raw['feats'], x.shape[-1])
        if self.view_rule == 'view_concat':
            result = torch.cat((direct, aligned), dim=-1)
        elif self.view_rule == 'view_mean':
            result = (direct + aligned) * .5
        else:
            # 每格比较两个朝向的最高类概率。分数高的一侧在框和分类上均占较大权重。
            strength = direct[:, 4:].amax(dim=1, keepdim=True).square()
            other = aligned[:, 4:].amax(dim=1, keepdim=True).square()
            weight = (strength + 1e-8) / (strength + other + 2e-8)
            result = torch.lerp(aligned, direct, weight)
        return result, raw
