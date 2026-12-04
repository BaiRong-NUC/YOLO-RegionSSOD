"""冻结检测器，对照 P3 局部对比和浅层网格的空间上下文重采样。"""

import torch
from torch import nn
from torch.nn import functional as F

from experiments.p3_detail.view_attention import ViewDetector
from experiments.p3_detail.content_grid import ContentGridDetector
from experiments.p3_detail.scale_budget import ScaleBudgetDetector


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


def resample_context(x, scale, mode):
    if mode == 'nearest':
        return F.interpolate(x, scale_factor=scale, mode='nearest-exact')
    if mode == 'bicubic':
        return F.interpolate(x, scale_factor=scale, mode='bicubic', align_corners=False).clamp(0, 1)
    mixed = F.interpolate(x, scale_factor=scale, mode='bilinear', align_corners=False)
    if mode == 'bilinear':
        return mixed
    nearest = F.interpolate(x, size=mixed.shape[-2:], mode='nearest-exact')
    # 邻域插值与最近点的相对差异越大，保留最近点响应的权重越高。
    difference = (nearest - mixed).abs().mean(dim=1, keepdim=True)
    gate = difference / (nearest.abs().mean(dim=1, keepdim=True) + difference + 1e-6)
    return mixed + gate * (nearest - mixed)


class DenseSpatialGrid(nn.Module):
    def __init__(self, downsample, mode):
        super().__init__()
        self.downsample = downsample
        self.mode = mode

    def forward(self, x):
        # 输入图像不变，从指定浅层开始让后续网络使用更密的网格。
        return self.downsample(resample_context(x, 1.5, self.mode))


class StemContext(nn.Module):
    def __init__(self, downsample, strength):
        super().__init__()
        self.downsample = downsample
        self.strength = strength

    def forward(self, x):
        # 原分辨率对照，按同一位置周围的平均特征估计纹理强弱。
        mean = F.avg_pool2d(x, 3, stride=1, padding=1, count_include_pad=False)
        residual = x - mean
        difference = residual.abs().mean(dim=1, keepdim=True)
        gate = difference / (mean.abs().mean(dim=1, keepdim=True) + difference + 1e-6)
        return self.downsample(x + self.strength * gate * residual)


class PhaseStem(nn.Module):
    def __init__(self, stem, strength):
        super().__init__()
        self.stem = stem
        self.stem.conv.stride = (1, 1)
        self.strength = strength

    def forward(self, x):
        # 原卷积只取偶数中心，相邻相位共享同一套权重；池化窗口对称以对齐框坐标。
        responses = self.stem(x)
        center = responses[..., ::2, ::2]
        peak = F.max_pool2d(responses, 3, stride=2, padding=1)
        return center + self.strength * (peak - center)


class PhaseDenseStem(nn.Module):
    def __init__(self, stem, mode):
        super().__init__()
        self.stem = stem
        self.stem.conv.stride = (1, 1)
        self.mode = mode

    def forward(self, x):
        # 在丢弃相邻相位前做共享卷积，再把真实相邻响应汇到 3/4 尺寸的特征网格。
        return resample_context(self.stem(x), 0.75, self.mode)


class MixedStem(nn.Module):
    def __init__(self, stem, rule):
        super().__init__()
        self.stem = stem
        self.rule = rule

    def forward(self, x):
        # 同一卷积核在插值图与原生网格各算第一层，后续层只走一次。
        smooth = self.stem(F.interpolate(x, scale_factor=1.5, mode='bilinear', align_corners=False))
        conv = self.stem.conv
        native = F.conv2d(x, conv.weight, conv.bias, 1, conv.padding, conv.dilation, conv.groups)
        if hasattr(self.stem, 'bn'):
            native = self.stem.bn(native)
        detail = resample_context(self.stem.act(native), 0.75, 'bilinear')
        residual = detail - smooth
        if self.rule in ('adaptive', 'contrast'):
            difference = residual.abs().mean(dim=1, keepdim=True)
            weight = difference / (smooth.abs().mean(dim=1, keepdim=True) + difference + 1e-6)
            if self.rule == 'contrast':
                weight = -weight
        else:
            weight = self.rule
        return smooth + weight * residual


class NeighborScores(nn.Module):
    def __init__(self, classifier, rule):
        super().__init__()
        self.classifier = classifier
        self.rule = rule

    def forward(self, features):
        logits = self.classifier(features)
        if self.rule == 'uniform':
            return logits + 0.25
        prob = logits.sigmoid()
        if self.rule == 'global':
            support = prob.amax(dim=(2, 3), keepdim=True)
        else:
            # 9×9 方环排除中心 3×3，减少同一物体紧邻网格的重复响应。
            h, w = logits.shape[-2:]
            nearby = F.pad(F.max_pool2d(prob, 3, 1, 1), (3, 3, 3, 3))
            support = torch.zeros_like(prob)
            for y, x in ((0, 0), (0, 3), (0, 6), (3, 0), (3, 6), (6, 0), (6, 3), (6, 6)):
                support = torch.maximum(support, nearby[..., y:y+h, x:x+w])
        if self.rule == 'competition':
            # 邻域中已有强响应时，减小对中心候选的提升；偏置固定于开发阶段。
            return logits + 0.4 - 0.7 * support
        return logits + (support - 0.15)


CONTRAST = {'fine025': ('fine', 0.25), 'fine050': ('fine', 0.50), 'coarse025': ('coarse', 0.25)}
NATIVE = {'native_sharp': (1, StemContext, 0.5), 'native_soft': (1, StemContext, -0.5),
          'phase025': (0, PhaseStem, 0.25), 'phase050': (0, PhaseStem, 0.5)}
DENSE = {'upsample640': (0, DenseSpatialGrid, 'bilinear'),
         'bicubic640': (0, DenseSpatialGrid, 'bicubic'), 'mix_contrast': (0, MixedStem, 'contrast'),
         'mix_neg025': (0, MixedStem, -0.25),
         'mix025': (0, MixedStem, 0.25), 'mix050': (0, MixedStem, 0.5), 'mixgate': (0, MixedStem, 'adaptive'),
         'dense': (3, DenseSpatialGrid, 'bilinear'), 'dense_edge': (3, DenseSpatialGrid, 'edge'),
         'dense_nearest': (3, DenseSpatialGrid, 'nearest'), 'stem_dense': (1, DenseSpatialGrid, 'bilinear'),
         'stem_edge': (1, DenseSpatialGrid, 'edge'), 'stem_nearest': (1, DenseSpatialGrid, 'nearest'),
         'phase_dense': (0, PhaseDenseStem, 'bilinear'), 'phase_edge': (0, PhaseDenseStem, 'edge')}
SCORE_CONTEXT = {'score_uniform': 'uniform', 'score_global': 'global', 'score_ring': 'ring',
                 'score_compete': 'competition'}
VIEWS = ('view_concat', 'view_mean', 'view_weighted')
CONTENT_GRID = {'grid_input': (-1, 0), 'grid_stem': (0, 0), 'grid_p2': (2, 0),
                'attn_input': (-1, .5), 'attn_stem': (0, .5)}
CONTEXT = ('original', 'input960', 'grid_native', 'mixed_input', 'mixed_native',
           *CONTRAST, *NATIVE, *DENSE, *SCORE_CONTEXT, *VIEWS, *CONTENT_GRID)


def apply_context(model, arm):
    if arm in ('original', 'input960', 'grid_native'):
        return
    layers = model.model
    if len(layers) != 24 or layers[15].f != [-1, 4] or type(layers[15]).__name__ != 'Concat':
        raise ValueError('上下文实验需要原 YOLO11s 第 15 层拼接')
    if arm in VIEWS:
        model.__class__ = ViewDetector
        model.view_rule = arm
        return
    if arm in CONTENT_GRID:
        model.__class__ = ContentGridDetector
        model.grid_stage, model.grid_strength = CONTENT_GRID[arm]
        return
    if arm in ('mixed_input', 'mixed_native'):
        model.__class__ = ScaleBudgetDetector
        model.native_grid = arm == 'mixed_native'
        return
    if arm in SCORE_CONTEXT:
        classifier = layers[-1].cv3[0]
        classifier[-1] = NeighborScores(classifier[-1], SCORE_CONTEXT[arm])
        return
    if arm in CONTRAST:
        index = 15
        source, strength = CONTRAST[arm]
        replacement = ContextConcat(strength, source)
    else:
        index, wrapper, option = (DENSE if arm in DENSE else NATIVE)[arm]
        replacement = wrapper(layers[index], option)
    replacement.i, replacement.f, replacement.type = index, layers[index].f, type(replacement).__name__
    layers[index] = replacement
    if arm in DENSE:
        head = layers[23]
        # 输入坐标系仍为 640；仅预测网格变密。清除原权重可能缓存的锚点。
        head.stride = head.stride / 1.5
        head.shape = None
