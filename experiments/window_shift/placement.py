"""固定逐图裁片预算，用整图分类响应选择窗口落点。"""

from itertools import product

import numpy as np


FIRST_ROUND = ('guided', 'random_shift', 'heat_sum', 'edge_cover')
PROTECTION_ROUND = ('guided', 'edge_cover', 'protected_shift')
ARMS = (*FIRST_ROUND, 'protected_shift')


def candidates(window, width, height):
    left, top, right, bottom = window
    w, h = right - left, bottom - top
    dx, dy = max(1, round(w / 8)), max(1, round(h / 8))
    moves = [(0, 0), (-dx, 0), (dx, 0), (0, -dy), (0, dy)]
    options = []
    for x, y in moves:
        # 移动左上角并保持宽高，避免直接截断越界框造成缩放倍率变化。
        x = min(max(0, left + x), width - w)
        y = min(max(0, top + y), height - h)
        candidate = (x, y, x + w, y + h)
        if candidate not in options:
            options.append(candidate)
    return options


def fully_covered(boxes, window):
    """一个粗检框必须完整落入同一个窗口。"""
    l, t, r, b = window
    return (boxes[:, 0] >= l) & (boxes[:, 1] >= t) & (boxes[:, 2] <= r) & (boxes[:, 3] <= b)


def choose(windows, heat, width, height, arm, seed=0, *, coarse_boxes=None, reward=0.0):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm == 'guided' or not windows:
        return list(windows)
    options = [candidates(window, width, height) for window in windows]
    if arm == 'random_shift':
        rng = np.random.default_rng(seed)
        return [group[rng.integers(len(group))] for group in options]

    # 仅用去除补边后的热图网格中心。两种打分对重叠位置均只记一次。
    rows, cols = heat.shape
    x = (np.arange(cols) + 0.5) * width / cols
    y = ((np.arange(rows) + 0.5) * height / rows)[:, None]
    maps = {}
    footprints = {}
    contained = {}
    protect = arm == 'protected_shift'
    if protect:
        if coarse_boxes is None:
            raise ValueError('保护规则需要本图的整图粗检结果')
        areas = (coarse_boxes[:, 2] - coarse_boxes[:, 0]) * (coarse_boxes[:, 3] - coarse_boxes[:, 1])
        small_boxes = coarse_boxes[(areas <= 32**2) & (coarse_boxes[:, 4] >= 0.10)]
    for group in options:
        for window in group:
            l, t, r, b = window
            if protect:
                footprints[window] = (l <= x) & (x < r) & (t <= y) & (y < b)
                contained[window] = fully_covered(small_boxes, window)
            if arm == 'heat_sum':
                maps[window] = (l <= x) & (x < r) & (t <= y) & (y < b)
            else:
                # 窗口外为零，从边缘向中心线性增加；分别按该轴半边长归一化。
                horizontal = np.minimum(x - l, r - x) * (2 / (r - l))
                vertical = np.minimum(y - t, b - y) * (2 / (b - t))
                maps[window] = np.maximum(0, np.minimum(horizontal, vertical))

    if protect:
        original_area = np.logical_or.reduce([footprints[w] for w in windows])
        original_boxes = np.logical_or.reduce([contained[w] for w in windows])

    def score(combination):
        coverage = np.maximum.reduce([maps[window] for window in combination])
        value = np.sum(heat * coverage, dtype=np.float64)
        if protect:
            # 保护所有原本有完整裁片的可信小框；由另一个窗口接手也允许。
            retained = np.logical_or.reduce([contained[w] for w in combination])
            if np.any(original_boxes & ~retained):
                return -np.inf
            # 粗检可能漏框；对完全滑出所有裁片的热图响应再施加单位权重惩罚。
            new_area = np.logical_or.reduce([footprints[w] for w in combination])
            value -= np.sum(heat, where=original_area & ~new_area, dtype=np.float64)
            if reward:
                # 按整图预测框取并集，换窗接手和两窗重复覆盖都不重复奖励。
                value += reward * np.count_nonzero(retained & ~original_boxes)
        return value

    # 原位排在首位；零响应或整组同分时优先保留原位。
    return list(max(product(*options), key=score))
