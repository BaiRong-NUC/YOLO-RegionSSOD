import numpy as np
import torch

from experiments.crop_review.evaluate import choose_one, fuse


def test_rescue_checks_class_overlap_and_confidence():
    # 高分同类已确认的小框应让位于局部，异类或低于工作点的预测不构成确认。
    coarse = torch.tensor([[0, 0, 9, 9, .6, 0], [10, 0, 19, 9, .7, 0], [20, 0, 29, 9, .6, 0]])
    tile = torch.tensor([[0, 0, 9, 9, .8, 0], [10, 0, 19, 9, .7, 1], [20, 0, 29, 9, .2, 0]])
    win = [(0, 0, 40, 40)]
    assert len(fuse(coarse, win, [tile], 'guided')) == 3
    result = fuse(coarse, win, [tile], 'rescue')
    assert len(result) == 5
    assert len(fuse(coarse, [], [], 'rescue')) == 3
    assert len(fuse(coarse, win, [tile[:0]], 'rescue')) == 3


def test_weak_density_uses_same_budget():
    # 大量已确认目标与少量低置信小目标分居两个等面积窗口。
    boxes = np.array([[0, 0, 8, 8, .9, 0], [10, 0, 18, 8, .6, 0], [40, 5, 48, 13, .12, 1]])
    wins = [(0, 0, 32, 32), (32, 0, 64, 32)]
    assert choose_one(boxes, wins, 'one_density', 0) == [0]
    assert choose_one(boxes, wins, 'one_weak', 0) == [1]
    assert choose_one(boxes, [], 'one_weak', 0) == []
    assert choose_one(boxes, wins[:1], 'one_weak', 0) == [0]
