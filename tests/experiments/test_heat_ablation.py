from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ultralytics.models.yolo.detect import DetectionPredictor

from experiments.window_shift.heat_ablation import DualPredictor, match_budget, select_heat
from experiments.window_shift import heat_ablation


def test_fine_head_heat_order_and_padding(monkeypatch):
    # 32 方形输入对应 4×4、2×2、1×1 和末尾的 8×8 四个尺度。
    monkeypatch.setattr(DetectionPredictor, 'postprocess', lambda *args: None)
    predictor = DualPredictor.__new__(DualPredictor)
    scores = torch.zeros(1, 6, 85)
    scores[0, 4, :16] = torch.arange(16)
    scores[0, 5, 16:21] = 100
    scores[0, 5, 21:] = torch.arange(64)
    predictor.postprocess((scores,), torch.zeros(1, 3, 32, 32), [np.zeros((16, 32, 3))])
    np.testing.assert_array_equal(predictor.heat, np.arange(4, 12).reshape(2, 4))
    np.testing.assert_array_equal(predictor.p2, np.arange(16, 48).reshape(4, 8))
    # 裁片必须来自三尺度预测，也不能覆盖整图的两张热图。
    predictor.capture = False
    predictor.postprocess((scores[..., :21],), torch.zeros(1, 3, 32, 32), [np.zeros((32, 32, 3))])
    np.testing.assert_array_equal(predictor.heat, np.arange(4, 12).reshape(2, 4))
    np.testing.assert_array_equal(predictor.p2, np.arange(16, 48).reshape(4, 8))
    with pytest.raises(ValueError, match='共享裁片'):
        predictor.postprocess((scores,), torch.zeros(1, 3, 32, 32), [np.zeros((32, 32, 3))])


def test_heat_interpolation_and_fusion():
    p3 = np.array([[0, 1]], dtype=np.float32)
    p2 = np.full((2, 4), 0.5, dtype=np.float32)
    np.testing.assert_allclose(select_heat('maximum', p3, p2), [[.5, .5, .75, 1]] * 2)
    np.testing.assert_allclose(select_heat('mean', p3, p2), [[.25, .375, .625, .75]] * 2)


def test_window_budget_at_edge_and_missing_proposal():
    # 第一窗在右上角贴边，第二窗缺候选时从原位开始平移。
    reference = [(5, 5, 26, 25), (40, 40, 60, 64)]
    assert match_budget(reference, reference, 100, 80) == reference
    assert match_budget(reference, [(90, 0, 100, 8)], 100, 80) == [(79, 0, 100, 20), reference[1]]


def test_full_p2_uses_only_its_own_windows(monkeypatch):
    # P2 只有一扇窗，P3 有两扇且尺寸不同。全 P2 不应补窗或套用 P3 宽高。
    maps = SimpleNamespace(heat=np.zeros((4, 4)), p2=np.zeros((8, 8)))
    calls = []

    def cluster(heat, width, height):
        calls.append(heat.shape)
        if heat is maps.p2:
            return [(10, 20, 40, 60)]
        return [(0, 0, 20, 20), (50, 50, 70, 70)]

    monkeypatch.setattr(heat_ablation, 'cluster_windows', cluster)
    detector = SimpleNamespace(model=SimpleNamespace(predictor=maps),
                               forward=lambda image, capture=False: torch.empty(0, 6))
    image = np.zeros((100, 100, 3))
    _, windows, _, _ = heat_ablation.predict(image, 'full_p2', detector, detector)
    assert calls == [(8, 8)]
    assert windows == [(10, 20, 40, 60)]


def test_fusion_preserves_unsupported_box_with_identical_windows(monkeypatch):
    # 裁片漏掉窗内小框时，只有选择性融合会保留它，两组仍使用同一扇窗。
    maps = SimpleNamespace(heat=np.zeros((4, 4)), p2=np.zeros((8, 8)))
    monkeypatch.setattr(heat_ablation, 'cluster_windows', lambda *args: [(10, 20, 40, 60)])
    box = torch.tensor([[20., 30., 25., 40., .5, 0.]])
    detector = SimpleNamespace(model=SimpleNamespace(predictor=maps),
                               forward=lambda image, capture=False: box if capture else box[:0])
    image = np.zeros((100, 100, 3))
    args = (image, 'full_p2', detector, detector)
    direct, original, _, _ = heat_ablation.predict(*args, reward=2)
    rescued, windows, _, _ = heat_ablation.predict(*args, reward=2, fusion='rescue')
    assert windows == original
    assert len(direct) == 0
    np.testing.assert_array_equal(rescued, box.numpy())
