import numpy as np
import torch
from ultralytics.models.yolo.detect import DetectionPredictor

from experiments.window_shift.heat_ablation import DualPredictor, match_budget, select_heat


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
