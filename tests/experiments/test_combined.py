"""检查完整方案确实在预算筛选之后保护窗口，并把裁片结果映回原图。"""

from types import SimpleNamespace

import numpy as np
import torch

from experiments.combined import evaluate


def test_rank_then_protect_only_the_selected_window(monkeypatch):
    heat = np.ones((8, 8))
    candidates = [(0, 0, 20, 20), (30, 30, 50, 50)]
    coarse = torch.tensor([[34., 34., 38., 38., .1, 0], [40., 40., 45., 45., .5, 0]])
    fine = SimpleNamespace(forward=lambda image, capture: coarse,
                           model=SimpleNamespace(predictor=SimpleNamespace(heat=heat)))
    original = SimpleNamespace(forward=lambda image: torch.tensor([[1., 1., 5., 5., .8, 1]]))
    monkeypatch.setattr(evaluate, 'cluster_windows', lambda *_: candidates)

    def protect(selected, response, w, h, arm, coarse_boxes):
        assert selected == candidates[1:] and arm == 'protected_shift' and response is heat
        return [(31, 31, 51, 51)]

    monkeypatch.setattr(evaluate, 'choose', protect)
    boxes, windows = evaluate.predict(np.zeros((64, 64, 3)), 'combined', original, fine)
    assert windows == [(31, 31, 51, 51)]
    # 裁片框已平移到原图，整图可信框在裁片没有对应证据时也保留下来。
    np.testing.assert_allclose(boxes, [[32, 32, 36, 36, .8, 1], [40, 40, 45, 45, .5, 0]])


def test_two_windows_protect_and_review_both_in_priority_order(monkeypatch):
    candidates = [(0, 0, 20, 20), (30, 30, 50, 50)]
    coarse = torch.tensor([[34., 34., 38., 38., .1, 0]])
    fine = SimpleNamespace(forward=lambda image, capture: coarse,
                           model=SimpleNamespace(predictor=SimpleNamespace(heat=np.ones((8, 8)))))
    original = SimpleNamespace(forward=lambda image: torch.tensor([[1., 1., 5., 5., .8, 1]]))
    monkeypatch.setattr(evaluate, 'cluster_windows', lambda *_: candidates)

    def protect(selected, *args, **kwargs):
        # 双窗联合保护，第二个原位候选因弱响应优先处理。
        assert selected == candidates[::-1]
        return selected

    monkeypatch.setattr(evaluate, 'choose', protect)
    boxes, windows = evaluate.predict(np.zeros((64, 64, 3)), 'combined', original, fine, 2)
    assert windows == candidates[::-1]
    assert sorted(row[0] for row in boxes) == [1., 31.]
