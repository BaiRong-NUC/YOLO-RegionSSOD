import numpy as np

from experiments.window_shift.placement import ARMS, candidates, choose


def test_bounded_translations_preserve_size_and_budget():
    # 边角处去重，并保留原位候选；两种极端尺寸都须保持宽高。
    for window in [(0, 0, 8, 8), (3, 4, 4, 5), (0, 0, 16, 12)]:
        options = candidates(window, 16, 12)
        assert options[0] == window
        assert len(options) == len(set(options))
        for l, t, r, b in options:
            assert 0 <= l < r <= 16 and 0 <= t < b <= 12
            assert (r-l, b-t) == (window[2]-window[0], window[3]-window[1])
    heat = np.zeros((12, 16))
    for arm in ARMS:
        assert choose([], heat, 16, 12, arm) == []
    windows = [(4, 2, 12, 10)]
    for arm in ('guided', 'heat_sum', 'edge_cover'):
        assert choose(windows, heat, 16, 12, arm) == windows


def test_edge_coverage_moves_towards_signal_and_uses_best_view():
    heat = np.zeros((16, 16))
    heat[7, 9] = 1
    windows = [(2, 4, 10, 12)]
    # 信号已在窗口内，热图总量无需平移；边缘打分偏好向右移动。
    assert choose(windows, heat, 16, 16, 'heat_sum') == windows
    assert choose(windows, heat, 16, 16, 'edge_cover') == [(3, 4, 11, 12)]
    # 第二个窗口已从内部看到了该位置，第一个窗口再挪也无额外贡献。
    pair = [*windows, (6, 4, 14, 12)]
    assert choose(pair, heat, 16, 16, 'edge_cover') == pair
    assert choose(pair, heat, 16, 16, 'random_shift', 23) == choose(pair, heat, 16, 16, 'random_shift', 23)


def test_shift_protects_previously_covered_small_box():
    heat = np.zeros((16, 16))
    heat[7, 9] = 1
    windows = [(2, 4, 10, 12)]
    coarse = np.array([[2, 7, 4, 9, .1, 0]])
    # 向右移动会切到原本完整的粗检框，即使中心响应改善也要留在原位。
    assert choose(windows, heat, 16, 16, 'protected_shift', coarse_boxes=coarse) == windows
    # 另一个窗口已完整覆盖这个小框，允许第一个窗口移动。
    pair = [*windows, (0, 6, 5, 12)]
    assert choose(pair, heat, 16, 16, 'protected_shift', coarse_boxes=coarse) == [(3, 4, 11, 12), pair[1]]


def test_shift_prices_heat_leaving_all_windows_even_without_coarse_detection():
    heat = np.zeros((16, 16))
    heat[7, 9] = 1
    windows = [(2, 4, 10, 12)]
    empty = np.empty((0, 6))
    assert choose(windows, heat, 16, 16, 'protected_shift', coarse_boxes=empty) == [(3, 4, 11, 12)]
    # 左边缘仅有较弱响应，没有形成保护框，新增的热图损失仍能阻止平移。
    heat[7, 2] = .35
    assert choose(windows, heat, 16, 16, 'edge_cover') == [(3, 4, 11, 12)]
    assert choose(windows, heat, 16, 16, 'protected_shift', coarse_boxes=empty) == windows


def test_reward_counts_new_boxes_once_and_respects_protection():
    heat = np.zeros((16, 16))
    window = (2, 4, 10, 12)
    shifted = (3, 4, 11, 12)
    new = np.array([[9, 7, 11, 9, .10, 0]])
    # 热图同分时，新增完整覆盖能推动一扇窗右移，第二扇重复覆盖没有额外奖励。
    pair = [window, window]
    assert choose(pair, heat, 16, 16, 'protected_shift', coarse_boxes=new) == pair
    assert choose(pair, heat, 16, 16, 'protected_shift', coarse_boxes=new, reward=1) == [window, shifted]
    # 即使奖励很高，也不能牺牲原来完整覆盖的小框。
    boxes = np.vstack([new, [2, 7, 4, 9, .5, 0]])
    assert choose([window], heat, 16, 16, 'protected_shift', coarse_boxes=boxes, reward=100) == [window]
