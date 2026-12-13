import numpy as np

from experiments.window_shift.crop_threshold import calibrate, filtered, measure


def test_p2_filter_reassigns_duplicate_to_original_branch():
    # 同一目标的高分 P2 框被过滤后，三尺度框应能重新匹配，整图框始终保留。
    boxes = np.array([[20, 20, 30, 30, .25, 0, 0],
                      [0, 0, 10, 10, .26, 0, 1],
                      [0, 0, 10, 10, .28, 0, 2],
                      [40, 40, 50, 50, .30, 0, 2]], dtype=np.float32)
    truth = [[dict(id=1, bbox=[0, 0, 10, 10], category_id=1, area=100)]]
    thresholds = calibrate([boxes], truth, 2, 1)
    assert measure([filtered(boxes, 2, thresholds['half'])], truth) == ({1}, 2)
    assert measure([filtered(boxes, 2, thresholds['equal'])], truth) == ({1}, 1)
    assert filtered(boxes, 1, thresholds['equal'])[:, 6].tolist() == [0]
