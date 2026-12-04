import numpy as np

from experiments.window_shift.evaluate import coverage, match_objects, paired_counts


def test_one_to_one_and_false_positives():
    truth = [dict(id=1, category_id=1, bbox=[0, 0, 10, 10], area=100),
             dict(id=2, category_id=1, bbox=[20, 20, 40, 40], area=1600)]
    # 大框也要参与匹配；同一真值的重复预测和类别错误的预测各记一次误检。
    boxes = np.array([[0, 0, 10, 10, .5, 0], [0, 0, 10, 10, .9, 0], [0, 0, 10, 10, .8, 1],
                      [20, 20, 60, 60, .25, 0], [70, 70, 75, 75, .24, 0]])
    assert match_objects(boxes, truth, .25) == ({1}, 2)
    assert match_objects(boxes, [], .25) == (set(), 4)
    assert match_objects(np.empty((0, 6)), truth, .25) == (set(), 0)


def test_cover_and_net_recovery():
    obj = dict(bbox=[10, 10, 3, 3])
    # 相邻窗口只碰到边界不算部分可见，任一窗口完整覆盖即可。
    assert coverage(obj, [(2, 3, 10, 15)]) == 'outside'
    assert coverage(obj, [(2, 3, 11, 15)]) == 'cut'
    assert coverage(obj, [(2, 3, 11, 15), (10, 10, 13, 13)]) == 'full'
    assert paired_counts({2, 3}, {1, 2}) == dict(recovered=1, lost=1, net=0)
