"""核验消融的层边界、训练工作点和两个种子的独立标色。"""

import pytest
import yaml

from reproduce.frfdet.config import AUTHOR, architecture
from reproduce.frfdet.table import BEST, BETTER, INK, rank
from scripts.reproduce.frfdet.evaluate import operating_point


def test_arms_only_replace_author_layers():
    # 防止模型名回退到 n 档，或把颈部的两处下采样漏掉。
    method = yaml.safe_load((AUTHOR / 'cfg/models/FRFDet/FRFDet-mul.yaml').read_text(encoding='utf8'))
    baseline = architecture('baseline')
    full = architecture('full')
    assert full['backbone'] == method['backbone']
    assert full['head'] == method['head']
    layers = baseline['backbone'] + baseline['head']
    target = full['backbone'] + full['head']
    expected = {'down': {0, 1, 3, 5, 7, 17, 20}, 'up': {11, 14}, 'fusion': {12, 15, 18, 21}}
    for arm, changed in expected.items():
        config = architecture(arm)
        assert config['scale'] == 's' and config['nc'] == 10
        assert config['backbone'] + config['head'] == [
            target[i] if i in changed else layer for i, layer in enumerate(layers)]
    assert {i for i, layer in enumerate(layers) if layer != target[i]} == set.union(*expected.values())


def test_metrics_use_counts_and_honor_missing_precision():
    values = operating_point(3, 1, 6)
    assert (values['precision'], values['recall'], values['f1']) == (75., 50., 60.)
    assert operating_point(0, 0, 6)['precision'] is None
    assert operating_point(0, 0, 6)['f1'] == 0


@pytest.mark.parametrize('lower, values', [(False, [3, 5, 5, 4, None]), (True, [3, 1, 1, 2, None])])
def test_color_best_ties_and_improvement(lower, values):
    # 最高精度和最低耗时方向相反，并列第一都要标记。
    assert rank(values, lower) == [INK, BEST, BEST, BETTER, INK]
