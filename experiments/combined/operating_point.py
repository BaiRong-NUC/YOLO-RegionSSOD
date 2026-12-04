"""在 val 对齐参考方法的误检数，固定组合方案的输出阈值到 test-dev。"""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.p3_detail.operating_point import counts, threshold_at_budget
from experiments.window_shift.evaluate import match_objects
from scripts.reproduce.sahi.evaluate_visdrone import ROOT, read_validation


def score_trace(folder, seed, gt):
    fp, small = [], []
    with (folder / f'{seed}-combined.jsonl').open(encoding='utf8') as stream:
        for i, line in enumerate(stream, 1):
            row = json.loads(line)
            assert row['id'] == i
            truth = gt.imgToAnns[i]
            small_ids = {a['id'] for a in truth if a['area'] <= 1024}
            events = []
            match_objects(np.asarray(row['boxes'], dtype=np.float32).reshape(-1, 6), truth, .10, events=events)
            # 按置信度从高到低匹配，改变最终输出门槛不影响更高分框的归属。
            fp.extend(s for s, obj in events if obj is None)
            small.extend(s for s, obj in events if obj in small_ids)
    return dict(fp=np.asarray(fp), small=np.asarray(small))


def compare(val, test):
    thresholds = {}
    results = []
    budget = None
    for folder, split in [(val, 'val'), (test, 'test')]:
        report = json.loads((folder / 'summary.json').read_text(encoding='utf8'))
        if report['split'] != split or len(report['seeds']) != 2:
            raise ValueError('需要 val 和 test-dev 上两份起点的完整报告')
        if split == 'val':
            budget = report.get('crop_budget', 1)
        elif budget != report.get('crop_budget', 1):
            raise ValueError('校准和复核必须使用同一裁片预算')
        images, gt = read_validation(ROOT / 'data/visdrone', None, split, rgb=False)
        assert len(images) == report['images']
        del images
        for entry in report['seeds']:
            seed, arms = entry['seed'], entry['arms']
            scores = score_trace(folder, seed, gt)
            assert counts(scores, .25) == dict(fp=arms['combined']['fp'], small=report['small']-arms['combined']['missed'])
            references = ('guided',) if budget == 2 else ('whole', 'one_density', 'guided')
            for arm in references:
                ref = arms[arm]
                if split == 'val':
                    thresholds[seed, arm] = threshold_at_budget(scores, ref['fp']), entry['weights']
                threshold, weights = thresholds[seed, arm]
                assert weights == entry['weights']
                at_threshold = counts(scores, threshold)
                results.append(dict(split=split, seed=seed, reference=arm, threshold=threshold,
                                    net=at_threshold['small']-(report['small']-ref['missed']),
                                    delta_fp=at_threshold['fp']-ref['fp']))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('val', type=Path)
    parser.add_argument('test', type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.val, args.test), indent=2))
