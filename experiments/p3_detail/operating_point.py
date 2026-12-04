"""在验证集确定原版阈值，再固定阈值到 test-dev 检查等误检对照。"""

import argparse
import json
from pathlib import Path

import numpy as np


def load_run(folder, split, reference=0, candidate=-1):
    report = json.loads((folder / 'summary.json').read_text(encoding='utf8'))
    baseline, method = report['runs'][reference], report['runs'][candidate]
    if report['split'] != split or reference < 0 or baseline is method:
        raise ValueError('需要同划分的不同对照臂')
    rows = [json.loads(line) for line in (folder / f'{reference}-images.jsonl').read_text(encoding='utf8').splitlines()]
    scores = {key: np.array([s for row in rows for s in row[key + '_scores']]) for key in ('fp','lt8','ge8')}
    if len(rows) != report['images'] or counts(scores, 0.25) != counts_in_report(baseline):
        raise ValueError('逐框分数与原版工作点不一致')
    return method, scores, (baseline['sha256'], baseline['context'])


def counts_in_report(run):
    return {k: run[k]['total'] - run[k]['missed'] for k in ('lt8', 'ge8')} | {'fp': run['fp']}


def counts(scores, threshold):
    return {key: int(np.count_nonzero(values >= threshold)) for key, values in scores.items()}


def threshold_at_budget(scores, budget):
    # 与第一个超预算的 FP 分数严格区分，相同分数整组处理。
    values = np.sort(scores['fp'])[::-1]
    if budget >= len(values):
        raise ValueError('目标误检预算超过已记录的分数范围')
    return float(np.nextafter(values[budget], np.inf))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--val', type=Path, required=True)
    parser.add_argument('--test', type=Path, required=True)
    parser.add_argument('--split', choices=['test', 'video'], default='test', help='复核集名称')
    parser.add_argument('--reference', type=int, default=0, help='两次运行的对照臂序号，从零开始')
    parser.add_argument('--val-candidate', type=int, default=-1)
    parser.add_argument('--test-candidate', type=int, default=-1)
    args = parser.parse_args()
    val, val_scores, val_reference = load_run(args.val, 'val', args.reference, args.val_candidate)
    test, test_scores, test_reference = load_run(args.test, args.split, args.reference, args.test_candidate)
    if val_reference != test_reference or (val['sha256'], val['context']) != (test['sha256'], test['context']):
        raise ValueError('验证与复核需要相同权重及方法')
    frozen = threshold_at_budget(val_scores, val['fp'])
    # 第二个阈值只描述同一条测试集曲线上的等 FP 点，不用于选择规则或部署。
    descriptive = threshold_at_budget(test_scores, test['fp'])
    print(json.dumps(dict(val_threshold=frozen, val_original=counts(val_scores, frozen),
                          val_method=counts_in_report(val), test_original_frozen=counts(test_scores, frozen),
                          test_method=counts_in_report(test), test_descriptive_threshold=descriptive,
                          test_original_at_same_fp=counts(test_scores, descriptive)), indent=2))


if __name__ == '__main__':
    main()
