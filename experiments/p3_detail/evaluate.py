"""整图单次推理，按缩放后的短边统计漏检；多权重时与第一份逐图配对。"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import torch
from ultralytics import __version__

from experiments.window_shift.evaluate import match_objects
from experiments.p3_detail.scene_bn import read_model
from experiments.p3_detail.content_grid import input_size
from experiments.p3_detail.context import CONTEXT, apply_context
from scripts.reproduce.sahi.evaluate_visdrone import ROOT, evaluate, read_validation


def start_weight(seed):
    return ROOT / f'cache/2026-11-24-RegionSSOD/worktree/runs/partial10_b2_formal100_s{seed}/weights/best.pt'


def paired(rows, reference, group):
    gains, losses, counts = [], [], []
    for row, base in zip(rows, reference, strict=True):
        current, previous = set(row[group]), set(base[group])
        gains.append(len(current - previous))
        losses.append(len(previous - current))
        counts.append(row['n_' + group])
    # 整张图有放回抽样，同时保留同图所有目标和两臂预测的相关性。
    rng = np.random.default_rng(2026)
    delta = np.subtract(gains, losses)
    counts = np.array(counts)
    draws = rng.integers(len(rows), size=(2000, len(rows)))
    totals = counts[draws].sum(axis=1)
    rates = 100 * delta[draws].sum(axis=1)[totals > 0] / totals[totals > 0]
    return dict(recovered=sum(gains), lost=sum(losses), net=int(delta.sum()),
                recall_delta_pp_ci95=np.percentile(rates, [2.5, 97.5]).tolist() if len(rates) else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=['val', 'test', 'video'], default='val')
    parser.add_argument('--weights', nargs='+', type=Path, help='同一起点的 A B C，依序传入')
    parser.add_argument('--context', nargs='+', choices=CONTEXT, help='同一冻结起点的各上下文规则，原版放在第一列')
    parser.add_argument('--limit', type=int, help='按文件名排序的前 N 图，仅作开发筛选')
    parser.add_argument('--score-trace', action='store_true', help='保留 ≥0.10 的匹配分数，用于误检预算对照')
    args = parser.parse_args()
    weights = args.weights or [start_weight(0), start_weight(1)]
    if args.context and (len(weights) != 1 or args.context[0] != 'original'):
        parser.error('--context 需要一份权重，并以 original 为第一组')
    if args.limit is not None and args.limit < 1:
        parser.error('--limit 必须为正数')
    arms = args.context or ['original'] * len(weights)
    if args.context:
        weights = weights * len(arms)
    if args.split == 'video':
        from experiments.p3_detail.video_review import read_review
        images, gt = read_review(args.limit)
    else:
        images, gt = read_validation(ROOT / 'data/visdrone', args.limit, args.split, rgb=False)
    output = Path(__file__).with_name('outputs') / f'{args.split}-{uuid4().hex[:10]}'
    output.mkdir(parents=True)
    print(output, flush=True)
    report = dict(split=args.split, images=len(images), coco_backend=type(gt).__module__,
                  ultralytics=__version__, torch=torch.__version__,
                  gpu=torch.cuda.get_device_name(), runs=[])
    reference = None
    previous = None
    for index, weight in enumerate(weights):
        model = read_model(weight)
        if arms[index] != 'original':
            apply_context(model.model, arms[index])
        def predict(image):
            size = input_size(arms[index], image)
            return model.predict(image, imgsz=size, rect=False, conf=0.001, iou=0.7,
                                 max_det=500, verbose=False, device=0)[0].boxes.data.cpu().numpy()

        for image in images[:5]:
            predict(image)
        rows, detections = [], []
        for image_id, image in enumerate(images, 1):
            start = perf_counter()
            boxes = predict(image)
            ms = (perf_counter() - start) * 1000  # CPU 回读已同步 GPU。
            truth = gt.imgToAnns[image_id]
            if args.score_trace:
                events = []
                match_objects(boxes, truth, 0.10, events=events)
                matched = {idx for score, idx in events if score >= 0.25 and idx is not None}
                fp = sum(score >= 0.25 and idx is None for score, idx in events)
            else:
                matched, fp = match_objects(boxes, truth, 0.25)
            gain = 640 / max(image.shape[:2])
            small = {obj['id'] for obj in truth if obj['area'] <= 1024}
            tiny = {obj['id'] for obj in truth if obj['id'] in small and min(obj['bbox'][2:]) * gain < 8}
            other = small - tiny
            rows.append(dict(image=gt.imgs[image_id]['file_name'], lt8=sorted(tiny & matched),
                             ge8=sorted(other & matched), n_lt8=len(tiny), n_ge8=len(other), fp=fp, ms=ms))
            if args.score_trace:
                rows[-1].update(fp_scores=[s for s, i in events if i is None],
                                lt8_scores=[s for s, i in events if i in tiny],
                                ge8_scores=[s for s, i in events if i in other])
            for x, y, r, b, score, label in boxes:
                detections.append(dict(image_id=image_id, category_id=int(label)+1, score=float(score),
                                       bbox=list(map(float, (x, y, r-x, b-y)))))
        with (output / f'{index}-images.jsonl').open('w', encoding='utf8') as trace:
            for row in rows:
                print(json.dumps(row), file=trace)
        with weight.open('rb') as f:
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
        result = dict(weight=str(weight), context=arms[index], sha256=digest, **evaluate(gt, detections), fp=sum(r['fp'] for r in rows),
                      mean_ms=float(np.mean([r['ms'] for r in rows])), p95_ms=float(np.percentile([r['ms'] for r in rows], 95)))
        for group in ('lt8', 'ge8'):
            total = sum(r['n_' + group] for r in rows)
            missed = total - sum(len(r[group]) for r in rows)
            result[group] = dict(total=total, missed=missed, missed_pct=100 * missed / total if total else None)
            if args.weights and reference is not None:
                result[group]['vs_first'] = paired(rows, reference, group)
                if index > 1:
                    result[group]['vs_previous'] = paired(rows, previous, group)
        if reference is None:
            reference = rows
        previous = rows
        report['runs'].append(result)
        (output / 'summary.json').write_text(json.dumps(report, indent=2), encoding='utf8')
        print(result, flush=True)


if __name__ == '__main__':
    main()
