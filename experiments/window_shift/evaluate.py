"""同图、同权重比较裁片平移前后的漏检、误检、AP 与端到端延迟。"""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
import uuid
import zlib

import numpy as np

from experiments.window_shift.placement import FIRST_ROUND, PROTECTION_ROUND


def match_objects(boxes, annotations, confidence, *, events=None):
    """所有尺寸真值共同参与同类一对一匹配，最后按小目标标注 ID 统计。"""
    xywh = np.array([obj['bbox'] for obj in annotations], dtype=float).reshape(-1, 4)
    ends = xywh[:, :2] + xywh[:, 2:]
    area = xywh[:, 2] * xywh[:, 3]
    classes = np.array([obj['category_id'] for obj in annotations])
    used = np.zeros(len(annotations), dtype=bool)
    fp = 0
    for row in boxes[np.argsort(-boxes[:, 4], kind='stable')]:
        if row[4] < confidence:
            break
        indices = np.flatnonzero((classes == int(row[5]) + 1) & ~used)
        if len(indices):
            side = np.maximum(0, np.minimum(ends[indices], row[2:4]) - np.maximum(xywh[indices, :2], row[:2]))
            intersection = side[:, 0] * side[:, 1]
            union = area[indices] + (row[2] - row[0]) * (row[3] - row[1]) - intersection
            ious = intersection / np.maximum(union, 1e-12)
            best = ious.argmax()
            if ious[best] >= 0.5:
                selected = indices[best]
                used[selected] = True
                if events is not None:
                    events.append((float(row[4]), annotations[selected]['id']))
                continue
        fp += 1
        if events is not None:
            events.append((float(row[4]), None))
    return {obj['id'] for obj, found in zip(annotations, used) if found and obj['area'] <= 32**2}, fp


def coverage(obj, windows):
    x, y, w, h = obj['bbox']
    partial = False
    for l, t, r, b in windows:
        if l <= x and t <= y and r >= x + w and b >= y + h:
            return 'full'
        partial |= l < x + w and t < y + h and r > x and b > y
    return 'cut' if partial else 'outside'


def paired_counts(baseline, method):
    recovered, lost = method - baseline, baseline - method
    return dict(recovered=len(recovered), lost=len(lost), net=len(recovered) - len(lost))


def run():
    import torch
    from experiments.window_shift.inference import Detector
    from scripts.reproduce.sahi.evaluate_visdrone import ROOT, evaluate, read_validation
    from scripts.reproduce.yolc.evaluate_regions import make_detector

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('val', 'test'), default='val')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--confidence', type=float, default=0.25)
    parser.add_argument('--protocol', choices=('original', 'protection'), default='original')
    args = parser.parse_args()
    arms = PROTECTION_ROUND if args.protocol == 'protection' else FIRST_ROUND
    if not 0.001 <= args.confidence <= 1 or (args.limit is not None and args.limit < 1):
        parser.error('工作阈值应在 [0.001, 1]，图像数应大于零')
    images, gt = read_validation(ROOT / 'data/visdrone', args.limit, args.split, rgb=False)
    output = Path(__file__).with_name('outputs') / f'{args.split}-{len(images)}-{uuid.uuid4().hex[:10]}'
    output.mkdir(parents=True)
    small = [obj for obj in gt.anns.values() if obj['area'] <= 32**2]
    report = dict(protocol=args.protocol, split=args.split, images=len(images), small_objects=len(small), confidence=args.confidence,
                  match_iou=0.5, gpu=torch.cuda.get_device_name(), torch=torch.__version__, runs=[])
    print(output, flush=True)
    for seed in (0, 1):
        weight = ROOT / f'cache/2026-11-24-RegionSSOD/worktree/runs/partial10_b2_formal100_s{seed}/weights/best.pt'
        with weight.open('rb') as f:
            sha256 = hashlib.file_digest(f, 'sha256').hexdigest()
        detector, reference = Detector(weight), make_detector(weight)
        # 对照旧入口逐框核验；任何坐标、分数、类别、顺序不一致都终止。
        for image in images[:5]:
            actual, _, _ = detector.predict(image, 'guided', 0)
            np.testing.assert_array_equal(actual, reference(image, 'guided'))
        del reference
        hits, covers, rows = {}, {}, {}
        initial_by_image = {}
        for arm in (arms if seed == 0 else reversed(arms)):
            for image in images[:5]:
                detector.predict(image, arm, 0)
            found, cover = set(), {}
            durations, detections = [], []
            false_positives = 0
            with (output / f's{seed}-{arm}-images.jsonl').open('w', encoding='utf8') as trace:
                for image_id, image in enumerate(images, 1):
                    name = gt.imgs[image_id]['file_name']
                    random_seed = zlib.crc32(name.encode())
                    torch.cuda.synchronize()
                    start = perf_counter()
                    boxes, initial, windows = detector.predict(image, arm, random_seed)
                    torch.cuda.synchronize()
                    ms = (perf_counter() - start) * 1000
                    durations.append(ms)
                    sizes = lambda ws: [(r-l, b-t) for l, t, r, b in ws]
                    if initial_by_image.setdefault(image_id, initial) != initial or sizes(initial) != sizes(windows):
                        raise RuntimeError(f'选区或裁片预算不一致: {name}')
                    truth = gt.imgToAnns[image_id]
                    matched, fp = match_objects(boxes, truth, args.confidence)
                    false_positives += fp
                    found.update(matched)
                    cover.update({obj['id']: coverage(obj, windows) for obj in truth if obj['area'] <= 32**2})
                    trace.write(json.dumps(dict(image=name, initial=initial, windows=windows, ms=ms,
                                                matched_small=sorted(matched), false_positives=fp)) + '\n')
                    for l, t, r, b, score, label in boxes:
                        detections.append(dict(image_id=image_id, category_id=int(label)+1, score=float(score),
                                               bbox=list(map(float, (l, t, r-l, b-t)))))
            hits[arm], covers[arm] = found, cover
            rows[arm] = dict(arm=arm, seed=seed, sha256=sha256, missed=len(small)-len(found), fp=false_positives,
                             mean_ms=float(np.mean(durations)), p95_ms=float(np.percentile(durations, 95)),
                             **evaluate(gt, detections))
            print(seed, arm, rows[arm]['missed'], rows[arm]['AP_small'], flush=True)
        for arm in arms:
            improved = {i for i in covers[arm] if covers['guided'][i] == 'cut' and covers[arm][i] == 'full'}
            row = rows[arm]
            row.update(paired_counts(hits['guided'], hits[arm]))
            row['cut_to_full'] = dict(objects=len(improved), **paired_counts(hits['guided'] & improved, hits[arm] & improved))
            report['runs'].append(row)
        with (output / f's{seed}-objects.jsonl').open('w', encoding='utf8') as f:
            for obj in small:
                i = obj['id']
                f.write(json.dumps(dict(annotation=obj, image=gt.imgs[obj['image_id']]['file_name'],
                                        matched={a: i in hits[a] for a in arms},
                                        coverage={a: covers[a][i] for a in arms})) + '\n')
    (output / 'summary.json').write_text(json.dumps(report, indent=2), encoding='utf8')


if __name__ == '__main__':
    run()
