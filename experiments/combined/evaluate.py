"""逐图独立运行各方案，轮换顺序，比较漏检和端到端延迟。"""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import torch

from experiments.crop_review.evaluate import choose_one, fuse
from experiments.p3_detail.evaluate import start_weight
from experiments.window_shift.evaluate import match_objects, paired_counts
from experiments.window_shift.inference import Detector
from experiments.window_shift.placement import choose
from reproduce.yolc.regions import cluster_windows
from scripts.reproduce.sahi.evaluate_visdrone import ROOT, evaluate, read_validation


ARMS = ('whole', 'one_density', 'guided', 'fine_whole', 'combined')


def predict(image, arm, original, fine, crop_budget=1):
    whole = fine if arm in ('combined', 'fine_whole') else original
    if arm in ('whole', 'fine_whole'):
        return whole.forward(image).cpu().numpy(), []
    coarse = whole.forward(image, capture=True)
    heat = whole.model.predictor.heat
    h, w = image.shape[:2]
    windows = cluster_windows(heat, w, h)
    if arm != 'guided':
        boxes = coarse.cpu().numpy()
        rule = 'one_weak' if arm == 'combined' else 'one_density'
        indices = choose_one(boxes, windows, rule, 0)
        if arm == 'combined' and crop_budget == 2:
            # YOLC 本身至多给两窗；保留优先窗，也复检剩余候选。
            indices += [i for i in range(len(windows)) if i not in indices]
        windows = [windows[i] for i in indices]
        if arm == 'combined':
            # 仅移动真要复检的窗口，保护规则不能依赖已被预算筛掉的窗口。
            windows = choose(windows, heat, w, h, 'protected_shift', coarse_boxes=boxes)
    tiles = []
    for l, t, r, b in windows:
        local = original.forward(image[t:b, l:r]).clone()
        local[:, :4] += local.new_tensor([l, t, l, t])
        tiles.append(local)
    return fuse(coarse, windows, tiles, 'rescue' if arm == 'combined' else 'guided'), windows


def summarize(path, gt, images):
    detections, matched, tiny_hits, times = [], set(), set(), []
    fp = calls = 0
    with path.open(encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            i = row['id']
            boxes = np.asarray(row['boxes'], dtype=np.float32).reshape(-1, 6)
            truth = gt.imgToAnns[i]
            found, false = match_objects(boxes, truth, .25)
            matched.update(found)
            gain = 640 / max(images[i-1].shape[:2])
            tiny_hits.update(a['id'] for a in truth if a['id'] in found and min(a['bbox'][2:])*gain < 8)
            fp += false
            calls += 1 + len(row['windows'])
            times.append(row['ms'])
            for l, t, r, b, score, cls in boxes:
                detections.append(dict(image_id=i, category_id=int(cls)+1, score=float(score),
                                       bbox=list(map(float, (l, t, r-l, b-t)))))
    assert len(times) == len(images)
    return (dict(calls=calls, fp=fp, mean_ms=float(np.mean(times)), p95_ms=float(np.percentile(times, 95)),
                 **evaluate(gt, detections)), matched, tiny_hits)


def run(split, limit, crop_budget=1):
    protocols = ARMS if crop_budget == 1 else ('guided', 'combined')
    images, gt = read_validation(ROOT / 'data/visdrone', limit, split, rgb=False)
    folder = Path(__file__).with_name('outputs') / f'{split}-{uuid4().hex[:10]}'
    folder.mkdir(parents=True)
    print(folder, flush=True)
    small = sum(a['area'] <= 1024 for a in gt.anns.values())
    tiny = sum(a['area'] <= 1024 and min(a['bbox'][2:])*640/max(images[a['image_id']-1].shape[:2]) < 8
               for a in gt.anns.values())
    report = dict(split=split, crop_budget=crop_budget, images=len(images), small=small, tiny=tiny, gpu=torch.cuda.get_device_name(),
                  backend=type(gt).__module__, torch=torch.__version__, seeds=[])
    for seed in (0, 1):
        weights = [start_weight(seed), ROOT / f'experiments/p3_detail/outputs/fine384/detail-s{seed}/weights/last.pt']
        models = [Detector(p) for p in weights]
        with ExitStack() as stack:
            streams = {arm: stack.enter_context((folder / f'{seed}-{arm}.jsonl').open('w', encoding='utf8')) for arm in protocols}
            for image in images[:5]:
                for arm in protocols:
                    predict(image, arm, *models, crop_budget)
            for i, image in enumerate(images, 1):
                # 按图轮换首个方案，计时到检测框回到 CPU，推理结果在计时外保存。
                offset = (i-1) % len(protocols)
                sizes = {}
                for arm in protocols[offset:] + protocols[:offset]:
                    torch.cuda.synchronize()
                    start = perf_counter()
                    boxes, windows = predict(image, arm, *models, crop_budget)
                    elapsed = (perf_counter()-start)*1000
                    if crop_budget == 2:
                        sizes[arm] = sorted((r-l, b-t) for l,t,r,b in windows)
                    row = dict(id=i, windows=windows, ms=elapsed, boxes=boxes.tolist())
                    print(json.dumps(row, separators=(',', ':')), file=streams[arm])
                if crop_budget == 2 and sizes['guided'] != sizes['combined']:
                    raise ValueError(f'第 {i} 图两臂的裁片预算不一致：{sizes}')
                if i % 250 == 0:
                    print(seed, i, flush=True)
        arms, hits, tiny_hits = {}, {}, {}
        for arm in protocols:
            result, hits[arm], tiny_hits[arm] = summarize(folder / f'{seed}-{arm}.jsonl', gt, images)
            arms[arm] = dict(**result, missed=small-len(hits[arm]), tiny_missed=tiny-len(tiny_hits[arm]))
        for arm in protocols[:-1]:
            arms[arm]['combined_vs_arm'] = paired_counts(hits[arm], hits['combined'])
        digests = {}
        for path in weights:
            with path.open('rb') as stream:
                digests[str(path.relative_to(ROOT))] = hashlib.file_digest(stream, 'sha256').hexdigest()
        report['seeds'].append(dict(seed=seed, weights=digests, arms=arms))
        (folder / 'summary.json').write_text(json.dumps(report, indent=2), encoding='utf8')
        print(seed, {a: (v['missed'], round(v['mean_ms'], 2)) for a, v in arms.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('val', 'test'), default='test')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--crop-budget', choices=(1, 2), type=int, default=1)
    args = parser.parse_args()
    run(args.split, args.limit, args.crop_budget)
