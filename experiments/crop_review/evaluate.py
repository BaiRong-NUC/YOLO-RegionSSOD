"""在同一批整图与裁片预测上配对检验两种机制：框替换和单裁片预算分配。"""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import uuid
import zlib

import numpy as np
import torch
from torchvision.ops import batched_nms, box_iou

from experiments.window_shift.evaluate import match_objects, paired_counts
from experiments.window_shift.inference import Detector
from experiments.window_shift.placement import choose
from reproduce.yolc.regions import cluster_windows
from scripts.reproduce.sahi.evaluate_visdrone import ROOT, evaluate, read_validation


ARMS = ('guided', 'union_nms', 'rescue', 'one_random', 'one_density', 'one_weak')


def choose_one(coarse, windows, arm, seed):
    if len(windows) < 2:
        return list(range(len(windows)))
    if arm == 'one_random':
        return [int(np.random.default_rng(seed).integers(len(windows)))]
    scores = []
    centers = (coarse[:, :2] + coarse[:, 2:4]) / 2
    areas = (coarse[:, 2] - coarse[:, 0]) * (coarse[:, 3] - coarse[:, 1])
    for l, t, r, b in windows:
        inside = (centers[:, 0] >= l) & (centers[:, 0] < r) & (centers[:, 1] >= t) & (centers[:, 1] < b)
        # 两种排序共享候选及密度分母；后者仅统计处于工作阈值以下的小框。
        mask = inside & (coarse[:, 4] >= .05)
        if arm == 'one_weak':
            mask &= (areas <= 32**2) & (coarse[:, 4] < .25)
        scores.append(mask.sum() / ((r-l)*(b-t)))
    return [int(np.argmax(scores))]


def fuse(coarse, windows, tiles, arm):
    keep = torch.ones(len(coarse), dtype=torch.bool, device=coarse.device)
    for l, t, r, b in windows:
        keep &= ~((coarse[:, 0] >= l) & (coarse[:, 1] >= t) & (coarse[:, 2] <= r) & (coarse[:, 3] <= b))
    fine = torch.cat(tiles) if tiles else coarse[:0]
    if arm == 'union_nms':
        boxes = torch.cat([coarse, fine])
        order = batched_nms(boxes[:, :4], boxes[:, 4], boxes[:, 5], .7)
        return boxes[order[:500]].cpu().numpy()
    if arm == 'rescue':
        # 仅审查原规则将删除的小框；局部同类证据达到工作阈值则维持原替换。
        area = (coarse[:, 2]-coarse[:, 0]) * (coarse[:, 3]-coarse[:, 1])
        chosen = torch.where(~keep & (area <= 32**2) & (coarse[:, 4] >= .25))[0]
        local = fine[fine[:, 4] >= .25]
        supported = (box_iou(coarse[chosen, :4], local[:, :4]) >= .5) & (coarse[chosen, 5, None] == local[:, 5])
        keep[chosen] = ~supported.any(dim=1)
    boxes = torch.cat([coarse[keep], fine])
    return boxes[boxes[:, 4].argsort(descending=True)[:500]].cpu().numpy()


def run(split, limit, include_shift=False):
    arms = (*ARMS, 'protected_shift') if include_shift else ARMS
    images, gt = read_validation(ROOT / 'data/visdrone', limit, split, rgb=False)
    folder = Path(__file__).with_name('outputs') / f'{split}-{len(images)}-{uuid.uuid4().hex[:8]}'
    folder.mkdir(parents=True)
    small = sum(a['area'] <= 32**2 for a in gt.anns.values())
    print(folder, flush=True)
    results = []
    for seed in (0, 1):
        weight = ROOT / f'cache/2026-11-24-RegionSSOD/worktree/runs/partial10_b2_formal100_s{seed}/weights/best.pt'
        with weight.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        detector = Detector(weight)
        hits = {a: set() for a in arms}
        fps = dict.fromkeys(arms, 0)
        calls = dict.fromkeys(arms, 0)
        # 每张图仅做一次整图和每个候选窗的一次前向，预测按臂写盘，避免六套 COCO 记录常驻内存。
        paths = {a: folder / f's{seed}-{a}.jsonl' for a in arms}
        with ExitStack() as stack:
            streams = {a: stack.enter_context(p.open('w', encoding='utf8')) for a, p in paths.items()}
            for i, image in enumerate(images, 1):
                h, w = image.shape[:2]
                coarse = detector.forward(image, capture=True)
                heat = detector.model.predictor.heat
                windows = cluster_windows(heat, w, h)
                coarse_np = coarse.cpu().numpy()
                shifted = choose(windows, heat, w, h, 'protected_shift', coarse_boxes=coarse_np) if include_shift else []
                tiles = {}
                for l, t, r, b in dict.fromkeys([*windows, *shifted]):
                    boxes = detector.forward(image[t:b, l:r]).clone()
                    boxes[:, :4] += boxes.new_tensor([l, t, l, t])
                    tiles[l,t,r,b] = boxes
                for arm in arms:
                    active = shifted if arm == 'protected_shift' else windows
                    indices = list(range(len(active)))
                    if arm.startswith('one_'):
                        indices = choose_one(coarse_np, windows, arm, zlib.crc32(gt.imgs[i]['file_name'].encode()))
                    selected = [active[j] for j in indices]
                    boxes = fuse(coarse, selected, [tiles[win] for win in selected], arm)
                    calls[arm] += 1 + len(indices)
                    found, fp = match_objects(boxes, gt.imgToAnns[i], .25)
                    hits[arm].update(found)
                    fps[arm] += fp
                    streams[arm].write(json.dumps(dict(image_id=i, selected=indices, windows=selected, matched=sorted(found), fp=fp,
                                                       boxes=boxes.tolist()), separators=(',', ':')) + '\n')
        for arm, p in paths.items():
            detections = []
            with p.open(encoding='utf8') as stream:
                for line in stream:
                    row = json.loads(line)
                    for l,t,r,b,score,c in row['boxes']:
                        # 沿用 float32 坐标差，与已有评测入口逐位对齐。
                        detections.append(dict(image_id=row['image_id'], category_id=int(c)+1, score=score,
                                               bbox=[l,t,float(np.float32(r)-np.float32(l)),float(np.float32(b)-np.float32(t))]))
            base = 'one_density' if arm.startswith('one_') else 'guided'
            result = dict(arm=arm, seed=seed, sha256=digest, baseline=base, small=small, images=len(images),
                          calls=calls[arm], missed=small-len(hits[arm]), fp=fps[arm],
                          **paired_counts(hits[base], hits[arm]), **evaluate(gt, detections))
            results.append(result)
            print(seed, arm, result['net'], result['AP_small'], flush=True)
    (folder / 'summary.json').write_text(json.dumps(results, indent=2), encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--include-shift', action='store_true', help='同时复核第一点的冻结保护平移规则')
    args = parser.parse_args()
    run(args.split, args.limit, args.include_shift)
