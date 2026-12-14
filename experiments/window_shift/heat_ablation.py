"""比较固定窗口预算的四种热图，或对照 P3、混合和全 P2 选窗。"""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import cv2
import numpy as np
import torch

from experiments.combined.evaluate import summarize
from experiments.crop_review.evaluate import fuse
from experiments.p3_detail.evaluate import start_weight
from experiments.window_shift.evaluate import coverage, paired_counts
from experiments.window_shift.inference import Detector, HeatPredictor, class_heat
from experiments.window_shift.placement import choose
from reproduce.yolc.regions import cluster_windows
from scripts.reproduce.sahi.evaluate_visdrone import ROOT, read_validation


ARMS = ('p3', 'p2', 'maximum', 'mean')
WINDOW_ARMS = ('p3', 'p2', 'full_p2')


class DualPredictor(HeatPredictor):
    def postprocess(self, preds, img, orig_imgs):
        # FineDetect 按 P3、P4、P5、P2 排列，新增分支在最后。
        output = preds[0] if isinstance(preds, (tuple, list)) else preds
        rows, cols = img.shape[-2] // 4, img.shape[-1] // 4
        count = rows * cols
        original_count = count // 4 + count // 16 + count // 64
        if not self.capture:
            if output.shape[-1] != original_count:
                raise ValueError('共享裁片必须只输出 P3、P4、P5')
            return super().postprocess(preds, img, orig_imgs)
        if output.shape[-1] != count + original_count:
            raise ValueError('需要四尺度整图检测头')
        self.p2 = class_heat(output[0, 4:, -count:], rows, cols, orig_imgs[0].shape)
        return super().postprocess(preds, img, orig_imgs)


class WholeDetector(Detector):
    predictor_class = DualPredictor


class SharedCrop:
    """整图首次前向完成设备迁移和卷积融合后，复用同一模型进行裁片推理。"""

    def __init__(self, whole):
        self.whole = whole
        self.view = None

    def forward(self, image):
        # AutoBackend 会复制并融合原模型，开关必须作用于实际执行前向的检测头。
        head = self.whole.model.predictor.model.model.model[-1]
        if self.view is None:
            self.view = head.crop_view()
        with head.use_crop(self.view):
            return self.whole.forward(image, capture=False)


def select_heat(arm, p3, p2):
    if arm == 'p3':
        return p3
    if arm in ('p2', 'full_p2'):
        return p2
    aligned = cv2.resize(p3, p2.shape[::-1], interpolation=cv2.INTER_LINEAR)
    if arm == 'maximum':
        return np.maximum(p2, aligned)
    if arm == 'mean':
        return (p2 + aligned) * 0.5
    raise ValueError(arm)


def match_budget(reference, proposals, width, height):
    """按密集区排名套用基线宽高，缺少对应候选时保留该原位。"""
    windows = []
    for i, original in enumerate(reference):
        if i >= len(proposals):
            windows.append(original)
            continue
        left, top, right, bottom = proposals[i]
        w, h = original[2] - original[0], original[3] - original[1]
        x = max(0, min((left + right - w) // 2, width - w))
        y = max(0, min((top + bottom - h) // 2, height - h))
        windows.append((x, y, x + w, y + h))
    return windows


def predict(image, arm, whole, crop, *, reward=0.0, fusion='guided'):
    height, width = image.shape[:2]
    boxes = whole.forward(image, capture=True)
    maps = whole.model.predictor
    heat = select_heat(arm, maps.heat, maps.p2)
    # 全 P2 直接使用聚类得到的窗口，候选不足也不再由 P3 补窗。
    proposals = cluster_windows(heat, width, height)
    initial = proposals
    if arm not in ('p3', 'full_p2'):
        reference = cluster_windows(maps.heat, width, height)
        initial = match_budget(reference, proposals, width, height)
    windows = choose(initial, heat, width, height, 'protected_shift', coarse_boxes=boxes.cpu().numpy(),
                     reward=reward)
    tiles = []
    for left, top, right, bottom in windows:
        local = crop.forward(image[top:bottom, left:right]).clone()
        local[:, :4] += local.new_tensor([left, top, left, top])
        tiles.append(local)
    return fuse(boxes, windows, tiles, fusion), windows, len(proposals), heat


def run(split, limit, *, full_p2=False, rewards=None, compare_crops=False, compare_fusion=False,
        shared=False, compare_shared=False):
    if sum(map(bool, (full_p2, rewards, compare_crops, compare_fusion, shared, compare_shared))) > 1:
        raise ValueError('一次只能选择一种对照实验')
    protocols = WINDOW_ARMS if full_p2 else ARMS
    prefix = 'windows' if full_p2 else 'heat'
    if rewards:
        # 奖励实验只改变全 P2 的平移评分，第一组始终是无奖励对照。
        protocols = ('full_p2', *rewards)
        prefix = 'reward'
    else:
        rewards = {}
    if compare_crops or compare_fusion:
        # 两项消融都固定全 P2 选窗和覆盖奖励，融合实验两组均用原版复检。
        protocols = ('guided', 'rescue') if compare_fusion else ('original_crop', 'fine_crop')
        prefix = 'fusion' if compare_fusion else 'crop_head'
        rewards = dict.fromkeys(protocols, 2.0)
    if shared or compare_shared:
        protocols = ('separate', 'shared') if compare_shared else ('shared',)
        prefix = 'sharing' if compare_shared else 'shared'
        rewards = dict.fromkeys(protocols, 2.0)
    folder = Path(__file__).with_name('outputs') / f'{prefix}-{split}-{uuid4().hex[:10]}'
    folder.mkdir(parents=True)
    print(folder, flush=True)

    images, gt = read_validation(ROOT / 'data/visdrone', limit, split, rgb=False)
    small = [a for a in gt.anns.values() if a['area'] <= 1024]
    tiny = sum(min(a['bbox'][2:]) * 640 / max(images[a['image_id'] - 1].shape[:2]) < 8 for a in small)
    report = dict(split=split, images=len(images), small=len(small), tiny=tiny, seeds=[],
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__, backend=type(gt).__module__)
    for seed in (0, 1):
        fine = ROOT / f'experiments/p3_detail/outputs/fine384/detail-s{seed}/weights/last.pt'
        weights = [fine]
        whole = WholeDetector(fine)
        crops = {}
        if not shared:
            weights.append(start_weight(seed))
            crops = dict.fromkeys(protocols, Detector(weights[1]))
        if shared or compare_shared:
            crops['shared'] = SharedCrop(whole)
        if compare_crops:
            crops['fine_crop'] = Detector(fine)

        def infer(image, arm):
            selection = 'full_p2' if arm in rewards else arm
            fusion = arm if compare_fusion else 'guided'
            return predict(image, selection, whole, crops[arm], reward=rewards.get(arm, 0.0), fusion=fusion)

        if whole.model.model.model[-1].stride.tolist() != [8, 16, 32, 4]:
            raise ValueError('检测尺度顺序不符')
        paths = {arm: folder / f'{seed}-{arm}.jsonl' for arm in protocols}
        with ExitStack() as stack:
            streams = {arm: stack.enter_context(path.open('w', encoding='utf8')) for arm, path in paths.items()}
            for image in images[:5]:
                for arm in protocols:
                    infer(image, arm)
            for i, image in enumerate(images, 1):
                offset = (i - 1) % len(protocols)
                budgets = set()
                reference_boxes = None
                for arm in protocols[offset:] + protocols[:offset]:
                    torch.cuda.synchronize()
                    start = perf_counter()
                    boxes, windows, proposed, heat = infer(image, arm)
                    elapsed = (perf_counter() - start) * 1000
                    if compare_shared:
                        # 复用冻结层应逐框一致，核对放在计时区间之外。
                        if reference_boxes is not None and not np.array_equal(reference_boxes, boxes):
                            raise ValueError(f'第 {i} 张图共享权重前后的输出不一致')
                        reference_boxes = boxes
                    if compare_crops or compare_fusion or compare_shared:
                        # 同一张图必须在完全相同的原图坐标裁片。
                        budgets.add(tuple(windows))
                    elif arm != 'full_p2' or rewards:
                        budgets.add(tuple((r - l, b - t) for l, t, r, b in windows))
                    elif len(windows) != proposed or proposed > 2:
                        raise ValueError(f'第 {i} 张图全 P2 窗口数异常')
                    row = dict(id=i, windows=windows, proposed=proposed, ms=elapsed, boxes=boxes.tolist(),
                               peak=float(heat.max()), mean=float(heat.mean()), above=float((heat >= .1).mean()))
                    print(json.dumps(row, separators=(',', ':')), file=streams[arm])
                if len(budgets) != 1:
                    raise ValueError(f'第 {i} 张图的窗口预算不同')
                if i % 100 == 0:
                    print(seed, i, flush=True)
        arms = {}
        for arm, path in paths.items():
            metrics, hits, tiny_hits = summarize(path, gt, images)
            if arm == protocols[0]:
                baseline = hits
            if arm == 'p2':
                mixed = hits
            arms[arm] = dict(**metrics, missed=len(small) - len(hits), tiny_missed=tiny - len(tiny_hits),
                             **window_stats(path, gt, images))
            arms[arm]['vs_' + protocols[0]] = paired_counts(baseline, hits)
            if rewards:
                arms[arm]['reward'] = rewards.get(arm, 0.0)
            elif arm == 'full_p2':
                arms[arm]['vs_mixed'] = paired_counts(mixed, hits)
            print(seed, arm, arms[arm], flush=True)
        digests = {}
        for path in weights:
            with path.open('rb') as stream:
                digests[str(path.relative_to(ROOT))] = hashlib.file_digest(stream, 'sha256').hexdigest()
        report['seeds'].append(dict(seed=seed, weights=digests, arms=arms))
        (folder / 'summary.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    return report


def window_stats(path, gt, images):
    # 评测时按标注中心落入同一个 16×10 网格的小目标数定义密集区，独立于选窗热图。
    dense = dense_full = full = fallback = 0
    crop_area = 0
    scores = []
    with path.open(encoding='utf8') as stream:
        for line in stream:
            row = json.loads(line)
            i = row['id']
            windows = row['windows']
            # 按实际裁入的像素累计，重叠部分随每次复检重复计入。
            crop_area += sum((r - l) * (b - t) for l, t, r, b in windows)
            fallback += max(0, len(windows) - row['proposed'])
            scores.append([row['peak'], row['mean'], row['above']])
            height, width = images[i - 1].shape[:2]
            cells = {}
            for obj in gt.imgToAnns[i]:
                if obj['area'] <= 1024:
                    x, y, w, h = obj['bbox']
                    key = (int((x + w / 2) * 16 / width), int((y + h / 2) * 10 / height))
                    cells.setdefault(key, []).append(obj)
            for objects in cells.values():
                count = sum(coverage(obj, windows) == 'full' for obj in objects)
                full += count
                if len(objects) >= 3:
                    dense += len(objects)
                    dense_full += count
    return dict(full=full, dense=dense, dense_full=dense_full, fallback=fallback,
                heat_means=np.mean(scores, axis=0).tolist(), crop_pixels=crop_area)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=('val', 'test'), default='val')
    parser.add_argument('--limit', type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--full-p2', action='store_true', help='同时评测原 P3、混合与全 P2 选窗')
    mode.add_argument('--compare-crops', action='store_true', help='固定全 P2 选窗与每框 2 分奖励，对照裁片模型')
    mode.add_argument('--compare-fusion', action='store_true', help='固定原版复检，对照区域替换和选择性保留')
    mode.add_argument('--shared', action='store_true', help='仅加载四尺度权重，裁片跳过 P2')
    mode.add_argument('--compare-shared', action='store_true', help='逐图对照独立权重与共享权重复检')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('图像数应大于零')
    run(args.split, args.limit, full_p2=args.full_p2, compare_crops=args.compare_crops,
        compare_fusion=args.compare_fusion, shared=args.shared, compare_shared=args.compare_shared)
