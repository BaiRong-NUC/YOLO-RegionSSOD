"""对上轮相同窗口重放四尺度复检，按 NMS 来源分别校准裁片输出阈值。"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from ultralytics.utils.nms import non_max_suppression

from experiments.window_shift.evaluate import match_objects, paired_counts
from experiments.window_shift.inference import Detector, HeatPredictor
from scripts.reproduce.sahi.evaluate_visdrone import ROOT, read_validation


class SourcePredictor(HeatPredictor):
    def postprocess(self, preds, img, orig_imgs):
        # 固定 640 输入，按 P3、P4、P5、P2 排列。保留 NMS 前的索引，避免按框大小猜来源。
        boxes, indices = non_max_suppression(preds, self.args.conf, self.args.iou,
                                             max_det=self.args.max_det, return_idxs=True)
        self.is_p2 = indices[0].flatten() >= 8400
        return self.construct_results(boxes, img, orig_imgs)


class SourceDetector(Detector):
    predictor_class = SourcePredictor


def tag_boxes(detector, image, row):
    # 只提高 0.25 以上的门槛，已被过滤的框无需重放。按六列精确核对裁片框。
    boxes = np.array(row['boxes'], dtype=float).reshape(-1, 6)
    boxes = boxes[boxes[:, 4] >= .25]
    sources = np.zeros(len(boxes), dtype=int)
    for left, top, right, bottom in row['windows']:
        local = detector.forward(image[top:bottom, left:right]).cpu().numpy().copy()
        local[:, :4] += [left, top, left, top]
        for box, p2 in zip(local, detector.model.predictor.is_p2.tolist(), strict=True):
            if box[4] < .25:
                continue
            matches = np.flatnonzero((boxes == box).all(axis=1) & (sources == 0))
            if len(matches) != 1:
                raise ValueError(f"图 {row['id']} 裁片预测无法唯一对齐 {box}")
            sources[matches[0]] = 2 if p2 else 1
    return np.column_stack((boxes, sources))


def replay(folder, seed, images, run):
    weights = ROOT / f'experiments/p3_detail/outputs/fine384/detail-s{seed}/weights/last.pt'
    with weights.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != run['weights'][str(weights.relative_to(ROOT))]:
            raise ValueError('复检权重不一致')
    detector = SourceDetector(weights)
    if detector.model.model.model[-1].stride.tolist() != [8, 16, 32, 4]:
        raise ValueError('检测层顺序异常')
    samples = []
    with (folder / f'{seed}-fine_crop.jsonl').open() as stream:
        for i, (line, image) in enumerate(zip(stream, images, strict=True), 1):
            row = json.loads(line)
            if row['id'] != i:
                raise ValueError('图像顺序不一致')
            samples.append(tag_boxes(detector, image, row))
            if i % 250 == 0:
                print(seed, i, flush=True)
    return samples


def filtered(boxes, source, threshold):
    # 来源 0 为整图，1 为裁片原三层，2 为裁片 P2。过滤在 NMS 和合并后执行。
    return boxes[(boxes[:, 6] < source) | (boxes[:, 4] >= threshold)]


def calibrate(samples, truth, source, target):
    # 每移除一个分数档，重新匹配受影响的图像。低分框可能接替刚删除的框。
    fps = [match_objects(boxes, anns, .25)[1] for boxes, anns in zip(samples, truth, strict=True)]
    total = sum(fps)
    if total <= target:
        raise ValueError('验证集没有新增误检')
    pending = {'half': (total + target) // 2, 'equal': target}
    changes = {}
    for i, boxes in enumerate(samples):
        for score in boxes[boxes[:, 6] >= source, 4]:
            changes.setdefault(score, set()).add(i)
    thresholds = {}
    for score, affected in sorted(changes.items()):
        threshold = float(np.nextafter(np.float32(score), np.float32(np.inf)))
        for i in affected:
            kept = filtered(samples[i], source, threshold)
            fp = match_objects(kept, truth[i], .25)[1]
            total += fp - fps[i]
            fps[i] = fp
        for name, budget in pending.items():
            if total <= budget:
                thresholds.setdefault(name, threshold)
        if len(thresholds) == len(pending):
            return thresholds
    raise ValueError('仅调整该分支无法达到误检目标')


def measure(samples, truth):
    hits = set()
    fp = 0
    for boxes, anns in zip(samples, truth, strict=True):
        found, false = match_objects(boxes, anns, .25)
        hits.update(found)
        fp += false
    return hits, fp


def run_split(folder, split, frozen, reuse):
    report = json.loads((folder / 'summary.json').read_text())
    if report['split'] != split or len(report['seeds']) != 2:
        raise ValueError('需要完整的双权重裁片对照')
    images, gt = read_validation(ROOT / 'data/visdrone', None, split, rgb=False)
    truth = [gt.imgToAnns[i] for i in range(1, len(images) + 1)]
    results = []
    for run in report['seeds']:
        seed = run['seed']
        path = folder / f'{seed}-sources.npz'
        if reuse:
            with np.load(path) as data:
                samples = list(data.values())
        else:
            samples = replay(folder, seed, images, run)
            np.savez_compressed(path, *samples)
        with (folder / f'{seed}-original_crop.jsonl').open() as stream:
            baseline, target = measure((np.asarray(json.loads(line)['boxes']).reshape(-1, 6)
                                        for line in stream), truth)
        for arm, (hits, fp) in [('original_crop', (baseline, target)), ('fine_crop', measure(samples, truth))]:
            reference = run['arms'][arm]
            if (report['small'] - len(hits), fp) != (reference['missed'], reference['fp']):
                raise ValueError(f'{arm} 0.25 工作点复核失败')
        for source, scope in [(1, 'crop'), (2, 'p2')]:
            key = f'{seed}-{scope}'
            if split == 'val':
                frozen[key] = calibrate(samples, truth, source, target)
            for name, threshold in frozen[key].items():
                hits, fp = measure((filtered(boxes, source, threshold) for boxes in samples), truth)
                row = dict(seed=seed, scope=scope, budget=name, threshold=threshold, fp=fp,
                           delta_fp=fp-target, missed=report['small']-len(hits), **paired_counts(baseline, hits))
                print(split, row, flush=True)
                results.append(row)
    (folder / 'thresholds.json').write_text(json.dumps(results, indent=2), encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('val', type=Path)
    parser.add_argument('test', type=Path)
    parser.add_argument('--reuse', action='store_true', help='使用已重放的来源记录')
    args = parser.parse_args()
    frozen = {}
    run_split(args.val, 'val', frozen, args.reuse)
    run_split(args.test, 'test', frozen, args.reuse)
