"""按共享方案逐图测量 test-dev，保存逐图证据和两份起点的指标。"""

import hashlib
import json
from time import perf_counter

import numpy as np
import thop
import torch

if __name__ == '__main__':
    # 读取数据的模块导入时即绑定 COCO 类，需先统一加速后端。
    import faster_coco_eval
    faster_coco_eval.init_as_pycocotools()

from experiments.window_shift.frf.head import ARMS, OUTPUT
from experiments.window_shift.heat_ablation import ROOT, SharedCrop, WholeDetector, predict, read_validation
from experiments.window_shift.evaluate import match_objects
from experiments.p3_detail.evaluate import start_weight
from scripts.reproduce.frfdet.evaluate import average_precision, operating_point


def weight(arm, seed):
    if arm == 'shared':
        return ROOT / f'experiments/p3_detail/outputs/fine384/detail-s{seed}/weights/last.pt'
    return OUTPUT / f'{arm}-s{seed}/weights/last.pt'


def profile(model, arm, seed):
    # 逐张量对齐原始三路，在卷积融合前统计参数及单次前向计算量。
    head = model.model[-1]
    sample = torch.zeros(1, 3, 640, 640)
    if arm != 'shared':
        reference = WholeDetector(weight('shared', seed)).model.model
        if ''.join(head.extra) != arm:
            raise ValueError('组合与权重不符')
        state = model.state_dict()
        for key, value in reference.state_dict().items():
            if not key.startswith(('model.23.detail.', 'model.23.cv2.3.', 'model.23.cv3.3.')):
                if not torch.equal(value, state[key]):
                    raise ValueError(f'冻结路径发生变化 {key}')
    whole = thop.profile(model, inputs=(sample,), verbose=False)[0] * 2e-9
    with head.use_crop(head.crop_view()):
        crop = thop.profile(model, inputs=(sample,), verbose=False)[0] * 2e-9
    if round(crop, 2) != 21.69:
        raise ValueError(f'裁片计算量发生变化 {crop}')
    return dict(params=sum(p.numel() for p in model.parameters()) / 1e6,
                whole_gflops=whole, crop_gflops=crop)


def collect(images, path, whole):
    crop = SharedCrop(whole)
    for image in images[:5]:
        predict(image, 'full_p2', whole, crop, reward=2.)
    with path.open('w', encoding='utf8') as stream:
        for index, image in enumerate(images, 1):
            torch.cuda.synchronize()
            start = perf_counter()
            boxes, windows, _, _ = predict(image, 'full_p2', whole, crop, reward=2.)
            elapsed = (perf_counter() - start) * 1000
            if len(windows) > 2 or len(boxes) > 500 or not np.isfinite(boxes).all():
                raise ValueError(f'第 {index} 张预测异常')
            row = dict(id=index, ms=elapsed, windows=windows, boxes=boxes.tolist())
            print(json.dumps(row, separators=(',', ':')), file=stream)
            if index % 400 == 0:
                print(path.stem, index, flush=True)


def score(path, gt):
    detections, times = [], []
    tp = fp = crops = 0
    with path.open(encoding='utf8') as stream:
        for index, line in enumerate(stream, 1):
            row = json.loads(line)
            if row['id'] != index:
                raise ValueError('图像序号不连续')
            boxes = np.asarray(row['boxes'], dtype=np.float32).reshape(-1, 6)
            _, false = match_objects(boxes, gt.imgToAnns[index], .25)
            fp += false
            tp += int((boxes[:, 4] >= .25).sum()) - false
            crops += len(row['windows'])
            times.append(row['ms'])
            for left, top, right, bottom, confidence, category in boxes:
                detections.append(dict(image_id=index, category_id=int(category) + 1,
                                       score=float(confidence), bbox=list(map(float, (
                                           left, top, right - left, bottom - top)))))
    if len(times) != len(gt.imgs):
        raise ValueError('评测记录不完整')
    return dict(images=len(times), crops=crops, mean_ms=float(np.mean(times)), fps=1000 / float(np.mean(times)),
                **operating_point(tp, fp, len(gt.anns)), **average_precision(gt, detections, max_det=500))


def historical(gt):
    # 两列既有参照复用逐图检测框与原计时，统一重算十四项指标。
    folder = ROOT / 'experiments/combined/outputs/test-e8b6c5e57f'
    summary = json.loads((folder / 'summary.json').read_text())
    for seed in (0, 1):
        checkpoint = start_weight(seed)
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if digest not in summary['seeds'][seed]['weights'].values():
            raise ValueError('历史起点不匹配')
        model = WholeDetector(checkpoint).model.model
        cost = thop.profile(model, inputs=(torch.zeros(1, 3, 640, 640),), verbose=False)[0] * 2e-9
        for arm in ('whole', 'guided'):
            metrics = score(folder / f'{seed}-{arm}.jsonl', gt)
            record = dict(arm=arm, seed=seed, sha256=digest, gpu=summary['gpu'], torch=summary['torch'],
                          size_mb=checkpoint.stat().st_size / 1e6, params=sum(p.numel() for p in model.parameters()) / 1e6,
                          gflops=cost * (1 + metrics['crops'] / len(gt.imgs)), **metrics)
            (OUTPUT / f'{arm}-s{seed}.json').write_text(json.dumps(record, indent=2), encoding='utf8')


def main():
    images, gt = read_validation(ROOT / 'data/visdrone', None, 'test', rgb=False)
    if not all((OUTPUT / f'{arm}-s{seed}.json').exists() for arm in ('whole', 'guided') for seed in (0, 1)):
        historical(gt)
    for seed in (0, 1):
        order = ('shared', *ARMS)
        for arm in reversed(order) if seed else order:
            checkpoint = weight(arm, seed)
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            result = OUTPUT / f'{arm}-s{seed}.json'
            if result.exists() and json.loads(result.read_text())['sha256'] == digest:
                continue
            whole = WholeDetector(checkpoint)
            costs = profile(whole.model.model, arm, seed)
            path = result.with_suffix('.jsonl')
            collect(images, path, whole)
            metrics = score(path, gt)
            gflops = costs['whole_gflops'] + costs['crop_gflops'] * metrics['crops'] / len(images)
            record = dict(arm=arm, seed=seed, sha256=digest, torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                          size_mb=checkpoint.stat().st_size / 1e6, gflops=gflops, **costs, **metrics)
            print(record, flush=True)
            temp = result.with_suffix('.tmp')
            temp.write_text(json.dumps(record, indent=2), encoding='utf8')
            temp.replace(result)


if __name__ == '__main__':
    main()
