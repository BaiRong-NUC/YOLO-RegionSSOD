"""用最后一轮 EMA 在原图坐标上重评五组，正反序各用一个种子。"""

import argparse
import hashlib
import json
from copy import deepcopy
from io import BytesIO
from time import perf_counter
from uuid import uuid4

import numpy as np
import thop
import torch

from reproduce.frfdet.config import ARMS, LOCAL, architecture
from experiments.window_shift.evaluate import match_objects


def average_precision(truth, detections, max_det=300):
    from pycocotools.cocoeval import COCOeval

    # 取同一张精度张量里的十类均值、第一类行人以及各面积段。
    if not detections:
        return dict(AP=0., AP50=0., pedestrian=0., AP_small=0., AP_medium=0., AP_large=0.)
    evaluator = COCOeval(truth, truth.loadRes(detections), 'bbox')
    evaluator.params.maxDets = [1, 10, max_det]
    evaluator.evaluate()
    evaluator.accumulate()
    precision = evaluator.eval['precision']
    values = dict(AP=precision[:, :, :, 0, -1], AP50=precision[0, :, :, 0, -1],
                  pedestrian=precision[:, :, 0, 0, -1], AP_small=precision[:, :, :, 1, -1],
                  AP_medium=precision[:, :, :, 2, -1], AP_large=precision[:, :, :, 3, -1])
    return {key: float(data[data >= 0].mean() * 100) for key, data in values.items()}


def operating_point(tp, fp, total):
    # 没有过阈值的预测时精确率未定义，召回和 F1 仍可计算。
    predicted = tp + fp
    return dict(tp=tp, fp=fp, precision=100 * tp / predicted if predicted else None,
                recall=100 * tp / total, f1=200 * tp / (total + predicted))


def read_model(path, arm, seed, epochs):
    # 只读取本机训练入口写出的检查点，核对实际图结构和训练预算。
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    network = checkpoint['ema'].float().eval()
    options = checkpoint['train_args']
    if checkpoint['epoch'] + 1 != epochs or options['seed'] != seed or options['epochs'] != epochs:
        raise ValueError(f'训练轮数或种子不匹配：{path}')
    expected = architecture(arm)
    for key in ('scale', 'nc', 'backbone', 'head'):
        if network.yaml[key] != expected[key]:
            raise ValueError(f'架构不匹配：{path} {key}')
    return network


@torch.inference_mode()
def score(network, images, truth, output):
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils.ops import non_max_suppression, scale_boxes

    resize = LetterBox((640, 640), auto=False)
    params = sum(p.numel() for p in network.parameters())
    # 统一测量仅包含半精度 EMA 模型的序列化大小，排除优化器和训练日志。
    buffer = BytesIO()
    torch.save({'model': network.half()}, buffer)
    size_mb = buffer.tell() / 1e6
    # 直接用完整输入统计计算量，避免用 32 像素样例按面积外推注意力开销。
    macs, _ = thop.profile(deepcopy(network.float()), inputs=(torch.zeros(1, 3, 640, 640),), verbose=False)
    gflops = 2 * macs / 1e9
    model = network.cuda().fuse(verbose=False)

    def predict(image):
        rgb = resize(image=image)[:, :, ::-1].transpose(2, 0, 1)
        tensor = torch.from_numpy(np.ascontiguousarray(rgb)).cuda().float().div_(255)
        output = model(tensor.unsqueeze(0))[0]
        boxes = non_max_suppression(output, conf_thres=0.001, iou_thres=0.7, max_det=300)[0]
        boxes[:, :4] = scale_boxes((640, 640), boxes[:, :4], image.shape)
        return boxes.cpu().numpy()

    for image in images[:5]:
        predict(image)
    detections, elapsed = [], []
    tp = fp = 0
    for index, image in enumerate(images, 1):
        torch.cuda.synchronize()
        start = perf_counter()
        boxes = predict(image)
        torch.cuda.synchronize()
        elapsed.append((perf_counter() - start) * 1000)
        if not np.isfinite(boxes).all():
            raise ValueError(f'第 {index} 张图预测非有限')
        events = []
        _, errors = match_objects(boxes, truth.imgToAnns[index], 0.25, events=events)
        tp += len(events) - errors
        fp += errors
        for x, y, right, bottom, score, label in boxes:
            detections.append(dict(image_id=index, category_id=int(label) + 1, score=float(score),
                                   bbox=list(map(float, (x, y, right - x, bottom - y)))))
    output.mkdir()
    (output / 'predictions.json').write_text(json.dumps(detections), encoding='utf8')
    (output / 'ms.json').write_text(json.dumps(elapsed), encoding='utf8')
    mean_ms = float(np.mean(elapsed))
    return dict(params=params, size_mb=size_mb, gflops=gflops, detections=len(detections),
                mean_ms=mean_ms, fps=1000 / mean_ms, p95_ms=float(np.percentile(elapsed, 95)),
                **operating_point(tp, fp, len(truth.anns)), **average_precision(truth, detections))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--formal', action='store_true')
    parser.add_argument('--split', choices=('val', 'test'), required=True)
    args = parser.parse_args()
    # 先启用 COCO 兼容后端，再导入共用数据与评测模块。
    import faster_coco_eval
    faster_coco_eval.init_as_pycocotools()
    from scripts.reproduce.frfdet.train import load_author
    from scripts.reproduce.sahi.evaluate_visdrone import ROOT, read_validation
    load_author()
    torch.set_num_threads(4)
    project = LOCAL / ('formal' if args.formal else 'pilot')
    epochs = 300 if args.formal else 30
    images, truth = read_validation(ROOT / 'data/visdrone', None, args.split, rgb=False)
    output = project / f'{args.split}-{uuid4().hex[:10]}'
    output.mkdir()
    print(output, flush=True)
    report = dict(split=args.split, epochs=epochs, images=len(images), objects=len(truth.anns), gpu=torch.cuda.get_device_name(),
                  torch=torch.__version__, backend=type(truth).__module__, runs=[])
    for seed in range(3 if args.formal else 2):
        for arm in (ARMS if seed % 2 == 0 else reversed(ARMS)):
            name = f'{arm}-s{seed}'
            path = project / name / 'weights/last.pt'
            model = read_model(path, arm, seed, epochs)
            with path.open('rb') as f:
                sha256 = hashlib.file_digest(f, 'sha256').hexdigest()
            row = dict(arm=arm, seed=seed, sha256=sha256, **score(model, images, truth, output / name))
            del model
            print(row, flush=True)
            report['runs'].append(row)
            temporary = output / 'summary.tmp'
            temporary.write_text(json.dumps(report, indent=2), encoding='utf8')
            temporary.replace(output / 'summary.json')


if __name__ == '__main__':
    main()
