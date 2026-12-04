"""冻结原网，从 train 原始标注学习同预算逐点和空间质量修正。"""

import argparse
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F
from torchvision.ops import box_convert, box_iou
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox

from experiments.p3_detail.evaluate import ROOT, start_weight
from experiments.p3_detail.quality_head import ContextQualityDetect, QualityAdapter, adjusted_boxes, anchor_features
from scripts.reproduce.esod.evaluate_visdrone import prepare_image


@torch.no_grad()
def collect(model, files):
    pad = LetterBox(new_shape=(640, 640), auto=False)
    data = ROOT / 'data/visdrone/original_annotations/train'
    batches = []
    for path in files:
        image, targets = prepare_image(path, data / f'{path.stem}.txt')
        h, w = image.shape[:2]
        gain = 640 / max(h, w)
        top = round((640 - round(h * gain)) / 2 - .1)
        left = round((640 - round(w * gain)) / 2 - .1)
        rgb = np.ascontiguousarray(pad(image=image)[:, :, ::-1].transpose(2, 0, 1))
        decoded, raw = model(torch.from_numpy(rgb).cuda().float().unsqueeze(0) / 255)
        # 保留置信度最高的候选及随机尾部样本，让弱小目标也能参与训练。
        score = decoded[0, 4:].amax(0)
        ordered = score.argsort(descending=True)
        tail = ordered[384:][score[ordered[384:]] > .003]
        idx = torch.cat([ordered[:384], tail[torch.randperm(len(tail), device='cuda')[:384]]])
        features = [anchor_features(decoded, raw['feats'], spatial)[0, idx] for spatial in (False, True)]
        boxes = decoded[0, :4].T[idx]
        cls_target = torch.zeros_like(decoded[0, 4:].T[idx])
        box_target = boxes.clone()
        positive = torch.zeros(len(idx), dtype=torch.bool, device='cuda')
        if targets:
            labels, xywh = zip(*targets)
            gt = boxes.new_tensor(xywh) * gain
            gt[:, 0] += left
            gt[:, 1] += top
            gt = box_convert(gt, 'xywh', 'cxcywh')
            iou = box_iou(box_convert(boxes, 'cxcywh', 'xyxy'), box_convert(gt, 'cxcywh', 'xyxy'))
            best, match = iou.max(1)
            positive = best >= .35
            box_target = gt[match]
            classes = torch.tensor(labels, device='cuda')[match] - 1
            cls_target[positive, classes[positive]] = best[positive].square()
        batches.append((*features, boxes, raw['scores'][0].T[idx], cls_target, box_target, positive))
    return [torch.cat(col) for col in zip(*batches)]


def train(weight, files, output, seed):
    torch.manual_seed(2026)
    detector = YOLO(str(weight))
    model = detector.model.cuda().float().eval()
    point, context, boxes, logits, labels, target, positive = collect(model, files)
    for spatial, features in ((False, point), (True, context)):
        torch.manual_seed(2026)
        adapter = QualityAdapter(logits.shape[1]).cuda()
        optimizer = torch.optim.AdamW(adapter.parameters(), lr=.002)
        for _ in range(8):
            for idx in torch.randperm(len(features), device='cuda').split(2048):
                delta = adapter(features[idx])
                cls = F.binary_cross_entropy_with_logits(logits[idx] + 3 * delta[:, 4:].tanh(), labels[idx])
                pos = positive[idx]
                # 仅匹配到标注的候选学习框误差，按各自尺寸归一化。
                denom = boxes[idx, 2:].clamp_min(1).repeat(1, 2)
                residual = (adjusted_boxes(boxes[idx], delta) - target[idx]) / denom
                box = (F.smooth_l1_loss(residual, torch.zeros_like(residual), beta=.1, reduction='none')
                       * pos[:, None]).sum() / (4 * pos.sum().clamp_min(1))
                loss = cls + .3 * box + .0005 * delta.square().mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        head = model.model[-1]
        head.__class__ = ContextQualityDetect
        head.spatial = spatial
        head.adapter = adapter.eval()
        arm = 'spatial' if spatial else 'point'
        torch.save({'model': model.cpu(), 'train_args': detector.overrides}, output / f'{arm}-s{seed}.pt')
        model.cuda()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    files = random.Random(20261204).sample(sorted((ROOT / 'data/visdrone/images/train').glob('*.jpg')), 512)
    (args.output / 'train.txt').write_text('\n'.join(p.name for p in files), encoding='utf8')
    for seed in (0, 1):
        train(start_weight(seed), files, args.output, seed)


if __name__ == '__main__':
    main()
