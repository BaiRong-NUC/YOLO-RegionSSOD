"""从训练整图估计 BN，比较统一统计与按画面选择的统计。"""

import argparse
import hashlib
import json
from pathlib import Path
import random

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox


def scene_value(image, feature):
    # 缩略图不填充，避免把填充比例当成亮度或纹理。
    thumb = cv2.cvtColor(cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    if feature == 'light':
        return float(thumb.mean())
    if feature == 'texture':
        return float(np.abs(cv2.Laplacian(thumb, cv2.CV_32F)).mean())
    raise ValueError(feature)


def read_model(path):
    if Path(path).suffix == '.json':
        return SceneDetector(Path(path))
    return YOLO(str(path))


class SceneDetector:
    """两个模型使用相同卷积权重和不同 BN 统计，每张图只运行一个。"""

    def __init__(self, path):
        config = json.loads(path.read_text(encoding='utf8'))
        self.feature = config['feature']
        self.threshold = config['threshold']
        self.models = []
        for name, digest in config['models']:
            weight = path.parent / name
            with weight.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
                    raise ValueError(f'场景模型校验失败 {weight}')
            self.models.append(YOLO(str(weight)))

    def predict(self, image, **kwargs):
        index = int(scene_value(image, self.feature) > self.threshold)
        return self.models[index].predict(image, **kwargs)


@torch.inference_mode()
def calibrate(weight, samples, output):
    detector = YOLO(str(weight))
    model = detector.model.float().cuda().eval()
    # 只更新 BN 缓冲区，卷积、检测头及 BN 的仿射参数全部冻结。
    for bn in model.modules():
        if isinstance(bn, torch.nn.BatchNorm2d):
            bn.reset_running_stats()
            bn.momentum = None
            bn.train()
    for offset in range(0, len(samples), 8):
        data = torch.from_numpy(np.stack(samples[offset:offset + 8])).cuda().float().div_(255)
        model(data)
    torch.save({'model': model.eval().cpu(), 'train_args': detector.overrides}, output)


def main():
    from experiments.p3_detail.evaluate import ROOT, start_weight

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    files = random.Random(20261204).sample(sorted((ROOT / 'data/visdrone/images/train').glob('*.jpg')), 512)
    features = {'light': [], 'texture': []}
    tensors = []
    pad = LetterBox(new_shape=(640, 640), auto=False)
    for file in files:
        image = cv2.imread(str(file))
        for feature in features:
            features[feature].append(scene_value(image, feature))
        tensors.append(np.ascontiguousarray(pad(image=image)[:, :, ::-1].transpose(2, 0, 1)))
    (args.output / 'train.txt').write_text('\n'.join(f.name for f in files), encoding='utf8')
    for seed in (0, 1):
        weight = start_weight(seed)
        calibrate(weight, tensors, args.output / f'static-s{seed}.pt')
        for feature, values in features.items():
            threshold = float(np.median(values))
            models = []
            for high in (False, True):
                selected = [x for x, value in zip(tensors, values) if (value > threshold) == high]
                out = args.output / f'{feature}-{int(high)}-s{seed}.pt'
                calibrate(weight, selected, out)
                with out.open('rb') as stream:
                    models.append((out.name, hashlib.file_digest(stream, 'sha256').hexdigest()))
            config = dict(feature=feature, threshold=threshold, models=models)
            (args.output / f'{feature}-s{seed}.json').write_text(json.dumps(config, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
