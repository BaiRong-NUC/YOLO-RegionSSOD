"""相同解码图轮换模型顺序，单 GPU 测整图到 CPU 检测框的延迟。"""

import argparse
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import torch

from experiments.p3_detail.scene_bn import read_model
from experiments.p3_detail.content_grid import input_size
from experiments.p3_detail.context import CONTEXT, apply_context
from experiments.p3_detail.evaluate import ROOT, read_validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', nargs=2, action='append', required=True, metavar=('ARM', 'CHECKPOINT'))
    args = parser.parse_args()
    images, _ = read_validation(ROOT / 'data/visdrone', 64, 'val', rgb=False)
    models = []
    for arm, path in args.model:
        if arm not in CONTEXT:
            parser.error(f'未知实验臂 {arm}')
        model = read_model(path)
        if arm != 'original':
            apply_context(model.model, arm)
        models.append((model, arm))

    def predict(index, image):
        model, arm = models[index]
        size = input_size(arm, image)
        return model.predict(image, imgsz=size, rect=False, conf=0.001, iou=0.7,
                             max_det=500, verbose=False, device=0)[0].boxes.data.cpu().numpy()

    for i in range(len(models)):
        for image in images[:8]:
            predict(i, image)
    durations = [[] for _ in models]
    for repeat in range(2):
        for j, image in enumerate(images):
            order = [(i + j) % len(models) for i in range(len(models))]
            for i in (order if repeat == 0 else reversed(order)):
                torch.cuda.synchronize()
                start = perf_counter()
                predict(i, image)
                durations[i].append((perf_counter() - start) * 1000)
    runs = [dict(arm=arm, weight=weight, mean_ms=np.mean(ms), median_ms=np.median(ms),
                 p95_ms=np.percentile(ms, 95), ms=ms) for (arm, weight), ms in zip(args.model, durations)]
    output = Path(__file__).with_name('outputs') / f'latency-{uuid4().hex[:10]}.json'
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(), images=64, repeats=2, runs=runs),
                                 indent=2), encoding='utf8')
    print(output)


if __name__ == '__main__':
    main()
