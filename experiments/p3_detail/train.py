"""从同一份起点权重继续训练一组；各组共享数据、优化器、轮数和选权重规则。"""

import argparse
from functools import partial
from pathlib import Path
import random

import yaml
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer

from experiments.p3_detail.evaluate import ROOT, start_weight
from experiments.p3_detail.model import install_branch


class DetailTrainer(DetectionTrainer):
    def __init__(self, *args, arm, **kwargs):
        self.arm = arm
        super().__init__(*args, **kwargs)

    def get_model(self, cfg=None, weights=None, verbose=True):
        # 先由原训练器完整装入基线权重，再接入零初始化的残差支路。
        model = super().get_model(cfg, weights, verbose)
        return install_branch(model, self.arm)


def pilot_data(project):
    # 固定先导图像，以相同训练子集和验证子集比较各个实验臂。
    project.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((ROOT / 'data/visdrone/dataset.yaml').read_text(encoding='utf8'))
    for split, count in [('train', 96), ('val', 32)]:
        images = sorted((ROOT / 'data/visdrone/images' / split).glob('*.jpg'))
        paths = sorted(random.Random(2026).sample(images, count))
        manifest = project / f'{split}.txt'
        manifest.write_text(''.join(path.as_posix() + '\n' for path in paths), encoding='utf8')
        config[split] = str(manifest)
    dataset = project / 'dataset.yaml'
    dataset.write_text(yaml.safe_dump(config), encoding='utf8')
    return dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', required=True, choices=list('ABCD'))
    parser.add_argument('--seed', type=int, required=True, choices=(0, 1))
    parser.add_argument('--data', type=Path, default=ROOT / 'data/visdrone/dataset.yaml')
    parser.add_argument('--pilot', action='store_true', help='96 张训练图、32 张验证图、3 轮先导实验')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--project', type=Path, default=Path(__file__).with_name('outputs') / 'train')
    args = parser.parse_args()
    if args.pilot:
        args.project = args.project / 'pilot'
        args.data = pilot_data(args.project.resolve())
        args.epochs = 3
    model = YOLO(str(start_weight(args.seed)))
    model.train(trainer=partial(DetailTrainer, arm=args.arm), data=str(args.data.resolve()),
                project=str(args.project.resolve()), name=f'{args.arm}-s{args.seed}',
                epochs=args.epochs, batch=args.batch, seed=args.seed, imgsz=640, device=0,
                optimizer='SGD', lr0=0.001, patience=0, workers=0, amp=False, deterministic=True,
                plots=False, max_det=500)


if __name__ == '__main__':
    main()
