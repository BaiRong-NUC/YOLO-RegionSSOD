"""在固定训练子集上，配对训练 P3 分类或分类与框回归残差，冻结原权重与 BN。"""

import argparse
from functools import partial
from pathlib import Path
import random

import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
import yaml

from experiments.p3_detail.evaluate import ROOT, start_weight
from experiments.p3_detail.head_context import ContextClassifier


class ContextTrainer(DetectionTrainer):
    def __init__(self, *args, spatial, joint, **kwargs):
        self.spatial = spatial
        self.joint = joint
        super().__init__(*args, **kwargs)

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg, weights, verbose)
        branch = model.model[-1].cv3[0]
        branch[-1] = ContextClassifier(branch[-1], self.spatial)
        if self.joint:
            # 框分支同样只修正 P3 的分布回归 logits，原有 DFL 解码继续共用。
            box_branch = model.model[-1].cv2[0]
            box_branch[-1] = ContextClassifier(box_branch[-1], self.spatial)
        return model

    def build_optimizer(self, model, *args, **kwargs):
        # 在训练器的通用解冻逻辑之后绑定优化器，避免任何原始权重被更新。
        model.requires_grad_(False)
        trainable = []
        for module in model.modules():
            if isinstance(module, ContextClassifier):
                module.delta.requires_grad_(True)
                trainable.extend(module.delta.parameters())
        return torch.optim.AdamW(trainable, lr=self.args.lr0, weight_decay=self.args.weight_decay)

    def _model_train(self):
        super()._model_train()
        for module in self.model.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.eval()


def subset_data(project):
    project.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((ROOT / 'data/visdrone/dataset.yaml').read_text(encoding='utf8'))
    for split, count in [('train', 384), ('val', 32)]:
        files = sorted((ROOT / 'data/visdrone/images' / split).glob('*.jpg'))
        chosen = sorted(random.Random(2026).sample(files, count))
        manifest = project / f'{split}.txt'
        manifest.write_text(''.join(p.as_posix() + '\n' for p in chosen), encoding='utf8')
        config[split] = str(manifest)
    data = project / 'data.yaml'
    data.write_text(yaml.safe_dump(config), encoding='utf8')
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', required=True, type=int, choices=(0, 1))
    parser.add_argument('--arm', required=True, choices=('point', 'spatial', 'joint_point', 'joint_spatial'))
    parser.add_argument('--project', required=True, type=Path)
    args = parser.parse_args()
    project = args.project.resolve()
    data = subset_data(project)
    YOLO(str(start_weight(args.seed))).train(
        trainer=partial(ContextTrainer, spatial=args.arm.endswith('spatial'), joint=args.arm.startswith('joint_')), data=str(data),
        project=str(project), name=f'{args.arm}-s{args.seed}', seed=args.seed, epochs=8, batch=8,
        imgsz=640, optimizer='AdamW', lr0=0.001, nbs=8, warmup_epochs=0, workers=0, device=0,
        mosaic=0, close_mosaic=0, scale=0, translate=0, amp=False, deterministic=True,
        plots=False, max_det=500)


if __name__ == '__main__':
    main()
