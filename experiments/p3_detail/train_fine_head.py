"""固定整图和原模型，只训练额外的步长 4 检测分支。"""

import argparse
from functools import partial
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer

from experiments.p3_detail.evaluate import start_weight
from experiments.p3_detail.fine_head import install_fine_head
from experiments.p3_detail.train_head import subset_data


class FineTrainer(DetectionTrainer):
    def __init__(self, *args, arm, **kwargs):
        self.arm = arm
        super().__init__(*args, **kwargs)

    def get_model(self, cfg=None, weights=None, verbose=True):
        return install_fine_head(super().get_model(cfg, weights, verbose), self.arm == 'pooled', self.arm == 'coarse')

    def build_optimizer(self, model, *args, **kwargs):
        model.requires_grad_(False)
        head = model.model[-1]
        for branch in (head.detail, head.cv2[-1], head.cv3[-1]):
            branch.requires_grad_(True)
        return torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=self.args.lr0,
                                 weight_decay=self.args.weight_decay)

    def _model_train(self):
        super()._model_train()
        # 原三尺度及骨干的运行统计同样冻结，以保留原检测路径。
        for module in self.model.modules():
            if isinstance(module, torch.nn.BatchNorm2d) and not module.weight.requires_grad:
                module.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=(0, 1), required=True)
    parser.add_argument('--arm', choices=('detail', 'pooled', 'coarse'), required=True)
    parser.add_argument('--project', type=Path, default=Path(__file__).with_name('outputs') / 'fine384')
    args = parser.parse_args()
    project = args.project.resolve()
    data = subset_data(project)
    YOLO(str(start_weight(args.seed))).train(
        trainer=partial(FineTrainer, arm=args.arm), data=str(data),
        project=str(project), name=f'{args.arm}-s{args.seed}', seed=args.seed, epochs=4, batch=4,
        imgsz=640, optimizer='AdamW', lr0=0.0005, nbs=4, warmup_epochs=0, workers=0, device=0,
        mosaic=0, close_mosaic=0, scale=0, translate=0, amp=False, deterministic=True,
        plots=False, max_det=500)


if __name__ == '__main__':
    main()
