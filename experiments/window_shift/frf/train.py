"""复用原共享方案的起点、抽样和训练参数。"""

from functools import partial

import torch
from ultralytics import YOLO

from experiments.p3_detail.train_fine_head import FineTrainer, start_weight, subset_data
from experiments.window_shift.frf.head import ARMS, OUTPUT, install


class SharedTrainer(FineTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        return install(super().get_model(cfg, weights, verbose), self.arm)

    def build_optimizer(self, model, *args, **kwargs):
        optimizer = super().build_optimizer(model, *args, **kwargs)
        extra = model.model[-1].extra
        extra.requires_grad_(True)
        optimizer.add_param_group({'params': extra.parameters()})
        return optimizer


def main():
    data = subset_data(OUTPUT)
    for arm in ARMS:
        for seed in (0, 1):
            name = f'{arm}-s{seed}'
            last = OUTPUT / name / 'weights/last.pt'
            if last.exists() and torch.load(last, map_location='cpu', weights_only=False)['epoch'] == -1:
                continue
            YOLO(str(start_weight(seed))).train(
                trainer=partial(SharedTrainer, arm=arm), data=str(data), project=str(OUTPUT),
                name=name, exist_ok=True, seed=seed, epochs=4, batch=4, imgsz=640,
                optimizer='AdamW', lr0=0.0005, nbs=4, warmup_epochs=0, workers=0, device=0,
                mosaic=0, close_mosaic=0, scale=0, translate=0, amp=False, deterministic=True,
                plots=False, max_det=500)


if __name__ == '__main__':
    main()
