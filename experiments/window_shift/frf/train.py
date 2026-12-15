"""复用原共享方案的起点、抽样和训练参数。"""

import argparse
from functools import partial
from shutil import copyfile

import torch
from ultralytics import YOLO

from experiments.p3_detail.train_fine_head import FineTrainer, start_weight, subset_data
from experiments.window_shift.frf.head import ARMS, MILESTONES, OUTPUT, STAGE2, STAGE2_ARMS, install


class SharedTrainer(FineTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        return install(super().get_model(cfg, weights, verbose), self.arm)

    def build_optimizer(self, model, *args, **kwargs):
        optimizer = super().build_optimizer(model, *args, **kwargs)
        extra = model.model[-1].extra
        extra.requires_grad_(True)
        optimizer.add_param_group({'params': extra.parameters()})
        return optimizer


def save_milestone(trainer):
    # 训练器从 0 计数，最终轮由训练器自己精简并保存至 last.pt。
    epoch = trainer.epoch + 1
    if epoch in MILESTONES[:-1]:
        copyfile(trainer.last, trainer.wdir / f'round-{epoch}.pt')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage2', action='store_true')
    stage2 = parser.parse_args().stage2
    output = STAGE2 if stage2 else OUTPUT
    epochs = MILESTONES[-1] if stage2 else 4
    data = subset_data(output)
    for arm in (STAGE2_ARMS if stage2 else ARMS):
        for seed in (0, 1):
            name = f'{arm}-s{seed}'
            last = output / name / 'weights/last.pt'
            if last.exists() and torch.load(last, map_location='cpu', weights_only=False)['epoch'] == -1:
                if not stage2 or all((last.parent / f'round-{n}.pt').exists() for n in MILESTONES[:-1]):
                    continue
            network = YOLO(str(start_weight(seed)))
            if stage2:
                network.add_callback('on_model_save', save_milestone)
            trainer = FineTrainer if arm == 'shared' else SharedTrainer
            network.train(
                trainer=partial(trainer, arm=arm), data=str(data), project=str(output),
                name=name, exist_ok=True, seed=seed, epochs=epochs, batch=4, imgsz=640,
                optimizer='AdamW', lr0=0.0005, nbs=4, warmup_epochs=0, workers=0, device=0,
                mosaic=0, close_mosaic=0, scale=0, translate=0, amp=False, deterministic=True,
                plots=False, max_det=500)


if __name__ == '__main__':
    main()
