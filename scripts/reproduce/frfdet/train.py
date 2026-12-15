"""在独立进程中使用作者版 Ultralytics 训练配对模型。"""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import yaml

from reproduce.frfdet.config import ARMS, AUTHOR, LOCAL, architecture, train_files
from scripts.reproduce.esod.author_val import prepare
from scripts.reproduce.esod.evaluate_visdrone import ROOT, VISDRONE_NAMES


def load_author():
    # 上游发布的是包内容，缺失的 hub 仅从同版 PyPI 补齐，避免改动子模块与本机安装。
    deps = LOCAL / 'deps'
    hub = deps / 'ultralytics/hub'
    if not hub.is_dir():
        raise FileNotFoundError('请按复现卡安装 local/deps 依赖')
    runtime = LOCAL / 'runtime'
    if not runtime.exists():
        with TemporaryDirectory(dir=LOCAL) as temp:
            package = Path(temp) / 'runtime/ultralytics'
            shutil.copytree(AUTHOR, package, ignore=shutil.ignore_patterns('.git', '__pycache__'))
            shutil.copytree(hub, package / 'hub')
            package.parent.rename(runtime)
    os.environ.update(YOLO_CONFIG_DIR=str(LOCAL), YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false')
    sys.path[:0] = [str(runtime), str(deps)]
    import ultralytics
    if Path(ultralytics.__file__).parent != runtime / 'ultralytics':
        raise RuntimeError('请在独立 Python 进程中运行作者版')


def dataset(project, full):
    source = ROOT / 'data/visdrone'
    train = train_files(source, full)
    target = project / 'dataset'
    if not target.exists():
        # 先完成整份数据，再发布给所有实验臂，避免误用中断生成的子集。
        with TemporaryDirectory(dir=project) as temp:
            folder = Path(temp) / 'dataset'
            prepare(source, folder, split='train', paths=train, output_split='train')
            prepare(source, folder, output_split='val')
            folder.rename(target)
    for split, count in [('train', len(train)), ('val', 548)]:
        images = {p.stem for p in (target / 'images' / split).glob('*.jpg')}
        labels = {p.stem for p in (target / 'labels' / split).glob('*.txt')}
        if len(images) != count or images != labels:
            raise ValueError(f'{split} 图像或标签不完整')
        if split == 'train' and {s.removesuffix('_masked') for s in images} != {p.stem for p in train}:
            raise ValueError('训练清单与固定抽样不匹配')
    manifest = '\n'.join(p.name for p in train)
    print('训练清单 SHA256', hashlib.sha256(manifest.encode()).hexdigest(), flush=True)
    data = dict(path=str(target), train='images/train', val='images/val', names=list(VISDRONE_NAMES))
    path = project / 'visdrone.yaml'
    path.write_text(yaml.safe_dump(data), encoding='utf8')
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', required=True, choices=ARMS)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--formal', action='store_true', help='完整训练集，300 轮，batch 16')
    args = parser.parse_args()
    load_author()
    from ultralytics.models.yolo.detect import DetectionTrainer

    project = LOCAL / ('formal' if args.formal else 'pilot')
    project.mkdir(exist_ok=True)
    name = f'{args.arm}-s{args.seed}'
    if (project / name).exists():
        raise FileExistsError(project / name)
    data = dataset(project, args.formal)
    # 作者按文件名推导模型宽度，否则会退回 n 档。
    model = project / f'{args.arm}-yolo11s.yaml'
    model.write_text(yaml.safe_dump(architecture(args.arm)), encoding='utf8')
    budget = dict(epochs=300, batch=16) if args.formal else dict(
        epochs=30, batch=4, nbs=4, warmup_epochs=1, mosaic=0, close_mosaic=0,
        scale=0, translate=0, cache='ram')
    options = dict(model=str(model), data=str(data), project=str(project), name=name,
                   imgsz=640, optimizer='SGD', lr0=0.01, seed=args.seed, device=0,
                   workers=0, pretrained=False, plots=False, amp=False, deterministic=True,
                   patience=0, val=args.formal, save=args.formal, max_det=300, **budget)
    # 只重评最后一轮 EMA，跳过上游对 best.pt 的重复加载与评测。
    class LastTrainer(DetectionTrainer):
        def final_eval(self):
            pass

    trainer = LastTrainer(overrides=options)
    trainer.train()
    if trainer.epoch + 1 != budget['epochs'] or not trainer.last.is_file():
        raise RuntimeError('训练未完成')


if __name__ == '__main__':
    main()
