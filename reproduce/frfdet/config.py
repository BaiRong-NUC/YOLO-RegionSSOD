"""从作者的两个端点配置生成 S 档消融，实验目录相互隔离。"""

from pathlib import Path
import random

import yaml

PAPER = Path(__file__).resolve().parent
AUTHOR = PAPER / 'upstream'
LOCAL = PAPER / 'local'
DOCS = PAPER.parents[1] / 'docs/reproduce/frfdet'
ARMS = ('baseline', 'down', 'up', 'fusion', 'full')
MODULES = {'down': 'IBS_D', 'up': 'IBS_U', 'fusion': 'SFRCFMul'}


def architecture(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    models = AUTHOR / 'cfg/models'
    base = yaml.safe_load((models / '11/yolo11.yaml').read_text(encoding='utf8'))
    method = yaml.safe_load((models / 'FRFDet/FRFDet-mul.yaml').read_text(encoding='utf8'))
    # 只替换指定算子，沿用作者的层引用、通道参数与分层卷积核。
    for section in ('backbone', 'head'):
        for index, layer in enumerate(method[section]):
            if arm == 'full' or layer[2] == MODULES.get(arm):
                base[section][index] = layer
    base.update(nc=10, scale='s')
    return base


def train_files(source, full):
    files = sorted((source / 'images/train').glob('*.jpg'))
    if len(files) != 6471:
        raise ValueError('需要 VisDrone DET 全部 6471 张训练图')
    return files if full else sorted(random.Random(2026).sample(files, 64))
