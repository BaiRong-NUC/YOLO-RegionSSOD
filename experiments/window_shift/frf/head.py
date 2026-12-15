"""在共享检测器的整图 P2 支路上组合三个作者算子。"""

import importlib.util
import sys
from pathlib import Path

from torch import nn
from torch.nn import functional as F

from experiments.p3_detail.fine_head import FineDetect
from reproduce.frfdet.config import AUTHOR

OUTPUT = Path(__file__).resolve().parents[1] / 'outputs/frf'
STAGE2 = OUTPUT / 'stage2'
MILESTONES = (4, 10, 20, 30)
ARMS = ('1', '2', '3', '12', '13', '23', '123')
REPLACE = 'replace'
STAGE2_ARMS = ('shared', *ARMS, REPLACE)


def load_source(name, path):
    # 单独加载作者文件，避免引入作者整套检测框架。
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def operators():
    # 作者实现依赖额外的激活函数工厂，只在加载期间提供该别名。
    alias = 'ultralytics.utils.act'
    previous = sys.modules.get(alias)
    sys.modules[alias] = load_source(alias, AUTHOR / 'utils/act.py')
    try:
        name = __name__ + '.operators_impl'
        module = load_source(name, AUTHOR / 'nn/FRFDet/FRFDet.py')
        sys.modules[name] = module
        return module
    finally:
        if previous is None:
            del sys.modules[alias]
        else:
            sys.modules[alias] = previous


ops = operators()


class SharedFineDetect(FineDetect):
    def fine_features(self, features):
        p3, _, _, shallow = features[:4]
        if '1' in self.extra:
            shallow = shallow + self.extra['1'](features[4])
        detail = self.detail(shallow)
        if REPLACE in self.extra:
            # P3 只经 IBS-U 放大，仍与第 2 层投影相加。
            return self.extra[REPLACE](p3) + detail
        fine = F.interpolate(p3, scale_factor=2, mode='bilinear', align_corners=False)
        if '2' in self.extra:
            # 保留已有插值路径，用可学习的残差补充放大细节。
            fine = fine + self.extra['2'](p3)
        if '3' in self.extra:
            fine, detail = self.extra['3']([fine, detail]).chunk(2, dim=1)
        return fine + detail


def install(model, arm):
    if arm not in (*ARMS, REPLACE):
        raise ValueError(arm)
    head = model.model[-1]
    head.__class__ = SharedFineDetect
    head.extra = nn.ModuleDict()
    if '1' in arm:
        head.f = [*head.f, 0]
        model.save = sorted(set(model.save) | {0})
        head.extra['1'] = ops.IBS_D(32, head.detail.in_channels)
    if '2' in arm or arm == REPLACE:
        head.extra[REPLACE if arm == REPLACE else '2'] = ops.IBS_U(128, 128, 2)
    if '3' in arm:
        head.extra['3'] = ops.SFRCFMul([128, 128], [3, 3])
    return model
