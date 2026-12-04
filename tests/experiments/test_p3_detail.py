"""第四项实验必须能保留原输出，并在一次系数更新后训练新支路。"""

from copy import deepcopy

import pytest
import torch
from ultralytics.nn.tasks import DetectionModel

from experiments.p3_detail.model import install_branch
from experiments.p3_detail.context import ContextConcat, DenseSpatialGrid, PhaseStem, apply_context


@pytest.mark.parametrize('arm', ['B', 'C', 'D'])
def test_zero_scale_and_gradient(arm):
    torch.manual_seed(22)
    base = DetectionModel('yolo11s.yaml', nc=10, verbose=False).eval()
    model = install_branch(deepcopy(base), arm).eval()
    # 非正方形也应正确拆开横、纵两个坐标方向。
    image = torch.rand(2, 3, 96, 128)
    with torch.no_grad():
        torch.testing.assert_close(model(image)[0], base(image)[0], rtol=0, atol=0)
    layer = model.model[15]
    model.train()
    seen = []
    handle = layer.register_forward_hook(lambda module, args, output: seen.append(output))
    optimizer = torch.optim.SGD(layer.parameters(), lr=0.1)
    for _ in range(2):
        optimizer.zero_grad()
        model(image)
        seen.pop().square().mean().backward()
        assert torch.isfinite(layer.scale.grad).all() and layer.scale.grad.abs().sum() > 0
        optimizer.step()
    handle.remove()
    assert layer.project[0].conv.weight.grad.abs().sum() > 0
    if arm == 'C':
        assert layer.attention.height.weight.grad.abs().sum() > 0


def test_spatial_context_and_decode_geometry():
    # 方形与非方形的常量特征经过空间加权后仍为常量，包含图像边缘。
    data = torch.ones(1, 3, 8, 12)
    assert torch.equal(ContextConcat(0.5, 'fine')([data, data]), torch.cat((data, data), dim=1))
    gate = DenseSpatialGrid(torch.nn.Identity(), 'edge')
    torch.testing.assert_close(gate(data), torch.ones(1, 3, 12, 18))
    model = DetectionModel('yolo11s.yaml', nc=10, verbose=False).eval()
    apply_context(model, 'stem_edge')
    with torch.no_grad():
        decoded = model(torch.zeros(1, 3, 128, 192))[0]
    head = model.model[-1]
    assert decoded.shape[-1] == sum(h*w for h, w in [(24, 36), (12, 18), (6, 9)])
    torch.testing.assert_close(head.stride * 1.5, torch.tensor([8., 16., 32.]))
    # 原图边界仍对应 128×192；网络外的 letterbox 对齐单位保持原值。
    assert model.stride.max() == 32 and abs(float(head.stride[0]) * 36 - 192) < 1e-4


def test_phase_stem_preserves_sampling_origin():
    model = DetectionModel('yolo11s.yaml', nc=10, verbose=False).eval()
    data = torch.rand(1, 3, 128, 192)
    stem = model.model[0]
    with torch.no_grad():
        # 步长 1 的响应取回原相位，在数值精度内恢复原卷积。
        torch.testing.assert_close(PhaseStem(deepcopy(stem), 0)(data), stem(data))
        apply_context(model, 'phase_dense')
        assert model.model[0](data).shape[-2:] == (96, 144)
        assert model(data)[0].shape[-1] == 24*36 + 12*18 + 6*9
