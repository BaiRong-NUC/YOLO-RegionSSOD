"""第四项实验必须能保留原输出，并在一次系数更新后训练新支路。"""

from copy import deepcopy

import pytest
import torch
from ultralytics.nn.tasks import DetectionModel

from experiments.p3_detail.model import install_branch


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
