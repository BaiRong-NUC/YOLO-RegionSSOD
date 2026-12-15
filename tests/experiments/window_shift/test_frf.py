"""覆盖七种组合的新增梯度、裁片旁路及解码缓存切换。"""

from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
from ultralytics.nn.tasks import DetectionModel

from experiments.p3_detail.fine_head import install_fine_head
from reproduce.frfdet.config import AUTHOR


def test_shared_combinations():
    if not (AUTHOR / 'nn/FRFDet/FRFDet.py').is_file():
        pytest.skip('需要 FRFDet 作者子模块')
    pytest.importorskip('einops')
    from experiments.window_shift.frf.head import ARMS, REPLACE, install

    base = DetectionModel('yolo11s.yaml', nc=10, verbose=False).eval()
    image = torch.rand(1, 3, 96, 128)
    with torch.no_grad():
        expected = base(image)[0]
    install_fine_head(base, False)
    assert set(ARMS) == {'1', '2', '3', '12', '13', '23', '123'}
    for arm in (*ARMS, REPLACE):
        model = install(deepcopy(base), arm).eval()
        head = model.model[-1]
        # 模拟投影在第一步之后离开零初值，避免阻断浅层支路的梯度。
        torch.nn.init.normal_(head.detail.weight, std=.01)
        assert ''.join(head.extra) == arm
        if arm == REPLACE:
            # 单测 P2，避免把主干已有的上采样也拦截。
            p3 = torch.rand(1, 128, 12, 16)
            shallow = torch.rand(1, 128, 24, 32)
            with torch.no_grad(), patch('torch.nn.functional.interpolate') as interpolate:
                fine = head.fine_features([p3, None, None, shallow])
                interpolate.assert_not_called()
                assert torch.equal(fine, head.extra[REPLACE](p3) + head.detail(shallow))
        result = model(image)[0]
        assert result.shape[-1] == expected.shape[-1] + 24 * 32
        result[:, :, -24 * 32:].sum().backward()
        for block in head.extra.values():
            assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in block.parameters())
        with torch.no_grad(), head.use_crop(head.crop_view()):
            assert torch.equal(model(image)[0], expected)
        with torch.no_grad():
            assert torch.equal(model(image)[0], result)
