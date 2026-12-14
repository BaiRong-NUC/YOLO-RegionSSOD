"""第四项实验必须能保留原输出，并在一次系数更新后训练新支路。"""

from copy import deepcopy

import pytest
import torch
import numpy as np
from ultralytics.nn.tasks import DetectionModel

from experiments.p3_detail.model import install_branch
from experiments.p3_detail.fine_head import install_fine_head
from experiments.p3_detail.context import ContextConcat, DenseSpatialGrid, NeighborScores, PhaseStem, apply_context
from experiments.p3_detail.operating_point import counts, threshold_at_budget
from experiments.p3_detail.quality_head import ContextQualityDetect, QualityAdapter
from experiments.p3_detail.view_attention import align_mirror
from experiments.p3_detail.content_grid import content_bounds, grid_size
from experiments.p3_detail.spatial_sampling import attention_sample, restore_boxes
from experiments.window_shift.evaluate import match_objects


def test_shared_crop_skips_p2_and_preserves_whole_decode_cache():
    model = DetectionModel('yolo11s.yaml', nc=10, verbose=False).eval()
    image = torch.rand(1, 3, 96, 128)
    with torch.no_grad():
        original = model(image)[0]
        install_fine_head(model, False).eval()
        head = model.model[-1]
        whole = model(image)[0]
        view = head.crop_view()
        assert view.cv2 is head.cv2 and view.cv3 is head.cv3
        # 相同输入大小下反复切换，确保裁片既跳过投影也不污染整图锚点。
        calls = []
        with head.detail.register_forward_hook(lambda *args: calls.append(1)):
            with head.use_crop(view):
                for _ in range(2):
                    torch.testing.assert_close(model(image)[0], original, rtol=0, atol=0)
            assert not calls
            torch.testing.assert_close(model(image)[0], whole, rtol=0, atol=0)
            assert calls == [1]


@pytest.mark.parametrize('pooled,coarse,stride', [(False, False, 4), (True, False, 4), (False, True, 8)])
def test_extra_head_preserves_existing_boxes(pooled, coarse, stride):
    base = DetectionModel('yolo11s.yaml', nc=10, verbose=False).eval()
    candidate = install_fine_head(deepcopy(base), pooled, coarse).eval()
    image = torch.rand(1, 3, 96, 128)
    with torch.no_grad():
        before = base(image)[0]
        after, raw = candidate(image)
    # 首三层框包含解码后的位置和类别分数，附加层需使用自己的实际步长。
    torch.testing.assert_close(after[..., :before.shape[-1]], before, rtol=0, atol=0)
    assert candidate.model[-1].stride[-1] == stride
    assert raw['feats'][-1].shape[-2:] == (96 // stride, 128 // stride)
    assert after.shape[-1] == before.shape[-1] + (96 // stride) * (128 // stride)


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


def test_ring_excludes_center_and_keeps_classes_separate():
    module = NeighborScores(torch.nn.Identity(), 'ring')
    scores = torch.full((1, 2, 12, 12), -10.0)
    scores[0, 0, 5, 5] = 8
    delta = module(scores) - scores
    # 相邻一格仍在排除范围内，同类别隔三格才获得邻域支持。
    assert delta[0, 0, 5, 5] < 0 and delta[0, 0, 5, 6] < 0
    assert delta[0, 0, 5, 8] > 0.8 and delta[0, 1, 5, 8] < 0
    assert delta[0, 0, 0, 0] < 0


def test_score_trace_keeps_matches_and_fp_budget_ties():
    truth = [dict(id=7, bbox=[1, 1, 2, 2], category_id=1, area=4)]
    boxes = np.array([[1, 1, 3, 3, .6, 0], [1, 1, 3, 3, .4, 0], [1, 1, 3, 3, .4, 0]])
    events = []
    assert match_objects(boxes, truth, .10, events=events) == ({7}, 2)
    assert events == [(.6, 7), (.4, None), (.4, None)]
    scores = {'fp': np.array([.4, .4]), 'lt8': np.array([.6])}
    assert counts(scores, threshold_at_budget(scores, 1)) == {'fp': 0, 'lt8': 1}


@pytest.mark.parametrize('spatial', [False, True])
def test_quality_adapter_zero_restores_decoded_boxes_and_scores(spatial):
    model = DetectionModel('yolo11s.yaml', nc=10, verbose=False).eval()
    image = torch.rand(2, 3, 96, 128)
    with torch.no_grad():
        expected = model(image)[0]
        head = model.model[-1]
        head.__class__ = ContextQualityDetect
        head.spatial = spatial
        head.adapter = QualityAdapter(10)
        # 非方形、多图和三个步长的锚点必须与原解码顺序一致。
        torch.testing.assert_close(model(image)[0], expected, rtol=0, atol=0)


def test_mirror_reverses_each_grid_and_restores_box_centers():
    levels = [torch.empty(1, 1, 3, 4), torch.empty(1, 1, 2, 2)]
    prediction = torch.arange(16).float().repeat(1, 14, 1)
    aligned = align_mirror(prediction, levels, 32)
    assert aligned[0, 0, 0] == 29 and aligned[0, 4, 12] == 13
    torch.testing.assert_close(align_mirror(aligned, levels, 32), prediction)


def test_content_bounds_tolerates_gpu_rounding_and_caps_grid_area():
    image = torch.full((1, 3, 640, 640), 114/255 + 3e-8)
    image[..., 140:500, :] = 113/255
    assert content_bounds(image) == [140, 0, 500, 640]
    h, w = grid_size(360, 640, 400)
    assert h*w <= 400 and h*32 > 360 and w*32 > 640


def test_uniform_attention_maps_outside_boxes_to_original_canvas():
    _, maps = attention_sample(torch.ones(1, 3, 18, 32), 24, 40, .5)
    boxes = torch.tensor([[[1., 54.], [0., 12.], [16., 4.], [8., 2.]]])
    expected = boxes * torch.tensor([.8, .75, .8, .75]).view(1, 4, 1)
    expected[:, 1] += 14
    torch.testing.assert_close(restore_boxes(boxes, maps, 2, (0, 14)), expected)


def test_mixed_grid_head_coordinates_cover_both_strides():
    model = DetectionModel('yolo11s.yaml', nc=10, verbose=False).eval()
    apply_context(model, 'mixed_native')
    with torch.no_grad():
        pred, raw = model(torch.zeros(1, 3, 480, 896))
    shapes = [f.shape[-2:] for f in raw['feats']]
    assert shapes[0] == (60, 112)
    assert shapes[1][0] * 2 < shapes[0][0] and shapes[1][1] * 2 < shapes[0][1]
    assert pred.shape == (1, 14, sum(h*w for h, w in shapes)) and torch.isfinite(pred).all()
