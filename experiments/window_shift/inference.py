"""对齐已有 guided 的 P3 热图、裁片前向与局部框替换流程。"""

import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionPredictor

from experiments.window_shift.placement import choose
from reproduce.yolc.regions import cluster_windows


def class_heat(scores, rows, cols, image_shape):
    """取每格最高类别分数，按当前尺度裁去整图补边。"""
    heat = scores.amax(dim=0).reshape(rows, cols)
    h, w = image_shape[:2]
    gain = min(cols / w, rows / h)
    used_w, used_h = max(1, round(w * gain)), max(1, round(h * gain))
    x, y = (cols - used_w) // 2, (rows - used_h) // 2
    return heat[y:y + used_h, x:x + used_w].cpu().numpy()


class HeatPredictor(DetectionPredictor):
    capture = True

    def postprocess(self, preds, img, orig_imgs):
        if self.capture:
            # 固定 640 方形输入，取 stride=8 分类响应并去掉 letterbox 补边。
            output = preds[0] if isinstance(preds, (tuple, list)) else preds
            rows, cols = img.shape[-2] // 8, img.shape[-1] // 8
            self.heat = class_heat(output[0, 4:, :rows * cols], rows, cols, orig_imgs[0].shape)
        return super().postprocess(preds, img, orig_imgs)


class Detector:
    predictor_class = HeatPredictor

    def __init__(self, weights):
        self.model = YOLO(str(weights))

    def forward(self, image, capture=False):
        if self.model.predictor is not None:
            self.model.predictor.capture = capture
        return self.model.predict(image, predictor=self.predictor_class, imgsz=640, rect=False, device=0,
                                  conf=0.001, iou=0.7, max_det=500, save=False, verbose=False)[0].boxes.data

    def predict(self, image, arm, seed):
        h, w = image.shape[:2]
        coarse = self.forward(image, capture=True)
        heat = self.model.predictor.heat
        initial = cluster_windows(heat, w, h)
        coarse_boxes = coarse.cpu().numpy() if arm == 'protected_shift' else None
        windows = choose(initial, heat, w, h, arm, seed, coarse_boxes=coarse_boxes)
        keep = torch.ones(len(coarse), dtype=torch.bool, device=coarse.device)
        fine = []
        for left, top, right, bottom in windows:
            # 与 guided 一致：仅替换完整落在窗口内的整图预测。
            keep &= ~((coarse[:, 0] >= left) & (coarse[:, 2] <= right) &
                      (coarse[:, 1] >= top) & (coarse[:, 3] <= bottom))
            boxes = self.forward(image[top:bottom, left:right]).clone()
            boxes[:, :4] += boxes.new_tensor([left, top, left, top])
            fine.append(boxes)
        boxes = torch.cat([coarse[keep], *fine])
        return boxes[boxes[:, 4].argsort(descending=True)[:500]].cpu().numpy(), initial, windows
