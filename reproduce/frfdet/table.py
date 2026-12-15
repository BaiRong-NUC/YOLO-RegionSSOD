"""从两次配对评测的汇总生成独立 SVG，逐种子比较，避免均值掩盖反向结果。"""

import argparse
from html import escape
import json
from pathlib import Path

from reproduce.frfdet.config import ARMS, DOCS

NAMES = ('YOLO11s 基线', '+ IBS-D', '+ IBS-U', '+ SFRCFMul', 'FRFDet-S')
# 字段、行名、显示精度；前九项由评测器按百分制输出。
ROWS = (
    ('precision', 'Precision 精确率', 2), ('recall', 'Recall 召回率', 2), ('f1', 'F1-score', 2),
    ('pedestrian', '行人 AP@0.5:0.95', 2), ('AP50', 'mAP@0.5', 2), ('AP', 'mAP@0.5:0.95', 3),
    ('AP_small', 'APs 小目标', 3), ('AP_medium', 'APm 中目标', 3), ('AP_large', 'APl 大目标', 3),
    ('params', 'Params (M)', 3), ('gflops', 'GFLOPs / 图', 2), ('fps', 'FPS (帧/秒)', 2),
    ('mean_ms', 'Latency (ms)', 2), ('size_mb', 'Model Size (MB)', 2),
)
LOWER = {'params', 'gflops', 'mean_ms', 'size_mb'}
STATIC = {'params', 'gflops', 'size_mb'}
INK, BEST, BETTER = '#233e52', '#99001f', '#d7343d'


def rank(values, lower):
    # 按表内显示精度判定并列，基线自己最优时也加粗。
    valid = [x for x in values if x is not None]
    if not valid:
        return [INK] * len(values)
    best = min(valid) if lower else max(valid)
    colors = []
    for value in values:
        color = INK
        if value == best:
            color = BEST
        elif value is not None and values[0] is not None:
            if (value < values[0] if lower else value > values[0]):
                color = BETTER
        colors.append(color)
    return colors


def render(report):
    runs = {(row['arm'], row['seed']): row for row in report['runs']}
    expected = {(arm, seed) for arm in ARMS for seed in (0, 1)}
    if len(report['runs']) != 10 or set(runs) != expected or report['epochs'] != 30:
        raise ValueError('初筛表需要五组各两个种子的完整结果')
    split = {'val': 'val', 'test': 'test-dev'}[report['split']]
    if report['images'] != (548 if split == 'val' else 1610):
        raise ValueError('评测图片数量不符')
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="2480" height="1190" viewBox="0 0 2480 1190" role="img">',
             f'<title>FRFDet-S 五组消融 · VisDrone DET {split}</title>',
             '<rect width="2480" height="1190" fill="white"/>',
             '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" style="font-variant-numeric:tabular-nums">']

    def text(x, y, label, size=34, color=INK, bold=False, anchor='middle'):
        weight = 700 if bold else 400
        parts.append(f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{anchor}" font-size="{size}" '
                     f'font-weight="{weight}">{escape(label)}</text>')

    def band(y, color):
        parts.append(f'<rect x="30" y="{y}" width="2420" height="62" fill="{color}"/>')

    text(40, 75, 'FRFDet-S 在航拍小目标检测中的表现', 56, '#142f43', True, 'start')
    text(2440, 72, '独立训练初筛   ·   64 张训练图   ×   30 轮', 32, INK, False, 'end')
    band(110, '#153850')
    band(172, '#e6eff4')
    text(265, 153, '评价指标', 35, 'white', True)
    text(1475, 153, f"VisDrone DET {split}   ·   {report['images']:,} 张   ·   种子 0 / 种子 1", 35, 'white', True)
    text(265, 215, '前九项单位为 %', 32, INK, True)
    centers = [695 + i * 390 for i in range(5)]
    for x, name in zip(centers, NAMES):
        text(x, 215, name, 34, INK, True)
    for index, (key, label, places) in enumerate(ROWS):
        y = 234 + 62 * index
        band(y, '#e1f4f0' if key == 'AP_small' else ('#f3f7fa' if index % 2 else 'white'))
        text(64, y + 43, label, 34, INK, key == 'AP_small', 'start')
        text(458, y + 43, '↓' if key in LOWER else '↑')
        pairs = []
        for seed in (0, 1):
            values = [runs[arm, seed][key] for arm in ARMS]
            if key == 'params':
                values = [v / 1e6 for v in values]
            pairs.append([None if v is None else round(v, places) for v in values])
        # 两份模型大小可能因序列化元数据稍有差别，显示值不同时分别列出。
        shared = key in STATIC and pairs[0] == pairs[1]
        for seed, values in enumerate(pairs[:1] if shared else pairs):
            colors = rank(values, key in LOWER)
            for x, value, color in zip(centers, values, colors):
                display = '—' if value is None else f'{value:.{places}f}'
                if shared:
                    text(x, y + 43, display, 34, color, color == BEST)
                else:
                    if seed == 0:
                        text(x, y + 43, '/', 31)
                    text(x + (18 if seed else -18), y + 43, display, 34, color, color == BEST,
                         'start' if seed else 'end')
    parts.append('<path d="M500 172V1102" stroke="#bed2df" stroke-width="2"/>')
    text(48, 1156, '红色优于同种子基线', 28, BETTER, False, 'start')
    text(395, 1156, '深红粗体为最优（含并列）', 28, BEST, True, 'start')
    text(2440, 1156, '↑ 越高越好     ↓ 越低越好     P / R / F1 阈值 0.25     640 × 640     单图端到端耗时', 28, INK, False, 'end')
    return '\n'.join([*parts, '</g></svg>', ''])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('val', type=Path)
    parser.add_argument('test', type=Path)
    args = parser.parse_args()
    reports = [json.loads((folder / 'summary.json').read_text(encoding='utf8')) for folder in (args.val, args.test)]
    if [r['split'] for r in reports] != ['val', 'test']:
        parser.error('按 val、test-dev 顺序传入评测目录')
    weights = [{(r['arm'], r['seed']): r['sha256'] for r in report['runs']} for report in reports]
    if weights[0] != weights[1]:
        parser.error('两次评测没有使用相同权重')
    tables = [render(report) for report in reports]
    for name, svg in zip(('val', 'test-dev'), tables):
        (DOCS / f'{name}-comparison.svg').write_text(svg, encoding='utf8')


if __name__ == '__main__':
    main()
