"""以共享方案为参考，输出十列配对结果和每个起点的小目标 AP 差值。"""

from html import escape
import json
import math

from experiments.window_shift.frf.diagram import FIGURES
from experiments.window_shift.frf.head import ARMS, OUTPUT
from reproduce.frfdet.table import BEST, BETTER, INK, LOWER, ROWS, rank

COLUMNS = ('shared', 'whole', 'guided', *ARMS)
NAMES = ('本文 · 共享权重', 'YOLO11s 基线', 'YOLC 本机迁移版', '+ ①', '+ ②', '+ ③',
         '+ ①②', '+ ①③', '+ ②③', '+ ①②③')


def load():
    runs = {}
    for arm in COLUMNS:
        for seed in (0, 1):
            row = json.loads((OUTPUT / f'{arm}-s{seed}.json').read_text(encoding='utf8'))
            if (row['arm'], row['seed'], row['images']) != (arm, seed, 1610):
                raise ValueError(f'评测记录不符 {arm} / {seed}')
            if not all(math.isfinite(row[key]) for key, _, _ in ROWS):
                raise ValueError(f'指标异常 {arm} / {seed}')
            runs[arm, seed] = row
    if len({(row['gpu'], row['torch']) for row in runs.values()}) != 1:
        raise ValueError('计时环境不同')
    return runs


def render(runs):
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="3900" height="1340" viewBox="0 0 3900 1340">',
             '<title>共享权重 P2 分支七种组合与三组参照</title>', '<rect width="3900" height="1340" fill="white"/>',
             '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" style="font-variant-numeric:tabular-nums">']

    def text(x, y, label, size=32, color=INK, bold=False, anchor='middle'):
        parts.append(f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{anchor}" font-size="{size}" '
                     f'font-weight="{700 if bold else 400}">{escape(label)}</text>')

    def band(y, color, x=30, width=3840):
        parts.append(f'<rect x="{x}" y="{y}" width="{width}" height="66" fill="{color}"/>')

    text(38, 76, '航拍小目标检测  ·  共享权重 P2 分支的七种组合', 53, INK, True, 'start')
    text(3855, 72, 'VisDrone DET test-dev   ·   1,610 张   ·   权重 0 / 权重 1', 38, INK, True, 'end')
    band(110, '#14364f')
    band(110, '#106c68', 1490, 2380)
    text(250, 155, '评价指标', 34, 'white', True)
    text(980, 155, '现有三种方法', 34, 'white', True)
    text(2680, 155, '共享权重 + 模块组合     ·     ① IBS-D 下采样      ② IBS-U 上采样      ③ SFRCFMul 融合', 34, 'white', True)
    band(176, '#e7eff6')
    text(250, 221, '前九项单位为 %', 31, INK, True)
    centers = [640 + 340 * index for index in range(10)]
    for x, name in zip(centers, NAMES, strict=True):
        text(x, 221, name, 32, INK, True)
    for index, (key, label, places) in enumerate(ROWS):
        y = 242 + 66 * index
        band(y, '#dff4ee' if key == 'AP_small' else ('#f3f7fa' if index % 2 else 'white'))
        text(55, y + 45, label, 32, INK, key == 'AP_small', 'start')
        text(430, y + 45, '↓' if key in LOWER else '↑')
        pairs = [[round(runs[arm, seed][key], places) for arm in COLUMNS] for seed in (0, 1)]
        single = key in ('params', 'size_mb') and pairs[0] == pairs[1]
        for seed, values in enumerate(pairs[:1] if single else pairs):
            for x, value, color in zip(centers, values, rank(values, key in LOWER), strict=True):
                if single:
                    text(x, y + 45, f'{value:.{places}f}', 32, color, color == BEST)
                else:
                    if seed == 0:
                        text(x, y + 45, '/', 29)
                    text(x + (16 if seed else -16), y + 45, f'{value:.{places}f}', 32, color, color == BEST,
                         'start' if seed else 'end')
    band(1166, '#e4f4f1')
    text(55, 1211, 'Δ APs（百分点） ↑', 31, '#106c68', True, 'start')
    for x, arm in zip(centers, COLUMNS, strict=True):
        delta = [runs[arm, seed]['AP_small'] - runs['shared', seed]['AP_small'] for seed in (0, 1)]
        label = '参考' if arm == 'shared' else ' / '.join(f'{value:+.3f}' for value in delta)
        text(x, 1211, label, 30, '#106c68', min(delta) > 0)
    for x in (470, 810, 1490, 2510, 3530):
        parts.append(f'<path d="M{x} 176V1232" stroke="#bbd2dc" stroke-width="2"/>')
    text(50, 1302, '红色优于同起点共享权重', 30, BETTER, False, 'start')
    text(615, 1302, '深红粗体为该权重最优（含并列）', 30, BEST, True, 'start')
    text(3850, 1302, 'P / R / F1 阈值 0.25   ·   RTX 4070 Ti 单图端到端   ·   YOLO11s、YOLC 沿用同机历史计时   ·   Δ 按未舍入值计算',
         29, INK, False, 'end')
    return '\n'.join([*parts, '</g></svg>'])


if __name__ == '__main__':
    FIGURES.mkdir(exist_ok=True)
    (FIGURES / 'comparison.svg').write_text(render(load()), encoding='utf8')
