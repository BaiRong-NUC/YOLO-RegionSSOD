"""将第二阶段完整 val 上的四次检查绘制为同轴对照小图。"""

import json
from io import StringIO

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from experiments.window_shift.frf.diagram import FIGURES
from experiments.window_shift.frf.head import MILESTONES, REPLACE, STAGE2, STAGE2_ARMS

COLORS = ('#006b68', '#b84322')


def validation():
    values = {}
    for arm in STAGE2_ARMS:
        for seed in (0, 1):
            for epoch in MILESTONES:
                path = STAGE2 / f'val-{epoch}/{arm}-s{seed}.json'
                row = json.loads(path.read_text(encoding='utf8'))
                if (row['arm'], row['seed'], row['epoch'], row['split'], row['images']) != (arm, seed, epoch, 'val', 548):
                    raise ValueError(f'验证划分或检查点不符 {path}')
                values[arm, seed, epoch] = row
    return values


def draw(values, metric, label):
    figure = Figure(figsize=(18, 11), facecolor='white')
    axes = figure.subplots(3, 3, sharex=True, sharey=True)
    figure.subplots_adjust(left=.065, right=.982, top=.805, bottom=.12, wspace=.12, hspace=.39)
    figure.text(.05, .91, f'共享权重 P2 · {label}（%）', size=23, weight='bold', color='#14364f')
    figure.text(.05, .86, 'VisDrone DET val  ·  548 张  ·  整图检测、选窗与裁片复检  ·  虚线为相同起点的原共享方案',
                size=13, color='#425d73')
    legend = [Line2D([], [], color=color, marker='o', linewidth=2.4, label=f'权重 {seed}')
              for seed, color in enumerate(COLORS)]
    figure.legend(handles=legend, loc='upper right', bbox_to_anchor=(.985, .96), ncol=2, frameon=False, fontsize=14)
    for axis, arm in zip(axes.flat, STAGE2_ARMS, strict=True):
        titles = {'shared': '原共享方案 · 双线性插值', REPLACE: '共享 · 纯 IBS-U'}
        title = titles.get(arm, '共享 + ' + ' + '.join(arm))
        axis.set_title(title, fontsize=14, color='#14364f', weight='bold')
        axis.set_facecolor('#f4f8fb')
        axis.spines[:].set_visible(False)
        axis.set_xticks(MILESTONES)
        axis.tick_params(length=0, pad=7, labelbottom=True, labelleft=True, colors='#425d73')
        axis.grid(axis='y', color='#d7e2ec')
        axis.margins(x=.075, y=.12)
        for seed, color in enumerate(COLORS):
            # 同一划分、同一训练日程，以原方案同期的表现作为参照。
            if arm != 'shared':
                reference = [values['shared', seed, epoch][metric] for epoch in MILESTONES]
                axis.plot(MILESTONES, reference, '--', color=color, alpha=.55, linewidth=1.4)
            points = [values[arm, seed, epoch][metric] for epoch in MILESTONES]
            axis.plot(MILESTONES, points, '-o', color=color, linewidth=2.4, markersize=6)
    figure.text(.05, .028, '横轴为训练轮次    ·    1  IBS-D 下采样      2  双线性插值 + IBS-U      3  SFRCFMul 融合',
                fontsize=13, color='#14364f')
    # 清理 Matplotlib 在路径坐标行尾添加的空格。
    svg = StringIO()
    figure.savefig(svg, format='svg', metadata={'Date': None})
    lines = [line.rstrip() for line in svg.getvalue().splitlines()]
    (FIGURES / f'val-{metric}.svg').write_text('\n'.join(lines) + '\n', encoding='utf8', newline='\n')


if __name__ == '__main__':
    FIGURES.mkdir(exist_ok=True)
    with mpl.rc_context({'font.family': 'Microsoft YaHei', 'svg.fonttype': 'none', 'svg.hashsalt': 'p2-stage2'}):
        records = validation()
        draw(records, 'AP_small', '小目标 AP')
        draw(records, 'AP', '总体 mAP@0.5:0.95')
