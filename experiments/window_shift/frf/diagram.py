"""对齐共享检测器层号，逐组合绘制整图和裁片路径。"""

from html import escape
from pathlib import Path

from experiments.window_shift.frf.head import ARMS, REPLACE

FIGURES = Path(__file__).with_name('figures')
COLORS = {'1': ('#ffedd4', '#ac4c07'), '2': ('#e9e4ff', '#5934af'), '3': ('#ffe2ea', '#aa2149')}
LABELS = {'1': '① IBS-D', '2': '② IBS-U', '3': '③ SFRCFMul'}


def diagram(arm):
    variant = '纯 IBS-U 放大 P3' if arm == REPLACE else ' + '.join(LABELS[key] for key in arm)
    title = '共享权重 · ' + (variant or '原方案')
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="2400" height="1210" viewBox="0 0 2400 1210">',
             f'<title>{title}</title>', '<rect width="2400" height="1210" fill="white"/>',
             '<defs><marker id="arrow" markerWidth="9" markerHeight="9" refX="8" refY="4.5" '
             'orient="auto" markerUnits="userSpaceOnUse"><path d="M0 0L9 4.5L0 9Z" fill="#42607a"/></marker></defs>',
             '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" text-anchor="middle">']

    def text(x, y, label, size=22, color='#183750', weight=500):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                     f'fill="{color}">{escape(label)}</text>')

    def box(x, y, width, label, note='', key=None):
        fill, stroke = COLORS.get(key, ('#e3f6f1', '#127664') if key == 'p2' else ('#edf5fc', '#557893'))
        height = 82 if note else 50
        parts.append(f'<rect x="{x-width//2}" y="{y-height//2}" width="{width}" height="{height}" '
                     f'rx="10" fill="{fill}" stroke="{stroke}" stroke-width="{4 if key in COLORS else 2}"/>')
        text(x, y - 6 if note else y + 8, label, 23, stroke if key else '#183750', 700)
        if note:
            text(x, y + 24, note, 19)

    def edge(path, key=None):
        color = COLORS[key][1] if key else '#42607a'
        parts.append(f'<path d="M{path}" fill="none" stroke="{color}" stroke-width="{4 if key else 2.6}" '
                     'stroke-linejoin="round" marker-end="url(#arrow)"/>')

    text(800, 56, title, 40, weight=700)
    text(2000, 56, 'P2 选窗与共享复检', 34, '#127664', 700)
    parts.append('<rect x="25" y="94" width="1550" height="1000" rx="22" fill="#f7fafc"/>')
    parts.append('<rect x="1600" y="94" width="775" height="1000" rx="22" fill="#f2faf8"/>')
    # 低层特征及其下采样旁路。
    box(158, 150, 224, '整图 640 × 640')
    edge('158 175V239')
    box(158, 280, 224, '0 Conv', '320 × 320 × 32')
    edge('270 280H325')
    box(430, 280, 210, '1 Conv', '160 × 160 × 64')
    edge('535 280H580')
    box(690, 280, 220, '2 C3k2', '160 × 160 × 128')
    if '1' in arm:
        edge('270 280H298V150H400', '1')
        box(575, 150, 350, LABELS['1'], '320² → 160² · 128 通道', '1')
        edge('750 150H864V255', '1')
        edge('800 280H839')
        box(864, 280, 50, '+')
        edge('889 280H925')
    else:
        edge('800 280H925')
    box(1025, 280, 200, '1×1 投影', '零初始化', 'p2')
    edge('1125 280H1175')
    # P3 上采样与 P2 融合。作者融合模块拼接两路后按通道拆分相加。
    if arm == REPLACE:
        box(690, 450, 240, 'IBS-U ×2', '80² → 160² · 128 通道', '2')
    else:
        box(690, 450, 240, '双线性插值 ×2', key='p2')
    edge('460 585V450H570')
    if '2' in arm:
        edge('460 520H565', '2')
        box(690, 520, 250, LABELS['2'] + ' ×2', key='2')
        edge('815 520H946V475', '2')
        edge('810 450H921')
        box(946, 450, 50, '+')
        edge('971 450H1290V321')
    else:
        edge('810 450H1290V321')
    if '3' in arm:
        box(1290, 280, 230, LABELS['3'], '拆为两路再相加', '3')
    else:
        box(1290, 280, 230, '逐元素相加', '160 × 160 × 128', 'p2')
    edge('1290 239V191')
    box(1290, 150, 300, '23 Detect · P2', '步长 4 · 仅整图', 'p2')
    edge('1440 150H1630')
    # 左下方按骨干、自顶向下、自底向上排列，标出全部特征跨层连接。
    edge('690 321V375H158V559')
    backbone = ['3 Conv', '4 C3k2', '5 Conv', '6 C3k2', '7 Conv', '8 C3k2', '9 SPPF', '10 C2PSA']
    for index, label in enumerate(backbone):
        y = 585 + index * 66
        box(158, y, 210, label)
        if index:
            edge(f'158 {y-41}V{y-25}')
    for y, label in [(610, '16 C3k2 · P3'), (678, '15 Concat'), (746, '14 Upsample'),
                     (814, '13 C3k2'), (882, '12 Concat'), (950, '11 Upsample')]:
        box(460, y, 242, label)
        if y != 950:
            edge(f'460 {y+43}V{y+25}')
    edge('263 1047H460V975')
    edge('263 651H302V678H339')
    edge('263 783H302V882H339')
    for y, label in [(678, '17 Conv'), (746, '18 Concat'), (814, '19 C3k2 · P4'),
                     (882, '20 Conv'), (950, '21 Concat'), (1018, '22 C3k2 · P5')]:
        box(860, y, 240, label)
        if y != 678:
            edge(f'860 {y-43}V{y-25}')
    edge('581 610H1170')
    edge('860 610V653')
    edge('581 814H665V746H740')
    edge('460 1047H665V950H740')
    for y, level, dims in [(610, 3, '80 × 80 × 128'), (814, 4, '40 × 40 × 256'), (1018, 5, '20 × 20 × 512')]:
        if level != 3:
            edge(f'980 {y}H1170')
        box(1290, y, 240, f'23 Detect · P{level}', dims)
        edge(f'1410 {y}H1500')
    edge('1500 1018V370H2020V320H2045')
    edge('1500 150V370')
    text(1270, 720, 'P3、P4、P5 整图与裁片共用', 22, '#127664', 700)
    # 右侧包括原图取窗、整图预测、保护性平移和局部替换。
    box(1810, 150, 360, 'P2 分类热图', '逐格取最高分并去补边', 'p2')
    edge('1810 191V239')
    box(1810, 280, 360, '聚类选窗', '合并密集区域，最多两窗', 'p2')
    box(2195, 320, 300, '整图预测框', '四路筛选、同类去重')
    edge('1810 321V358C1830 358 1830 382 1810 382V470H1870')
    edge('2195 361V470H2130')
    box(2000, 470, 260, '保护性平移', '每新增覆盖一框 +2', 'p2')
    edge('2000 511V569')
    box(2000, 610, 630, '从原始航拍图裁片', '按平移后窗口取图，等比例缩放并补边到 640 × 640')
    edge('2000 651V709')
    box(2000, 750, 630, '同一模型复检 · 关闭 P2 及附加模块', '复用第 0–22 层与 P3、P4、P5，映射回原图坐标', 'p2')
    edge('2000 791V849')
    edge('2345 320H2358V890H2315')
    box(2000, 890, 630, '合并整图与复检框', '以局部结果替换完全入窗的整图框，保留其余整图框')
    edge('2000 931V977')
    box(2000, 1018, 630, '输出位置、类别和置信度', '按分数排序，每张原图最多 500 框', 'p2')
    text(1200, 1160, '训练用 VisDrone 水平框监督，仅更新整图 P2 及其附加模块。蓝色为原检测路径，绿色为共享方案，彩色编号标出本组增量。', 25)
    return '\n'.join([*parts, '</g></svg>'])


if __name__ == '__main__':
    FIGURES.mkdir(exist_ok=True)
    for combination in ('', *ARMS, REPLACE):
        (FIGURES / f'{combination or "shared"}.svg').write_text(diagram(combination), encoding='utf8')
