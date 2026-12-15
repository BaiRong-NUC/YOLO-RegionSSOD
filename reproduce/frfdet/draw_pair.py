"""沿用 S³OD 画布、分区和层坐标，分别输出作者基线和方法 SVG。"""

from html import escape

from reproduce.frfdet.config import DOCS


def render(method):
    name = 'FRFDet-S' if method else 'YOLO11s'
    down, up, merge = ('IBS-D', 'IBS-U', 'SFRCFMul') if method else ('步长 2 卷积', '最近邻插值', 'Concat')
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1400" height="1430" viewBox="0 0 1400 1430" role="img">',
             f'<title>{name} · VisDrone 整图检测路径</title>',
             '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10" fill="#547685"/></marker></defs>',
             '<rect width="1400" height="1430" fill="white"/><g font-family="Microsoft YaHei, sans-serif">']

    def text(x, y, label, size=20):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="#09557e">{escape(label)}</text>')

    def box(x, y, w, heading, body, color):
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="80" rx="6" fill="{color}" stroke="#9cabb2"/>')
        text(x + 15, y + 31, heading, 21)
        text(x + 15, y + 59, body, 17)

    def arrow(path):
        parts.append(f'<path d="{path}" fill="none" stroke="#547685" stroke-width="2" marker-end="url(#arrow)"/>')

    text(47, 51, name, 38)
    text(360, 50, '论文方法 · 对称采样和乘法融合' if method else '论文基线 · 常规采样和拼接', 24)
    text(1050, 50, 'VisDrone  /  十类水平框')
    parts.append('<rect x="38" y="65" width="1324" height="1322" rx="17" fill="#ededed" stroke="#c8ced1"/><path d="M446 65V1387 M446 239H1362 M446 827H1362 M38 353H446" fill="none" stroke="#a8b4ba"/>')
    text(54, 104, 'Backbone · ① 下采样', 24)
    text(462, 104, 'Neck / Head · 三尺度预测', 24)
    for i, label in enumerate(('P3  80 × 80  层 4', 'P4  40 × 40  层 6', 'P5  20 × 20  层 10')):
        x, y = 80 + i * 32, 297 - i * 54
        parts.append(f'<path d="M{x} {y}l18 -19h165l-18 19z" fill="white" stroke="#478db9"/>')
        text(x + 18, y - 4, label, 15)
        arrow(f'M{x+180} {y-12}H{365+i*21}V{179-i*9}H483')
    colors = ['#ffe5a0', '#f6cba6', '#bae3dc']
    box(485, 130, 234, '② 上采样', up, colors[1])
    box(780, 130, 246, '③ 融合与 ① 下采样', merge + ' 与 C3k2', colors[2])
    box(1095, 130, 230, 'Detect · 第 23 层', '16、19、22 层输入', '#cfdaeb')
    arrow('M719 170H778')
    arrow('M1026 170H1093')
    text(54, 394, '整图检测路径', 24)
    steps = [('VisDrone 整图输入', '等比缩放并补边至 640 × 640'), (f'① {down}', '逐级提取 P3、P4、P5 特征'),
             (f'② {up}', '自顶向下逐级放大两次'), (f'③ {merge}', '上下行各融合两次，① 回落两级'),
             ('三尺度检测头', '步长 8、16、32，共 8,400 个位置'), ('解码与去重', '置信度 ≥ 0.001，类内 NMS 0.7'),
             ('映射回原图', '每图最多保留 300 个水平框')]
    for index, (heading, body) in enumerate(steps):
        y = 423 + index * 130
        box(75, y, 326, heading, body, colors[index - 1] if 1 <= index <= 3 else '#d4e4f1')
        if index < 6:
            arrow(f'M238 {y+80}v48')
    text(469, 289, '改动位置与论文证据', 25)
    details = [
        ('① 下采样 · 层 0、1、3、5、7、17、20',
         '扩展通道，深度卷积加残差，再压缩并把 2 × 2 空间位置重排为通道。' if method else '3 × 3 卷积以步长 2 采样。微小目标在连续缩小后可用的位置减少。'),
        ('② 上采样 · 层 11、14',
         '通道重排为 2 × 2 空间位置，扩展、深度卷积、投影，不加残差。' if method else '最近邻插值复制相邻位置的值，目标局部的细节依赖浅层补充。'),
        ('③ 双向融合 · 层 12、15、18、21',
         '两路分组后做交叉乘法、投影、残差和拼接。卷积核组合依次为 3/5、3/3、3/5、3/7。' if method else '按通道拼接两路特征，交给后续 C3k2 处理。背景纹理也会进入融合。')]
    for i, (heading, body) in enumerate(details):
        y = 337 + 137 * i
        box(481, y, 839, heading, body, colors[i])
        arrow(f'M401 {593+130*i}H{438-i*12}V{y+40}H479')
    text(481, 752, '表 I · VisDrone val，作者 S 档总体 AP 为 23.4 → 26.1，计算量 10.7 → 15.7 G。', 18)
    text(481, 790, '表 V · T 档单项 AP 增量依次为 +1.4、+0.7、+0.9 点。本机另测 S 档。', 18)
    text(469, 878, '训练监督与输出', 25)
    box(481, 911, 839, '十类水平框监督 → 第 23 层', '任务对齐分配正样本，分类使用 BCE，框回归使用 CIoU 和 DFL。', '#d8d1ea')
    arrow('M481 951H403')
    box(481, 1071, 839, '整图水平框', '原图坐标、类别和置信度。每张图只前向一次。', '#c2e4be')
    arrow('M401 1243H440V1111H479')
    arrow('M899 1151V1218')
    box(481, 1220, 839, '同机配对评测', '固定权重，在 val 与 test-dev 按原图面积统计小目标 AP，并测量单图延迟。', '#ffe5a0')
    return '\n'.join([*parts, '</g></svg>', ''])


if __name__ == '__main__':
    for name, method in [('baseline', False), ('method', True)]:
        (DOCS / f'{name}-architecture.svg').write_text(render(method), encoding='utf8')
