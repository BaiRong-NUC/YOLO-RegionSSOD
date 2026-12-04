"""沿用复现卡的 SVG 画布和层坐标，绘制三个自研实验的独立配对图。"""

from pathlib import Path
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[2]
SVG = 'http://www.w3.org/2000/svg'
ET.register_namespace('', SVG)

# 每一行依次描述改动处、问题、基线、方法与证据边界。
PAIRS = {
    'placement': ('窗口落点', 20, '候选窗口落点', '相同预算下，窗口一侧受益，另一侧可能失去完整覆盖。',
                  ('保留密集区原位', '按热图密度确定最多两个窗口，固定窗口宽高。'),
                  ('保护原覆盖后平移', '允许原位与四向平移。保留可信小框的完整覆盖，扣除移出热图响应。'),
                  '额外前向次数与逐图窗口宽高匹配。'),
    'fusion': ('跨视图框替换', 26, '整图与裁片框合并', '整框被覆盖时直接删除，裁片可能没有检出对应目标。',
               ('区域内局部替换', '删除完整落在窗口内的整图框，保留所有局部候选。'),
               ('按局部证据保留整框', '对于高分整图小框，检查同类局部框。缺少可靠匹配时保留整框。'),
               '另测全部视图预测并集加类内 NMS。'),
    'budget': ('重检预算分配', 20, '两候选选一处', '高密度区域可能主要包含整图已经高置信识别的目标。',
               ('候选框密度排序', '整图分数达到 0.05 的框按中心计数，除以窗口面积。'),
               ('弱响应小框密度排序', '只计分数在 [0.05, 0.25) 内且面积不超过 32² 的框，再按密度排序。'),
               '每图最多增加一次裁片前向，比较同预算随机和密度规则。'),
}


def draw():
    template = ROOT / 'docs/reproduce/asahi/method-architecture.svg'
    out = ROOT / 'docs/reproduce/proposal'
    out.mkdir(exist_ok=True)
    for key, (title, stage, operation, problem, base, method, control) in PAIRS.items():
        for suffix, (choice, detail) in [('baseline', base), ('method', method)]:
            tree = ET.parse(template)
            tree.find(f'{{{SVG}}}title').text = f'{title} · {choice}'
            labels = tree.findall(f'.//{{{SVG}}}text')
            replacements = {0: '项目实验', 1: title + ' · ' + choice, 14: '一次整图推理的路径',
                            15: '监督来自既有水平框检测权重。本实验冻结网络，标注仅用于评测。',
                            16: '原图 → 640×640', 17: '航拍图保留完整上下文', 18: '整图 YOLO11s',
                            19: '提取 P3 热图与整图粗框', 20: '生成候选窗口', 21: '密集区提供最多两个窗口',
                            22: '重检选中的裁片', 23: '共享检测器，输入 640×640', 24: '坐标还原',
                            25: '局部框映射到原图坐标系', 26: '跨视图合并', 27: '整图框与局部框共同参与',
                            30: '本机配对实验', 31: '待解决的问题', 32: problem, 33: '① ' + choice,
                            34: detail, 35: '对照条件', 36: control, 37: '推理载体',
                            38: '两份裁片训练的 YOLO11s 权重，FP32，VisDrone 十类水平框。',
                            41: '按分数保留最多 500 个框。', 43: '逐标注对齐工作点漏检，同时评测 COCO AP_small、总体 AP 和误检。'}
            replacements[stage] = '① ' + operation
            replacements[stage+1] = choice
            # 左栏仅高亮此次实际改动的阶段，对应右栏同号细节卡。
            changed_y = str(int(labels[stage].get('y')) - 30)
            for rect in tree.findall(f'.//{{{SVG}}}rect'):
                if rect.get('x') == '75':
                    rect.set('fill', '#ffe5a0' if rect.get('y') == changed_y else '#d4e4f1')
            for index, value in replacements.items():
                labels[index].text = value
            tree.write(out / f'{key}-{suffix}.svg', encoding='utf-8', xml_declaration=True)


if __name__ == '__main__':
    draw()
