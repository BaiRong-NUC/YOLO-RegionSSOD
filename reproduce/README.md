# 外部论文复现

每篇论文使用一个独立子目录。`upstream/` 保存固定版本的作者代码，同篇目录保存适配实现和绘图源码。项目编写的训练与评测入口放在 [scripts/reproduce](../scripts/reproduce/)，对应测试放在 [tests/reproduce](../tests/reproduce/)，基线图和方法图放在 [docs/reproduce](../docs/reproduce/)。各处使用相同的论文简称。

**本轮第一步：近年航拍水平框检测。** 实验与旧论文分列；不把多组权重重复计作多篇论文。

| 实现 | 本机配对结论 | 复现卡 |
|---|---|---|
| [FRFDet](frfdet/) · [作者源码](frfdet/upstream/) | 64 图、30 轮五组初筛。完整 FRFDet-S 相对 YOLO11s 的 val 总体 AP 低 0.369 / 0.354 点。仅 IBS-D 在两划分两种子的小目标 AP 均升，test-dev 高 0.115 / 0.176 点，每图多用 1.36 / 2.63 ms。全量待测。另测[共享 P2 七种组合与纯 IBS-U](../experiments/window_shift/frf/)，384 图同训 30 轮，均未在两起点同时提高 test-dev 小目标 AP。纯替换相对原共享版变化 −0.193 / +0.185 点，总体 AP 下降 0.291 / 0.260 点 | [双种子指标与结构图](../docs/reproduce/frfdet/) |
| [SCAHI 作者融合](scahi/upstream/) | 相同视图，F2 优于 F0，两份权重小目标 AP 都升 | [SCAHI](../docs/reproduce/scahi/) |
| [DAASD 密度分档](daasd/) | 相对固定切片小目标 AP 均升，整体更慢 | [DAASD](../docs/reproduce/daasd/) |
| [ASAHI 分辨率网格](asahi/) | 相对固定块小目标 AP 均升，速度方向不一 | [ASAHI](../docs/reproduce/asahi/) |
| [YOLC 密集区选窗](yolc/regions.py) | YOLO11s 等预算下，密集区比随机位置的小目标 AP 高 7.723 / 7.666 点；独立于历史 CenterNet 训练对照 | [YOLC](../docs/reproduce/yolc/#yolo11s-上的等预算选区对照) |
| [BUTR 作者解码器](butr/upstream/) | test-dev 两尺度均比固定 250 查询精度高；比固定 500 查询少、精度略低，未提速 | [BUTR](../docs/reproduce/butr/) |
| [ASA-NMS 作者后处理](asanms/upstream/) | 相对同候选硬 NMS，两份权重的小目标 AP 各低 0.016 / 0.057 点 | [ASA-NMS](../docs/reproduce/asanms/) |

## 历史复现

| 论文 | 作者代码 | 复现进度 |
|---|---|---|
| [S³OD](s3od/) | [Rotated Faster R-CNN / DOTA-v1.5](s3od/upstream/) | 已在 VisDrone 上完成两个种子的伪框筛选离线评测，DOTA-v1.5 完整检测指标待测。[复现卡](../docs/reproduce/s3od/) |
| [ESOD](esod/) | [YOLOv5m / VisDrone](esod/upstream/) | 已重评作者权重，并与本机 YOLOv5m 做了 32 图双种子训练对照。整图耗时缩短，小目标 AP 两次均下降。[复现卡](../docs/reproduce/esod/) |
| [SAHI](sahi/) | [切片推理 / VisDrone](sahi/upstream/) | 两份 YOLO11s 权重的小目标 AP 分别提高 11.88、11.53 点，整图耗时增加。已追踪一辆整图漏检、单块找回的小车，批量归因待做。[单车输入对照](../analyzes/reproduce/sahi/) · [复现卡](../docs/reproduce/sahi/) |
| [YOLC](yolc/) | [CenterNet / VisDrone](yolc/upstream/) | 548 图本机对照，作者权重的小目标 AP 提高 2.81 点。16 图双种子独立训练 30 轮，小目标 AP 变化 −0.01685 / +0.00013 点，召回率略升，单图耗时增加。[复现卡](../docs/reproduce/yolc/) |

| 新增论文与作者源码 | 本机对照 | 记录 |
|---|---|---|
| [SNIP / SNIPER](snip/upstream/) | 三尺度等前向预算，val 与 test-dev 两个划分、两份权重的 AP_small 均升 | [卡片](../docs/reproduce/snip/) |
| [Soft-NMS](softnms/upstream/) | 同一批候选改用高斯降分，两个划分两份权重的小目标 AP 均升 | [卡片](../docs/reproduce/softnms/) |
| [WBF](wbf/upstream/) | 相同双视图，坐标融合使两个种子的小目标 AP 均降 | [卡片](../docs/reproduce/wbf/) |
| [RemDet](remdet/upstream/) | 作者 Tiny 权重已重评；双种子 64 图独立训练的骨干替换均下降 | [卡片](../docs/reproduce/remdet/) |
| [NWD](nwd/upstream/) | 同一 YOLOv8s 迁移回归损失，双种子结果一升一降 | [卡片](../docs/reproduce/nwd/) |
| [Focal Loss / Detectron](focal/upstream/) | RetinaNet 表 1b 的两套分类损失，64 图双种子小目标 AP 均略降且接近零 | [卡片](../docs/reproduce/focal/) |

新克隆仓库后，在仓库根目录执行 `git submodule update --init --recursive` 即可获取登记的作者版本。新增论文时，在同级目录登记作者来源、精确版本、权重来源、评测协议、论文报告值、本机值和差异。
