# 航拍目标检测论文复现

[FRFDet-S 五组独立训练初筛](docs/reproduce/frfdet/)在 64 图、30 轮、双种子下，完整模型相对同训 YOLO11s 的 val 总体 AP 低 0.369 / 0.354 点。仅 IBS-D 在 val 和 test-dev 的小目标 AP 均提高，test-dev 高 0.115 / 0.176 点，每图多用 1.36 / 2.63 ms。全量训练待验证。[五组指标表](docs/reproduce/frfdet/test-dev-comparison.svg)

[共享权重 P2 第二阶段](experiments/window_shift/frf/)在 384 张图上同训 30 轮。七种组合与纯 IBS-U 均未同时提高两份权重的 test-dev 小目标 AP。纯替换相对原共享方案变化 −0.193 / +0.185 点，总体 AP 下降 0.291 / 0.260 点。[十一列总图](experiments/window_shift/frf/figures/comparison-30.svg) · [4 轮总图](experiments/window_shift/frf/figures/comparison.svg) · [论文复现卡](docs/reproduce/frfdet/)

[整图与复检共享权重](experiments/window_shift/SHARED.md)后，所需参数从 19.032 M 降到 9.600 M。VisDrone DET test-dev 两份权重逐图输出完全一致，共享版每图耗时分别变化 +0.214 / −0.497 ms。

[选择性融合对照](experiments/window_shift/FUSION.md)固定全 P2 选窗与原版复检，test-dev 相对区域替换少漏 308 / 337 个小目标，误检多 3,961 / 3,836 个，小目标 AP 降低 0.078 / 0.151 点。主方案继续采用区域替换。

当前采用四尺度整图检测和原版三尺度局部复检。[裁片分支阈值对照](experiments/window_shift/CROP_HEAD.md#分开调整复检阈值)中，只提高裁片 P2 阈值至约 0.296，test-dev 比原版复检少漏 154 / 180 个小目标，误检增加 822 / 765 个。按验证集原版误检数校准后多漏 102 / 138 个。

[局部复检也用 P2 检测头](experiments/window_shift/CROP_HEAD.md)。固定每框奖励 2 分及逐图裁片坐标，VisDrone DET test-dev 两份权重相对原版裁片在 0.25 下净少漏 316 / 361 个小目标，小目标 AP 提高 0.171 / 0.165 点，误检增加 1,524 / 1,469 个，每图多用 1.68 / 1.47 ms。按验证集误检数校准后，测试集多漏 104 / 46 个。

在全 P2 保护性平移上增加[新增小框覆盖奖励](experiments/window_shift/COVERAGE_REWARD.md)，每新增完整覆盖一个可信预测小框加 2 分。在相同逐图裁片预算下，VisDrone DET test-dev 两份权重相对无奖励版本净少漏 57 / 48 个小目标，误检少 46 / 22 个，小目标 AP 提高 0.060 / 0.137 点。

全 P2 选窗由细粒度分支独立确定裁片数量、尺寸和位置。与 P3 定尺寸、P2 定位置的混合方案相比，VisDrone DET test-dev 两份权重在阈值 0.25 下净少漏 712 / 594 个小目标，误检少 1,400 / 1,408 个，小目标 AP 高 0.751 / 0.803 点，每图快 8.77 / 9.07 ms。每图最多两窗，实际少裁 92 / 98 块。[全 P2 与两组基线的比较](experiments/window_shift/FULL_P2.md)

在带 P2 检测头的 YOLO11s 上，用 P3 固定窗口数量和尺寸，再用 P2 选择复检位置。相对 P3 选位，DET test-dev 两份权重在阈值 0.25 下净少漏 1,002 / 1,012 个小目标，小目标 AP 高 0.476 / 0.651 点，总体 AP 下降，误检多 1,983 / 1,746 个，每图多用 9.72 / 10.01 ms。在 val 对齐误检后固定阈值到 test-dev，仍少漏 596 / 578 个，误检变化 +249 / −3。[四组热图消融](experiments/window_shift/HEAT_ABLATION.md)

四项组合已按原版 YOLC 的双窗预算复核。相同裁片数、宽高和置信度 0.25 下，在 DET test-dev 净少漏 1,044 / 1,056 个小目标，小目标 AP 高 0.227 / 0.264 点，每图多用 2.96 / 2.93 ms，全尺寸误检多 5,256 / 5,159 个。在 val 对齐误检后固定门槛到 test-dev，组合多漏 47 / 56 个。[双窗实测与误检校准](experiments/combined/README.md#对齐原版-yolc-双窗预算)

四项改进一起用于 VisDrone DET test-dev（1,610 张）。对比原版 YOLO11s 只看整图，两份权重净少漏 7,049 / 7,175 个小目标，平均每图多用 23.67 / 23.98 ms。与原版同样只放大一块时，净少漏 1,571 / 1,655 个，误检多 5,701 / 5,583 个，每图多用 2.43 / 2.76 ms。与最多放大两块的本机原版 YOLC 比，组合快 7.65 / 7.41 ms，但多漏 485 / 354 个。[五种方案的独立计时与误检校准](experiments/combined/README.md)

YOLO11s 内部第 23 层 Detect 新增步长 4 分支，融合 Backbone 第 2 层的 P2 细节和 Neck 第 16 层的 P3 特征。两份起点在 DET val、test-dev 的小目标 AP、总体 AP 和极小目标召回均提高。在 val 校准误检后固定阈值到 test-dev，多检出 524 / 430 个极小目标，少报 144 / 135 个框。额外 VID 视频源上的小目标 AP 一降一升。[检测头实验与对照](experiments/p3_detail/FINE_HEAD.md)

[课题中期报告](docs/paper/中期报告.md) 和 [YOLO11s 框架图](docs/reproduce/proposal/yolo11s-inference-map.svg) 按同一编号标出①保护性窗口平移、②弱响应小框单窗排序、③跨视图保留整图小框，以及④整图步长 4 检测分支，并在报告中给出各自的配对结果。

第四个候选方向已评测 P2 → P3 融合、检测头上下文和有效画面网格。在同一 640 张量、单次前向和原网格面积预算内，把灰色填充区的网格分给真实画面，两份固定权重在 DET test-dev 分别净少漏 1,381 / 1,407 个极小目标，在源编号独立的 VID 抽帧上净少漏 51 / 75 个。注意力的独立增益尚未稳定。[方案和代码](experiments/p3_detail/) · [完整对照与视频复核](experiments/p3_detail/CONTEXT.md)

**当前进度：第一步，六篇近年工作中有四篇的推理改动提高了本机小目标 AP。** 在 VisDrone 十类水平框 val 上，[SCAHI](docs/reproduce/scahi/)、[DAASD](docs/reproduce/daasd/)、[ASAHI](docs/reproduce/asahi/)、[YOLC](docs/reproduce/yolc/) 分别优于各自的本机配对基线，方向在两份 YOLO11s 权重上一致。这不等于四种方法都提高整图速度，或作者模型已独立重训成功。旧的 10% 标注面积不再是约束；早期 SAHI/SNIP/Soft-NMS 及[单车诊断](analyzes/reproduce/one-car/)不计入本轮篇数。

[BUTR](docs/reproduce/butr/) 在 test-dev 上相对固定 500 查询，两份作者权重分别少用 19.21% / 15.92% 的查询，小目标 AP 各低 0.039 点，未缩短整图耗时。各篇同机基线与方法的对照见[本轮总览](docs/reproduce/README.md)。

[ASA-NMS](docs/reproduce/asanms/) 在 val 548 图上用空间抑制替代硬 NMS，两份权重的小目标 AP 分别低 0.016 / 0.057 点，未复现精度收益。

当前关注无人机航拍水平框小目标的检测精度与整图推理耗时。[ESOD](docs/reproduce/esod/) 的论文主要效果在本机小样本初筛中未稳定复现。与普通 YOLOv5m 相比，ESOD 的整图处理耗时缩短，模型前向变慢，两个训练种子的小目标 AP 分别低 0.285、0.336 点。[S³OD](docs/reproduce/s3od/) 已完成 VisDrone 的 SAT 伪框离线评测，DOTA-v1.5 原协议待测。

[SAHI](docs/reproduce/sahi/) 的切片推理在两份裁片训练的 YOLO11s 权重上提高了小目标 AP（+11.88、+11.53 点），代价是整图推理时间增加。复现卡收录了本机对照及 RemDet、YOLC 的公开复现条件。

[YOLC](docs/reproduce/yolc/) 迁移到 YOLO11s 后，在裁片尺寸、数量与前向次数都相同的条件下，密集区比随机位置的小目标 AP 高 **7.723 / 7.666 点**。这是「选哪里」的收益。原模型的作者权重开启局部放大后提高 2.81 点；16 图、30 轮独立训练的两个种子各变化 −0.01685 / +0.00013 点，仍不能称为训练收益稳定。

在两份 YOLO11s 权重上，本机 VisDrone val 的小目标 AP 同向提升出现在三个推理改动上：SAHI 切片、[SNIP 三尺度筛框](docs/reproduce/snip/)（+0.606 / +0.614 点）、[Soft-NMS 重叠降分](docs/reproduce/softnms/)（+0.154 / +0.123 点）。保持设置换到 test-dev，SNIP 得到 +0.471 / +0.261 点，Soft-NMS 得到 +0.083 / +0.079 点。其余对照中，[WBF](docs/reproduce/wbf/) 双视图融合与 [RemDet](docs/reproduce/remdet/) 小样本骨干替换两次都下降，[NWD](docs/reproduce/nwd/) 回归损失一升一降。按阶段与耗时解读详见[结果总览](docs/reproduce/README.md)。

[Focal Loss](docs/reproduce/focal/) 也已完成 RetinaNet 的 64 图、30 轮双种子配对。两臂小目标 AP 都接近零，方法比平衡交叉熵低 0.00645 / 0.00581 点。

| 内容 | 目录 |
|---|---|
| 论文复现卡、基线图和方法图 | [docs/reproduce](docs/reproduce/) |
| 作者源码、项目适配与绘图源码 | [reproduce](reproduce/) |
| 本项目编写的运行和评测入口 | [scripts/reproduce](scripts/reproduce/) |
| 本项目编写的论文专用测试 | [tests/reproduce](tests/reproduce/) |

新克隆仓库后，在根目录执行 `git submodule update --init --recursive` 获取固定版本的作者代码。每新增一篇论文，在对应目录使用同一论文简称，分别记录作者版本、权重、数据划分、评测命令、论文值、本机值及差异。
