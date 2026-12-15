# FRFDet-S 在 VisDrone 上的五组配对训练

| 作者基线 · YOLO11s | 作者方法 · FRFDet-S |
|---|---|
| ![YOLO11s 整图检测与监督](baseline-architecture.svg) | ![FRFDet-S 的对称采样和跨尺度融合](method-architecture.svg) |

## 迁移到本项目共享权重方案

[第二阶段十一列总图](../../../experiments/window_shift/frf/figures/comparison-30.svg)与[逐组结构和验证曲线](../../../experiments/window_shift/frf/)使用 384 张图，同训 30 轮。七种组合和纯 IBS-U 均未同时提高两份起点的 test-dev 小目标 AP。纯 IBS-U 替换双线性插值后，小目标 AP 变化 −0.193 / +0.185 点，总体 AP 下降 0.291 / 0.260 点，单图多用 0.785 / 1.399 ms。

[第一阶段 P2 的七种组合、十列总表及逐组结构图](../../../experiments/window_shift/frf/)使用已有两份训练起点，在相同 384 张图上训练新增分支 4 轮。三项全加的 test-dev 小目标 AP 相比原共享方案变化 +0.141 / −0.395 点。七组均未在两份权重上同时提高小目标 AP。此处只接入整图 P2 分支，下方五组实验则改动骨干与颈部。

## 本机独立训练初筛

**在 64 图、30 轮的训练预算下，完整 FRFDet-S 未复现论文的总体 AP 增益。** 对比同训 YOLO11s，val 总体 AP 从 1.568 / 1.438 降到 1.199 / 1.084，两个种子都低于基线。test-dev 的小目标 AP 提高，总体 AP 和召回率均降低。论文用完整训练集从头训练 300 轮，当前实验只能判断小样本下的方向。

**仅替换下采样的 IBS-D 是唯一在两个划分、两个种子上都提高小目标 AP 的组。** 它在 test-dev 同时减少约 19.4% 参数并提高总体 AP，但 val 总体 AP 略降。每图计算量从 21.69 增到 25.05 GFLOPs，两份权重的推理都更慢。单独用 SFRCFMul 在 test-dev 的精确率最高，召回却从 4.14% / 4.31% 降至 2.38% / 2.31%。这里检验的是三尺度网络内的四处融合，迁移到 P2 仍需单独验证。

以下各列按种子 0 / 1 报告方法减基线。AP 差值单位为百分点，按未舍入的原值计算。val 共 548 图、38,759 个标注，test-dev 共 1,610 图、75,102 个标注。

| 改动 | val Δ小目标 AP | val Δ总体 AP | test-dev Δ小目标 AP | test-dev Δ总体 AP | test-dev Δ耗时（ms） |
|---|---:|---:|---:|---:|---:|
| IBS-D | +0.132 / +0.051 | −0.056 / −0.045 | +0.115 / +0.176 | +0.091 / +0.077 | +1.36 / +2.63 |
| IBS-U | −0.176 / −0.064 | −0.327 / −0.110 | −0.094 / +0.092 | −0.117 / −0.014 | +0.42 / +1.36 |
| SFRCFMul | −0.201 / −0.116 | −0.463 / −0.226 | −0.078 / −0.001 | −0.136 / −0.110 | +2.44 / +3.49 |
| FRFDet-S | −0.144 / −0.138 | −0.369 / −0.354 | +0.081 / +0.101 | −0.100 / −0.116 | +4.91 / +6.01 |

### test-dev 五组对照

![五组独立训练的 test-dev 检测精度和开销](test-dev-comparison.svg)

### val 五组对照

![五组独立训练的 val 检测精度和开销](val-comparison.svg)

每个数按相同种子、表内显示精度单独标色。参数量、计算量、模型大小在两个种子显示值一致时只列一次。现有项目主方案使用不同训练起点和复检预算，表中仅比较本轮从头训练的五组。

## 论文证据与复现范围

Si 等，*FRFDet: Efficient UAV Small Object Detection with Symmetric Sampling and Scalable Fusion*，IEEE ICME 2026。使用含附录的 arXiv v1（2026-07-05，12 页）。Zotero `Research/YOLO-RegionSSOD/01 已选复现论文` 下同名分类 `WSZRIBS6`，条目 `AAGMYZB5`，附件 `FL952FBR`，MD5 `89d2db9bc1c9beaccaa81cf9ae98eb2d`。[出版记录](https://doi.org/10.1109/ICME66108.2026.11790752) · [论文与附录](https://arxiv.org/pdf/2607.04125v1) · [作者仓库](https://github.com/HZAI-ZJNU/FRFDet/tree/d424df831da98f0184a8316e73b545add2b0f7a5)

**作者报告。** 第 4 页表 I 在 VisDrone val、640 输入下对比 YOLO11-S 和 FRFDet-S。总体 AP 从 23.4 到 26.1（+2.7 点），AP50 从 38.9 到 42.5，参数量从 9.4 到 9.3 M。按表中数值计算，计算量从 10.7 到 15.7 G，RTX 4090、batch 1 的 FPS 从 164.4 到 123.7。正文对计算量的描述与这两行存在出入。表 I 未列 VisDrone 小目标 AP 或训练方差。第 3 页图 5 中 S 档乘法相对加法在 VisDrone、HazyDet、UAVDT 的 AP 差为 +0.3、0、−0.1 点。

**作者权重重评。** 作者仓库及 Releases 尚未找到对应检查点。本机五组均从随机初始化开始。论文第 5 页表 V 的单项消融采用 T 档。下面只把 T 档数值作为机制参考，S 档的单项收益由本机重测。表 V 中组合 IBS 后再加 SFRCF 为 21.5 → 22.2（+0.7 点），单独加 SFRCF 为 19.3 → 20.2（+0.9 点）。

| 本机组别 | 结构变化（作者层号，从 0 开始） | 对应问题 | 论文 T 档 AP |
|---|---|---|---:|
| `baseline` | YOLO11s 步长卷积、最近邻放大、通道拼接 | 逐级缩小后小目标只占很少网格 | 19.3 |
| `down` | ① 0、1、3、5、7、17、20 层改 IBS-D | 深度卷积加残差，压缩后把 2×2 位置移至通道 | 20.7 |
| `up` | ② 11、14 层改 IBS-U | 通道重排为空间位置，再用卷积重建细节 | 20.0 |
| `fusion` | ③ 12、15、18、21 层改 SFRCFMul | 两路分组交叉相乘，检验背景纹理干扰能否减轻 | 20.2 |
| `full` | ①②③ 全部采用作者乘法版 YAML | 检验完整结构的联合效果 | 22.2 |

作者实现固定在 `d424df831da98f0184a8316e73b545add2b0f7a5`。以两端 YAML 生成三组单项配置，显式使用 S 档。层 23 从第 16、19、22 层读取 P3、P4、P5，三个尺度均只看整图。保留作者的任务对齐分配与 BCE、CIoU、DFL 损失。此次未使用项目的额外 P2 检测分支或局部复检。[模型配置](../../../reproduce/frfdet/config.py) · [作者模块](https://github.com/HZAI-ZJNU/FRFDet/blob/d424df831da98f0184a8316e73b545add2b0f7a5/nn/FRFDet/FRFDet.py)

## 本机协议

- **训练数据。** VisDrone2019-DET 官方 train 6,471 张按文件名排序，`random.Random(2026)` 无放回抽 64 张，排序后以换行符连接文件名，SHA-256 为 `d1876e18a1c5926e148beb8b94d15405be54268d1a0160d7f820700485f96975`。沿用 [ESOD 数据转换](../../../scripts/reproduce/esod/author_val.py)，0 和 11 类区域涂灰，保留十类中截断等级小于 2 的框。验证和测试沿用[同一原图协议](../../../scripts/reproduce/sahi/evaluate_visdrone.py)。
- **训练设置。** 五组各训练种子 0 和 1，640×640、30 轮、batch 和 nbs 均为 4，SGD，初始学习率 0.01，动量 0.937，权重衰减 0.0005。预热设置 1 轮，作者实现取至少 100 步。关闭 Mosaic、随机缩放和位移，保留 HSV 与水平翻转。FP32，workers 0，开启 deterministic，内存缓存图像，框架提示内存缓存可能影响确定性。统一使用第 30 轮 `last.pt` 内的 EMA，未按验证集挑选权重。
- **评测。** 两个划分使用同一批权重。对每张原图等比补边到 640×640，单标签预测，置信度下限 0.001，类内 NMS IoU 0.7，最多 300 框。按原图坐标计算 COCO AP（IoU 0.50 到 0.95，间距 0.05），小、中、大目标沿用 COCO 面积区间，行人取类别 1。P、R、F1 采用所有尺寸和类别的累计计数，置信度 ≥ 0.25，按分数降序做同类 IoU ≥ 0.5 一对一匹配。训练器自带的矩形验证及其自动工作点只作训练记录。
- **开销。** 统计融合前参数量，THOP 实际输入 1×3×640×640，按 2 FLOPs/MAC 报告，未计全部重排和逐元素操作。MB 指只含半精度 EMA 模型的序列化字节数除以 10⁶。推理用融合后的 FP32 网络，预热 5 图，batch 1，前后同步 CUDA。从已解码 BGR 原图开始，包括补边、设备传输、前向、解码、NMS、坐标还原和回读，排除读盘和指标统计。FPS = 1000 / 平均毫秒。种子 0 按表中顺序执行，种子 1 逆序，每个划分各测一遍。
- **环境。** Windows、RTX 4070 Ti、Python 3.12、PyTorch 2.10.0+cu128、torchvision 0.25.0+cu128、NumPy 2.2.6、ultralytics-thop 2.2.2、faster-coco-eval 1.8.1。`yolo` 环境中隔离加载作者的 Ultralytics 8.3.47 代码包，缺少的 `hub` 目录取自同版 PyPI 包。所有训练与评测输出保存在 `reproduce/frfdet/local/`。

**工程烟测。** 本机补齐依赖后，作者 T 和 S 档在十类、640 输入上通过合成样本前向、损失及反向检查。输出 `[1,14,8400]`，参数量 2,595,254 / 9,332,350。实际精度以独立训练表为准。

## 重跑

在仓库根目录使用 `yolo` 环境，数据位于 `data/visdrone`。首次运行初始化子模块与隔离依赖。训练入口拒绝覆盖已有的同名训练目录。每次评测生成独立的结果目录，保存 `summary.json`、逐图耗时及预测。

```powershell
git submodule update --init reproduce/frfdet/upstream
python -m pip install --target reproduce/frfdet/local/deps --no-deps einops==0.8.2 timm==1.0.22 ultralytics==8.3.47
foreach ($seed in 0,1) {
    $arms = @('baseline','down','up','fusion','full')
    if ($seed -eq 1) { [array]::Reverse($arms) }
    foreach ($arm in $arms) {
        python -m scripts.reproduce.frfdet.train --arm $arm --seed $seed
        if ($LASTEXITCODE -ne 0) { throw "训练失败 $arm $seed" }
    }
}
python -m scripts.reproduce.frfdet.evaluate --split val
python -m scripts.reproduce.frfdet.evaluate --split test
python -m reproduce.frfdet.draw_pair
```

本次两张指标表的生成命令如下。重测时换成对应的输出目录。生成器核对两个划分的十个检查点 SHA-256。

```powershell
python -m reproduce.frfdet.table reproduce/frfdet/local/pilot/val-adc6cf9e05 reproduce/frfdet/local/pilot/test-9c7a5f6ba6
```

正式训练由用户启动。在上述训练循环中改用 `0,1,2`，为训练命令和两条评测命令增加 `--formal`，输出进入 `local/formal/`。对应 6,471 张图、300 轮、batch 16、SGD、初始学习率 0.01，使用作者默认增强，仍评测最后一轮 EMA。完整训练所需显存和论文未披露的数据处理、选模细节尚待核验。
