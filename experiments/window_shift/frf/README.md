# 共享权重 P2 分支的七种组合与纯 IBS-U

## 第二阶段 · 384 张训练图 × 30 轮

| [原方案 · 双线性插值](figures/shared.svg) | [② · 双线性插值 + IBS-U](figures/2.svg) | [纯 IBS-U 替换](figures/replace.svg) |
|---|---|---|
| ![原方案](figures/shared.svg) | ![并联放大](figures/2.svg) | ![仅经 IBS-U 放大](figures/replace.svg) |

纯替换组只在第 16 层 P3 到第 23 层 P2 之间使用 IBS-U。作者算子将 80×80×128 的通道重排到 160×160×32，再经卷积输出 160×160×128，与第 2 层的 1×1 投影相加。② 组额外加上双线性放大的 P3。两组参数量相同，THOP 未计函数式插值和逐元素加法，每张原图的总计算量还受实际复检窗口数影响。

原共享方案、[七种组合](#模块位置)与纯替换各用两份起点，沿用下文的配对协议，重新训练 30 轮。每轮在 32 张图上快速检查，第 4、10、20、30 轮另取 EMA 在全部 548 张 val 上走完整选窗复检流程。固定第 30 轮评测 test-dev。同一起点的九个模型逐图轮换计时顺序。YOLO11s 和 YOLC 使用下文同机历史记录。第二阶段按 30 轮衰减学习率，第 4 轮的学习率为 0.0004505，第一阶段末轮为 0.00012875，两个第 4 轮需要区分。

在下文相同环境中运行，结果写入 `experiments/window_shift/outputs/frf/stage2/`。

```powershell
python -B -m experiments.window_shift.frf.train --stage2
python -B -m experiments.window_shift.frf.evaluate --stage2
python -B -m experiments.window_shift.frf.curves
python -B -m experiments.window_shift.frf.table --stage2
python -B -m experiments.window_shift.frf.diagram
```

## 第一阶段 · 384 张训练图 × 4 轮

[十种方法高清对比表](figures/comparison.svg) · [原共享方案](../SHARED.md) · [FRFDet 原文、作者实现与复现记录](../../../docs/reproduce/frfdet/README.md)

![七种组合与三组参照](figures/comparison.svg)

**原共享方案的两份权重平均小目标 AP 最高，为 11.128。** 单看权重 0，①②③ 达到 11.151，超过原方案 0.141 点。换到权重 1，①②③ 为 10.851，低于原方案 0.395 点。七组在权重 1 上的小目标 AP 和总体 AP 均下降。

下表按权重 0 / 1 列出相对原共享方案的变化，AP 用百分点，差值按未舍入数据计算。

| 组合 | Δ 小目标 AP | Δ 总体 AP | Δ GFLOPs / 图 | Δ 毫秒 / 图 |
|---|---:|---:|---:|---:|
| ① | −0.047 / −0.176 | +0.011 / −0.198 | +4.206 / +4.556 | +6.788 / +0.388 |
| ② | +0.023 / −0.384 | −0.058 / −0.307 | +2.589 / +2.589 | +5.346 / +0.642 |
| ③ | +0.075 / −0.255 | −0.184 / −0.383 | +1.806 / +1.806 | +4.993 / +1.810 |
| ①② | −0.090 / −0.189 | −0.071 / −0.105 | +6.821 / +6.565 | +8.231 / +19.312 |
| ①③ | −0.185 / −0.207 | −0.116 / −0.202 | +6.295 / +6.470 | +8.535 / +3.252 |
| ②③ | +0.030 / −0.417 | −0.395 / −0.495 | +4.462 / +4.368 | +6.636 / −2.498 |
| ①②③ | +0.141 / −0.395 | −0.019 / −0.375 | +8.708 / +8.681 | +9.488 / +1.236 |

原共享版重评的小目标 AP 为 11.010 / 11.245，总体 AP 为 17.706 / 17.829，均与历史结果一致。单图计时从历史 40.59 / 43.77 ms 变为本轮 42.37 / 53.14 ms。①② 权重 1 的前两个 400 图批次分别为 83.7、82.9 ms，接下来两批为 62.8、60.9 ms，保留完整 1,610 张的均值 72.45 ms。分批计时存在波动，难以据此确定微小速度差异。七组计算量均增加。

## 模块位置

| [原共享方案](figures/shared.svg) | [①②③ 全部加入](figures/123.svg) |
|---|---|
| ![原共享](figures/shared.svg) | ![全组合](figures/123.svg) |

| [① IBS-D](figures/1.svg) | [② IBS-U](figures/2.svg) | [③ SFRCFMul](figures/3.svg) |
|---|---|---|
| ![下采样](figures/1.svg) | ![上采样](figures/2.svg) | ![融合](figures/3.svg) |
| [①② 下采样和上采样](figures/12.svg) | [①③ 下采样和融合](figures/13.svg) | [②③ 上采样和融合](figures/23.svg) |
| ![下采样和上采样](figures/12.svg) | ![下采样和融合](figures/13.svg) | ![上采样和融合](figures/23.svg) |

三个算子均从作者子模块 `d424df831da98f0184a8316e73b545add2b0f7a5` 加载。下列接法是针对[本项目检测头](../../p3_detail/fine_head.py)设计的迁移实验，全部位于第 23 层整图 P2 分支。[组合实现](head.py)

* ① 第 0 层的 320×320×32 经 IBS-D 下采样至 160×160×128，与第 2 层相加后送入零初始化的 1×1 投影。并行支路保留原有第 1 层和第 2 层的预训练路径。
* ② 第 16 层的 80×80×128 经 IBS-U 放大两倍，与原双线性插值相加。两路都读 P3。
* ③ 对放大后的 P3 和投影后的浅层特征做 SFRCFMul，使用两组 3×3 核。将输出的 256 通道拆成两份 128 通道再相加，沿用 P2 分类和回归层。

## 配对协议

沿用[原分支训练设置](../../p3_detail/FINE_HEAD.md)。两份起点为本机 `partial10_b2_formal100_s0` 和 `s1` 的 `best.pt`，每组从相应起点重建 P2，分类和回归从 P3 复制。固定随机数 2026 抽取 384 张训练图，32 张 val 图做训练期间检查。训练 4 轮，batch 4，640×640，AdamW 初始学习率 0.0005，FP32。仅训练 P2 投影、分类、回归及启用的模块，冻结其余参数和 BN 统计。统一读取最后一轮 EMA，逐张量核对与原共享版共用的层。

VisDrone DET test-dev 共 1,610 张、75,102 个有效目标，按原图面积统计 50,837 个小目标。整图四路预测，全 P2 热图聚类，保护性平移按新增覆盖每框奖励 2 分，每图至多两窗。裁片复用同一模型的 P3、P4、P5，跳过 P2 全部分支，局部框替换完全入窗的整图框。分数下限 0.001，NMS IoU 0.7，最多 500 框。P、R、F1 按 0.25 置信度和同类 IoU ≥ 0.5 一对一匹配。AP 取 COCO 0.50 至 0.95，行人取第一类。比较多个组合后，结果仅描述本次双起点筛选。

RTX 4070 Ti，PyTorch 2.10.0+cu128。权重 0 顺序、权重 1 逆序，分组预热 5 张。从已解码原图到最终框回到 CPU，计入预处理、选窗、裁片、推理和合并。FPS 按平均毫秒的倒数换算。GFLOPs 按 THOP 的整图计算量加实际平均裁片数乘以每片 21.686 估算。不同热图会改变窗口数。文件大小以保存的单份 `.pt` 字节除以 10⁶。YOLO11s 与 YOLC 本机迁移版使用同机历史 `experiments/combined/outputs/test-e8b6c5e57f` 的 `whole` 与 `guided` 逐图框和耗时，统一重算指标。共享原方案使用 `fine384/detail-s{0,1}/weights/last.pt` 重新推理计时。

## 本机复跑

在仓库根目录使用 `yolo` 环境和 `einops==0.8.2`，需要已初始化的 FRFDet 子模块、上述本机起点、参考权重和历史逐图结果。训练与评测按组合和起点写入 `experiments/window_shift/outputs/frf/`。同一协议下重复执行会跳过已完成项。更改协议时应使用新的输出目录。

```powershell
python -B -m experiments.window_shift.frf.train
python -B -m experiments.window_shift.frf.evaluate
python -B -m experiments.window_shift.frf.diagram
python -B -m experiments.window_shift.frf.table
```
