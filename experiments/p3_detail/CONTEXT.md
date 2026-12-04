# 第四点后续实验：浅层采样与 P3 空间上下文

问题是在同一张 VisDrone 整图上，能否少漏短边不足 8 像素的小目标，同时提高 `AP_small`。所有实验保留同一个 0.25 工作点，并记录全尺寸误检。目标分组始终按原图缩到 640 时的短边定义，包括 960 输入对照。评测、起点权重、忽略区和 GT 匹配沿用[第一轮实验](README.md)。

## 开发筛选与方法选择

按文件名排序取 val 前 100 张作探索，随后评完整 val 548 张，前 100 张包含在其中。两份起点的结果分别列出。test-dev 1,610 张用于冻结方案复核。第一轮零门控支路训练 3 轮后，B 的系数为 −0.00629 / −0.00107，C 为 −0.00163 / −0.00031。系数接近零提示短训期间支路贡献可能很小，其实际影响还取决于支路激活幅度。

| 实验位置与对照 | 开发观察与取舍 |
|---|---|
| P3 拼接时用本位置减去 3×3 邻域均值，增强浅层或上采样分支 | 增强浅层 0.25 倍时两份权重分别净少漏 51 / 49 个，`AP_small` 低 1.26 / 0.45 点，误检增加。增强 0.5 倍同样降低 `AP_small`。 |
| 原始网格上在第一层之后按邻域差异增强或平滑，或在第一层融合相邻采样位置的局部峰值 | 增强和抑噪未在两份权重上同时改善漏检与 AP。先导峰值融合的两档强度也未达标。 |
| 从 Backbone 第 2 层 P2 开始把网格放大 1.5 倍 | 双线性与边缘加权均未在该子集超过原版。把加密提前到第 0 层输出后，两指标均提高，进入完整 val。 |
| 在 640 输入的第一层以步长 1 保留各位置响应，再将特征从 640 重采样到 480 | 后续三层预测网格为 120、60、30，解码步长同步除以 1.5。按邻域差异给最近点加权与普通双线性比较，完整 val 上两起点的加权版均少漏一些，但 `AP_small` 略低，冻结普通双线性 `phase_dense` 做复核。 |
| 在同一个输入上直接插值到 960，然后运行原网络 | `upsample640` 为双线性，`bicubic640` 为三次插值并把输入限定在 [0,1]；两者都只读取同一份 640 张量。另设直接从原照片构造 960 输入的 `input960`。第一层两路响应的正向混合、负向差分和自适应混合，开发结果均未一致超过简单插值。 |

冻结网格方案后，在 test-dev 同时测原版、上述三种输入对照、第一层输出最近邻加密 `stem_nearest` 和 `phase_dense`。所有模型参数个数均与原版相同，网格加密后检测位置从 8,400 增至 18,900。

## 原始 640 网格的分类分支对照

在第 23 层 Detect 的 P3 分类末端加一个输出 10 类分数修正量的 1×1 卷积，初始输出为零。逐点组使用 128 通道分类特征和它的 ReLU；空间组使用相同分类特征和门控后的 3×3 邻域差分。两组都只训练 2,570 个参数，分类之外的推理路径相同。用同一训练子集训练两组，才能衡量邻域信号相对普通分类适配的增量。

从 VisDrone train 固定抽 384 张；训练期间的监测使用固定 32 张 val。每个起点训练 8 轮、batch 8、AdamW、初始学习率 0.001，不开预热、Mosaic 或随机缩放，统一使用最后一轮权重。模型的原权重与 BN 统计冻结。两份训练起点、完整 val、test-dev 的指标全部分别配对。

分类残差的第一份权重在 val 上少漏，而总体 AP 略降，因此增设 `joint_point`、`joint_spatial`，把同类残差同时接到 P3 四条边的分布回归 logits 上，使用原有 DFL 解码。样本、超参数、轮数和工作阈值均沿用分类对照。在查看本轮 test-dev 指标前，按完整 val 决定固定网格候选：两起点的 `<8` 净少漏和 `AP_small` 增量均为正才进入复核；两个空间候选都满足时，选两起点中较小的 `AP_small` 增量更高的一个。test-dev 使用相应的同预算逐点对照来判断空间上下文本身的增量。若两个候选都未满足，原样记录验证结果。

## 复核入口

在仓库根目录的 `yolo` 环境运行。`--split test` 使用 test-dev；省略时评完整 val。`--limit 100` 只用于开发筛选。权重与逐图结果均在 Git 忽略目录。训练和评测都记录实际运行臂，逐图记录保留标注 ID，可复算找回和新增漏检。

```powershell
$project = 'experiments/p3_detail/outputs/head384'
foreach ($s in 0, 1) {
    $base = "cache/2026-11-24-RegionSSOD/worktree/runs/partial10_b2_formal100_s$s/weights/best.pt"
    python -m experiments.p3_detail.evaluate --weights $base --split test --context original input960 upsample640 bicubic640 stem_nearest phase_dense
    foreach ($arm in 'point','spatial') {
        python -m experiments.p3_detail.train_head --project $project --seed $s --arm $arm
        if ($LASTEXITCODE -ne 0) { throw "训练失败 $arm / $s" }
    }
    python -m experiments.p3_detail.evaluate --weights $base "$project/point-s$s/weights/last.pt" "$project/spatial-s$s/weights/last.pt" --split test
}
```

默认 AP 入口为 pycocotools。本轮长评测另使用已安装的 faster-coco-eval 1.8.1 的 COCO 兼容接口。对同一批 100 图的原版、`phase_dense`、`phase_edge` 核对 8 个 AP 输出值（全尺寸及小、中、大三组的 AP 和 AP50），最大绝对差小于 1.43×10⁻¹⁴ 点，工作点漏检、误检和逐图配对统计一致。train、val、test-dev 三者的文件名交集均为空。
