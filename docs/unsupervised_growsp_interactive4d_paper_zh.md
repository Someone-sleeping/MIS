# 基于 GrowSP 伪标签的无监督交互式 3D 场景分割

## 摘要

交互式 3D 场景分割旨在通过用户点击、画线、框选或文本提示等交互信号，逐步优化复杂点云场景中的目标实例分割结果。现有交互式方法通常依赖人工语义或实例标注进行训练，限制了其在大规模室内外点云中的扩展性。本文提出一种基于 GrowSP 伪标签的无监督交互式 3D 分割框架，在训练阶段不使用 S3DIS 人工语义标签，而是利用 GrowSP 在点云上生成的超点/伪对象标签作为训练监督。方法首先复现 GrowSP 的 0.05 m 稀疏量化流程，将原始 S3DIS 点云与 GrowSP 伪标签严格对齐；随后将有效伪簇重新编码为交互式分割对象，并将点击、线条、框选与文本提示统一编码为 prompt 特征，输入 Interactive4D 风格的解码器进行目标 mask 预测。为提高收敛速度，本文进一步将 GrowSP 训练好的 backbone 权重迁移到交互式分割网络，并对输入通道不一致的第一层卷积进行自适应映射。实验表明，在不使用 S3DIS 训练集人工标签的条件下，该方法能够完成交互式 3D 分割训练，并在 GrowSP pseudo object 监督下达到 69.43% 的最佳训练 mIoU。本文验证了无监督点云分组与交互式分割训练相结合的可行性，为低标注成本的交互式 3D 理解提供了一条实用路径。

**关键词：** 无监督点云分割；交互式分割；3D 场景理解；GrowSP；伪标签；S3DIS

## 1. 引言

3D 点云场景分割是机器人感知、室内建模、自动驾驶和增强现实中的关键任务。相比 2D 图像，3D 点云具有稀疏、不规则、遮挡强和场景尺度变化大的特点，使得精确标注成本极高。对于 S3DIS 这类室内场景数据，人工标注通常需要同时处理复杂空间结构、物体边界和语义类别，扩展到新场景或新类别时成本进一步增加。

交互式分割为降低标注和修正成本提供了另一种路径。用户可以通过点击前景/背景、拖拽框选、画线或输入文本描述，逐步引导模型修正目标区域。该范式在 2D 图像中已经被 Segment Anything Model 等方法证明具有很强的实用价值，但在 3D 点云中仍面临两个核心问题：第一，3D 交互信号形式更加多样，不同交互方式需要统一表达；第二，现有交互式 3D 分割训练往往仍需要高质量人工标注，无法摆脱标注成本瓶颈。

本文关注一个更现实的问题：能否在没有人工语义标签参与训练的情况下，训练一个可交互的 3D 分割模型？为此，我们将无监督点云分组方法 GrowSP 与 Interactive4D 交互式分割框架结合起来。GrowSP 能够从原始点云中产生超点或伪对象分组，虽然这些分组并不等价于人工语义标签，但它们包含了局部几何和外观一致性信息，可作为交互式 mask 学习的弱监督来源。

本文主要贡献如下：

1. 提出一种 GrowSP pseudo-label 驱动的无监督交互式 3D 分割训练流程，在训练阶段不使用 S3DIS 人工语义标签。
2. 设计 S3DIS-GrowSP 伪标签对齐数据集，复现 GrowSP 量化过程，将伪簇稳定转换为交互式对象监督。
3. 将点击、画线、框选和文本提示编码为统一交互特征，使多种用户交互方式能够进入同一分割解码流程。
4. 实现 GrowSP backbone 到 Interactive4D backbone 的权重迁移，并处理输入通道不一致问题，提高训练初始化质量。
5. 在 S3DIS 室内场景上完成完整训练，验证该无监督交互式训练流程的可行性。

## 2. 相关工作

### 2.1 3D 点云场景分割

点云语义与实例分割方法通常依赖稀疏卷积、点基网络或 transformer 解码器来处理不规则 3D 数据。基于 MinkowskiEngine 的稀疏卷积网络能够高效处理大规模点云，并被广泛用于室内外 3D 分割任务。然而，全监督训练需要大量点级标签，限制了模型在新环境中的快速迁移。

### 2.2 无监督点云分组与伪标签

无监督点云分组方法试图从几何连续性、颜色一致性和局部结构中发现潜在对象或区域。GrowSP 属于此类方法，它通过超点生长和特征学习生成可用于下游任务的伪标签。伪标签不可避免存在过分割、欠分割和语义不一致问题，但它们能够提供比随机监督更有结构的目标区域，适合用于训练交互式 mask 预测模型。

### 2.3 交互式分割

交互式分割通过用户反馈逐步优化预测结果。2D 图像中的 SAM 将点、框和 mask 提示编码为统一 prompt，并输出可编辑分割结果。3D 交互式分割则需要处理点云稀疏性和空间邻域关系，用户交互通常包括点击、画线、空间框选和文本描述。Interactive4D 通过点击模拟、稀疏卷积 backbone 和 transformer 解码器实现 4D/3D 点云交互分割，是本文实现的基础框架。

### 2.4 语言提示与开放词汇分割

CLIP 类图文模型将文本和图像映射到共享语义空间，使开放词汇分割成为可能。在 3D 中实现真正开放词汇分割通常需要额外的图文/点云对齐训练。本文当前版本保留文本交互入口，并将文本提示编码为统一 prompt 特征，但无监督训练阶段不使用 S3DIS 类别名称作为监督，从而避免语义标签泄露。因此，本文方法更准确地说是“支持文本提示形式的无监督交互式分割”，而不是完整开放词汇 3D 语义分割。

## 3. 方法

### 3.1 问题定义

给定一个 3D 点云场景：

```text
P = {(x_i, f_i)}_{i=1}^N
```

其中 `x_i` 表示三维坐标，`f_i` 表示颜色、强度、距离等点特征。交互式分割的目标是在用户交互集合 `Q` 的条件下预测每个点的对象 mask：

```text
M = F(P, Q)
```

传统训练使用人工标签 `Y_gt` 监督 `M`。本文不使用人工训练标签，而使用 GrowSP 生成的伪对象标签 `Y_growsp`：

```text
min_theta L(F_theta(P, Q), Y_growsp)
```

其中 `Q` 可包含点击、线条、框选和文本提示。训练时 S3DIS ground truth 不进入训练损失，仅可用于外部验证或诊断。

### 3.2 GrowSP 伪标签对齐

GrowSP 输出的伪标签基于其内部 0.05 m 稀疏量化后的点集，因此不能直接与原始 S3DIS 点云逐点对应。本文构建 `GrowSPPseudoS3DISDataset`，在数据读取阶段复现 GrowSP 的量化流程：

1. 读取 GrowSP 预处理后的 S3DIS `.ply` 点云。
2. 提取坐标和 RGB 特征。
3. 对坐标做中心化。
4. 可选地按照空间范围裁剪场景。
5. 以 0.05 m voxel size 执行 sparse quantization。
6. 读取对应 `.npy` GrowSP pseudo labels。
7. 检查伪标签长度与量化后点数是否一致。

若出现长度不一致，则直接报错，避免 silent misalignment。对齐后，每个 GrowSP 伪簇被视作一个候选交互对象。

### 3.3 伪对象重编码

GrowSP 原始伪标签可能包含负值、背景、过小簇或不连续 id。本文将其重新编码为交互式分割对象 id：

```text
0: background / ignored
1..K: valid pseudo objects
```

只保留点数不小于阈值的伪簇。过小簇被置为背景，以降低噪声监督。随机采样点云后再次 compact object ids，确保 object id 连续且背景不会被误作为对象。

由于该训练流程不使用 S3DIS 语义类别，所有有效伪对象在训练中映射到统一 pseudo semantic label。这样做的目的不是学习 13 类语义分类，而是学习在交互提示下从复杂场景中分离目标区域。

### 3.4 多交互方式统一编码

本文保留并扩展交互式输入形式，包括：

- **点击交互**：用户在目标或错误区域选择点，用于指示前景或修正边界。
- **画线交互**：用户沿目标结构或边界拖拽线条，线段被离散化为一组空间提示点。
- **框选交互**：用户以空间包围框选择目标候选区域。
- **文本交互**：用户输入类似“优化桌子的类别分割”或“refine object”的自然语言提示。

不同交互形式首先被编码为 prompt 表示，再融合为 unified prompt feature。统一编码的优势在于：后续分割网络不需要为每种交互方式设计独立解码器，而是将所有交互都视为条件信息，输入同一 mask 预测流程。

在无监督训练版本中，文本交互不使用真实 S3DIS 类别名称作为监督标签。训练阶段的类别文本统一为 `"object"`，从而避免利用人工语义标签。推理界面仍允许输入自然语言文本，文本编码器会将用户输入映射为提示特征，参与分割 refinement。

### 3.5 GrowSP Backbone 初始化

Interactive4D 与 GrowSP backbone 的输入特征维度不完全一致。本文采用部分参数迁移策略：

1. 遍历 GrowSP checkpoint 中的 backbone 参数。
2. 去除 `module.`、`model.`、`backbone.` 等前缀。
3. 对名称和 shape 完全匹配的参数直接加载。
4. 对第一层稀疏卷积 `conv0p1s1.kernel` 执行输入通道适配。

具体而言，GrowSP 第一层输入包含更多通道，而当前 Interactive4D 输入使用强度和距离等压缩特征。本文将 GrowSP 权重中 RGB 相关通道取平均作为强度初始化，将坐标/几何相关通道取平均作为距离初始化，从而得到目标网络需要的两个输入通道。

该策略能够在不改变 Interactive4D 主体结构的前提下，利用 GrowSP 已学习的几何表达能力。

### 3.6 训练目标

模型输出每个交互对象的 mask logits。训练损失包含交互式分割中常用的交叉熵损失和 Dice 损失：

```text
L = lambda_bce L_bce + lambda_dice L_dice
```

点击附近点可通过距离权重获得更高训练权重，使模型更重视用户明确指出的错误区域或目标区域。由于当前无监督版本不使用真实类别文本监督，文本对齐损失在该设置中不作为主要优化目标。

## 4. 实验设置

### 4.1 数据集

实验使用 S3DIS 室内点云数据。训练阶段不读取 S3DIS 人工语义标签，而使用 GrowSP 预处理点云和 GrowSP pseudo labels：

```text
GrowSP point clouds:
/home/magic/magic/cm/codex/GrowSP/data/S3DIS/input

GrowSP pseudo labels:
/home/magic/magic/cm/codex/GrowSP/ckpt/S3DIS/pseudo_t1260
```

验证阶段可以保留 S3DIS ground truth 用于诊断，但其不参与无监督训练损失。

### 4.2 实现细节

训练环境为 `cm_inter4d`。模型使用 Interactive4D 风格结构，包括稀疏卷积 backbone、transformer mask decoder 和 prompt 条件分割头。训练使用 GrowSP checkpoint 初始化 backbone：

```text
/home/magic/magic/cm/codex/GrowSP/ckpt/S3DIS/ckpts/model_1270_checkpoint.pth
```

训练运行 30 个 epoch，batch size 为 1。每个房间最多采样 9000 个点，GrowSP 对齐 voxel size 为 0.05 m。训练中使用体素量化、中心化和数据增强。

### 4.3 评价指标

本文报告训练阶段相对于 GrowSP pseudo object labels 的 mIoU。需要强调，该数值不是 S3DIS 13 类人工语义 mIoU，而是模型预测对象 mask 与 GrowSP 伪对象标签之间的一致性：

```text
pseudo mIoU = IoU(predicted masks, GrowSP pseudo object masks)
```

因此，该指标衡量的是模型对无监督伪对象监督的拟合能力，而不是语义分类精度。

## 5. 实验结果

完整训练结果如下：

| Epoch | Pseudo mIoU | Loss |
| --- | ---: | ---: |
| 25 | 0.6905 | 4.2107 |
| 26 | 0.6905 | 4.1424 |
| 27 | 0.6874 | 4.1464 |
| 28 | **0.6943** | **4.1407** |
| 29 | 0.6841 | 4.2304 |

最佳模型出现在 epoch 28，pseudo mIoU 为 0.6943，即 69.43%。最后一个 epoch 的 pseudo mIoU 为 0.6841，即 68.41%。这表明模型在没有人工训练标签的情况下，能够有效学习 GrowSP 伪对象边界，并在交互提示条件下输出稳定 mask。

训练完成后，`last.ckpt` 可正常加载，文本编码 sanity check 输出维度为 `(2, 128)`，说明交互式文本提示分支在模型恢复后可用。

## 6. 消融分析建议

当前实现完成了主实验。为了进一步形成完整投稿版本，建议补充以下消融：

### 6.1 是否使用 GrowSP backbone 初始化

比较随机初始化与 GrowSP backbone 初始化。预期 GrowSP 初始化能够加速早期收敛，并提升最终 pseudo mIoU。

### 6.2 GrowSP 伪标签质量影响

比较不同 GrowSP 训练阶段或不同 pseudo label 版本，例如 `pseudo_t1260` 与更早/更晚 pseudo labels。该实验可分析伪标签质量对交互式分割训练的影响。

### 6.3 多交互方式贡献

分别训练或测试 click-only、click+line、click+box、click+line+box+text 设置，比较达到相同 IoU 所需交互次数。

### 6.4 文本提示影响

比较无文本提示、统一 `"object"` 文本提示和自然语言 refinement prompt。由于当前训练不是完整开放词汇对齐，文本提示更适合作为交互条件，而非语义分类依据。

### 6.5 伪对象过滤阈值

改变 `min_points_per_object`，分析过小伪簇过滤对训练稳定性和最终 mIoU 的影响。

## 7. 交互式推理

训练完成后，可使用最佳 checkpoint 启动交互界面：

```bash
cd /home/magic/magic/cm/codex/Interactive4D
conda activate cm_inter4d
CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false python scripts/run_UI.py \
  --weights saved/2026-06-29_110607-Interactive4d_training/epoch=28.ckpt \
  --dataset_scenes interactive_scenes_s3dis_rich_no_ceiling \
  --voxel_size 0.05
```

界面支持点击、画线、框选和文本输入。对于室内 S3DIS 场景，建议使用去除房顶后的 rich scene 目录，以减少遮挡并提高点选效率。

## 8. 局限性

本文方法仍有以下局限：

1. **伪标签误差会传递到交互模型。** GrowSP 伪标签存在过分割和欠分割时，模型会学习这些噪声边界。
2. **当前训练不是完整开放词汇训练。** 虽然界面支持文本输入，但训练阶段没有进行 CLIP 式图文/点云语义对齐。
3. **pseudo mIoU 不等价于语义 mIoU。** 当前主要指标衡量模型拟合 GrowSP pseudo objects 的能力，不能直接代表 S3DIS 语义类别分割精度。
4. **场景级泛化仍需更多数据验证。** 当前实现重点验证 S3DIS 室内场景，后续需要扩展到 ScanNet、SemanticKITTI 或 nuScenes 等数据集。

## 9. 结论

本文提出一种基于 GrowSP 伪标签的无监督交互式 3D 场景分割方法。该方法在训练阶段不使用 S3DIS 人工语义标签，而是将 GrowSP 生成的伪对象作为监督信号，并通过统一 prompt 编码融合点击、画线、框选和文本交互。实验表明，该方法可以完成端到端训练，并在 GrowSP pseudo object 监督下达到 69.43% 的最佳 pseudo mIoU。该结果说明，无监督点云分组能够为交互式 3D 分割提供有效训练信号，为构建低标注成本、可交互、可扩展的 3D 分割系统提供了可行方向。

## 参考文献占位

[1] Interactive4D: Interactive 4D LiDAR Segmentation.

[2] GrowSP: Unsupervised Point Cloud Semantic Segmentation via Growing Superpoints.

[3] Segment Anything Model.

[4] CLIP: Learning Transferable Visual Models From Natural Language Supervision.

[5] S3DIS: Stanford Large-Scale 3D Indoor Spaces Dataset.

[6] MinkowskiEngine: Sparse Tensor Networks for 3D Perception.
