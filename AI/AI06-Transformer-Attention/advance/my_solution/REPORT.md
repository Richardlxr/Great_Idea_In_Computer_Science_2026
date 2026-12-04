# AI06 Advance 最终提交报告：从一次注意力到 208M 字符级 GPT

> 课程：ACM 班 *Great Ideas in Computer Science 2026* · AI06 Transformer Attention
> 框架：PyTorch（阶段 1–4 在 Mac CPU + `float64` 下逐项对拍；阶段 5 在 GPU + `bf16` 下训练）
> 结构约定：**全程采用 Pre-Norm**（`x = x + Sublayer(LayerNorm(x))`，塔顶接 `Final LayerNorm`），与原论文 *Attention Is All You Need* 的 Post-Norm 顺序不同，下文与结构图均已明确标明。
> 证据原则：阶段 1–4 均为固定随机权重实验，**随机权重热力图只说明矩阵运算与结构性质，不代表语言理解**；语言规律与语义分工仅在阶段 5（G6-A）真实训练后的权重中验证。

---

## 直接可提交材料总览（对应任务书 G1–G7）

| 任务 Goal | 提交内容 | 对应文件（均可直接查阅 / 运行） | 状态 |
| --- | --- | --- | :---: |
| **G1** | 结构图终稿（Pre-Norm）、三种注意力 Q/K/V 与掩码分析 | [outputs/figures/stage1_transformer_architecture.png](outputs/figures/stage1_transformer_architecture.png)（源文件 [.drawio](outputs/figures/stage1_transformer_architecture.drawio)）<br>[docs/阅读笔记1-AttentionIsAllYouNeed.md](docs/阅读笔记1-AttentionIsAllYouNeed.md) | ✅ |
| **G2** | 固定实验协议、单头 PyTorch vs `basic` NumPy 对拍、交叉注意力检查 | [core/protocol.py](core/protocol.py)、[core/attn.py](core/attn.py)<br>[scripts/check_single_head.py](scripts/check_single_head.py)、[outputs/logs/stage1.txt](outputs/logs/stage1.txt) | ✅ |
| **G3** | 多头注意力（4 头并行 + padding 掩码）、手写 LayerNorm、FFN、Pre-Norm Block | [core/attn.py](core/attn.py)、[core/block.py](core/block.py)、[core/model.py](core/model.py)、[main.py](main.py)<br>[scripts/check_multi_head.py](scripts/check_multi_head.py)、[outputs/logs/stage2.txt](outputs/logs/stage2.txt)<br>[outputs/figures/stage2_multi_head_attention_heatmaps.png](outputs/figures/stage2_multi_head_attention_heatmaps.png) | ✅ |
| **G4** | 正弦位置编码、逐层张量形状表、叠 12 层 Pre-Norm / Post-Norm / 去 LN / 去残差对比 | [scripts/check_block.py](scripts/check_block.py)、[outputs/logs/stage3.txt](outputs/logs/stage3.txt)<br>[outputs/figures/stage3_sinusoidal_pos_encoding.png](outputs/figures/stage3_sinusoidal_pos_encoding.png)<br>[outputs/figures/stage3_12layer_ln_residual_ablation.png](outputs/figures/stage3_12layer_ln_residual_ablation.png) | ✅ |
| **G5** | 2×2（±位置 × ±因果）置换与改未来干预实验、训练并行 vs 生成逐前缀等价数值证明 | [scripts/exp_interventions.py](scripts/exp_interventions.py)、[outputs/logs/stage4.txt](outputs/logs/stage4.txt)<br>[outputs/figures/stage4_intervention_heatmaps.png](outputs/figures/stage4_intervention_heatmaps.png)<br>[outputs/figures/stage4_error_summary.png](outputs/figures/stage4_error_summary.png) | ✅ |
| **G6-A** | 40 亿字网文清洗管线 + 字符级 Pre-Norm `CharGPT`（13M → 28M → 208M + 退火 + 8 题材 SFT） | [charlm/gpt.py](charlm/gpt.py)、[charlm/train.py](charlm/train.py)、[charlm/sample.py](charlm/sample.py)、[charlm/prepare_corpus.py](charlm/prepare_corpus.py)<br>[outputs/logs/stage5.txt](outputs/logs/stage5.txt)<br>[outputs/figures/stage5_scaling_curve.png](outputs/figures/stage5_scaling_curve.png)<br>[outputs/figures/stage5_trained_vs_random_attn.png](outputs/figures/stage5_trained_vs_random_attn.png) | ✅ |
| **G7** | 至少两篇阅读笔记、汇报 PPT（17 页）、本最终提交报告 | [docs/阅读笔记1-AttentionIsAllYouNeed.md](docs/阅读笔记1-AttentionIsAllYouNeed.md)<br>[docs/阅读笔记2-DecoderOnlyGPT与训练实践.md](docs/阅读笔记2-DecoderOnlyGPT与训练实践.md)<br>[presentation/ai06-progress-pre.pptx](presentation/ai06-progress-pre.pptx)、本报告 [REPORT.md](REPORT.md) | ✅ |

> **版权与体积说明**：网络小说训练语料、检查点与 5 套 `model_bf16.pt` 权重均保存在远端训练机 `pc-wsl:~/lxr/ai06/`，由根目录 `.gitignore` 严格排除，不进入公开 git 仓库；本报告与 PPT 仅展示模型生成的短样例、指标与图表，不粘贴任何原小说片段。

---

## 一、Transformer 架构与三种注意力的 Q/K/V 来源（G1）

![Transformer Pre-Norm 架构终稿](outputs/figures/stage1_transformer_architecture.png)

### 1.1 编码器、解码器与三种注意力对比

原始 Transformer 用于翻译（如英文 → 德文），包含左塔编码器（Encoder）与右塔解码器（Decoder）；所有注意力块共用完全相同的缩放点积公式 `S = Q Kᵀ / √d_k`、`A = softmax(S + mask)`、`O = A V`，差别只在 **Q/K/V 从哪里来** 以及 **是否加因果掩码**：

| 注意力位置 | Q 来自 | K、V 来自 | 掩码 | 权重矩阵 `A` 形状 | 为什么这样设计 |
| --- | --- | --- | --- | --- | --- |
| ① 编码器自注意力 | 英文句上一层 | 英文句上一层 | 无 | `n_src × n_src` | 英文整句一开始就完整给出，各位置可以双向互看 |
| ② 解码器自注意力 | 德文前缀上一层 | 德文前缀上一层 | **因果（`triu(1)`）** | `n_tgt × n_tgt` | 德文逐词生成，训练时必须遮住未来位置防止偷看答案 |
| ③ 交叉注意力 | 解码器（德文） | 编码器最终输出 `memory`（英文） | 无 | `n_tgt × n_src`（非方阵） | 英文整句全部可见，不存在“未来”，只需让每个德文词去查相关英文词 |

### 1.2 Pre-Norm 与 Decoder-only（GPT）

- **Pre-Norm vs Post-Norm**：原论文写的是 `x = LN(x + Sublayer(x))`（Post-Norm）；本项目按任务书与现代大模型实践采用 **Pre-Norm**：
  ```text
  Y = X + MultiHeadAttention(LayerNorm(X), blocked)
  Z = Y + FFN(LayerNorm(Y))
  ```
  并在堆叠完所有层后补一层 `Final LayerNorm` 再接词表投影头。这样外层的残差主干道 `X + ...` 不被反复归一化打断，深层数值和梯度更稳（见第三节 12 层实测）。
- **从翻译双塔到 GPT**：续写任务没有另一门语言的原文，直接删掉左塔 Encoder 和右塔的 ③ 交叉注意力，只留“词嵌入 + 位置编码 → `N` 层（因果多头自注意力 + FFN）→ Final LN → Linear”，即本项目的 `MiniTransformer`（[core/model.py](core/model.py)）与 `CharGPT`（[charlm/gpt.py](charlm/gpt.py)）。

---

## 二、实验协议、核心实现与逐层形状对拍（G2–G4）

### 2.1 固定实验协议（[core/protocol.py](core/protocol.py)）

阶段 1–4 全部在 **CPU + `torch.float64` + `model.eval()`** 下运行（Apple Silicon 的 MPS 不支持 `float64`，且 `eval()` 关掉 Dropout 保证确定性）：

- 维度规格：`B = 2`，`d_model = 32`，`n_heads = 4`，`d_head = 8`，`d_ff = 128`；
- 测试长度：`LENGTHS = (1, 2, 8)`；数值容差：`TOL = 1e-6`；
- 固定种子：`SEED_W = 0`（参数）、`SEED_X = 1`（输入）；
- 掩码约定：统一使用布尔张量 `blocked`，**`True = 屏蔽`**（与 `nn.MultiheadAttention` 一致；调用 `F.scaled_dot_product_attention` 时传入 `~blocked`）。

### 2.2 逐层张量形状表（`B=2, n=8, d_model=32, h=4, d_head=8, d_ff=128`）

摘自实测日志 [stage2.txt](outputs/logs/stage2.txt) 与 [stage3.txt](outputs/logs/stage3.txt)：

| 步骤 | 张量 / 操作 | 形状 | 说明 |
| --- | --- | --- | --- |
| 1 | `X_tok` | `(2, 8, 32)` | 输入词向量序列 |
| 2 | `pe = sinusoidal_pos_encoding(8, 32)` | `(8, 32)` | 正弦位置编码，广播加到 `X_tok` 得到 `X` |
| 3 | `ln1(X)` | `(2, 8, 32)` | Pre-Norm：进入注意力前沿最后一维归一化 |
| 4 | `Q, K, V = split_heads(X @ W)` | `(2, 4, 8, 8)` | 拆成 4 个头并行计算，每头 8 维 |
| 5 | `S = Q Kᵀ / √8` | `(2, 4, 8, 8)` | 缩放点积打分表 |
| 6 | `blocked = causal_blocked(8)` | `(8, 8)` | 严格上三角为 `True`，广播到 `(2, 4, 8, 8)`；若有 padding 则与 `(2, 1, 1, 8)` 按位或 |
| 7 | `A = softmax_lastdim(S_masked)` | `(2, 4, 8, 8)` | 沿最后一维归一化，每行权重非负且和为 1 |
| 8 | `attn_out = merge_heads(A @ V) @ W_O` | `(2, 8, 32)` | 拼回 `d_model` 并经输出投影融合多头信息 |
| 9 | `Y = X + attn_out` | `(2, 8, 32)` | 第 1 个残差连接 |
| 10 | `ffn_h = ReLU(fc1(ln2(Y)))` | `(2, 8, 128)` | Pre-Norm 后逐位置升维 4 倍并引入非线性 |
| 11 | `Z = Y + fc2(ffn_h)` | `(2, 8, 32)` | 降回 `d_model` 并做第 2 个残差连接（Block 输出） |

### 2.3 数值对拍汇总（阶段 1–3 全量通过）

| 对拍项目 | 对照基准 | 测试条件 | 最大绝对误差 | 结果 |
| --- | --- | --- | ---: | :---: |
| 单头 `attention`（[stage1.txt](outputs/logs/stage1.txt)） | `basic` 手写 NumPy 版 | `n=1,2,8` × `causal=False/True` | `max\|ΔA\|=1.11e-16`, `max\|ΔO\|=4.44e-16` | ✅ |
| 交叉注意力（[stage1.txt](outputs/logs/stage1.txt)） | 形状与行和检查 | `n_tgt=3, n_src=5, d=8` | `A:(3,5)`, 行和全 `1.000000` | ✅ |
| 多头一次算完（[stage2.txt](outputs/logs/stage2.txt)） | 逐头循环调用单头 × 4 | `n=1,2,8` × `causal=False/True` | `max\|ΔA\|=2.78e-16`, `max\|Δout\|=8.88e-16` | ✅ |
| 多头核心 `attention`（[stage2.txt](outputs/logs/stage2.txt)） | `F.scaled_dot_product_attention` | `n=1,2,8` × `causal=False/True` | `max\|ΔO\|=6.66e-16` | ✅ |
| `MultiHeadAttention`（[stage2.txt](outputs/logs/stage2.txt)） | `nn.MultiheadAttention` | `n=1,2,8` × `causal=False/True` | `max\|ΔA\|=5.55e-16`, `max\|Δout\|=9.99e-16` | ✅ |
| 右侧 padding + 因果（[stage2.txt](outputs/logs/stage2.txt)） | `nn.MultiheadAttention(key_padding_mask)` | 第 1 条真实长 5、补齐 3 位 | `max\|Δout\|=5.55e-16`, 补齐位权重 `0.0`, `NaN=0` | ✅ |
| 手写 `my_layer_norm`（[stage3.txt](outputs/logs/stage3.txt)） | `nn.LayerNorm` | `B=2, n=8, d=32` | `max\|ΔY\|=8.88e-16` | ✅ |
| `FeedForward` 逐位置独立性（[stage3.txt](outputs/logs/stage3.txt)） | 只改位置 3 的输入 | `B=2, n=8, d=32` | 位置 3 变 `3.5262`，其余 7 位变化 `0.00e+00` | ✅ |

> **padding 边界补充检查**：若改为**左侧补齐** `[1,1,1,0,0,0,0,0]` 并同时开启因果掩码，前 3 行所有可见位置均被屏蔽，softmax 会立刻产生 `NaN`（实测 `[0, 1, 2]` 行出现 `NaN`）；右侧补齐保留了对角线可见，所以严格无 `NaN`。

### 2.4 关键结构现象可视化（随机权重）

![多头注意力 4 个头与单头热力图](outputs/figures/stage2_multi_head_attention_heatmaps.png)

- **多头不是把同一张图复制 4 份**：在相同输入下，4 组独立投影头两两权重矩阵最大差异达 `0.765`，每个头关注的位置分布完全不同；若强行复制同一组权重，4 个头差异退化为 `0.000`。（注：此处为随机权重，仅说明多头并行投影的运算机制，不代表语义理解。）

![正弦位置编码与相对距离余弦](outputs/figures/stage3_sinusoidal_pos_encoding.png)

- **正弦位置编码**：64×32 矩阵各行模长恒为 `√(32/2) = 4.0000`；相距 `k=3` 的任意两位置点积 `PE[i]·PE[i+3] = 12.272398`，跨所有起点极差仅 `1.07e-14`，点积只取决于相对距离。

![叠 12 层 Pre-Norm vs Post-Norm vs 消融对比](outputs/figures/stage3_12layer_ln_residual_ablation.png)

- **叠 12 层对比（[stage3.txt](outputs/logs/stage3.txt)）**：
  - 拿掉 LayerNorm（红线）：12 层后输出标准差一路飙升至 `3.418`，深层数值失控；
  - 拿掉残差（橙线）：第 1 层就丢失原输入方向（余弦相似度从 `1.0` 直接跌到 `0` 附近，第 12 层 `-0.2299`）；
  - **Pre-Norm（蓝线，本项目）**：12 层后标准差平稳保持在 `1.618`，与原输入余弦相似度仍保留 **`0.7280`**（高于 Post-Norm 的 `0.4482`），兼顾数值稳定与深层信息直通。

---

## 三、干预实验：结构性质与训练/生成等价的数值证明（G5）

脚本：[scripts/exp_interventions.py](scripts/exp_interventions.py)，完整日志：[outputs/logs/stage4.txt](outputs/logs/stage4.txt)。

### 3.1 前提校验：`eval()` 确定性

当 `dropout = 0.1` 时，同一输入连续前向两次：`train()` 模式下差异达 `1.03`（随机丢弃噪声），切换 `eval()` 后差异严格为 **`0.00e+00`**。干预实验一律在 `eval()` 下进行，避免随机噪声混入结构结论。

### 3.2 2×2 干预实验（±位置编码 × ±因果掩码）

对 `n = 8`（打乱排列 `perm = [3, 0, 7, 2, 5, 1, 6, 4]`；改未来为只修改最后一个位置 `t = 7` 并检查前 `0..6` 位输出变化）：

| 条件组合 | 对应模型家族 | 打乱词序置换误差 `max\|Δ\|` | 改最后一词前缀变化 `max\|Δ\|` | 现象结论 |
| --- | --- | ---: | ---: | --- |
| 无位置 + 无因果 | 集合 / 词袋（Set） | **`4.44e-16`** | `1.77e-01` | 严格置换等变（分不清词序），且后面词会影响前面 |
| 有位置 + 无因果 | 编码器（Encoder / BERT） | `2.01e+00` | `1.69e-01` | 位置编码打破置换等变，但仍可双向看到未来 |
| 无位置 + 有因果 | NoPE 解码器 | `6.98e-01` | **`0.00e+00`** | 因果掩码既隔绝未来，又隐式打破了位置对称性 |
| **有位置 + 有因果** | **GPT（Decoder-only）** | **`2.17e+00`** | **`0.00e+00`** | **既能分辨词序，又严格禁止前面偷看未来** |

- **`n = 1` 退化检查**：序列长度为 1 时只有一个位置，4 种组合两项误差全为 `0.00e+00`。
- **反面教材验证（任务书明确提醒）**：若错误地先把 `Z = X + PE` 打包在一起再整块打乱 `Z[:, perm, :]`，测得误差仅为 **`4.44e-16`**（假零误差），根本测不出位置编码的作用；正确做法是先重排内容 `X[:, perm, :]`，再把固定下标的 `PE` 加回原位置。

### 3.3 训练并行 vs 生成逐前缀：为什么算出来完全一样？

训练时把整句长度为 `n = 8` 的序列一次并行喂入模型；生成时只能先喂前 1 个词、再喂前 2 个词……逐前缀喂入。实验 3 直接对比两种方式在每个位置 `t = 0..7` 的输出最大绝对误差：

- **开启因果掩码**：单层 `TransformerBlock` 逐位置误差全部 **`≤ 6.66e-16`**，2 层完整 `MiniTransformer`（`token_ids → logits`）最大误差同样为 **`6.66e-16`**（全部 `pass=True`）；
- **关闭因果掩码**：前 7 个位置误差高达 **`0.11 ~ 0.79`**（并行时偷看了未来位置，和逐前缀生成彻底不一致）。

这就是 Transformer 训练与生成区别的核心：**训练已知完整序列，靠因果掩码一次矩阵乘法并行算出全部位置；生成时未知后续词，只能逐步自回归拼接，而因果掩码保证了这两种算出来的结果在数学上严丝合缝。**

![阶段 4 干预实验误差汇总图](outputs/figures/stage4_error_summary.png)

![阶段 4 2x2 注意力热力图](outputs/figures/stage4_intervention_heatmaps.png)

---

## 四、可选方向拓展实践：208M 字符级网文 GPT（G6-A）

### 4.1 语料切分与模型设置（严防数据泄露）

- **按整本书切分，再建词表、再滑窗**：从公开网文语料筛选清洗出 **1,717 本**爽文小说，按整本书严格划分（同一本书绝不跨集合）：
  - `train.bin`：1,695 本 / **39.77 亿字**（7.5 GiB，`uint16`）；
  - `val.bin`：14 本 / **2,077 万字**（40 MiB）；
  - `test.bin`：8 本 / **2,275 万字**（44 MiB）；
  - `cooldown.bin`：236 本 / **5.07 亿字**（高分爽文退火精调子集）；
  - `sft_data`：3,972 条训练 / 320 条验证（8 大网文题材指令微调集）。
- **词表**：严格仅由 `train` 统计前 **6,000** 高频字符（`0=<unk>, 1=<bos>, 2=<eos>`），训练集 OOV 仅 `0.0051%`，验证集 OOV `0.0072%`。
- **模型实现**（[charlm/gpt.py](charlm/gpt.py)、[charlm/train.py](charlm/train.py)）：固定上下文窗口 `block_size = 512`，Pre-Norm 残差块、`bias=False`、Embedding 与 LM Head 权重共享、右移 1 位交叉熵目标、`bf16` 混合精度 + FlashAttention、余弦学习率衰减。

### 4.2 三档缩放 + 退火 + 8 题材 SFT 实测结果（[stage5.txt](outputs/logs/stage5.txt)）

| 训练阶段 | 精确参数量 | 结构 (`L/H/D`) | 步数 | 已训 Tokens | `train_loss` | `val_loss` | `val_ppl` | 备注 |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | --- |
| 随机初始化基线（XL） | 208.1M | 16 / 16 / 1024 | 0 | 0 | 8.9082 | 8.9075 | 7387.53 | 全词表瞎蒙基线 |
| **S 档预训练** | 13.1M | 6 / 6 / 384 | 2,300 | 301.5M | 3.0883 | 3.1603 | **23.58** | 4×GPU |
| **M 档预训练** | 28.5M | 8 / 8 / 512 | 4,600 | 602.9M | 2.7816 | 2.8478 | **17.25** | 4×GPU |
| **XL 档预训练** | 208.1M | 16 / 16 / 1024 | 15,000 | 3,932.2M | 2.1875 | **2.3760** | **10.76** | Google Colab GPU |
| **XL 退火微调** | 208.1M | 16 / 16 / 1024 | 1,500 | 393.2M | **2.0734** | 2.3826 | 10.83 | 高分爽文子集续训 |
| **XL 8 题材 SFT** | 208.1M | 16 / 16 / 1024 | 372 | 3,972 条×3ep | 2.0570 | **2.2512\*** | **9.50\*** | 提示区 `-100` 屏蔽，best@250 步 |

> 注：`*` SFT 指标在 320 条 8 题材指令验证集的正文区测得；其余 4 档均在同一套 2,077 万字通用验证集 `val.bin` 上评测。退火阶段在更窄的高分爽文子集上把 `train_loss` 从 `2.16` 压到 `2.07`，动作与爽文风格更浓，但通用验证损失轻微上浮 `0.0066`，体现了窄分布微调的分布偏移。

![阶段 5 规模缩放与困惑度对比](outputs/figures/stage5_scaling_curve.png)

### 4.3 打开黑盒：训练前后注意力热力图对比

在同一测试句 `林尘看着金色面板，冷笑道：“你找死！”` 上对比随机权重与训练完成的 `CharGPT-XL`（16 层 × 16 头 = 256 头）：

- **256 个头平均注意力熵从 `2.157` 降至 `1.137`**（几乎减半）；
- 随机初始化时下三角一片均匀淡蓝，毫无规律；训练后自发涌现出明确的分工头：
  1. **前字组词头（`L5·H7`）**：平均上一字权重 `prev = 0.95`，整条副对角线发亮，把单字拼成“林尘、金色、面板、冷笑、找死”；
  2. **主角追踪头（`L12·H2`）**：后面的“笑 / 道 / ””跨十几个字回头死盯主角“林尘”（权重 `0.88~0.95`）；
  3. **引号配对头（`L4·H2`）**：右引号 `”` 精准回看左引号 `“`（权重 `0.59`）；
  4. **句首锚点头（`L9·H12`）**：第 0 列平均权重 `0.99`，自然涌现出大语言模型中常见的 *Attention Sink* 现象。

![CharGPT-XL 训练前后注意力热力图对比](outputs/figures/stage5_trained_vs_random_attn.png)

### 4.4 实际生成样例与采样温度观察（全部为模型生成，非原小说）

- **采样温度对比**：低温（`temp=0.6, top_k=20`）下模型容易落入高概率循环复读（如反复生成“宿命就是宿命”“剑意就是剑意”）；调到 `temp=0.8~1.0` 配 `top_k=40~80, top_p=0.95` 后立刻打破复读，情节连贯且富有变化。
- **预训练 208M 成长过程**（统一给定开头：`林尘睁开双眼，看着眼前悬浮的金色面板，嘴角微微上扬：`）：
  - `Step 0`（`val_ppl = 7388`）：`暂龈涌>佤峡把愠鵟曙椎侮Ｂ愠晚Ｄ眩……`（权重全随机，纯乱码）
  - `Step 500`（`val_ppl = 44.1`）：`“你还是说是个？”“没错，他也是个天下第三天时间……”`（学会引号对话与高频词，但逻辑不通）
  - `Step 3000`（`val_ppl = 13.6`）：`“我可以给你看看，现在你可以打听清楚了！” “哦？” 林尘看着面板上的数据，脸色忽然一变，有些意外。`（已能扣回前文“林尘”和“面板”）
  - `Step 15000`（`val_ppl = 10.76`）：`“终于到我的第一个小目标了！” 第三百四十二章 ……看着眼前的金色面板，林尘微微一笑，直接伸出右手，抓向了眼前的那块金色面板！“叮！”`（自动换章、连贯动作与系统音效一气呵成）
- **8 题材指令 SFT 实测**（`temp=0.8, top_k=40`，仅微调 372 步即可按指令切换风格）：
  - `指令：写一个玄幻修仙题材小说` → `“没想到你小子竟然得到了三头飞天炎狮。”……周御龙微微一笑，闭眼催动黑鳞巨蟒，一道道黑光激荡而出`
  - `指令：写一个霸总题材小说` → `“我们公司的资金，已经快要达到每月100万！”……听到这个消息，李天的眼睛一下子亮了起来`
  - `指令：写一个悬疑灵异题材小说` → `“前面就是黑雾沼泽了，这一次的阴气比之前强盛了百倍……”一缕缕浓郁黑气凝聚，化为一张张狰狞的鬼脸`

---

## 五、一键复现命令

在项目根目录 `AI06-Transformer-Attention/` 下运行（使用 `uv` 与项目本地 `.venv`）：

```bash
# 1. 运行端到端 Transformer 主流程（含详细中文注释，适合阅读数据流）
uv run python advance/my_solution/main.py

# 2. 一键重跑阶段 1–4 全部对拍、干预实验、日志与图表
uv run python advance/my_solution/scripts/run_checks.py all --save-logs

# 3. 运行阶段 5 语料切分与零泄露单元测试
uv run python advance/my_solution/charlm/test_prepare_corpus.py
```

> 本地草稿文件 `advance/my_solution/playground.py` 仅用于临时试验，不属于正式提交核心内容；所有正式代码、日志、图表、两篇阅读笔记、汇报 PPT 与本报告均已按目录整理就绪。
