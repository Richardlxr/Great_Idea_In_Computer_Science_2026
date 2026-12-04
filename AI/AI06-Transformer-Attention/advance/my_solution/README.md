# AI06 Advance：Transformer 结构实现与实验框架

本目录是 AI06 Advance 的工作区，按 **核心接口 / 主程序脚本 / 子项目 / 文档 / 产物附件 / 演示材料** 六块清晰分离。

---

## 1. 项目框架

```text
advance/
├── README.md                                          # 课程阅读路线（课程原文件）
├── tutorials/                                         # 阶段学习教程（00-路线图 ~ 05-字符级GPT与训练代码阅读）
└── my_solution/                                       # 本目录
    ├── README.md                                      # ← 项目总览与接口/主函数索引
    ├── main.py                                        # ★ Transformer 启动主函数（端到端前向传播 + 逐步生成演示）
    │
    ├── core/                                          # 【核心接口库】可复用的模型零件（不直接当主程序跑）
    │   ├── __init__.py                                #   统一导出所有接口
    │   ├── protocol.py                                #   G2 实验协议：尺寸、种子、容差、固定输入
    │   ├── attn.py                                    #   阶段 1–2：softmax、掩码、单头 & 多头注意力
    │   ├── block.py                                   #   阶段 3：位置编码、LayerNorm、MHA、FFN、Pre-Norm Block
    │   └── model.py                                   #   完整 Decoder-only Transformer（MiniTransformer）
    │
    ├── scripts/                                       # 【验证与实验脚本】对拍、画图与日志生成
    │   ├── run_checks.py                              #   批量运行器：一键跑 stage1 ~ stage4 / all
    │   ├── check_single_head.py                       #   阶段 1：与 basic NumPy 版对拍 + 交叉注意力
    │   ├── check_multi_head.py                        #   阶段 2：逐头循环 / SDPA / nn.MHA 对拍 + padding + 热力图
    │   ├── check_block.py                             #   阶段 3：Block 形状日志 + 因果性 + 12 层对比 + 位置编码图
    │   └── exp_interventions.py                       #   阶段 4：G5 干预实验（2×2 ±位置/±因果 + 并行 vs 逐前缀）
    │
    ├── charlm/                                        # 【阶段 5 独立子项目】G6-A 字符级网络小说 GPT（数据与训练）
    │   ├── README.md                                  #   语料下载、清洗与切分说明
    │   ├── download_corpus.py                         #   公开小说语料下载脚本
    │   ├── prepare_corpus.py                          #   清洗筛选、书名切分、建词表与 uint16 编码
    │   ├── test_prepare_corpus.py                     #   数据处理单元测试
    │   ├── gpt.py                                     #   Pre-Norm CharGPT 模型（S/M/L/XL + FlashAttention）
    │   ├── train.py                                   #   训练脚本（单卡 / 多卡 DDP、bf16、梯度累积、断点续训）
    │   └── sample.py                                  #   加载权重按温度 / top-k / top-p 续写小说
    │
    ├── docs/                                          # 【文档与笔记】阅读笔记、阶段总结
    │   ├── 阅读笔记1-AttentionIsAllYouNeed.md          #   G1 论文结构与三种注意力笔记
    │   ├── 阶段3笔记.md                                #   阶段 3 位置编码与 LayerNorm 理解笔记
    │   └── assets/                                    #   笔记内嵌截图
    │       └── stage3_pos_encoding_vs_onehot_cosine.png
    │
    ├── outputs/                                       # 【程序产物与附件】脚本生成的图与日志
    │   ├── figures/                                   #   结构图与实验图表（按 stageN_<内容> 命名）
    │   │   ├── stage1_transformer_architecture.drawio #   原始 Transformer 结构图源文件
    │   │   ├── stage1_transformer_architecture.png    #   原始 Transformer 结构图
    │   │   ├── stage2_multi_head_attention_heatmaps.png
    │   │   ├── stage3_sinusoidal_pos_encoding.png
    │   │   ├── stage3_12layer_ln_residual_ablation.png
    │   │   ├── stage4_intervention_heatmaps.png
    │   │   └── stage4_error_summary.png
    │   └── logs/                                      #   各阶段对拍与检查日志
    │       ├── stage1.txt
    │       ├── stage2.txt
    │       ├── stage3.txt
    │       └── stage4.txt
    │
    ├── presentation/                                  # 【Pre 演示材料】汇报 PPT
    │   └── ai06-progress-pre.pptx
    │
    └── playground.py                                  # 本地临时草稿（已加入 .gitignore，不提交）
```

### 阅读与调用关系（从入口一层层往里看）

```text
main.py（Transformer 启动主函数：输入句子 → 前向传播 → 预测下一个字 → 自回归生成）
  └── core/model.py : MiniTransformer（词嵌入 + 位置编码 + N 层 Block + 输出头）
        └── core/block.py : TransformerBlock（LN + MultiHeadAttention + FFN + 残差）
              └── core/attn.py（softmax、因果/padding 掩码、单头/多头注意力）

scripts/run_checks.py（实验与对拍调度器，独立于模型主流程）
  └── scripts/check_*.py ──▶ 产出写入 outputs/figures/ 和 outputs/logs/
```

---

## 2. 哪些是接口（`core/`）

所有可复用零件都放在 `core/` 中，外部统一 `from core import ...` 或按模块导入：

| 文件 | 接口名称 | 输入 / 输出形状 | 作用 |
| --- | --- | --- | --- |
| `core/protocol.py` | `D_MODEL`, `N_HEADS`, `D_HEAD`, `D_FF`, `LENGTHS`, `TOL`, `DTYPE` | 常量 | 统一实验协议（`32 / 4 / 8 / 128`，`float64`，容差 `1e-6`） |
| `core/protocol.py` | `make_weights()`, `make_mha_weights()`, `make_x(n)`, `make_batch(B, n)` | 固定种子张量 | 生成可复现的固定参数与固定输入 |
| `core/protocol.py` | `get_device()` | `torch.device` | 自动选择 `cuda → mps → cpu`（训练阶段使用） |
| `core/attn.py` | `softmax_lastdim(S)` | `(..., n) -> (..., n)` | 沿最后一维的数值稳定 softmax |
| `core/attn.py` | `causal_blocked(n)` | `() -> (n, n)` bool | 因果掩码，`True = 屏蔽`（严格上三角） |
| `core/attn.py` | `padding_blocked(key_pad)` | `(B, n_k) -> (B, 1, 1, n_k)` | 补齐掩码，广播到 `(B, h, n_q, n_k)` 的列 |
| `core/attn.py` | `attention(Q, K, V, blocked=None)` | `(..., n_q, d_k), ... -> (S, A, O)` | 缩放点积注意力核心（自注意力与交叉注意力通用） |
| `core/attn.py` | `split_heads(X, n_heads)` / `merge_heads(H)` | `(..., n, d) <-> (..., h, n, d_h)` | 多头切分与拼回（`reshape` + `transpose`） |
| `core/attn.py` | `multi_head_attention(X, W_Q, W_K, W_V, W_O, n_heads, blocked=None, X_kv=None)` | `(..., n_q, d) -> (A, out)` | 函数式多头注意力（阶段 2 对拍用） |
| `core/block.py` | `sinusoidal_pos_encoding(max_len, d_model)` | `() -> (max_len, d_model)` | 正弦位置编码（多频率 sin/cos，反映相对距离） |
| `core/block.py` | `my_layer_norm(x, eps=1e-5)` | `(..., d) -> (..., d)` | 手写 LayerNorm（用于理解与 `nn.LayerNorm` 对拍） |
| `core/block.py` | `MultiHeadAttention(d_model, n_heads)` | `X -> (A, out)` | `nn.Module` 版多头注意力（包装 `attn.py` 核心） |
| `core/block.py` | `FeedForward(d_model, d_ff, dropout=0.0)` | `(..., n, d) -> (..., n, d)` | 逐位置两层前馈网络（`d_model → d_ff → d_model`） |
| `core/block.py` | `TransformerBlock(d_model, n_heads, d_ff, dropout=0.0)` | `X, blocked -> (A, Z)` | **最小 Pre-Norm Transformer 块**（`Y = X + MHA(LN(X))`, `Z = Y + FFN(LN(Y))`） |
| `core/model.py` | `MiniTransformer(vocab_size, d_model, n_heads, d_ff, n_layers)` | `token_ids -> (logits, attn_list)` | **完整 Decoder-only Transformer**（含自回归 `generate()`） |

---

## 3. 哪些是主函数（`main.py` 与 `scripts/`）

所有命令均在仓库根目录 `AI06-Transformer-Attention/` 下用 `uv run` 执行：

```bash
# 1. 运行 Transformer 启动主函数（最适合从头到尾阅读整个模型的数据流）
uv run python advance/my_solution/main.py

# 2. 运行各阶段对拍与画图检查（批量或按阶段）
uv run python advance/my_solution/scripts/run_checks.py all --save-logs
uv run python advance/my_solution/scripts/run_checks.py stage1
uv run python advance/my_solution/scripts/run_checks.py stage2
uv run python advance/my_solution/scripts/run_checks.py stage3
uv run python advance/my_solution/scripts/run_checks.py stage4
```

也可以直接运行 `scripts/` 下的单个脚本：

| 主脚本 | 对应阶段 | 做什么 | 生成产物 |
| --- | --- | --- | --- |
| `scripts/check_single_head.py` | 阶段 1（G1/G2） | PyTorch 单头 vs `basic` NumPy 版对拍 + 交叉注意力形状检查 | `outputs/logs/stage1.txt` |
| `scripts/check_multi_head.py` | 阶段 2（G3） | 多头形状表 + 逐头循环 / SDPA / `nn.MultiheadAttention` 对拍 + padding 检查 + 4 头热力图 | `outputs/logs/stage2.txt`<br>`outputs/figures/stage2_multi_head_attention_heatmaps.png` |
| `scripts/check_block.py` | 阶段 3（G3/G4） | LayerNorm / MHA / FFN 对拍 + Block 逐层形状与因果性 + 叠 12 层对比 + 位置编码分析 | `outputs/logs/stage3.txt`<br>`outputs/figures/stage3_sinusoidal_pos_encoding.png`<br>`outputs/figures/stage3_12layer_ln_residual_ablation.png` |
| `scripts/exp_interventions.py` | 阶段 4（G5） | 2×2（±位置 × ±因果）置换与改未来干预 + 整句并行 vs 逐前缀对拍 + 热力图与误差汇总图 | `outputs/logs/stage4.txt`<br>`outputs/figures/stage4_intervention_heatmaps.png`<br>`outputs/figures/stage4_error_summary.png` |

---

## 4. 图表与附件命名索引

所有图片按 **`stage<阶段>_<内容说明>.<扩展名>`** 统一命名：

| 路径 | 内容说明 |
| --- | --- |
| `outputs/figures/stage1_transformer_architecture.png` | Transformer 结构终稿（已去掉多余图例并标明 Pre-Norm 顺序，源文件 `.drawio` 同目录） |
| `outputs/figures/stage2_multi_head_attention_heatmaps.png` | 同一输入、随机权重下 4 个头与单头的注意力权重热力图对比 |
| `outputs/figures/stage3_sinusoidal_pos_encoding.png` | 64×32 正弦位置编码矩阵（左）与前 32 位置余弦相似度矩阵（右） |
| `outputs/figures/stage3_12layer_ln_residual_ablation.png` | 叠 12 层对比：Pre-Norm vs Post-Norm vs 拿掉 LayerNorm vs 拿掉残差 |
| `outputs/figures/stage4_intervention_heatmaps.png` | 阶段 4 干预实验：2×2（有/无位置 × 有/无因果）注意力权重热力图（`n=8`） |
| `outputs/figures/stage4_error_summary.png` | 阶段 4 干预实验：2×2 误差与并行/逐前缀误差对数汇总图 |
| `outputs/figures/stage5_scaling_curve.png` | 阶段 5 缩放实测：S / M / XL 预训练验证损失曲线与 5 阶段最终困惑度 PPL 对比 |
| `outputs/figures/stage5_trained_vs_random_attn.png` | 阶段 5 训练前后注意力对比：CharGPT-XL 随机权重 vs 涌现出的组词 / 主角追踪 / 引号配对头 |
| `docs/assets/stage3_pos_encoding_vs_onehot_cosine.png` | 笔记插图：正弦位置编码与标准基向量的相对距离余弦相似度对比 |

---

## 5. 当前进度与提交状态（2026-12-04 · 全部完成）

> 最终提交总报告与 G1–G7 验收清单请直接查阅：**[REPORT.md](REPORT.md)**

| 阶段 / Goal | 状态 | 已有产物 | 还差什么 |
| --- | :---: | --- | --- |
| **阶段 1–3（G1–G4）** | ✅ 已完成 | `core/` 全套接口、`main.py`、`stage1~3.txt`、`stage1~3_*.png`（结构图已标明 Pre-Norm） | 无 |
| **阶段 4（G5）** | ✅ 已完成 | `scripts/exp_interventions.py`、`stage4.txt`、`stage4_*.png` | 无（已全部 `pass=True`） |
| **阶段 5（G6-A）** | ✅ 已完成 | S（`PPL 23.58`）/ M（`17.25`）/ XL（`10.76`）/ 退火（`10.83`）/ 8 题材 SFT（`9.50`）全收官，`stage5.txt`、`stage5_scaling_curve.png`、`stage5_trained_vs_random_attn.png` | 无（bf16 权重全部归档在 `pc-wsl:~/lxr/ai06/runs/`，不入 git） |
| **阶段 6（G7）** | ✅ 已完成 | 两篇正式阅读笔记（`docs/阅读笔记1~2`）、17 页终版汇报 PPT（`presentation/ai06-progress-pre.pptx`）、最终提交报告（`REPORT.md`） | 无（可直接提交） |
