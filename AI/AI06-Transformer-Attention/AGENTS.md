# AGENTS.md：AI06 Transformer Attention

给接手这个项目的 agent 看：我在做什么、做到哪、怎么配合我。回复用简体中文；代码、命令、提交信息用英文（教学/阅读用脚本内部可写清晰中文注释）。

## 我在做什么

- 课程作业 AI06（ACM 班 Great Ideas in CS 2026）。任务书是 `README.md`，Goal 编号 G1–G7。
- **basic 已完成并提交**：`basic/my_solution/my_attention.py` 是我写的 NumPy 单头注意力，在 advance 里当对拍的标准答案。
- **现在做 advance**：
  - 框架用 PyTorch。
  - G6 选 **A**：字符级 GPT，用清洗筛选后的纯爽文网络小说语料训练（40 亿字已备好），模型尽量做大。
- 路线图：`advance/tutorials/00-路线图.md`
  - 阶段 1：单头 + 实验协议 + 读结构图
  - 阶段 2：多头
  - 阶段 3：Transformer 块
  - 阶段 3.5：训练入门（玩具任务）
  - 阶段 4：干预实验（G5）
  - 阶段 5a/5b：训练 GPT 并逐档放大（G6-A）
  - 阶段 6：报告和讲解（G7）

## 当前进度（2026-12-02 晚）

- **阶段 1–4（G1–G5）代码、对拍、干预实验、日志与图表已全部完成**：
  - `advance/my_solution/` 已整理为清晰结构（详见 `advance/my_solution/README.md`）：
    - `main.py`：干净的端到端 Transformer 启动主函数（逐行中文注释，用于阅读数据流）
    - `core/`：核心接口库（`protocol.py`、`attn.py`、`block.py`、`model.py`）
    - `scripts/`：各阶段对拍与实验主脚本（`run_checks.py`、`check_single_head.py`、`check_multi_head.py`、`check_block.py`、`exp_interventions.py`）
    - `docs/`：阅读笔记与阶段笔记（含 `docs/assets/`）
    - `outputs/figures/` & `outputs/logs/`：全部规范命名图表与 `stage1~4.txt`
    - `presentation/`：进度汇报 PPT（Mac 桌面另有 14 页新版）
    - `charlm/`：阶段 5 语料、模型与训练子项目
  - 阶段 3.5（玩具任务）已跳过，直接完成阶段 4（G5 干预实验：2×2 ±位置×±因果置换与修改未来、单层 Block 与 2 层 `MiniTransformer` 并行 vs 逐前缀对拍，全部 `pass=True`）。
  - 已完成阶段 5 代码阅读指南 `advance/tutorials/05-字符级GPT与训练代码阅读.md`。
- **阶段 5（G6-A）训练进展（已由 `dalab` 切至 Google Colab L4，经 `pc-wsl` 监控与回收）**：
  - **S 档（13.1M）已完成**（`pc-wsl:~/lxr/ai06/runs/gpt_S/`）：2,300 步 / 301.5M tokens，`train_loss=3.0883`，`val_loss=3.1603`（`val_ppl=23.58`），已导出 `model_bf16.pt`（30M）与 `samples_300chars.txt`。
  - **M 档（28.5M）已完成**（`pc-wsl:~/lxr/ai06/runs/gpt_M/`）：4,600 步 / 602.9M tokens，`train_loss=2.7816`，`val_loss=2.8478`（`val_ppl=17.25`），已导出 `model_bf16.pt`（61M）与 `samples_300chars.txt`。
  - **XL 档（208.1M）→ 退火微调 → 8 题材指令 SFT 正在 Google Colab NVIDIA L4 (23GB) 运行中**：
    - `pc-wsl:~/lxr/ai06/runs/` 已部署 `keepalive_daemon.py`（后台保活）、`monitor_colab.sh`（状态监控）、`build_sft_dataset.py`、`sft_data/`（8 题材 `sft_train.jsonl` 5.1M / `sft_val.jsonl` 417K）与 `train_sft.py`。
    - 查看实时进度：`ssh pc-wsl "bash ~/lxr/ai06/runs/monitor_colab.sh"`。
  - **语料现状**：`pc-wsl:~/lxr/ai06/data/processed/` 保留完整 8.5 GiB `uint16` 数据集；原 `/mnt/d/web-novels-materials/`（72 GiB）及 `data/raw` 软链已清理。
- **阶段 6（G7）待完成**：
  - 等 Colab 上 XL / 退火 / SFT 完成后回收日志与权重，画规模曲线与随机 vs 训练后注意力热力图；
  - 补注结构图终稿（标明 Pre-Norm）、写第 2 篇正式阅读笔记、整理最终报告与 presentation。

## 怎么配合我（2026-12-02 更新）

- 我会 C++，Python、PyTorch 和 Transformer 都是新学的。**我现在对亲手敲代码细节不是很追求了，能大概看懂就行，重点是理解 Transformer 整个框架的思路、架构和实验现象。**
- **代码、对拍、实验、训练、画图、配环境由你来写并跑通**；给我读的代码（如 `main.py`、`core/`）写清大白话中文注释，标明每个函数是干嘛的、调用的哪里的，能用 C++ 类比就类比。
- **不要说 AI 套话/空话**（如“陷阱”“严谨边界”“消融观察”“工程好习惯”），用直白自然的大白话讲清楚。
- 讲解尽量用小矩阵、具体数字和可视化图，不要干讲概念。
- 我问自己的笔记或代码时，先解释、给建议；没让你改就别动我写的笔记正文。

## 代码约定（阶段 1 定下的，后面沿用）

- 维度一律写 `dim=-1`、`transpose(-2, -1)`，不用 `.T`、`axis=1`。
- 掩码参数叫 `blocked`，**True = 屏蔽**。官方实现：`F.scaled_dot_product_attention` 里 True = 可看，`nn.MultiheadAttention` 里 True = 屏蔽。
- `attention(Q, K, V, blocked=None)` 返回 `(S, A, O)`，S 是屏蔽前的打分。
- 实验协议（`advance/my_solution/core/protocol.py`）：
  - `D_MODEL=32, N_HEADS=4, D_HEAD=8, D_FF=128, LENGTHS=(1,2,8), TOL=1e-6, DTYPE=float64`。
  - 权重只由 `SEED_W=0` 决定，输入只由 `SEED_X=1` 和 n 决定。
- 对拍和干预实验用 CPU + float64（MPS 不支持 float64）；训练用 GPU + bf16/float32。
- 结构采用 **pre-norm**（任务书要求），和原论文的 post-norm 不同，报告里要写明。

## 环境

- **Mac（主力开发机）**：
  - VS Code 工作区根目录就是 `AI06-Transformer-Attention/`。
  - 用 uv：`uv sync`、`uv run python advance/my_solution/xxx.py`。不要用 Miniconda base 的 `python3`。
  - `pyproject.toml` 的 `[tool.pyright] extraPaths = ["basic/my_solution", "advance/my_solution"]`。
- **训练控制机 `ssh pc-wsl`**：Windows WSL（`/` 125 GiB 剩 ~71 GiB，`/mnt/d` 剩 ~486 GiB），RTX 4060 Ti 8GB。
  - 工作区 `~/lxr/ai06/`：`repo/` 是只含 AI06 的 sparse clone，另有 `data/processed`（8.5 GiB 就绪训练集）、`runs/`（已回收 `gpt_S/`、`gpt_M/`，以及控制 Google Colab 训练的 `keepalive_daemon.py`、`monitor_colab.sh`、`train_sft.py`、`sft_data/` 等）。
  - uv + Python 3.13（`~/.local/bin/uv`，非登录 shell 需加 PATH）；在 Linux 上 torch 是 CUDA 13 版本。
  - **本地 4060Ti 也在跑我另一个项目的 forestgrm 训练**，用之前先看一眼 `nvidia-smi`。
- **云端训练机（Google Colab NVIDIA L4 23GB）**：通过 `pc-wsl` 上的 `colab` CLI（session `ai06_xl`）管理，当前正在跑 XL 预训练 → 退火 → 8 题材 SFT。
- **代码同步**：Mac 上 commit + push 到我的 GitHub fork（公开仓库），WSL 上 `cd ~/lxr/ai06/repo && git pull --no-rebase --ff-only`（未 commit 时也可直接 `rsync` 同步代码文件）。

## 红线

- 网络小说有版权。语料、checkpoint、模型权重**一律不进 git**（仓库是公开的，还会给课程仓库提 PR）。报告里只放模型生成的短样例和曲线，不贴原文。已在项目根目录添加 `.gitignore` 屏蔽 `data/`、`checkpoints/`、`runs/`、`*.bin`、`*.pt` 等。
- **我说了才 commit / push。** 提交信息用 Conventional Commits，不加 Co-Authored-By 或 AI 署名。
- 不要动和本任务无关的未提交改动（仓库里 system04、theory07 有我正在做的东西）。
- 已知但还没处理：`basic/my_solution/__pycache__/*.pyc` 和 `.DS_Store` 被 git 跟踪了。我没说要处理就别动。
