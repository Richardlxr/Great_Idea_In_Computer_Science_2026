# AGENTS.md：AI06 Transformer Attention

给接手这个项目的 agent 看：我在做什么、做到哪、怎么配合我。回复用简体中文；代码、命令、提交信息用英文。

## 我在做什么

- 课程作业 AI06（ACM 班 Great Ideas in CS 2026）。任务书是 `README.md`，Goal 编号 G1–G7。
- **basic 已完成并提交**：`basic/my_solution/my_attention.py` 是我写的 NumPy 单头注意力，在 advance 里当对拍的标准答案。
- **现在做 advance**：
  - 框架用 PyTorch。
  - G6 选 **A**：字符级 GPT，用我自己提供的网络小说（爽文）语料训练，模型尽量做大，训练跑几天也可以。
- 路线图：`advance/tutorials/00-路线图.md`
  - 阶段 1：单头 + 实验协议 + 读结构图
  - 阶段 2：多头
  - 阶段 3：Transformer 块
  - 阶段 4：干预实验
  - 阶段 5a/5b：训练 GPT 并逐档放大
  - 阶段 6：报告和讲解
- 每个阶段一篇任务式教程（`advance/tutorials/0N-*.md`）。**我做完一篇，你再写下一篇。**

## 当前进度（2026-11-17）

阶段 1，教程 `advance/tutorials/01-结构与实验协议-PyTorch单头.md`。

| 任务 | 状态 |
| --- | --- |
| 0 建目录、1 PyTorch 张量、2 `attn.py` | 已完成。`attn.py` 是我自己写的 |
| 3 `protocol.py`、4 `check_single_head.py` | 由 agent 提供。对拍 6 行全过，日志在 `logs/stage1.txt` |
| 5 float32 误差 | 现成代码，跑一下即可 |
| **6 交叉注意力 `cross_attention_demo()`** | **下一步**，我自己写。`check_single_head.py` 里留了位置 |
| 7 读论文 Figure 1、画结构图、写 G1 笔记 | 未开始 |

还没决定的事：

- "训练入门"那篇（loss、梯度、优化器、训练/验证集、过拟合）放在阶段 5 开头，还是阶段 3 之后。等我拍板。
- 阶段 1 做完后写阶段 2（多头注意力）的教程。

## 怎么配合我

- 我会 C++，Python、PyTorch 和 Transformer 都是新学的。我喜欢**做中学**，看到学的东西马上派上用场。能用 C++ 类比的地方就类比。
- **不要一上来就讲一大堆概念。** 从我已经写过的代码出发，每次只引入一个新概念，放在要用它的那个任务前面。全景图放在零件都做完之后。讲不到的部件只说名字，并注明"阶段几再学"。
- **基础设施由你来写。** 实验协议、对拍脚本、日志、画图、数据加载、训练循环这类代码，直接给出写好的文件，教程里标 **▶ 任务**（跑一下、看懂结果）。**🛠 任务**只留给和理解 Transformer 有关的部分：注意力变体、多头的形状变换、掩码、Block、位置编码、干预实验、采样。
- 教程格式：
  - 先读后做，每个任务包括代码骨架、测试、**实际运行得到的预期输出**、折叠起来的参考答案，以及"🔥 本任务用到的 PyTorch"小框。
  - 预期输出必须真的跑出来，不能编。
- 我问自己的代码时，先解释、给修改建议；**没让你改，就不要改**我写的文件（`attn.py`、`playground.py`、笔记）。

## 代码约定（阶段 1 定下的，后面沿用）

- 维度一律写 `dim=-1`、`transpose(-2, -1)`，不用 `.T`、`axis=1`，这样阶段 2 加 batch/head 维时代码不用改。
- 掩码参数叫 `blocked`，**True = 屏蔽**。注意官方实现正好相反：`F.scaled_dot_product_attention` 里 True = 可看，`nn.MultiheadAttention` 里 True = 屏蔽。对拍时要换算。
- `attention(Q, K, V, blocked=None)` 返回 `(S, A, O)`，S 是屏蔽前的打分。
- 实验协议（`advance/my_solution/protocol.py`）：
  - `D_MODEL=32, N_HEADS=4, D_HEAD=8, LENGTHS=(1,2,8), TOL=1e-6, DTYPE=float64`。
  - 权重只由 `SEED_W=0` 决定，输入只由 `SEED_X=1` 和 n 决定。
  - 权重乘 `1/√d_model`。
- 对拍和干预实验用 CPU + float64（MPS 不支持 float64）；训练用 GPU + float32/bf16。
- 结构采用 **pre-norm**（任务书要求），和原论文的 post-norm 不同，报告里要写明。

## 环境

- **Mac（主力开发机）**：
  - VS Code 工作区根目录就是 `AI06-Transformer-Attention/`。
  - 用 uv：`uv sync`、`uv run python advance/my_solution/xxx.py`，命令都在这个目录下执行。
  - 不要用 Miniconda base 的 `python3`。
  - `pyproject.toml` 的 `[tool.pyright] extraPaths = ["basic/my_solution"]` 是为了让 Pylance 能解析 `import my_attention`。
- **训练机 `ssh pc-wsl`**：Windows WSL，RTX 4060 Ti 8GB。
  - 工作区 `~/ai06/`：`repo/` 是只含 AI06 的 sparse clone，另有 `data/raw`、`data/processed`、`runs/`，说明见 `~/ai06/README.md`。
  - uv + Python 3.13；在 Linux 上 torch 是 CUDA 13 版本。
  - 长时间训练放在 tmux 里跑。
  - **这张 GPU 也在跑我另一个项目的 forestgrm 训练**，用之前先看一眼 `nvidia-smi`。
- **代码同步**：Mac 上 commit + push 到我的 GitHub fork（公开仓库），WSL 上 `git pull`。
- **Colab**：Google AI Pro 每月 200 CU，单次会话不超过 12 小时。只当加速器用（A100 跑超参搜索、或 4060Ti 被占用时顶上）。所以训练脚本要和设备无关，能断点续训，数据路径做成参数。

## 红线

- 网络小说有版权。语料、checkpoint、模型权重**一律不进 git**（仓库是公开的，还会给课程仓库提 PR）。报告里只放模型生成的短样例和曲线，不贴原文。阶段 5 开始时先把 `data/`、`checkpoints/` 加进 `.gitignore`。
- **我说了才 commit / push。** 提交信息用 Conventional Commits，不加 Co-Authored-By 或 AI 署名。
- 不要动和本任务无关的未提交改动（仓库里 system04、theory07 有我正在做的东西）。
- 已知但还没处理：`basic/my_solution/__pycache__/*.pyc` 和 `.DS_Store` 被 git 跟踪了。我没说要处理就别动。
