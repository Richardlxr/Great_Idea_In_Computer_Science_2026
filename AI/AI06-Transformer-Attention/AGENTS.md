# AGENTS.md：AI06 Transformer Attention

给接手这个项目的 agent 看：我在做什么、做到哪、怎么配合我。回复用简体中文；代码、命令、提交信息用英文。

## 我在做什么

- 课程作业 AI06（ACM 班 Great Ideas in CS 2026）。任务书是 `README.md`，Goal 编号 G1–G7。
- **basic 已完成并提交**：`basic/my_solution/my_attention.py` 是我写的 NumPy 单头注意力，在 advance 里当对拍的标准答案。
- **现在做 advance**：
  - 框架用 PyTorch。
  - G6 选 **A**：字符级 GPT，用清洗筛选后的纯爽文网络小说语料训练（40 亿字已备好在 `pc-wsl` 上），模型尽量做大，训练跑几天也可以。
- 路线图：`advance/tutorials/00-路线图.md`
  - 阶段 1：单头 + 实验协议 + 读结构图
  - 阶段 2：多头
  - 阶段 3：Transformer 块
  - 阶段 4：干预实验
  - 阶段 5a/5b：训练 GPT 并逐档放大
  - 阶段 6：报告和讲解
- 每个阶段一篇任务式教程（`advance/tutorials/0N-*.md`）。**我做完一篇，你再写下一篇。**

## 当前进度（2026-11-19）

- **阶段 1 已完成**。结构图和 G1 笔记是 agent 写的初稿，加上我的口头总结；阶段 6 出终稿时再改成自己的话。
- **阶段 2 进行中**，教程 `advance/tutorials/02-多头注意力.md`：
  - agent 已提供：`protocol.py` 新增 `make_mha_weights()`、`make_batch()`；`check_multi_head.py`；`figures/stage2_heads.png`（由参考实现生成）。
  - 下一步我来做：手算两个头，在 `attn.py` 里写 `split_heads`、`merge_heads`、`multi_head_attention`、`padding_blocked`。
  - 我写完后，agent 跑测试和 `check_multi_head.py`，生成 `logs/stage2.txt`，然后告诉我结果。
- 已决定：训练入门放在 **阶段 3.5**（阶段 3 之后），用玩具任务把 Block 训起来。路线图已更新。
- **阶段 5 语料与仓库防护（已提前就绪）**：
  - 已新增项目 `.gitignore`（屏蔽 `data/`、`checkpoints/`、`runs/`、`*.bin`、`*.jsonl`、`*.parquet`、`*.pt`、`playground.py` 等），并已同步到 `pc-wsl`。
  - 已在 `advance/my_solution/charlm/` 完成语料下载与爽文清洗/切分/编码流水线（`download_corpus.py`、`prepare_corpus.py`、`test_prepare_corpus.py`、`README.md`），并在 `pc-wsl` 跑完全量流程：
    - 原始数据取自公开数据集 `wdndev/webnovel-chinese`（38.99 GB，10 分片）+ `chenrm/webnovel-ciweimao`（0.94 GB 压缩，49 分片），存放在 D 盘用后可删目录 `/mnt/d/web-novels-materials/`（72 GiB，已软链至 `~/lxr/ai06/data/raw/web-novels-materials`）。
    - 经去广告/去繁体/去 NSFW/过滤言情种田宅斗并按爽文分排序后，从 11,790 本中精选最纯的 1,717 本（`wdndev` 86.9% + `ciweimao` 13.1%，`shuang_score` 97.1–662.9），严格按书名切分并仅由训练集建 6,000 字符词表。
    - 最终独立 `uint16` 训练数据已就绪于 `~/lxr/ai06/data/processed/`（8.5 GiB：`train.bin` 39.77 亿字、`val.bin` 2,077 万字、`test.bin` 2,275 万字、`cooldown.bin` 5.07 亿字，`vocab.json`/`meta.json`/`stats.json`，训练集 OOV 0.0051%）；训练不依赖 D 盘。

## 怎么配合我

- 我会 C++，Python、PyTorch 和 Transformer 都是新学的。我喜欢**做中学**，看到学的东西马上派上用场。能用 C++ 类比的地方就类比。
- **不要一上来就讲一大堆概念。** 从我已经写过的代码出发，每次只引入一个新概念，放在要用它的那个任务前面。全景图放在零件都做完之后。讲不到的部件只说名字，并注明"阶段几再学"。
- **基础设施由你来写，也由你来跑。** 实验协议、对拍脚本、日志、画图、配环境、数据加载、训练循环，都由你写好、跑好，教程里标 📋，只告诉我**做了什么、结论是什么**（我大概知道就行）。不要让我跑对拍或配环境。**🛠 任务**只留给和理解 Transformer 有关的部分：注意力变体、多头的形状变换、掩码、Block、位置编码、干预实验、采样。我写完 🛠 任务后，由你来跑测试。
- **讲解要举具体例子**：用小矩阵、手算得出的数字来讲，不要只讲概念。每个新零件都按"手算 → 写代码 → 拿掉它看会怎样"三步走。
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
- **训练机 `ssh pc-wsl`**：Windows WSL（7.8 GiB 内存，`/` 125 GiB 剩 ~27 GiB，`/mnt/d` 剩 ~445 GiB），RTX 4060 Ti 8GB。
  - 工作区 `~/lxr/ai06/`：`repo/` 是只含 AI06 的 sparse clone，另有 `data/raw`（软链到 `/mnt/d/web-novels-materials`）、`data/processed`（8.5 GiB 就绪训练集）、`runs/`，说明见 `~/lxr/ai06/README.md`。
  - uv + Python 3.13（`~/.local/bin/uv`，非登录 shell 需加 PATH）；在 Linux 上 torch 是 CUDA 13 版本。
  - 长时间训练放在 tmux 里跑；大体积数据处理注意控制内存并发（WSL 仅 7.8 GiB RAM）。
  - **这张 GPU 也在跑我另一个项目的 forestgrm 训练**，用之前先看一眼 `nvidia-smi`。
- **代码同步**：Mac 上 commit + push 到我的 GitHub fork（公开仓库），WSL 上 `cd ~/lxr/ai06/repo && git pull --no-rebase --ff-only`（WSL 配了 `pull.rebase=true`，用 `--no-rebase --ff-only` 可避开未提交 `.pyc` 导致的 rebase 报错）。
- **Colab**：Google AI Pro 每月 200 CU，单次会话不超过 12 小时。只当加速器用（A100 跑超参搜索、或 4060Ti 被占用时顶上）。所以训练脚本要和设备无关，能断点续训，数据路径做成参数。

## 红线

- 网络小说有版权。语料、checkpoint、模型权重**一律不进 git**（仓库是公开的，还会给课程仓库提 PR）。报告里只放模型生成的短样例和曲线，不贴原文。已在项目根目录添加 `.gitignore` 屏蔽 `data/`、`checkpoints/`、`runs/`、`*.bin`、`*.pt` 等。
- **我说了才 commit / push。** 提交信息用 Conventional Commits，不加 Co-Authored-By 或 AI 署名。
- 不要动和本任务无关的未提交改动（仓库里 system04、theory07 有我正在做的东西）。
- 已知但还没处理：`basic/my_solution/__pycache__/*.pyc` 和 `.DS_Store` 被 git 跟踪了。我没说要处理就别动。
