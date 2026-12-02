# 阶段 5：字符级 GPT 与训练代码阅读指南

> **你在哪一阶段**：阶段 1–4 的结构实现与 G5 干预实验已经全部通过；阶段 5（任务书 **G6-A**）的 **S 档（13.1M）和 M 档（28.5M）已经训完并收回 `pc-wsl`**，**XL 档（208.1M）预训练 → 退火微调 → 8 题材 SFT** 正在 **Google Colab（NVIDIA L4 23GB）** 上连续训练中。
> **这篇文档用来干嘛**：你不用一行行抠训练工程样板。顺着下面 4 个文件的阅读顺序，花 20 分钟就能看懂“一个真实的大模型训练脚本到底怎么把阶段 3 写的 `TransformerBlock` 训成会写小说的 GPT”，同时把最后 **G6-A / G7 汇报**要讲的原理全串起来。

---

## 0. 推荐阅读顺序（4 个文件一条线）

阶段 5 的所有代码都在 [advance/my_solution/charlm/](../my_solution/charlm/) 里，按数据流顺序读最省力：

```text
1. charlm/README.md + prepare_corpus.py   语料怎么清洗、按书切分、编成 uint16 二进制
                │
                ▼
2. charlm/gpt.py                          模型本体（和阶段 3 的 core/model.py 一一对应）
                │
                ▼
3. charlm/train.py                        训练主循环（取批 → 算 loss → 反向传播 → 更新权重）
                │
                ▼
4. charlm/sample.py                       加载训好的 checkpoint，给开头续写小说
```

---

## 1. 先看 `gpt.py`：和阶段 3 的 `core/model.py` 一对照，4 处升级秒懂

你已经读过 [core/model.py](../my_solution/core/model.py)（`MiniTransformer`）和 [core/block.py](../my_solution/core/block.py)（`TransformerBlock`）。[charlm/gpt.py](../my_solution/charlm/gpt.py) 里的 `CharGPT` **架构完全一样（都是 Pre-Norm Decoder-only GPT）**，只是为了上 GPU 跑得快、训得稳，做了 4 处升级：

| 零件 | 阶段 3 教学版（`core/model.py`） | 阶段 5 实战版（`charlm/gpt.py`） | 为什么要这么改 |
| --- | --- | --- | --- |
| **注意力计算** | 手写 `attention(Q, K, V, causal_blocked)` | `CausalSelfAttention`（L46–87）：<br>1. 一个 `qkv_proj(d -> 3d)` 一次算完 Q/K/V；<br>2. 默认调 `F.scaled_dot_product_attention(..., is_causal=True)` | 阶段 2 已经对拍过，它和手写版误差 `1e-16`；但在 NVIDIA GPU（4090 / Colab L4）上会自动走 **FlashAttention**，不用把 `512×512` 矩阵写回显存，速度提升 5–10 倍。同时留了 `return_attn=True` 分支，训完后专门用来画真实注意力热力图。 |
| **FFN 激活函数** | `ReLU()` | `MLP`（L90–101）：`GELU()` | GELU 是 ReLU 的平滑版，负半轴不会直接归零死掉，是 GPT-2 之后的标配。 |
| **位置编码** | 固定公式 `sinusoidal_pos_encoding` | `pos_emb = nn.Embedding(block_size, d_model)`（L128） | 阶段 3–4 不训练只能用固定公式；现在要训几十亿字，直接用可学习查表让模型自己学位置表示。 |
| **输入/输出权重** | `tok_emb` 和 `lm_head` 各自独立 | **权重共享 Weight Tying**（L135）：<br>`self.lm_head.weight = self.tok_emb.weight` | C++ 类比：两个对象存同一个指针。输入把字号映成向量，输出把向量打分回字表，共用一块 `(6000, d_model)` 矩阵既省显存，又让收敛更稳。 |

### 看 `gpt.py` 时顺手瞄一眼这两处细节

1. **残差分支初始化缩放（L139–142）**：
   - `out_proj.weight` 和 `fc2.weight`（每个 Block 里加回残差主干道的最后一层）初始化标准差乘了 $\frac{1}{\sqrt{2 \times \text{n\_layers}}}$。
   - 原因你在阶段 3 叠 12 层图里见过：每多一层都会往残差主干道加一次方差，层数越深（比如 XL 有 16 层），把每次加进去的幅度按层数开方缩小，深层激活值一开始才不会飘大。
2. **`forward` 里的两个出口（L177–184）**：
   - **训练时（传了 `targets`）**：一口气对全部 `T = 512` 个位置算 `logits: (B, 512, 6000)`，再算交叉熵 `F.cross_entropy`。——这就是阶段 4 实验 3 证明的“整句一次并行算完”。
   - **生成时（`targets is None`）**：只对最后一个位置 `x[:, [-1], :]` 算 `lm_head`，前面 511 个位置的词表打分根本不用，直接省掉 99% 的输出层计算。

### 4 档模型规模速查（`PRESETS`，L37–43，`vocab_size = 6000`）

| 档位 | 层数 `n_layers` | 宽度 `d_model` | 头数 `n_heads` | 每头维数 `d_head` | 上下文 `block_size` | 精确参数量 |
| --- | :---: | :---: | :---: | :---: | :---: | ---: |
| **S** | 6 | 384 | 6 | 64 | 512 | **13.1M**（13,127,424） |
| **M** | 8 | 512 | 8 | 64 | 512 | **28.5M**（28,517,376） |
| **L** | 12 | 768 | 12 | 64 | 512 | **90.0M**（89,974,272） |
| **XL** | 16 | 1024 | 16 | 64 | 512 | **208.1M**（208,062,464） |

---

## 2. 再看 `train.py`：把 434 行拆成 6 块积木就全透明了

打开 [charlm/train.py](../my_solution/charlm/train.py) 时，不用从第 1 行逐字往下啃，直接按下面 6 块跳着看行号就行（argparse 和写 json 日志那些属于纯工具代码，扫一眼即可）。

### 积木 1：数据怎么喂进模型？—— `memmap` + 右移一位目标（`get_batch`，L62–82）

语料预处理阶段（`prepare_corpus.py`）已经把 1,717 本清洗后的爽文按**书名**严格切成了 `train.bin`（39.77 亿字）、`val.bin`（2,077 万字）、`test.bin`（2,275 万字）和 `cooldown.bin`（5.07 亿字），词表 `vocab.json`（6,000 字）**只根据训练集统计**，没见过的生僻字统一映射为 `<unk>`（避免测试集信息泄露，满足任务书 G6-A 要求）。

训练时（L222–223）：
```python
train_data = np.memmap(args.data_dir / args.train_file, dtype=np.uint16, mode="r")
```
- **为什么用 `memmap`？** `train.bin` 有 7.95 GB，全部读进内存太慢也太占空间。`np.memmap` 对应 C++ / Linux 的 `mmap()`，把文件直接映射成数组，读到哪一段操作系统才从 SSD 缓存加载哪一段。每个汉字编号用 `uint16`（0–65535）刚好装下 6,000 字词表，体积比 `int64` 省 4 倍。
- **核心中的核心：右移一位目标（L72–73）**：
  ```python
  x_np = np.stack([data[i : i + block_size] for i in ix]).astype(np.int64)
  y_np = np.stack([data[i + 1 : i + 1 + block_size] for i in ix]).astype(np.int64)
  ```
  假设随机切到的连续 6 个字是 `"林尘睁开双眼"`：
  ```text
  位置 t:    0     1     2     3     4
  输入 x:   "林"  "尘"  "睁"  "开"  "双"
  目标 y:   "尘"  "睁"  "开"  "双"  "眼"
  ```
  配着 `CharGPT` 里的因果掩码，位置 0 只看到 `"林"` 去猜 `"尘"`，位置 1 看到 `"林尘"` 去猜 `"睁"`……**一条 512 字的样本，一次前向传播同时在做 512 道填空题！**

### 积木 2：Loss 和 PPL 怎么读懂？（`estimate_loss`，L86–110 & L325）

`F.cross_entropy(logits, targets)` 算的是每个位置预测出正确答案概率 $p$ 的负对数平均：$\text{loss} = -\frac{1}{N}\sum \ln p_{\text{正确}}$。

你可以直接拿这几个刻度对照你正在跑的训练日志：
- **第 0 步（随机权重）**：6,000 个字均匀瞎猜，概率约 $\frac{1}{6000}$，理论 loss = $\ln(6000) \approx \mathbf{8.70}$，困惑度 $\text{PPL} = e^{\text{loss}} \approx 6000$。
- **学会高频字和标点**：`val_loss` 很快掉到 `4.0 ~ 5.0`（PPL 55–150），开始像中文但句意不通。
- **学会短语和网文常见句式**：`val_loss` 降到 `3.0 ~ 3.5`（PPL 20–33），能看出明显的爽文节奏和对话格式。
- **能连贯续写段落**：`val_loss` 降到 `2.3 ~ 2.8`（PPL 10–16），相当于写每一个字时，模型心里只剩十来个合理候选字。

注意 `estimate_loss` 里两个细节：
1. 评估前切 `model.eval()`（关 Dropout），评估完切回 `model.train()`；
2. 每次评估都用固定种子 `eval_seed = 12345` 采相同的验证批次，所以每一步画出来的 `val_loss` 曲线平滑可比，不会因为刚好抽到难/易批次上下乱跳。

### 积木 3：优化器与学习率曲线（`build_optimizer`, L124–142 & `get_lr`, L113–121）

- **`AdamW` 参数分组（L124–142）**：把参数分成两组——二维及以上的权重矩阵（`Linear`、`Embedding`）加 `weight_decay = 0.1` 防止权重长得过大；一维参数（`LayerNorm` 的缩放/偏移、`bias`）不加衰减（`0.0`）。在 CUDA 上开启 `fused=True`，把多步小算子合成一个 GPU 内核加速。
- **线性预热 + 余弦退火（`get_lr`, L113–121）**：
  - 前 `warmup_steps` 步：学习率从 0 线性升到峰值 `lr`（刚开训梯度方向很乱，步子迈太大会直接把参数炸飞）；
  - 后面直到 `max_steps`：按 $\frac{1}{2}(1 + \cos(\pi \cdot \text{progress}))$ 平滑降到 `min_lr`（前期大步快跑找大方向，后期小步精修抠细节）。

### 积木 4：核心 25 行训练步（L371–398）—— 一次看懂 3 个大模型必备技巧

这 25 行就是整个训练的心脏，读懂它你就懂了所有现代 GPT 训练框架的基本套路：

```python
# 1. 按当前步数算学习率，塞进优化器
lr = get_lr(step, args.warmup_steps, args.max_steps, args.lr, args.min_lr)
for pg in optimizer.param_groups:
    pg["lr"] = lr

# 2. 清空上一步的梯度（set_to_none=True 比填 0 更快、更省显存）
optimizer.zero_grad(set_to_none=True)

# 3. 梯度累积：显存一次塞不下超大 batch，就分 grad_accum 次小 batch 算，把梯度叠在一起
for micro in range(args.grad_accum):
    if is_ddp:
        # 只在最后一次 micro-step 才触发 4 张卡的梯度同步，省掉前面几次白白通信
        model.require_backward_grad_sync = micro == args.grad_accum - 1
    x, y = get_batch(train_data, args.batch_size, cfg.block_size, device, rng)
    with amp_ctx:                      # bf16 混合精度：矩阵乘用 bf16，速度翻倍、显存省一半
        _, loss = model(x, y)
        loss = loss / args.grad_accum  # 除以累积次数，使累加后的总梯度 = 大 batch 的平均梯度
    loss.backward()                    # 反向传播，把梯度累加到每个参数的 .grad 上

# 4. 梯度裁剪：把所有参数梯度的总 L2 范数压在 1.0 以内，防止某批脏数据把权重一脚踢飞
torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

# 5. 用累加好的梯度，由 AdamW 真正更新一次权重！
optimizer.step()
```

顺手算一下单步吃掉的字数（L273）：
$$\text{tokens\_per\_step} = \text{batch\_size} \times \text{block\_size} \times \text{grad\_accum} \times \text{world\_size}$$
不管是在多卡还是在单卡（比如 Colab L4 上调大 `grad_accum` 凑出同样的有效大 batch），只要总 `tokens_per_step = 262,144`，每更新一次参数模型就同时消化 **26.2 万个汉字**；跑 15,000 步正好吃掉约 **39.3 亿字**。

### 积木 5：单卡与多卡（DDP）怎么统一写法？（`setup_distributed`, L39–59 & L270–271）

`train.py` 同一份代码同时兼容单卡（如 Google Colab L4 / 本地 4060Ti）和多卡（4×4090）：
- **单卡直接运行**（`python train.py ...`）：环境变量里没有 `RANK`，自动走 `is_ddp = False, world_size = 1`，靠调大 `--grad-accum` 凑出一样的大 batch。
- **多卡运行**（`torchrun --standalone --nproc_per_node=4 train.py ...`）：系统自动起 4 个进程，每张卡放一份相同的模型副本，但随机数种子错开（`args.seed + 1000 * rank`，L302）各自吃不同的小说片段；反向传播时 `DDP` 通过 NCCL 把梯度求平均同步；只有 0 号卡（`is_master`）负责打日志、跑验证、存盘，其余卡在 `dist.barrier()`（L366）同步等待。

### 积木 6：断点续训（`--resume`）、退火微调（`--init-from`）与 SFT 指令微调

代码里特意把两个加载参数拆开了，看区别就秒懂：
- **`--resume ckpt_latest.pt`**：训练中断（比如 Colab 断连重接）时接着跑——**恢复模型权重 + 恢复 AdamW 优化器状态 + 恢复当前步数 `step`**。
- **`--init-from ckpt_best.pt --train-file cooldown.bin`**：给 XL 档做退火微调——**只加载训好的模型权重，不加载旧优化器，步数归零**，换上更干净的 5 亿字精品爽文 `cooldown.bin` 和很小的学习率（`5e-5 -> 5e-6`）再精磨。
- **进阶扩展：8 题材指令微调 SFT（`pc-wsl:~/lxr/ai06/runs/train_sft.py`）**：
  - 预训练模型只会“顺着开头往下续写”，还听不懂“写一个霸总题材小说”这样的指令。
  - SFT 的核心改动非常巧妙：**把输入拼成 `题材：霸总\n正文：\n<小说正文>`，在算交叉熵 loss 时把前面提示词和 padding 位置的 target 设成 `-100`**（PyTorch `F.cross_entropy` 默认 `ignore_index=-100`，直接跳过不算 loss），这样模型既能通过因果注意力**看到**你的题材要求，又只对后面的正文算梯度，学会“按题材命题作文”。

---

## 3. 最后看 `sample.py` 与 `CharGPT.generate()`：怎么“吐字成章”

打开 [charlm/sample.py](../my_solution/charlm/sample.py)（只有 78 行）和 [charlm/gpt.py](../my_solution/charlm/gpt.py#L186-L228) 的 `generate()`：

1. 把开头字符串逐字查 `stoi` 变成整数数组 `x`（没见过的字用 `<unk>`）；
2. 进入循环，每次只吐 **1 个新字**（阶段 4 实验 3 的逐前缀生成）：
   - 截断保留最近 `block_size = 512` 个字作为上下文 `cond = out[:, -block_size:]`；
   - 跑一次前向传播，取出最后一个位置的词表打分 `logits: (B, 6000)`；
   - 经过三个采样旋钮挑出下一个字 `next_id`，拼回 `out` 末尾继续下一轮。

### 三个采样旋钮怎么影响文风？

| 旋钮 | 代码位置 | 调小了会怎样 | 调大了会怎样 | 推荐值 |
| --- | --- | --- | --- | --- |
| **`temperature`（温度）** | `logits = logits / temperature`（L207） | 接近 `0` 时变成死板贪心（`argmax`），极容易陷入复读机死循环 | `> 1.0` 时把高/低概率拉平，用词天马行空但容易胡言乱语 | `0.7 ~ 0.9` |
| **`top_k`** | 只留打分前 $k$ 个字，其余设 $-\infty$（L208–210） | 候选太窄，句式单调 | 太大时容易抽到长尾生僻怪字 | `30 ~ 50` |
| **`top_p`（核采样）** | 按概率从高到低累加，凑够 $p$ 就截断（L212–220） | 只留最稳的极少数词 | 放宽多样性；好处是能自动适应语境（写固定成语时候选自动收窄，写新剧情时候选自动放宽） | `0.90 ~ 0.95` |

---

## 4. 当前已出炉的结果 & 正在训练的 XL 怎么盯盘？

### 已有实测基线（已保存在 `pc-wsl:~/lxr/ai06/runs/`）

| 档位 | 参数量 | 训练 tokens | 最优 `train_loss` | 最优 `val_loss` | 最优 `val_ppl` | 状态 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **S** | 13.1M | 301.5M（2,300 步） | `3.0883` | **`3.1603`** | `23.58` | 已完成（已导出 30M bf16 权重） |
| **M** | 28.5M | 602.9M（4,600 步） | `2.7816` | **`2.8478`** | `17.25` | 已完成（已导出 61M bf16 权重） |
| **XL** | 208.1M | 计划 15,000 步 | 训练中 | 训练中 | 训练中 | Google Colab L4 正在跑（初始 `8.91` → 460 步已降到 `3.92`，后续接退火与 8 题材 SFT） |

光是对比 S → M 就已经能看到清晰的规模效应：参数和算力翻倍后，`val_loss` 从 `3.1603` 降到 `2.8478`（`val_ppl` 从 `23.58` 降到 `17.25`）。

### 正在 Colab 上跑 XL 时怎么盯盘（`pc-wsl` 上跑 `bash ~/lxr/ai06/runs/monitor_colab.sh`）

1. **看 `loss` 和吞吐（`k tok/s`）**：前几百步 `loss` 会断崖式往下掉（`8.91 -> 3.92`），之后平稳缓慢下降是正常现象；同时留意单卡 L4 的总时长与 Colab 会话续命（已有 `keepalive_daemon.py` 定时保活，并且每 `eval_interval` 都会存 `ckpt_latest.pt` 可随时 `--resume`）。
2. **看 `train_loss` vs `val_loss`**：因为我们有 40 亿字海量语料，正常情况下 `val_loss` 会紧贴着 `train_loss` 一起往下降。
3. **打开 `samples.txt` 看“从乱码到写小说”的演变**：同一个开头 `"林尘睁开双眼，看着眼前悬浮的金色面板，嘴角微微上扬："` 在不同步数、不同档位（S vs M vs XL vs XL-SFT）的续写进化过程，截几段放进 G7 汇报 PPT 效果极好！

### 等 Colab 上 XL 跑完拉回 `pc-wsl` 后，我们接着做

1. **画规模曲线（Scaling Curve）**：用 S（13.1M）/ M（28.5M）/ XL（208.1M）/ XL-cooldown 的 `metrics.jsonl` 画“训练曲线”和“参数量 vs 最优验证损失 `val_loss`”对比图。
2. **画真假注意力对比图**：用 `CharGPT(..., return_attn=True)` 对比同一句小说在**随机权重** vs **训好的模型**下的注意力热力图，直观回应任务书那句“随机权重只能看结构，训练后的权重才开始出现语言关联”。
3. **挑 2–3 段续写样例 + 不同 `temperature / top_k` 对比**（含 SFT 题材控制效果），整理进 G6-A 和 G7 最终报告（绝不贴原始小说正文，只放模型生成结果与统计曲线）。
