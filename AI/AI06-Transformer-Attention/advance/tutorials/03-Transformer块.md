# 阶段 3：最小 Transformer 块——把剩下的零件拼起来

> **从哪出发**：阶段 1–2 你已经写了 `attention`、`split_heads`、`merge_heads`（都在 `attn.py` 里，阶段 3 直接复用这 3 个函数，不卡进度）。
> **本阶段做什么**：把论文结构图里除了注意力之外的 4 个零件一个个补齐，拼成一个能直接跑、下阶段还能直接拿去训练的 **Pre-Norm Transformer 块**：
> 1. **位置编码**：告诉模型每个词排在第几位；
> 2. **LayerNorm**：把每个位置的向量拉回均值 0、方差 1；
> 3. **FFN（逐位置前馈网络）**：每个位置自己消化、加工信息；
> 4. **残差连接 + 组装 `TransformerBlock`**：保留直通车道，再和原论文的 Post-Norm 对比。
>
> 为了方便后面训练（阶段 3.5 和阶段 5），顺带学一个 PyTorch 写法：**`nn.Module`**（C++ 类比：写一个带成员变量和 `operator()` 的类）。
> **本阶段对应**：G3（最小 Transformer 块）、G4（位置表示、逐层形状与掩码行为）。
> **做完你会有**：`block.py` 里的完整 `TransformerBlock`、逐层形状日志、位置编码热力图、12 层消去零件对比图。
> 预计用时：5–7 小时。

延续三步走：**手算一个小例子 → 写代码复现手算 → 拿掉它看会怎样**。

> **分工**：你做 ✍（手算）和 🛠（在 `block.py` 里写 5 个小零件）。
> 对拍、逐层形状日志、叠 12 层对比、画图都由 agent 做好并跑好（标 📋），结果已经贴在下面。
> 每个 🛠 任务写完告诉我，我来帮你跑测试和 `check_block.py`。

---

## 总览：本阶段的文件

```text
advance/my_solution/
├── protocol.py                      agent 已更新：新增 D_FF = 128（4 × d_model）
├── attn.py                          复用你已写好的 attention、split_heads、merge_heads
├── block.py                         ★ 你新建并写入本阶段的 5 个零件
├── check_block.py                   agent 已写好并负责运行：6 部分检查 + 生成两张图
├── logs/stage3.txt                  agent 运行生成（你写完 block.py 后生成）
├── figures/stage3_pos_encoding.png  agent 已生成：正弦位置编码与相对距离热力图
├── figures/stage3_ablation.png      agent 已生成：叠 12 层拿掉 LayerNorm / 残差对比图
└── playground.py                    草稿
```

## 任务地图

| 任务 | 做什么 | 谁做 | 用时 |
| --- | --- | --- | --- |
| 1 ✍+🛠 | 手算前两个位置的 4 维正弦编码，写 `sinusoidal_pos_encoding` | 你 | 45 min |
| 2 ✍+🛠 | 手算两行向量的 LayerNorm，写 4 行 `my_layer_norm` | 你 | 35 min |
| 3 ✍+🛠 | 手算 2→4→2 的 ReLU 小网络，初识 `nn.Module`，写 `FeedForward` | 你 | 45 min |
| 4 🛠 | 用 4 个 `nn.Linear` 把多头注意力装进 `MultiHeadAttention` | 你 | 35 min |
| 5 🛠 | 按 Pre-Norm 公式拼成 `TransformerBlock` | 你 | 30 min |
| 6 📋 | 对拍、逐层形状日志、因果性与 `eval()` 检查 | agent | — |
| 7 📖 | 拿掉零件会怎样：看 12 层对比图和位置编码图，回答两个问题 | 你读 | 25 min |
| 8 | 读论文 §3.3、§3.5，补笔记 | 你 | 40 min |

---

## 1. 位置编码：告诉模型“谁在前、谁在后”

### 1.1 为什么注意力自己分不清顺序

回顾你写过的 `attention(Q, K, V)`：它算的是位置 $i$ 和位置 $j$ 的点积 $q_i \cdot k_j$，再加权求和。
公式里**一次也没出现过下标 $i$ 和 $j$**！

也就是说，如果不加掩码、也不告诉它位置，把句子里的词打乱顺序（比如 `"猫 追 狗"` 变成 `"狗 追 猫"`）：
注意力算出的权重和输出向量只是**跟着一起挪了位置**，数值本身完全不变。
模型光看向量，根本不知道谁在前面、谁在后面（阶段 4 会专门做实验证明这一点）。

最直接的办法：在进第一层 Block 之前，给每个位置 $pos = 0, 1, 2, \dots$ 加一个专属的**位置向量**（形状和词向量一样，都是 `d_model` 维）：

```text
X = X_tok + PE[:n]       # (..., n, d_model) + (n, d_model)，自动广播到 batch 维
```

### 1.2 正弦位置编码怎么算（原论文 §3.5）

直接把整数 `0, 1, 2, ...` 塞进向量不行——句子一长，数字变成 1000、2000，会把原本大小在 1 左右的词向量淹没掉。

原论文用一组不同频率的正弦、余弦波来给每个位置“编号”：

- 第 $2i$ 列（偶数列）：$\text{PE}[pos, 2i] = \sin\!\left(\dfrac{pos}{10000^{2i / d_{\text{model}}}}\right)$
- 第 $2i+1$ 列（奇数列）：$\text{PE}[pos, 2i+1] = \cos\!\left(\dfrac{pos}{10000^{2i / d_{\text{model}}}}\right)$

**直觉上它就像一只指针表（或者二进制计数器）**：
- 左边几列（$2i$ 小）转得很快，每走一步数值就明显变化——像秒针；
- 右边几列（$2i$ 大）转得很慢，走几十上百步才慢慢变一点——像时针；
- 拼在一起，每个位置都有独一无二的“时刻读数”，而且所有数值都稳稳落在 $[-1, 1]$ 之间。

> **另一种常见做法：可学习位置编码**
> 阶段 5 训 GPT 时，我们也可以直接用 `nn.Embedding(max_len, d_model)`——本质就是一个 `max_len × d_model` 的查表数组（C++ 里的 `vector<array<float, d_model>>`），位置向量一开始随机，跟着训练慢慢学出来。
> 它的缺点是**没训练前只是随机噪声**；正弦编码不需要训练就能直接用，所以阶段 3、4 我们先用正弦编码。

### ✍+🛠 任务 1：手算 + 写 `sinusoidal_pos_encoding`

**先手算**：取 `d_model = 4`（共两对列：$2i = 0$ 和 $2i = 2$）。
- 第 0、1 列的分母：$10000^{0/4} = 1$
- 第 2、3 列的分母：$10000^{2/4} = \sqrt{10000} = 100$

算出 `pos = 0` 和 `pos = 1` 的 4 个数（弧度制，提示：$\sin(1) \approx 0.8415$，$\cos(1) \approx 0.5403$，$\sin(0.01) \approx 0.0100$，$\cos(0.01) \approx 1.0000$）：
- `PE[0]` = `[sin(0), cos(0), sin(0), cos(0)]` = `[ ?, ?, ?, ? ]`
- `PE[1]` = `[sin(1), cos(1), sin(0.01), cos(0.01)]` = `[ ?, ?, ?, ? ]`
- 顺便算一下每一行的平方和（模长平方）：$\sin^2 \theta + \cos^2 \theta + \sin^2 \phi + \cos^2 \phi = ?$

**再写代码**：新建 `advance/my_solution/block.py`，写进第一个函数：

```python
import torch
from torch import nn

from attn import attention, merge_heads, split_heads


def sinusoidal_pos_encoding(max_len, d_model, dtype=None, device=None):
    """返回形状 (max_len, d_model) 的正弦位置编码。
    偶数列 2i 用 sin(pos / 10000^(2i / d_model))，奇数列 2i+1 用 cos(...)"""
    # TODO:
    # 1. assert d_model % 2 == 0
    # 2. if dtype is None: dtype = torch.get_default_dtype()
    # 3. pos: (max_len, 1)，从 0 到 max_len-1
    # 4. i2:  (1, d_model // 2)，从 0 开始步长为 2（0, 2, 4, ...）
    # 5. angles = pos / (10000.0 ** (i2 / d_model))   # 广播成 (max_len, d_model // 2)
    # 6. 建全 0 的 pe:(max_len, d_model)，偶数列 pe[:, 0::2] = sin(angles)，奇数列 pe[:, 1::2] = cos(angles)
    # 7. return pe
```

**测试**（写完告诉我，我来跑；想自己试就粘到 `playground.py`）：

```python
import torch
from block import sinusoidal_pos_encoding

torch.set_printoptions(precision=4, sci_mode=False)
pe = sinusoidal_pos_encoding(max_len=4, d_model=4, dtype=torch.float64)
print("pe.shape =", tuple(pe.shape))
print("pe =\n", pe)
print("每行模长平方 =", (pe ** 2).sum(dim=-1))
```

**预期输出**：

```text
pe.shape = (4, 4)
pe =
 tensor([[ 0.0000,  1.0000,  0.0000,  1.0000],
        [ 0.8415,  0.5403,  0.0100,  1.0000],
        [ 0.9093, -0.4161,  0.0200,  0.9998],
        [ 0.1411, -0.9900,  0.0300,  0.9996]], dtype=torch.float64)
每行模长平方 = tensor([2., 2., 2., 2.], dtype=torch.float64)
```

看输出：第 0、1 列每走一步变化很大，第 2、3 列每次只挪 0.01；每行模长平方恒为 `d_model / 2 = 2`，不管位置排到多靠后，向量都不会越变越大。

<details>
<summary>卡住了再看：参考实现</summary>

```python
def sinusoidal_pos_encoding(max_len, d_model, dtype=None, device=None):
    assert d_model % 2 == 0, "d_model 必须是偶数"
    if dtype is None:
        dtype = torch.get_default_dtype()
    pos = torch.arange(max_len, dtype=dtype, device=device)[:, None]
    i2 = torch.arange(0, d_model, 2, dtype=dtype, device=device)[None, :]
    angles = pos / (10000.0 ** (i2 / d_model))
    pe = torch.zeros(max_len, d_model, dtype=dtype, device=device)
    pe[:, 0::2] = torch.sin(angles)
    pe[:, 1::2] = torch.cos(angles)
    return pe
```

</details>

> 🔥 本任务用到的 PyTorch
> - `torch.arange(0, d_model, 2)`：生成 `0, 2, 4, ...`，第三个参数是步长。
> - `pe[:, 0::2]` 和 `pe[:, 1::2]`：切片步长为 2，分别选中所有偶数列和所有奇数列。
> - `(max_len, 1)` 除以 `(1, d_model // 2)`：利用广播一次算出整张角度表，不用写双层 for 循环。

---

## 2. LayerNorm：把每个位置的向量拉回同一量级

### 2.1 它在算什么

网络叠很多层以后，每层做一次矩阵乘法、再做一次加法，向量里的数字很容易越滚越大（或者越乘越小）。
**LayerNorm（层归一化）**做的事很简单：对**每个位置自己的那一行 `d_model` 个数**，减掉这一行的均值，再除以这一行的标准差：

$$\text{LN}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}}$$

其中 $\mu$ 是这一行的平均值，$\sigma^2 = \frac{1}{d}\sum_{j=1}^{d} (x_j - \mu)^2$ 是这一行的总体方差，$\varepsilon = 10^{-5}$ 用来防止分母变成 0。

归一化之后，不管原来的数字是 `[100, 200, 300]` 还是 `[0.01, 0.02, 0.03]`，出来全都是**均值 0、标准差 1**。

PyTorch 的 `nn.LayerNorm(d_model)` 在这之后还多乘了一个可学习的缩放向量 $\gamma$（初值全 1）、加了一个可学习的偏移向量 $\beta$（初值全 0）：$\gamma \odot \text{LN}(x) + \beta$。这样训练时如果模型觉得某些维度需要大一点，可以自己调回来。初始化阶段 $\gamma=1, \beta=0$，算出来的和上面的公式完全一样。

> **注意区分**：LayerNorm 沿**最后一维（`dim=-1`，一个位置内部的特征维）**做归一化，**每个位置独立算，互相不串联**。所以它完全不会泄露未来位置的信息，对因果掩码是安全的。

### ✍+🛠 任务 2：手算 + 写 `my_layer_norm`

**先手算**：对下面两行向量分别做 LayerNorm（忽略极小的 $\varepsilon = 10^{-5}$）：
- 第 0 行：`[1, 3, 5, 7]`（均值 = 4，减均值 = `[-3, -1, 1, 3]`，方差 = `(9+1+1+9)/4 = 5`，标准差 $\sqrt{5} \approx 2.236$）
- 第 1 行：`[10, 10, 20, 20]`（均值 = ?，方差 = ?，标准差 = ?，归一化结果可以心算出来！）

**再写代码**：在 `block.py` 里加上 `my_layer_norm`（4 行，用来验证你真的懂了 LayerNorm；后面 `TransformerBlock` 里直接用 `nn.LayerNorm`）：

```python
def my_layer_norm(x, eps=1e-5):
    """沿最后一维做 LayerNorm（不含可学习的 gamma/beta）"""
    # TODO:
    # 1. mean = x.mean(dim=-1, keepdim=True)
    # 2. var  = x.var(dim=-1, unbiased=False, keepdim=True)   # 注意 unbiased=False，除以 d 而不是 d-1
    # 3. return (x - mean) / torch.sqrt(var + eps)
```

**测试**（我来跑）：

```python
import torch
from torch import nn
from block import my_layer_norm

torch.set_printoptions(precision=4, sci_mode=False)
x = torch.tensor([[1.0, 3.0, 5.0, 7.0],
                  [10.0, 10.0, 20.0, 20.0]], dtype=torch.float64)
y_my = my_layer_norm(x)
y_ref = nn.LayerNorm(4, dtype=torch.float64)(x)
print("y_my =\n", y_my)
print("和 nn.LayerNorm 最大误差 =", (y_my - y_ref).abs().max().item())
```

**预期输出**：

```text
y_my =
 tensor([[-1.3416, -0.4472,  0.4472,  1.3416],
        [-1.0000, -1.0000,  1.0000,  1.0000]], dtype=torch.float64)
和 nn.LayerNorm 最大误差 = 0.0
```

<details>
<summary>卡住了再看：参考实现</summary>

```python
def my_layer_norm(x, eps=1e-5):
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, unbiased=False, keepdim=True)
    return (x - mean) / torch.sqrt(var + eps)
```

</details>

> 🔥 本任务用到的 PyTorch
> - `x.var(dim=-1, unbiased=False, keepdim=True)`：PyTorch 默认 `unbiased=True`（样本方差，除以 `d - 1`）；`nn.LayerNorm` 用的是总体方差（除以 `d`），所以要传 `unbiased=False`。
> - 和 `softmax_lastdim` 一样，全写 `dim=-1, keepdim=True`，这样不管输入是 `(n, d)` 还是 `(B, n, d)` 都能直接算。

---

## 3. FFN（逐位置前馈网络）+ 初识 `nn.Module`

### 3.1 为什么注意力后面还要接一个 FFN

把一层的两件事分开看，分工非常清楚：
- **多头注意力**：负责**跨位置交流**——把别的词的信息按权重搬过来汇总。但它做的都是线性加权求和，没有“非线性判断”。
- **FFN（Feed-Forward Network）**：负责**每个位置自己加工**——对每个位置的向量**独立**做一次两层小网络：先**扩宽**（`d_model → d_ff`，通常是 4 倍，协议里 `32 → 128`），过一次非线性激活函数 `ReLU`（负数清零、正数保留），再**压回** `d_model`（`128 → 32`）：

$$\text{FFN}(x) = \text{ReLU}(x W_1 + b_1)\, W_2 + b_2$$

所有位置共用同一组 `W_1, b_1, W_2, b_2`，位置与位置之间**完全不交流**。
直觉上：注意力相当于开会，大家交换信息；FFN 相当于散会后，每个人回到自己工位，用脑子把刚才听到的东西消化整理一遍。

> **小知识**：原论文用 `ReLU(x) = max(0, x)`（好算、直白）；现在的 GPT（比如 GPT-2）常把 `ReLU` 换成 `GELU`（一条更平滑的曲线，负数附近不那么硬切）。阶段 3 我们沿用原论文的 `nn.ReLU()`，阶段 5 想换 `nn.GELU()` 只要改一行。

### 3.2 顺带认识 `nn.Module` 和 `nn.Linear`

前两个阶段我们都是手写 `W_Q, W_K, W_V` 再传进普通函数。但到了一个完整的 Transformer 块，参数一下子有十几个矩阵和偏置向量，手动传来传去太乱了。

PyTorch 的做法是继承 `nn.Module`，**C++ 类比非常直接**：
- `__init__(self, ...)` = **构造函数**：在这里声明这个块拥有哪些子零件（比如 `self.fc1 = nn.Linear(d_model, d_ff)`）。第一行必须写 `super().__init__()`。
- `forward(self, X)` = **`operator()`**：写数据怎么依次流过这些零件。调用时直接写 `ffn(X)`，PyTorch 会自动转去执行 `forward(X)`。
- `nn.Linear(in_dim, out_dim)` = 帮你包好了权重矩阵和偏置，算的是 `X @ weight.T + bias`（注意它内部存的 `weight` 形状是 `(out_dim, in_dim)`，比手写的转置了一下）。
- 好处：只要零件挂在 `self.xxx` 上，PyTorch 会自动帮你记下所有参数——以后 `blk.parameters()` 一行就能把全部参数交给优化器训练，`blk.to("cuda")` 一行就能全部搬上显卡，`blk.eval()` 一行就能切到评估模式。

### ✍+🛠 任务 3：手算 2→4→2 的 FFN + 写 `FeedForward`

**先手算**：假设有 2 个位置，每个位置 2 维：`X = [[2, -1], [-1, 3]]`。
先把它扩宽到 4 维，再过 `ReLU`，再压回 2 维（偏置都取 0）：

- 第 1 层 `fc1` 把 `[a, b]` 变成 4 个数：`[a, -a, a + b, -b]`
  - 位置 0 `[2, -1]` → 线性输出 `[2, -2, 1, 1]` → 过 `ReLU`（负数变 0）→ `[2, 0, 1, 1]`
  - 位置 1 `[-1, 3]` → 线性输出 `[ ?, ?, ?, ? ]` → 过 `ReLU` → `[ ?, ?, ?, ? ]`
- 第 2 层 `fc2` 把这 4 个数 `[h0, h1, h2, h3]` 压回 2 个数：`[h0 + h2, h1 - h2 + h3]`
  - 位置 0 → `[2 + 1, 0 - 1 + 1]` = `[3, 0]`
  - 位置 1 → `[ ?, ? ]`

注意两点：
1. 位置 0 和位置 1 全程互不影响；
2. 如果没有中间的 `ReLU`，两层矩阵相乘 `(X W1) W2 = X (W1 W2)` 可以合并成一个矩阵，扩宽到 4 维就白扩了。正是 `ReLU` 挑出了不同组合的激活通道，才有了非线性表达能力。

**再写代码**：在 `block.py` 里加上 `FeedForward` 类：

```python
class FeedForward(nn.Module):
    """逐位置前馈网络：d_model -> d_ff -> d_model"""

    def __init__(self, d_model, d_ff, dropout=0.0):
        super().__init__()
        # TODO:
        # self.fc1 = nn.Linear(d_model, d_ff)
        # self.act = nn.ReLU()
        # self.drop = nn.Dropout(dropout)
        # self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, X):
        # TODO: fc1 -> act -> drop -> fc2
```

**测试**（我来跑，先验证你的手算）：

```python
import torch
from block import FeedForward

torch.set_printoptions(precision=4, sci_mode=False)
ffn = FeedForward(d_model=2, d_ff=4).to(torch.float64).eval()
with torch.no_grad():
    ffn.fc1.weight.copy_(torch.tensor([
        [1.0,  0.0],
        [-1.0, 0.0],
        [1.0,  1.0],
        [0.0, -1.0],
    ], dtype=torch.float64))
    ffn.fc1.bias.zero_()
    ffn.fc2.weight.copy_(torch.tensor([
        [1.0, 0.0,  1.0, 0.0],
        [0.0, 1.0, -1.0, 1.0],
    ], dtype=torch.float64))
    ffn.fc2.bias.zero_()

X2 = torch.tensor([[ 2.0, -1.0],
                   [-1.0,  3.0]], dtype=torch.float64)
with torch.no_grad():
    h = ffn.act(ffn.fc1(X2))
    out = ffn(X2)
print("隐藏层 ReLU(X W1) =\n", h)
print("FFN 输出 =\n", out)
```

**预期输出**：

```text
隐藏层 ReLU(X W1) =
 tensor([[2., 0., 1., 1.],
        [0., 1., 2., 0.]], dtype=torch.float64)
FFN 输出 =
 tensor([[ 3.,  0.],
        [ 2., -1.]], dtype=torch.float64)
```

<details>
<summary>卡住了再看：参考实现</summary>

```python
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.0):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, X):
        return self.fc2(self.drop(self.act(self.fc1(X))))
```

</details>

> 🔥 本任务用到的 PyTorch
> - `nn.Dropout(dropout)`：训练时按概率 `dropout` 随机把一部分元素置零，防止死记硬背；`eval()` 模式下什么都不做。本阶段默认 `dropout=0.0`，先留好接口给阶段 4、5 用。
> - `with torch.no_grad():`：告诉 PyTorch 这段代码只是做前向检查、不用记录求导信息，省内存，打印出来的张量也不会带 `grad_fn=<...>`。

---

## 4. 🛠 任务 4：把多头注意力装进 `MultiHeadAttention`

刚学会了 `nn.Module`，顺手把阶段 2 的多头注意力也包成一个 `nn.Module`。
核心运算**完全复用**你在 `attn.py` 里已经写好的 `split_heads`、`attention`、`merge_heads`，只是把 4 个投影矩阵换成 4 个 `nn.Linear(d_model, d_model, bias=False)`：

```text
X  ─ self.w_q ─ split_heads ─▶ Q
X_kv ─ self.w_k ─ split_heads ─▶ K
X_kv ─ self.w_v ─ split_heads ─▶ V
attention(Q, K, V, blocked)  ─▶ A, O
self.w_o(merge_heads(O))     ─▶ out
```

在 `block.py` 里加上：

```python
class MultiHeadAttention(nn.Module):
    """多头注意力模块：用 4 个 nn.Linear 包装阶段 1–2 的 attn.py 核心"""

    def __init__(self, d_model, n_heads):
        super().__init__()
        # TODO:
        # 1. assert d_model % n_heads == 0
        # 2. self.n_heads = n_heads
        # 3. 建 4 个不带 bias 的 nn.Linear(d_model, d_model, bias=False)：w_q, w_k, w_v, w_o

    def forward(self, X, blocked=None, X_kv=None):
        # TODO:
        # 1. if X_kv is None: X_kv = X
        # 2. Q = split_heads(self.w_q(X), self.n_heads)，K、V 同理（从 X_kv 来）
        # 3. _, A, O = attention(Q, K, V, blocked)
        # 4. return A, self.w_o(merge_heads(O))
```

**测试**（我来跑）：

```python
import torch
from attn import causal_blocked
from block import MultiHeadAttention
from protocol import D_MODEL, DTYPE, N_HEADS, make_batch

torch.manual_seed(0)
mha = MultiHeadAttention(d_model=D_MODEL, n_heads=N_HEADS).to(DTYPE).eval()
Xb = make_batch(2, 5)
with torch.no_grad():
    A, out = mha(Xb, blocked=causal_blocked(5))
print("A.shape =", tuple(A.shape), " out.shape =", tuple(out.shape))
print("第 0 条第 0 个头 A 的上三角最大值 =", A[0, 0].triu(diagonal=1).abs().max().item())
print("参数总数 =", sum(p.numel() for p in mha.parameters()))
```

**预期输出**：

```text
A.shape = (2, 4, 5, 5)  out.shape = (2, 5, 32)
第 0 条第 0 个头 A 的上三角最大值 = 0.0
参数总数 = 4096
```

`4096` 刚好是 `4 × 32 × 32`——4 个 `32×32` 的投影矩阵，一个不多一个不少。

<details>
<summary>卡住了再看：参考实现</summary>

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0, "d_model 必须能被 n_heads 整除"
        self.n_heads = n_heads
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

    def forward(self, X, blocked=None, X_kv=None):
        if X_kv is None:
            X_kv = X
        Q = split_heads(self.w_q(X), self.n_heads)
        K = split_heads(self.w_k(X_kv), self.n_heads)
        V = split_heads(self.w_v(X_kv), self.n_heads)
        _, A, O = attention(Q, K, V, blocked)
        return A, self.w_o(merge_heads(O))
```

</details>

---

## 5. 🛠 任务 5：残差连接 + 拼成 `TransformerBlock`

### 5.1 残差连接和 Pre-Norm

现在所有零件都在手里了，怎么串成一个 Block？
最朴素的想法是直接串联：`X → MHA → FFN → Z`。但层一多，输入 `X` 经过几十层随机矩阵变换后，早就面目全非了，梯度也很难传回去。

**残差连接（Residual Connection）**的做法极其简单：不是让子层直接输出新向量，而是把子层的输出**加回到输入上**：

```text
Y = X + MultiHeadAttention(LayerNorm(X), blocked)
Z = Y + FFN(LayerNorm(Y))
```

C++ 类比：不是 `x = f(x)` 把原值覆盖掉，而是 `x += f(x)` 在原值上做增量修改。
这样就始终留着一条畅通无阻的**主干道**：哪怕某一层刚初始化时还没学明白，输入信息也能顺着 `X + ...` 直接往后传，不至于半路丢光。
这也就是为什么阶段 2 强调多头输出必须乘 `W_O` 回到 `d_model` 维——形状和 `X` 一样，才能直接做 `X + out`。

> **Pre-Norm vs 原论文的 Post-Norm（报告里要写明）**
> - **本项目采用 Pre-Norm**（任务书要求，也是 GPT-2 / LLaMA 等现代模型的主流）：先 `LayerNorm`，再进子层，最后加残差：`Y = X + Sublayer(LN(X))`。
> - **原论文（2017）画的是 Post-Norm**：先算子层、加残差，最后再 `LayerNorm`：`Y = LN(X + Sublayer(X))`。
> 两者差别在第 7 章的 12 层对比图里一眼就能看出来：Pre-Norm 的主干道上**没有任何归一化挡路**，输入信息（以及后面的梯度）穿透得更顺。

### 🛠 任务 5：写 `TransformerBlock`

在 `block.py` 末尾加上 `TransformerBlock`（代码就 10 来行）：

```python
class TransformerBlock(nn.Module):
    """最小 Pre-Norm Transformer 块：
    Y = X + MultiHeadAttention(LayerNorm(X), blocked)
    Z = Y + FFN(LayerNorm(Y))
    """

    def __init__(self, d_model, n_heads, d_ff, dropout=0.0):
        super().__init__()
        # TODO:
        # self.ln1  = nn.LayerNorm(d_model)
        # self.attn = MultiHeadAttention(d_model, n_heads)
        # self.ln2  = nn.LayerNorm(d_model)
        # self.ffn  = FeedForward(d_model, d_ff, dropout=dropout)
        # self.drop = nn.Dropout(dropout)

    def forward(self, X, blocked=None):
        # TODO:
        # 1. A, attn_out = self.attn(self.ln1(X), blocked=blocked)
        # 2. Y = X + self.drop(attn_out)
        # 3. Z = Y + self.drop(self.ffn(self.ln2(Y)))
        # 4. return A, Z
```

**测试**（我来跑）：

```python
import torch
from attn import causal_blocked
from block import TransformerBlock, sinusoidal_pos_encoding
from protocol import D_FF, D_MODEL, DTYPE, N_HEADS, make_batch

torch.manual_seed(0)
blk = TransformerBlock(d_model=D_MODEL, n_heads=N_HEADS, d_ff=D_FF).to(DTYPE).eval()
X = make_batch(2, 8) + sinusoidal_pos_encoding(8, D_MODEL, dtype=DTYPE)
with torch.no_grad():
    A, Z = blk(X, blocked=causal_blocked(8))
print("输入 X.shape =", tuple(X.shape))
print("输出 A.shape =", tuple(A.shape), " Z.shape =", tuple(Z.shape))
print("单个 Block 参数总数 =", sum(p.numel() for p in blk.parameters()))
```

**预期输出**：

```text
输入 X.shape = (2, 8, 32)
输出 A.shape = (2, 4, 8, 8)  Z.shape = (2, 8, 32)
单个 Block 参数总数 = 12576
```

算一笔小账：这 `12,576` 个参数里，多头注意力占 `4,096`（32.6%），**FFN 占 `8,352`（66.4%，整整三分之二！）**，两个 LayerNorm 只占 `128`（1.0%）。很多时候大家只记得注意力，其实 Transformer 里大部分参数都在 FFN 里。

<details>
<summary>卡住了再看：参考实现</summary>

```python
class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, X, blocked=None):
        A, attn_out = self.attn(self.ln1(X), blocked=blocked)
        Y = X + self.drop(attn_out)
        Z = Y + self.drop(self.ffn(self.ln2(Y)))
        return A, Z
```

</details>

---

## 6. 📋 对拍、形状日志与 `eval()`（agent 做，你看结论）

你写完 `block.py` 后，我来运行 `check_block.py` 并把结果存进 `logs/stage3.txt`。
下面是用参考实现真实跑出的第 1–4 部分输出（你写对了结果会完全一样）：

```text
== 1. my_layer_norm vs nn.LayerNorm ==
输入 X：  均值范围 [1.770, 5.053]，标准差范围 [4.465, 5.832]
输出 Y：  均值绝对值最大 9.71e-17，标准差范围 [1.000000, 1.000000]
vs nn.LayerNorm：max|ΔY| = 8.88e-16  pass = True

== 2. MultiHeadAttention(nn.Module) vs nn.MultiheadAttention ==
  n  causal    max|ΔA|  max|Δout|  pass
  1   False   0.00e+00   0.00e+00  True
  1    True   0.00e+00   0.00e+00  True
  2   False   5.55e-16   9.99e-16  True
  2    True   5.55e-16   9.99e-16  True
  8   False   3.33e-16   6.66e-16  True
  8    True   2.22e-16   5.55e-16  True
全部通过

== 3. FeedForward 逐位置独立性（只改位置 3，其余位置不能变）==
输入形状 (2, 8, 32) -> 隐藏层 (2, 8, 128) -> 输出形状 (2, 8, 32)
位置 3 输出最大变化:     3.5262
其余 7 个位置最大变化:   0.00e+00  pass = True

== 4. Pre-Norm TransformerBlock 逐层形状（B=2, n=8, d_model=32, h=4, d_ff=128）==
X_tok                        (2, 8, 32)     token 向量输入
pe = sinusoidal_pos_encoding (8, 32)        位置向量，自动广播到 batch 维
X = X_tok + pe               (2, 8, 32)     加入位置信息
ln1(X)                       (2, 8, 32)     Pre-Norm：先归一化再进注意力
A (attn weights)             (2, 4, 8, 8)   4 个头，每个头 n×n
attn_out                     (2, 8, 32)     多头输出，回到 d_model
Y = X + attn_out             (2, 8, 32)     第 1 个残差连接
ln2(Y)                       (2, 8, 32)     Pre-Norm：先归一化再进 FFN
ffn_h = ReLU(fc1(ln2(Y)))    (2, 8, 128)    扩宽到 d_ff = 128
ffn_out = fc2(ffn_h)         (2, 8, 32)     压回 d_model
Z = Y + ffn_out              (2, 8, 32)     第 2 个残差连接（Block 输出）
手写逐步 vs blk(X)：max|ΔZ| = 0.00e+00  pass = True

-- 多长度形状与因果性检查（只改最后一个位置，前面位置在 causal=True 下必须不变）--
  n      out_shape     causal前缀变化        无掩码前缀变化  pass
  1     (2, 1, 32)       0.00e+00       0.00e+00  True
  2     (2, 2, 32)       0.00e+00       6.28e-01  True
  8     (2, 8, 32)       0.00e+00       1.75e-01  True
全部通过

-- dropout=0.1 时 train() 与 eval() 的区别 --
train() 连续跑两次：max|ΔZ| = 0.9831（dropout 随机清零，结果会抖）
eval()  连续跑两次：max|ΔZ| = 0.00e+00（关闭 dropout，确定可复现）
```

**看这 4 条结论就够了**：

1. **逐层形状全对齐**：除了注意力权重 `A` 是 `(2, 4, 8, 8)`、FFN 中间扩宽到 `(2, 8, 128)`，其余每一步进出都是 `(2, 8, 32)`——所以**任意多个 Block 可以直接像乐高一样一块接一块叠起来**。
2. **整块保持因果性**：加上 LayerNorm、FFN 和残差之后，开因果掩码时改动最后一个位置，前面所有位置的变化依然严格为 `0.00e+00`——因为 LayerNorm 和 FFN 都是“只看自己这一行”，不串位置。
3. **一个小插曲（也能加深对 LayerNorm 的理解）**：改最后一个位置时，不能给它所有 32 维都加同一个常数（比如 `+5.0`），因为 LayerNorm 减均值会把它**完全抵消掉**；得换一个方向不同的向量才算真的改了内容。
4. **为什么做实验要调 `eval()`**：有 dropout 时，`train()` 模式连续算两遍结果差了 `0.98`；切到 `eval()` 后误差严格 `0.00e+00`。阶段 4 做干预实验必须先 `eval()`，才不会把随机噪声当成结构差异。

---

## 7. 📖 任务 7：拿掉零件会怎样（我已跑好，你看图回答问题）

### 7.1 叠 12 层：拿掉 LayerNorm 或拿掉残差

脚本第 5 部分把 12 个随机初始化的 Block 叠在一起，用**完全相同的一批权重**，对比 4 种接法：
- **Pre-Norm（完整，本项目）**：`Y = X + Attn(LN1(X))`，`Z = Y + FFN(LN2(Y))`
- **Post-Norm（原论文顺序）**：`Y = LN1(X + Attn(X))`，`Z = LN2(Y + FFN(Y))`
- **拿掉 LayerNorm（只留残差）**：`Y = X + Attn(X)`，`Z = Y + FFN(Y)`
- **拿掉残差（只留 LayerNorm）**：`Y = Attn(LN1(X))`，`Z = FFN(LN2(Y))`

**实际输出**：

```text
== 5. 叠 12 层对比：Pre-Norm vs Post-Norm vs 拿掉 LayerNorm vs 拿掉残差 ==
变体                            第0层std    第4层std    第8层std    第12层std       第12层与X余弦
Pre-Norm（完整，本项目）             1.141     1.294     1.519      1.618         0.7280
Post-Norm（原论文顺序）             1.141     1.001     1.001      1.001         0.4482
拿掉 LayerNorm（只留残差）           1.141     1.551     2.377      3.418         0.3293
拿掉残差（只留 LayerNorm）           1.141     0.226     0.202      0.268        -0.2299
```

![叠 12 层对比图](../my_solution/outputs/figures/stage3_12layer_ln_residual_ablation.png)

看两张图就能把残差、LayerNorm 和 Pre/Post-Norm 的区别一次记住：
- **左图（数值规模 std）**：
  - 拿掉 LayerNorm（红线）一路往上冲，12 层就从 `1.14` 涨到 `3.42`（层数再多或权重稍大就会直接炸成 `inf`）；
  - Pre-Norm（蓝线）和 Post-Norm（绿线）都很稳。
- **右图（第 12 层和原始输入 `X` 的余弦相似度）**：
  - 拿掉残差（橙线）**第 1 层就断崖式掉到接近 0**，后面在 0 附近乱晃（第 12 层甚至成了 `-0.23`）——原始输入的信息第一层就被随机矩阵搅没了；
  - Pre-Norm（蓝线）第 12 层还能保住 `0.73` 的相似度，比 Post-Norm（绿线 `0.45`）更通透，因为 Post-Norm 每层都会对主干道重新做一次归一化。

### 7.2 正弦位置编码长什么样

**实际输出**：

```text
== 6. 正弦位置编码（max_len=64, d_model=32）==
形状: (64, 32)，取值范围: [-1.0000, 1.0000]
每个位置向量的模长范围: [4.0000, 4.0000]（理论值 √(d_model/2) = 4.0000）
相距 k=3 的任意两位置点积 PE[i]·PE[i+3] = 12.272398，所有 i 的最大极差 = 1.07e-14
相邻位置余弦相似度 cos(PE[0], PE[1]) = 0.9571，相距 10 步 cos(PE[0], PE[10]) = 0.6287
```

![正弦位置编码与相似度热力图](../my_solution/outputs/figures/stage3_sinusoidal_pos_encoding.png)

看两张图：
- **左图（64 个位置 × 32 维）**：左边细密红蓝条纹转得飞快（高频，区分相邻位置），右边大块条纹变得极慢（低频，区分相隔很远的位置）。
- **右图（前 32 个位置的余弦相似度）**：是一条条**平行于主对角线的斜带**！这意味着 `PE[i]` 和 `PE[j]` 有多像，**只取决于它们的相对距离 `|i - j|`**，不取决于它们在句子的开头还是结尾。上面的数字也验证了：`PE[0]·PE[3]`、`PE[1]·PE[4]`、…、`PE[60]·PE[63]` 全部等于 `12.272398`（极差只有 `1.07e-14`）。

### 两个小问题（写进笔记，见任务 8）

1. 如果把整个 Block 叠 12 层，**只保留 LayerNorm、拿掉残差**，或者**只保留残差、拿掉 LayerNorm**，分别会出什么问题？对照上面的图用一两句话说清楚。
2. 为什么说注意力和 FFN 是“一个管横着交流、一个管竖着加工”？哪个占了 Block 里的大部分参数？

---

## 8. 读论文 + 阶段 3 checkpoint

### 任务 8：读论文 §3.3 & §3.5，补笔记

- **阅读**：[Attention Is All You Need](https://arxiv.org/abs/1706.03762)
  - §3.3 *Position-wise Feed-Forward Networks*（不到半页）：核对公式 $\text{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2$，论文里 `d_model = 512, d_ff = 2048`（也是 4 倍）。
  - §3.5 *Positional Encoding*（半页）：核对正弦公式，以及作者为什么提了一句“它和可学习位置编码效果几乎一样”。
- **补笔记**（`notes/阅读笔记1-AttentionIsAllYouNeed.md`）：
  - 把“读后疑问”里标着（阶段 3）的两条补答完：
    1. 残差和 LayerNorm 各自做什么、Pre-Norm 和原论文 Post-Norm 差在哪；
    2. 正弦位置编码为什么用不同频率的 sin/cos，和可学习位置编码有什么区别。
  - 附上任务 7 的两个小问题回答。

### 阶段 3 checkpoint

- [ ] 在 `block.py` 写完任务 1–5（`sinusoidal_pos_encoding`、`my_layer_norm`、`FeedForward`、`MultiHeadAttention`、`TransformerBlock`），告诉我，我来跑测试和 `check_block.py` 生成 `logs/stage3.txt`
- [ ] 能口头顺一遍一个 Pre-Norm Block 的数据流：`X_tok + PE → LN1 → MHA → +残差 → LN2 → FFN(32→128→32) → +残差`
- [ ] 能说出 LayerNorm 沿哪一维做、FFN 为什么不破坏因果性、实验前为什么要 `eval()`
- [ ] 能对着 `stage3_ablation.png` 说出拿掉 LayerNorm 和拿掉残差分别会怎样
- [ ] 笔记补完阶段 3 的两条疑问

做完告诉我，接下来就是 **阶段 3.5（训练入门）**：用你刚写好的 `TransformerBlock`，在 CPU 上几分钟训一个玩具任务，亲眼看 loss 掉下去、注意力热力图从随机噪点长出规律！

---

## 附录：本阶段常见错误

| 现象 | 原因 | 解决 |
| --- | --- | --- |
| `my_layer_norm` 和 `nn.LayerNorm` 差了一截（比如 0.1） | `x.var(...)` 忘了传 `unbiased=False` | 传 `unbiased=False` |
| `nn.Module` 报错 `AttributeError: cannot assign module before Module.__init__() call` | `__init__` 第一行漏了 `super().__init__()` | 补上 `super().__init__()` |
| `TransformerBlock` 对拍不过，误差很大 | 写成了 Post-Norm `self.ln1(X + attn_out)` | 本项目用 Pre-Norm：`X + self.attn(self.ln1(X))` |
| `dropout > 0` 时同样输入跑两次结果不一样 | 模型还处在默认的 `train()` 模式 | 跑测试和实验前调 `blk.eval()` |
