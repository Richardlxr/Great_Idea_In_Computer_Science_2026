"""阶段 3：最小 Pre-Norm Transformer 块（位置编码 + LayerNorm + 多头注意力 + FFN + 残差）

整体数据流（单层 Pre-Norm Block）：
    X = X_tok + 位置编码                             # 给每个词加上“我在第几位”的信号
    Y = X + MultiHeadAttention(LayerNorm(X), mask)   # ① 跨位置交流（开会）+ 残差主干道
    Z = Y + FeedForward(LayerNorm(Y))                # ② 每个位置各自消化加工 + 残差主干道
"""

import torch
from torch import nn

from .attn import attention, merge_heads, split_heads


def sinusoidal_pos_encoding(max_len, d_model, dtype=None, device=None):
    """正弦位置编码，返回形状 (max_len, d_model)。

    原理：用不同频率的 sin / cos 给每个位置编一个唯一“读数”：
    - 靠左的维度频率高（像秒针），相邻位置变化明显；
    - 靠右的维度频率低（像时针），刻画长距离位置；
    - 每个位置模长固定为 sqrt(d_model / 2)，且两位置点积只取决于相对距离 |i - j|。
    """
    assert d_model % 2 == 0, "d_model must be even"
    if dtype is None:
        dtype = torch.get_default_dtype()
    pos = torch.arange(max_len, dtype=dtype, device=device)[:, None]  # (max_len, 1)：位置索引 0, 1, ...
    i2 = torch.arange(0, d_model, 2, dtype=dtype, device=device)[None, :]  # (1, d_model // 2)：偶数列 0, 2, 4, ...
    angles = pos / (10000.0 ** (i2 / d_model))  # 广播成 (max_len, d_model // 2) 的角度表
    pe = torch.zeros(max_len, d_model, dtype=dtype, device=device)
    pe[:, 0::2] = torch.sin(angles)  # 偶数列填 sin
    pe[:, 1::2] = torch.cos(angles)  # 奇数列填 cos
    return pe


def my_layer_norm(x, eps=1e-5):
    """手写 LayerNorm（不含可学习缩放/偏移），用于和 nn.LayerNorm 对拍。

    沿最后一维（每个位置自己的 d_model 个特征）减去均值、除以标准差，
    把每个位置的向量拉回均值 0、方差 1，防止多层叠加后数值爆炸或进入 softmax 时饱和。
    """
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, unbiased=False, keepdim=True)  # 总体方差（除以 d），与 nn.LayerNorm 一致
    return (x - mean) / torch.sqrt(var + eps)


class MultiHeadAttention(nn.Module):
    """多头注意力模块（负责“跨位置交流”）。

    把 d_model 维切成 n_heads 个小头，每个头独立算缩放点积注意力，再拼回 d_model 并乘 W_O 混合。
    - 输入：X (..., n_q, d_model)，可选掩码 blocked（True=屏蔽），可选 X_kv（用于交叉注意力）
    - 输出：注意力权重 A (..., n_heads, n_q, n_k) 和输出 out (..., n_q, d_model)
    """

    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        # 4 个投影矩阵：把所有头的投影并排放在一个 (d_model, d_model) 线性层里一次算完
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)  # 把各头拼接后的结果混合起来

    def forward(self, X, blocked=None, X_kv=None):
        if X_kv is None:
            X_kv = X  # 默认自注意力：Q、K、V 都来自同一句话
        Q = split_heads(self.w_q(X), self.n_heads)  # (..., n_heads, n_q, d_head)
        K = split_heads(self.w_k(X_kv), self.n_heads)  # (..., n_heads, n_k, d_head)
        V = split_heads(self.w_v(X_kv), self.n_heads)  # (..., n_heads, n_k, d_head)
        _, A, O = attention(Q, K, V, blocked)  # 核心注意力（阶段 1 的实现）
        return A, self.w_o(merge_heads(O))  # 拼回 (..., n_q, d_model) 再经 W_O 混合


class FeedForward(nn.Module):
    """逐位置前馈网络（负责“每个位置各自消化加工”）。

    所有位置共用同一组参数，位置之间互不串联（因此不会破坏因果性）：
        d_model -> d_ff (先扩宽 4 倍) -> ReLU (非线性筛选) -> d_model (压回原维)
    注：单个 TransformerBlock 里约 2/3 的参数都在这里。
    """

    def __init__(self, d_model, d_ff, dropout=0.0):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, X):
        return self.fc2(self.drop(self.act(self.fc1(X))))


class TransformerBlock(nn.Module):
    """最小 Pre-Norm Transformer 块（本项目的核心积木，可以一块接一块叠起来）。

    Pre-Norm 顺序（先归一化再进子层，残差主干道上没有归一化挡路）：
        Y = X + drop(MultiHeadAttention(ln1(X), blocked))
        Z = Y + drop(FeedForward(ln2(Y)))
    注：2017 原论文是 Post-Norm：LN(X + Sublayer(X))；现代 GPT / LLaMA 普遍用 Pre-Norm。
    """

    def __init__(self, d_model, n_heads, d_ff, dropout=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)  # 注意力前的归一化
        self.attn = MultiHeadAttention(d_model, n_heads)  # 跨位置交流
        self.ln2 = nn.LayerNorm(d_model)  # FFN 前的归一化
        self.ffn = FeedForward(d_model, d_ff, dropout=dropout)  # 逐位置加工
        self.drop = nn.Dropout(dropout)  # 训练时防过拟合，eval() 时自动关闭

    def forward(self, X, blocked=None):
        # 第一段：先归一化 -> 多头注意力 -> 残差加回原输入 X
        A, attn_out = self.attn(self.ln1(X), blocked=blocked)
        Y = X + self.drop(attn_out)

        # 第二段：先归一化 -> 逐位置 FFN -> 残差加回 Y
        Z = Y + self.drop(self.ffn(self.ln2(Y)))
        return A, Z
