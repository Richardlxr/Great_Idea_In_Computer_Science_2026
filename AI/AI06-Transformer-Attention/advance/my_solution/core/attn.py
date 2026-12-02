import torch


def softmax_lastdim(S):
    """沿最后一维的数值稳定 softmax（basic 的 softmax_rows 换成 dim=-1）"""
    # TODO: 减最大值（amax, keepdim=True）→ exp → 除以和（keepdim=True）
    max_vals = S.amax(dim=-1, keepdim=True)
    exp_S = (S - max_vals).exp()
    return exp_S / exp_S.sum(dim=-1, keepdim=True)


def causal_blocked(n, device=None):
    """n×n 因果掩码，True = 屏蔽：第 i 行屏蔽 j > i，保留对角线"""
    # TODO: 一行搞定，见 2.2
    return torch.triu(torch.ones(n, n, dtype=torch.bool, device=device), diagonal=1)


def attention(Q, K, V, blocked=None):
    """缩放点积注意力。Q:(..., n_q, d_k)  K:(..., n_k, d_k)  V:(..., n_k, d_v)
    blocked: 可广播到 (..., n_q, n_k) 的布尔张量，True = 屏蔽；None = 不屏蔽
    返回 S（屏蔽前的打分）、A、O"""
    # TODO:
    # 1. d_k = Q.shape[-1]
    # 2. assert：K 的最后一维 == d_k；K 和 V 的倒数第二维（键的个数）相同
    # 3. S = Q @ K.transpose(-2, -1) / d_k ** 0.5
    # 4. 有 blocked 就 masked_fill 成 -inf（存到新变量，S 本身保留屏蔽前的值）
    # 5. A = softmax_lastdim(...)，O = A @ V
    # 6. return S, A, O
    d_k = Q.shape[-1]
    assert K.shape[-1] == d_k, "K 的最后一维必须等于 Q 的最后一维"
    assert K.shape[-2] == V.shape[-2], "K 和 V 的倒数第二维（键的个数）必须相同"
    S = Q @ K.transpose(-2, -1) / d_k**0.5
    if blocked is not None:
        S_masked = S.masked_fill(blocked, float("-inf"))
    else:
        S_masked = S
    A = softmax_lastdim(S_masked)
    O = A @ V
    return S, A, O


def split_heads(X, n_heads):
    """(..., n, d_model) -> (..., n_heads, n, d_head)"""
    # TODO:
    # 1. *batch, n, d_model = X.shape      （*batch 收走前面所有维度，可能为空）
    # 2. assert d_model 能被 n_heads 整除；d_head = d_model // n_heads
    # 3. reshape 成 (*batch, n, n_heads, d_head)，再 transpose(-3, -2)
    *batch, n, d_model = X.shape
    assert d_model % n_heads == 0, "d_model 必须能被 n_heads 整除"
    d_head = d_model // n_heads
    X_reshaped = X.reshape(*batch, n, n_heads, d_head)
    return X_reshaped.transpose(-3, -2)


def merge_heads(H):
    """(..., n_heads, n, d_head) -> (..., n, n_heads * d_head)，split_heads 的逆操作"""
    # TODO: 先 transpose(-3, -2) 换回 (..., n, h, d_head)，再 reshape 把最后两维合并
    H_transposed = H.transpose(-3, -2)
    *batch, n, h, d_head = H_transposed.shape
    return H_transposed.reshape(*batch, n, h * d_head)


def multi_head_attention(X, W_Q, W_K, W_V, W_O, n_heads, blocked=None, X_kv=None):
    """多头注意力。
    X: (..., n_q, d_model)；X_kv: (..., n_k, d_model)，为 None 时表示自注意力（X_kv = X）。
    W_*: (d_model, d_model)。blocked 可广播到 (..., n_heads, n_q, n_k)，True = 屏蔽。
    返回注意力权重 A: (..., n_heads, n_q, n_k) 和混合输出 out: (..., n_q, d_model)。
    """
    if X_kv is None:
        X_kv = X
    Q = split_heads(X @ W_Q, n_heads)      # 投影并切成 n_heads 个头
    K = split_heads(X_kv @ W_K, n_heads)
    V = split_heads(X_kv @ W_V, n_heads)
    _, A, O = attention(Q, K, V, blocked)  # 各头并行算缩放点积注意力
    return A, merge_heads(O) @ W_O         # 拼回 d_model 维再经 W_O 混合各头信息


def padding_blocked(key_pad):
    """把补齐标记 key_pad: (B, n_k)（True = 补齐位）扩成 (B, 1, 1, n_k)，
    以便广播到注意力分数矩阵 (B, h, n_q, n_k) 的列上，让所有位置都不看补齐位。
    """
    return key_pad[:, None, None, :]

