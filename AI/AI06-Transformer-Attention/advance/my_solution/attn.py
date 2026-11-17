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
