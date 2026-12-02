"""阶段 2 对拍：多头注意力（core/attn.py 的 split_heads / merge_heads / padding_blocked / multi_head_attention）

运行（在 AI06-Transformer-Attention 目录下）：
    uv run python advance/my_solution/scripts/check_multi_head.py | tee advance/my_solution/outputs/logs/stage2.txt

五部分：
1. 形状表：每一步的张量形状
2. 多头（一次算完） vs 逐头循环（每个头单独调阶段 1 的单头 attention）
3. vs F.scaled_dot_product_attention（掩码 True = 可以看，要取反）
4. vs nn.MultiheadAttention（掩码 True = 屏蔽，和我们一样；权重要转置）
5. padding 掩码：右侧补齐 vs 左侧补齐
最后画 4 个头的热力图，并和"单头"、"复制同一组权重的 4 个头"对比。
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from torch import nn  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]  # advance/my_solution
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.attn import (  # noqa: E402
    attention,
    causal_blocked,
    merge_heads,
    multi_head_attention,
    padding_blocked,
    split_heads,
)
from core.protocol import (  # noqa: E402
    D_HEAD,
    D_MODEL,
    DTYPE,
    LENGTHS,
    N_HEADS,
    TOL,
    make_batch,
    make_mha_weights,
)

B = 2
FIG_PATH = ROOT / "outputs" / "figures" / "stage2_multi_head_attention_heatmaps.png"


def max_err(a, b):
    return (a - b).abs().max().item()


def mask_for(n, causal):
    return causal_blocked(n) if causal else None


# ---------------------------------------------------------------- 1. 形状表
def shape_table():
    n = 8
    print(f"== 1. 形状表（B={B}, n={n}, d_model={D_MODEL}, h={N_HEADS}, d_head={D_HEAD}）==")
    W_Q, W_K, W_V, W_O = make_mha_weights()
    X = make_batch(B, n)
    Q_all = X @ W_Q
    Q = split_heads(Q_all, N_HEADS)
    K = split_heads(X @ W_K, N_HEADS)
    V = split_heads(X @ W_V, N_HEADS)
    blocked = causal_blocked(n)
    S, A, O = attention(Q, K, V, blocked)
    M = merge_heads(O)
    out = M @ W_O
    rows = [
        ("X", X, "输入"),
        ("X @ W_Q", Q_all, "4 个头的 Q 并排放在最后一维"),
        ("Q = split_heads(X @ W_Q)", Q, "K、V 同形"),
        ("S = Q Kᵀ / √d_head", S, "每个头一张 n×n 打分表"),
        ("blocked = causal_blocked(n)", blocked, "自动广播到 (B, h, n, n)"),
        ("A = softmax(S)", A, ""),
        ("O = A V", O, "每个头各自的输出"),
        ("merge_heads(O)", M, "4 个头拼回 d_model"),
        ("out = merge_heads(O) @ W_O", out, "和 X 同形，阶段 3 才能做残差 X + out"),
    ]
    for name, t, note in rows:
        print(f"{name:<28} {str(tuple(t.shape)):<14} {note}")
    print()


# ---------------------------------------------------------------- 2. 逐头循环
def loop_reference(X, Ws, blocked):
    """不用 split_heads：第 h 个头直接取 W 的第 h 段列，调阶段 1 的单头 attention"""
    W_Q, W_K, W_V, W_O = Ws
    As, Os = [], []
    for h in range(N_HEADS):
        cols = slice(h * D_HEAD, (h + 1) * D_HEAD)
        _, A_h, O_h = attention(X @ W_Q[:, cols], X @ W_K[:, cols], X @ W_V[:, cols], blocked)
        As.append(A_h)
        Os.append(O_h)
    return torch.stack(As, dim=-3), torch.cat(Os, dim=-1) @ W_O


def compare_with_loop():
    print("== 2. 多头（一次算完） vs 逐头循环（阶段 1 的单头 × 4）==")
    print(f"{'n':>3} {'causal':>7} {'max|ΔA|':>10} {'max|Δout|':>10}  pass")
    Ws = make_mha_weights()
    ok_all = True
    for n in LENGTHS:
        for causal in (False, True):
            X = make_batch(B, n)
            blocked = mask_for(n, causal)
            A, out = multi_head_attention(X, *Ws, N_HEADS, blocked)
            A_ref, out_ref = loop_reference(X, Ws, blocked)
            eA, eO = max_err(A, A_ref), max_err(out, out_ref)
            ok = eA < TOL and eO < TOL
            ok_all &= ok
            print(f"{n:>3} {str(causal):>7} {eA:10.2e} {eO:10.2e}  {ok}")
    print("全部通过" if ok_all else "有失败！")
    print()


# ---------------------------------------------------------------- 3. SDPA
def compare_with_sdpa():
    print("== 3. 单头核心 attention（加了 B、h 两维） vs F.scaled_dot_product_attention ==")
    print("   注意：SDPA 的布尔掩码 True = 可以看，所以传 ~blocked")
    print(f"{'n':>3} {'causal':>7} {'max|ΔO|':>10}  pass")
    W_Q, W_K, W_V, _ = make_mha_weights()
    ok_all = True
    for n in LENGTHS:
        for causal in (False, True):
            X = make_batch(B, n)
            Q, K, V = (split_heads(X @ W, N_HEADS) for W in (W_Q, W_K, W_V))
            blocked = mask_for(n, causal)
            _, _, O = attention(Q, K, V, blocked)
            allowed = None if blocked is None else ~blocked
            O_ref = F.scaled_dot_product_attention(Q, K, V, attn_mask=allowed, dropout_p=0.0)
            e = max_err(O, O_ref)
            ok = e < TOL
            ok_all &= ok
            print(f"{n:>3} {str(causal):>7} {e:10.2e}  {ok}")
    print("全部通过" if ok_all else "有失败！")
    print()


# ---------------------------------------------------------------- 4. nn.MultiheadAttention
def make_torch_mha(Ws):
    """把我们的 W 装进 nn.MultiheadAttention。
    nn.Linear 存的是转置：y = x @ weight.T，所以 weight = W.T；Q/K/V 三块竖着拼成 in_proj_weight"""
    W_Q, W_K, W_V, W_O = Ws
    mha = nn.MultiheadAttention(
        D_MODEL, N_HEADS, dropout=0.0, bias=False, batch_first=True, dtype=DTYPE
    )
    with torch.no_grad():
        mha.in_proj_weight.copy_(
            torch.cat([W.transpose(-2, -1) for W in (W_Q, W_K, W_V)], dim=0)
        )
        mha.out_proj.weight.copy_(W_O.transpose(-2, -1))
    return mha.eval()


def compare_with_nn_mha():
    print("== 4. multi_head_attention vs nn.MultiheadAttention ==")
    print("   注意：nn.MultiheadAttention 的 attn_mask True = 屏蔽，和我们的 blocked 一样")
    print(f"{'n':>3} {'causal':>7} {'max|ΔA|':>10} {'max|Δout|':>10}  pass")
    Ws = make_mha_weights()
    mha = make_torch_mha(Ws)
    ok_all = True
    for n in LENGTHS:
        for causal in (False, True):
            X = make_batch(B, n)
            blocked = mask_for(n, causal)
            A, out = multi_head_attention(X, *Ws, N_HEADS, blocked)
            with torch.no_grad():
                out_ref, A_ref = mha(
                    X, X, X, attn_mask=blocked, need_weights=True, average_attn_weights=False
                )
            eA, eO = max_err(A, A_ref), max_err(out, out_ref)
            ok = eA < TOL and eO < TOL
            ok_all &= ok
            print(f"{n:>3} {str(causal):>7} {eA:10.2e} {eO:10.2e}  {ok}")
    print("全部通过" if ok_all else "有失败！")
    print()


# ---------------------------------------------------------------- 5. padding
def padding_demo():
    n = 8
    lengths = torch.tensor([8, 5])
    print(f"== 5. padding 掩码：B={B}, n={n}，第 0 条真实长度 8，第 1 条真实长度 5 ==")
    Ws = make_mha_weights()
    X = make_batch(B, n)
    pos = torch.arange(n)

    # 右侧补齐：真实内容在前，补齐位在后
    key_pad = pos[None, :] >= lengths[:, None]  # (B, n)，True = 补齐位
    print("右侧补齐 key_pad[1] =", key_pad[1].int().tolist())
    blocked = causal_blocked(n) | padding_blocked(key_pad)
    print("blocked = causal | padding 的形状:", tuple(blocked.shape))
    A, out = multi_head_attention(X, *Ws, N_HEADS, blocked)
    print("第 1 条：所有头、所有行落在补齐位上的最大权重:", A[1, :, :, 5:].abs().max().item())
    print("A 里 nan 的个数:", torch.isnan(A).sum().item())
    mha = make_torch_mha(Ws)
    with torch.no_grad():
        out_ref, A_ref = mha(
            X, X, X,
            attn_mask=causal_blocked(n),
            key_padding_mask=key_pad,
            need_weights=True,
            average_attn_weights=False,
        )
    print(f"vs nn.MultiheadAttention(key_padding_mask)：max|ΔA| = {max_err(A, A_ref):.2e}，"
          f"max|Δout| = {max_err(out, out_ref):.2e}")

    # 左侧补齐：补齐位在前，真实内容在后
    key_pad_left = pos[None, :] < (n - lengths)[:, None]
    print("左侧补齐 key_pad[1] =", key_pad_left[1].int().tolist())
    blocked_left = causal_blocked(n) | padding_blocked(key_pad_left)
    A_left, _ = multi_head_attention(X, *Ws, N_HEADS, blocked_left)
    nan_rows = torch.isnan(A_left).any(dim=-1)  # (B, h, n)
    print("左侧补齐 + 因果：出现 nan 的行（第 1 条、第 0 个头）:",
          nan_rows[1, 0].nonzero().flatten().tolist())
    print()


# ---------------------------------------------------------------- 6. 热力图
def heads_figure():
    n = 8
    print("== 6. 拿掉多头会怎样：同一个 X（第 0 条，n=8，无掩码）==")
    W_Q, W_K, W_V, W_O = make_mha_weights()
    X = make_batch(B, n)[0]

    A4, _ = multi_head_attention(X, W_Q, W_K, W_V, W_O, N_HEADS)  # (h, n, n)
    A1, _ = multi_head_attention(X, W_Q, W_K, W_V, W_O, 1)  # (1, n, n)，一个 d_head=32 的头

    # 4 个头都复制第 0 个头的那段列：参数量一样，但 4 组投影完全相同
    copy = lambda W: W[:, :D_HEAD].repeat(1, N_HEADS)  # noqa: E731
    A_copy, _ = multi_head_attention(X, copy(W_Q), copy(W_K), copy(W_V), W_O, N_HEADS)

    def max_pair_diff(A):
        return max(max_err(A[i], A[j]) for i in range(len(A)) for j in range(i + 1, len(A)))

    print(f"4 个不同的头：两两之间 A 的最大差异     = {max_pair_diff(A4):.3f}")
    print(f"复制同一组权重的 4 个头：两两最大差异   = {max_pair_diff(A_copy):.3f}")
    for h in range(N_HEADS):
        print(f"头 {h}：每个位置最看重的位置 argmax =", A4[h].argmax(dim=-1).tolist())
    print("单头(d_head=32)：argmax              =", A1[0].argmax(dim=-1).tolist())

    cmap = LinearSegmentedColormap.from_list(
        "blue_seq", ["#ffffff", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
    )
    panels = [(f"头 {h}（d_head={D_HEAD}）", A4[h]) for h in range(N_HEADS)]
    panels.append((f"单头（d_head={D_MODEL}）", A1[0]))
    plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Noto Sans CJK SC", "DejaVu Sans"]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.1 * len(panels), 3.4), layout="constrained")
    for ax, (title, A) in zip(axes, panels):
        im = ax.imshow(A.numpy(), cmap=cmap, vmin=0, vmax=1)
        ax.set_title(title, fontsize=11)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.tick_params(labelsize=8, length=0)
        ax.set_xlabel("键位置 j（被看的）", fontsize=9)
    axes[0].set_ylabel("查询位置 i（在看的）", fontsize=9)
    fig.colorbar(im, ax=axes, shrink=0.8, label="注意力权重 A[i, j]")
    fig.suptitle("同一句输入、随机权重：4 个头各有一张注意力图（随机权重只说明运算，不代表语言理解）",
                 fontsize=11)
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PATH, dpi=150)
    print("热力图已保存:", FIG_PATH.relative_to(Path.cwd()) if FIG_PATH.is_relative_to(Path.cwd()) else FIG_PATH)
    print()


def run():
    torch.set_printoptions(precision=4, sci_mode=False)
    shape_table()
    compare_with_loop()
    compare_with_sdpa()
    compare_with_nn_mha()
    padding_demo()
    heads_figure()


if __name__ == "__main__":
    run()
