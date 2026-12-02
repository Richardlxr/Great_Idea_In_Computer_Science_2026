"""阶段 3 对拍与检查：位置编码、LayerNorm、FFN、残差与最小 Pre-Norm Transformer 块（core/block.py）

运行（在 AI06-Transformer-Attention 目录下）：
    uv run python advance/my_solution/scripts/check_block.py | tee advance/my_solution/outputs/logs/stage3.txt

六部分：
1. my_layer_norm vs nn.LayerNorm 对拍 + 均值/方差检查
2. MultiHeadAttention(nn.Module) vs nn.MultiheadAttention 对拍
3. FeedForward 逐位置独立性检查（只改位置 3，其余位置输出误差为 0）
4. Pre-Norm TransformerBlock 逐层形状日志、因果性检查（n=1,2,8）与 train()/eval() 对比
5. 叠 12 层对比：完整 Pre-Norm vs Post-Norm vs 拿掉 LayerNorm vs 拿掉残差
6. 正弦位置编码检查 + 画图（stage3_sinusoidal_pos_encoding.png、stage3_12layer_ln_residual_ablation.png）
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]  # advance/my_solution
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.attn import causal_blocked  # noqa: E402
from core.block import (  # noqa: E402
    FeedForward,
    MultiHeadAttention,
    TransformerBlock,
    my_layer_norm,
    sinusoidal_pos_encoding,
)
from core.protocol import (  # noqa: E402
    D_FF,
    D_HEAD,
    D_MODEL,
    DTYPE,
    LENGTHS,
    N_HEADS,
    SEED_W,
    TOL,
    make_batch,
    make_mha_weights,
)

B = 2
FIG_DIR = ROOT / "outputs" / "figures"
FIG_PE = FIG_DIR / "stage3_sinusoidal_pos_encoding.png"
FIG_ABLATION = FIG_DIR / "stage3_12layer_ln_residual_ablation.png"


def max_err(a, b):
    return (a - b).abs().max().item()


def mask_for(n, causal):
    return causal_blocked(n) if causal else None


def make_block(seed=SEED_W, dropout=0.0):
    """固定种子初始化一个 float64 的 TransformerBlock，并设为 eval()"""
    torch.manual_seed(seed)
    blk = TransformerBlock(D_MODEL, N_HEADS, D_FF, dropout=dropout).to(DTYPE)
    return blk.eval()


# ---------------------------------------------------------------- 1. LayerNorm
def check_layer_norm():
    print("== 1. my_layer_norm vs nn.LayerNorm ==")
    X = make_batch(B, 8) * 5.0 + 3.0  # 故意放大并平移，看归一化效果
    ln = nn.LayerNorm(D_MODEL, dtype=DTYPE).eval()
    Y_my = my_layer_norm(X)
    with torch.no_grad():
        Y_ref = ln(X)
    err = max_err(Y_my, Y_ref)
    print(f"输入 X：  均值范围 [{X.mean(dim=-1).min():.3f}, {X.mean(dim=-1).max():.3f}]，"
          f"标准差范围 [{X.std(dim=-1, unbiased=False).min():.3f}, {X.std(dim=-1, unbiased=False).max():.3f}]")
    print(f"输出 Y：  均值绝对值最大 {Y_my.mean(dim=-1).abs().max():.2e}，"
          f"标准差范围 [{Y_my.std(dim=-1, unbiased=False).min():.6f}, {Y_my.std(dim=-1, unbiased=False).max():.6f}]")
    print(f"vs nn.LayerNorm：max|ΔY| = {err:.2e}  pass = {err < TOL}")
    print()


# ---------------------------------------------------------------- 2. MultiHeadAttention 模块
def check_mha_module():
    print("== 2. MultiHeadAttention(nn.Module) vs nn.MultiheadAttention ==")
    print(f"{'n':>3} {'causal':>7} {'max|ΔA|':>10} {'max|Δout|':>10}  pass")
    W_Q, W_K, W_V, W_O = make_mha_weights()

    my_mha = MultiHeadAttention(D_MODEL, N_HEADS).to(DTYPE).eval()
    ref_mha = nn.MultiheadAttention(
        D_MODEL, N_HEADS, dropout=0.0, bias=False, batch_first=True, dtype=DTYPE
    ).eval()
    with torch.no_grad():
        # nn.Linear 存的是转置 (out_features, in_features)
        my_mha.w_q.weight.copy_(W_Q.T)
        my_mha.w_k.weight.copy_(W_K.T)
        my_mha.w_v.weight.copy_(W_V.T)
        my_mha.w_o.weight.copy_(W_O.T)
        ref_mha.in_proj_weight.copy_(torch.cat([W_Q.T, W_K.T, W_V.T], dim=0))
        ref_mha.out_proj.weight.copy_(W_O.T)

    ok_all = True
    for n in LENGTHS:
        for causal in (False, True):
            X = make_batch(B, n)
            blocked = mask_for(n, causal)
            with torch.no_grad():
                A, out = my_mha(X, blocked=blocked)
                out_ref, A_ref = ref_mha(
                    X, X, X, attn_mask=blocked, need_weights=True, average_attn_weights=False
                )
            eA, eO = max_err(A, A_ref), max_err(out, out_ref)
            ok = eA < TOL and eO < TOL
            ok_all &= ok
            print(f"{n:>3} {str(causal):>7} {eA:10.2e} {eO:10.2e}  {ok}")
    print("全部通过" if ok_all else "有失败！")
    print()


# ---------------------------------------------------------------- 3. FFN 逐位置独立性
def check_ffn_positionwise():
    print("== 3. FeedForward 逐位置独立性（只改位置 3，其余位置不能变）==")
    torch.manual_seed(SEED_W)
    ffn = FeedForward(D_MODEL, D_FF, dropout=0.0).to(DTYPE).eval()
    X = make_batch(B, 8)
    X_mod = X.clone()
    X_mod[:, 3, :] += 10.0  # 只大幅改动位置 3

    with torch.no_grad():
        Y = ffn(X)
        Y_mod = ffn(X_mod)

    diff_per_pos = (Y - Y_mod).abs().max(dim=0).values.max(dim=-1).values  # (n,)
    other_max = torch.cat([diff_per_pos[:3], diff_per_pos[4:]]).max().item()
    pos3_diff = diff_per_pos[3].item()
    print(f"输入形状 {tuple(X.shape)} -> 隐藏层 ({B}, 8, {D_FF}) -> 输出形状 {tuple(Y.shape)}")
    print(f"位置 3 输出最大变化:     {pos3_diff:.4f}")
    print(f"其余 7 个位置最大变化:   {other_max:.2e}  pass = {other_max == 0.0}")
    print()


# ---------------------------------------------------------------- 4. Pre-Norm Block 形状表、因果性与 eval()
def check_block_shapes_and_causality():
    n = 8
    print(f"== 4. Pre-Norm TransformerBlock 逐层形状（B={B}, n={n}, d_model={D_MODEL}, h={N_HEADS}, d_ff={D_FF}）==")
    blk = make_block(SEED_W, dropout=0.0)
    X_tok = make_batch(B, n)
    pe = sinusoidal_pos_encoding(n, D_MODEL, dtype=DTYPE)  # (n, d_model)
    X = X_tok + pe  # 广播加到每个 batch

    with torch.no_grad():
        ln1_x = blk.ln1(X)
        blocked = causal_blocked(n)
        A, attn_out = blk.attn(ln1_x, blocked=blocked)
        Y = X + attn_out
        ln2_y = blk.ln2(Y)
        ffn_h = blk.ffn.act(blk.ffn.fc1(ln2_y))
        ffn_out = blk.ffn.fc2(ffn_h)
        Z = Y + ffn_out
        A_blk, Z_blk = blk(X, blocked=blocked)

    rows = [
        ("X_tok", X_tok, "token 向量输入"),
        ("pe = sinusoidal_pos_encoding", pe, "位置向量，自动广播到 batch 维"),
        ("X = X_tok + pe", X, "加入位置信息"),
        ("ln1(X)", ln1_x, "Pre-Norm：先归一化再进注意力"),
        ("A (attn weights)", A, f"{N_HEADS} 个头，每个头 n×n"),
        ("attn_out", attn_out, "多头输出，回到 d_model"),
        ("Y = X + attn_out", Y, "第 1 个残差连接"),
        ("ln2(Y)", ln2_y, "Pre-Norm：先归一化再进 FFN"),
        ("ffn_h = ReLU(fc1(ln2(Y)))", ffn_h, f"扩宽到 d_ff = {D_FF}"),
        ("ffn_out = fc2(ffn_h)", ffn_out, "压回 d_model"),
        ("Z = Y + ffn_out", Z, "第 2 个残差连接（Block 输出）"),
    ]
    for name, t, note in rows:
        print(f"{name:<28} {str(tuple(t.shape)):<14} {note}")
    print(f"手写逐步 vs blk(X)：max|ΔZ| = {max_err(Z, Z_blk):.2e}  pass = {max_err(Z, Z_blk) < TOL}")

    print("\n-- 多长度形状与因果性检查（只改最后一个位置，前面位置在 causal=True 下必须不变）--")
    print(f"{'n':>3} {'out_shape':>14} {'causal前缀变化':>14} {'无掩码前缀变化':>14}  pass")
    ok_all = True
    for length in LENGTHS:
        X_len = make_batch(B, length) + sinusoidal_pos_encoding(length, D_MODEL, dtype=DTYPE)
        X_future = X_len.clone()
        # 注意不能所有维加同一个常数（LayerNorm 会减均值把它抵消掉），直接换成另一组向量
        X_future[:, -1, :] = make_batch(B, 1, seed=99)[:, 0, :]
        with torch.no_grad():
            _, Z_c1 = blk(X_len, blocked=causal_blocked(length))
            _, Z_c2 = blk(X_future, blocked=causal_blocked(length))
            _, Z_u1 = blk(X_len, blocked=None)
            _, Z_u2 = blk(X_future, blocked=None)
        if length == 1:
            e_c, e_u = 0.0, 0.0
            ok = tuple(Z_c1.shape) == (B, length, D_MODEL)
        else:
            e_c = max_err(Z_c1[:, :-1, :], Z_c2[:, :-1, :])
            e_u = max_err(Z_u1[:, :-1, :], Z_u2[:, :-1, :])
            ok = (e_c < TOL) and (e_u > 1e-3)
        ok_all &= ok
        print(f"{length:>3} {str(tuple(Z_c1.shape)):>14} {e_c:14.2e} {e_u:14.2e}  {ok}")
    print("全部通过" if ok_all else "有失败！")

    print("\n-- dropout=0.1 时 train() 与 eval() 的区别 --")
    blk_drop = make_block(SEED_W, dropout=0.1)
    blk_drop.train()
    torch.manual_seed(10)
    _, Z_t1 = blk_drop(X, blocked=causal_blocked(n))
    _, Z_t2 = blk_drop(X, blocked=causal_blocked(n))
    blk_drop.eval()
    with torch.no_grad():
        _, Z_e1 = blk_drop(X, blocked=causal_blocked(n))
        _, Z_e2 = blk_drop(X, blocked=causal_blocked(n))
    print(f"train() 连续跑两次：max|ΔZ| = {max_err(Z_t1, Z_t2):.4f}（dropout 随机清零，结果会抖）")
    print(f"eval()  连续跑两次：max|ΔZ| = {max_err(Z_e1, Z_e2):.2e}（关闭 dropout，确定可复现）")
    print()


# ---------------------------------------------------------------- 5. 叠 12 层：拿掉零件会怎样
def run_stack(blocks, X, blocked, mode):
    """用同一批 12 个 Block 的权重，按不同连接方式跑一遍，记录每层的标准差和与输入 X 的余弦相似度。
    mode:
      - pre_norm:    Y = X + Attn(LN1(X)),  Z = Y + FFN(LN2(Y))
      - post_norm:   Y = LN1(X + Attn(X)),  Z = LN2(Y + FFN(Y))
      - no_ln:       Y = X + Attn(X),       Z = Y + FFN(Y)
      - no_residual: Y = Attn(LN1(X)),      Z = FFN(LN2(Y))
    """
    h = X
    stds = [h.std().item()]
    cos_to_x = [1.0]
    with torch.no_grad():
        for blk in blocks:
            if mode == "pre_norm":
                _, h = blk(h, blocked=blocked)
            elif mode == "post_norm":
                _, a = blk.attn(h, blocked=blocked)
                y = blk.ln1(h + a)
                h = blk.ln2(y + blk.ffn(y))
            elif mode == "no_ln":
                _, a = blk.attn(h, blocked=blocked)
                y = h + a
                h = y + blk.ffn(y)
            elif mode == "no_residual":
                _, a = blk.attn(blk.ln1(h), blocked=blocked)
                h = blk.ffn(blk.ln2(a))
            else:
                raise ValueError(mode)
            stds.append(h.std().item())
            cos = F.cosine_similarity(h.reshape(-1, D_MODEL), X.reshape(-1, D_MODEL), dim=-1).mean().item()
            cos_to_x.append(cos)
    return stds, cos_to_x


def check_ablation_and_plot():
    n_layers = 12
    n = 8
    print(f"== 5. 叠 {n_layers} 层对比：Pre-Norm vs Post-Norm vs 拿掉 LayerNorm vs 拿掉残差 ==")
    blocks = [make_block(SEED_W + i, dropout=0.0) for i in range(n_layers)]
    X = make_batch(B, n) + sinusoidal_pos_encoding(n, D_MODEL, dtype=DTYPE)
    blocked = causal_blocked(n)

    modes = [
        ("pre_norm", "Pre-Norm（完整，本项目）"),
        ("post_norm", "Post-Norm（原论文顺序）"),
        ("no_ln", "拿掉 LayerNorm（只留残差）"),
        ("no_residual", "拿掉残差（只留 LayerNorm）"),
    ]
    results = {}
    print(f"{'变体':<26} {'第0层std':>9} {'第4层std':>9} {'第8层std':>9} {'第12层std':>10} {'第12层与X余弦':>14}")
    for key, label in modes:
        stds, cos = run_stack(blocks, X, blocked, key)
        results[key] = (label, stds, cos)
        print(f"{label:<24} {stds[0]:9.3f} {stds[4]:9.3f} {stds[8]:9.3f} {stds[12]:10.3f} {cos[12]:14.4f}")

    # 画图
    plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    layers = list(range(n_layers + 1))
    colors = {
        "pre_norm": "#2563EB",
        "post_norm": "#0D9488",
        "no_ln": "#DC2626",
        "no_residual": "#D97706",
    }
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), layout="constrained")
    for key, _ in modes:
        label, stds, cos = results[key]
        ax1.plot(layers, stds, marker="o", markersize=4, linewidth=2, color=colors[key], label=label)
        ax2.plot(layers, cos, marker="o", markersize=4, linewidth=2, color=colors[key], label=label)

    ax1.set_title("各层输出的标准差（数值规模有没有失控）", fontsize=11)
    ax1.set_xlabel("层数（0 = 输入）", fontsize=10)
    ax1.set_ylabel("隐藏状态标准差 std", fontsize=10)
    ax1.set_yscale("log")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.5, loc="upper left")

    ax2.set_title("各层输出与原始输入 X 的余弦相似度（输入信息还剩多少）", fontsize=11)
    ax2.set_xlabel("层数（0 = 输入）", fontsize=10)
    ax2.set_ylabel("平均余弦相似度 cos(h_l, X)", fontsize=10)
    ax2.axhline(0.0, color="#94A3B8", linestyle="--", linewidth=1)
    ax2.set_ylim(-0.32, 1.08)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.5, loc=(0.03, 0.30))

    fig.suptitle(f"同一批随机权重叠 {n_layers} 层（d_model={D_MODEL}, h={N_HEADS}, d_ff={D_FF}）：拿掉 LayerNorm 或残差会怎样",
                 fontsize=11.5)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_ABLATION, dpi=150)
    rel = FIG_ABLATION.relative_to(Path.cwd()) if FIG_ABLATION.is_relative_to(Path.cwd()) else FIG_ABLATION
    print("对比图已保存:", rel)
    print()


# ---------------------------------------------------------------- 6. 位置编码分析与画图
def check_pos_encoding_and_plot():
    max_len = 64
    print(f"== 6. 正弦位置编码（max_len={max_len}, d_model={D_MODEL}）==")
    pe = sinusoidal_pos_encoding(max_len, D_MODEL, dtype=DTYPE)
    # 归一化后算余弦相似度
    pe_norm = pe / pe.norm(dim=-1, keepdim=True)
    sim = pe_norm @ pe_norm.T  # (max_len, max_len)

    # 相对距离平移不变性：dot(pe[i], pe[i+k]) 对任意 i 都相等！
    k = 3
    dots_k = torch.tensor([(pe[i] * pe[i + k]).sum().item() for i in range(max_len - k)], dtype=DTYPE)
    dot_spread = (dots_k.max() - dots_k.min()).item()

    print(f"形状: {tuple(pe.shape)}，取值范围: [{pe.min().item():.4f}, {pe.max().item():.4f}]")
    print(f"每个位置向量的模长范围: [{pe.norm(dim=-1).min().item():.4f}, {pe.norm(dim=-1).max().item():.4f}]"
          f"（理论值 √(d_model/2) = {(D_MODEL / 2) ** 0.5:.4f}）")
    print(f"相距 k={k} 的任意两位置点积 PE[i]·PE[i+{k}] = {dots_k[0].item():.6f}，"
          f"所有 i 的最大极差 = {dot_spread:.2e}")
    print(f"相邻位置余弦相似度 cos(PE[0], PE[1]) = {sim[0, 1].item():.4f}，"
          f"相距 10 步 cos(PE[0], PE[10]) = {sim[0, 10].item():.4f}")

    plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), layout="constrained")

    im1 = ax1.imshow(pe.numpy(), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax1.set_title(f"正弦位置编码 PE（{max_len} 个位置 × {D_MODEL} 维）", fontsize=11)
    ax1.set_xlabel("维度索引（左：高频快变  →  右：低频慢变）", fontsize=9.5)
    ax1.set_ylabel("位置 pos（0 .. 63）", fontsize=9.5)
    fig.colorbar(im1, ax=ax1, shrink=0.85, label="sin / cos 数值")

    sim32 = sim[:32, :32].numpy()
    im2 = ax2.imshow(sim32, cmap="Blues", vmin=0, vmax=1)
    ax2.set_title("前 32 个位置之间的余弦相似度（只看相对距离 |i - j|）", fontsize=11)
    ax2.set_xlabel("位置 j", fontsize=9.5)
    ax2.set_ylabel("位置 i", fontsize=9.5)
    fig.colorbar(im2, ax=ax2, shrink=0.85, label="cos(PE[i], PE[j])")

    fig.suptitle("正弦位置编码：给每个位置一个唯一“编号”，且点积只取决于相对距离", fontsize=11.5)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PE, dpi=150)
    rel = FIG_PE.relative_to(Path.cwd()) if FIG_PE.is_relative_to(Path.cwd()) else FIG_PE
    print("位置编码图已保存:", rel)
    print()


def run():
    torch.set_printoptions(precision=4, sci_mode=False)
    check_layer_norm()
    check_mha_module()
    check_ffn_positionwise()
    check_block_shapes_and_causality()
    check_ablation_and_plot()
    check_pos_encoding_and_plot()


if __name__ == "__main__":
    run()
