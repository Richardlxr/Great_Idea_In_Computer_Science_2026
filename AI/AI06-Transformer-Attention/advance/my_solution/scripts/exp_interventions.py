"""阶段 4（G5）：干预实验——用数字证明“位置、掩码、并行与逐步”

运行方式（在 AI06-Transformer-Attention 目录下）：
    uv run python advance/my_solution/scripts/exp_interventions.py

======================================================================
本文件与 core/ 的对应关系（先扫一眼，心里就有数了）：
  advance/my_solution/
  ├── core/
  │   ├── protocol.py   -> 实验常量与固定输入：D_MODEL=32, N_HEADS=4, D_FF=128,
  │   │                    LENGTHS=(1, 2, 8), DTYPE=float64, TOL=1e-6, make_batch()
  │   ├── attn.py       -> causal_blocked(n) 生成 n×n 因果掩码（True = 屏蔽未来）
  │   ├── block.py      -> TransformerBlock（单层 Pre-Norm 块）、sinusoidal_pos_encoding()
  │   └── model.py      -> MiniTransformer（完整 Decoder-only GPT，用于实验 3 多层复核）
  └── scripts/
      └── exp_interventions.py  <- ★ 你现在在这个文件里！
======================================================================

你要自己动手补全的是下面标了「★ TODO 1 ~ 4」的 4 个核心函数（每个约 5–12 行）：
  - TODO 1：forward_block(...)               按开关决定加不加 PE、开不开因果掩码，跑一次前向
  - TODO 2：measure_permutation_error(...)   实验 1：打乱词序，测置换等变误差
  - TODO 3：measure_future_mod_error(...)    实验 2：替换最后一个位置，测前面位置的变化
  - TODO 4：measure_parallel_vs_prefix(...)  实验 3：整句并行前向 vs 长度 1..n 逐前缀前向

其余的建模型、打印表格、画两张图、串起全流程的代码都已经搭好。
写完一个 TODO 就可以直接运行一次脚本看效果，不用等 4 个全写完！
"""

import sys
from pathlib import Path

import torch

# 把 advance/my_solution 加进 Python 搜索路径，下面就能直接 from core.xxx import ...
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# -------------------- 从你前 3 个阶段写好的 core/ 里导入零件 --------------------
from core.attn import causal_blocked  # noqa: E402
from core.block import TransformerBlock, sinusoidal_pos_encoding  # noqa: E402
from core.model import MiniTransformer  # noqa: E402
from core.protocol import (  # noqa: E402
    D_FF,
    D_MODEL,
    DTYPE,
    LENGTHS,
    N_HEADS,
    SEED_W,
    TOL,
    make_batch,
)

# -------------------- 实验公共参数与图表保存路径（已配好） --------------------
B = 2
FIG_DIR = ROOT / "outputs" / "figures"
FIG_HEATMAPS = FIG_DIR / "stage4_intervention_heatmaps.png"
FIG_ERRORS = FIG_DIR / "stage4_error_summary.png"


# ==============================================================================
# 工具函数（已搭好，你写 TODO 时直接调用即可）
# ==============================================================================


def max_err(a, b):
    """计算两个同形状张量之间的最大绝对误差（返回一个普通 Python float）。"""
    return (a - b).abs().max().item()


def make_block(seed=SEED_W, dropout=0.1):
    """固定种子建一个 float64 的 Pre-Norm TransformerBlock，并切到 eval() 模式。

    注意这里故意设 dropout=0.1 再调用 .eval()：
    只要 .eval() 生效，Dropout 就会被彻底关掉，同一输入跑多次误差严格为 0。
    """
    torch.manual_seed(seed)
    blk = TransformerBlock(D_MODEL, N_HEADS, D_FF, dropout=dropout).to(DTYPE)
    return blk.eval()


def make_mini_gpt(vocab_size=32, n_layers=2, max_len=16, seed=SEED_W):
    """固定种子建一个 2 层 float64 的 MiniTransformer（eval 模式），用于实验 3 复核。"""
    torch.manual_seed(seed)
    model = MiniTransformer(
        vocab_size=vocab_size,
        d_model=D_MODEL,
        n_heads=N_HEADS,
        d_ff=D_FF,
        n_layers=n_layers,
        max_len=max_len,
        dropout=0.1,
    ).to(DTYPE)
    return model.eval()


def make_perm(n):
    """给长度为 n 的序列生成一个确定的非平凡打乱下标。

    - n = 1：只能是 [0]
    - n = 2：交换前后 -> [1, 0]
    - n = 8：固定打乱 -> [3, 0, 7, 2, 5, 1, 6, 4]（确保几乎每个位置都搬了家）
    """
    if n == 1:
        return torch.tensor([0], dtype=torch.long)
    if n == 2:
        return torch.tensor([1, 0], dtype=torch.long)
    if n == 8:
        return torch.tensor([3, 0, 7, 2, 5, 1, 6, 4], dtype=torch.long)
    return torch.arange(n - 1, -1, -1, dtype=torch.long)


# ==============================================================================
# ★ 你的动手区：请补全下面 4 个函数（每个约 5–12 行）
# ==============================================================================


def forward_block(block, X, use_pos, use_causal, pe):
    """★ TODO 1：根据开关 (use_pos, use_causal) 跑一次 TransformerBlock 前向传播。

    参数：
        block:      eval() 模式的 TransformerBlock（调用方式：A, Y = block(X_in, blocked=blocked)）
        X:          输入词向量，形状 (B, n, d_model)，不要原地修改它
        use_pos:    bool —— True 表示给每个位置加上正弦位置编码 pe[:n]；False 表示不加
        use_causal: bool —— True 表示构造 n×n 因果掩码 causal_blocked(n)；False 表示传 None
        pe:         预先算好的位置编码表，形状 (max_len, d_model)

    返回：
        A: 注意力权重，形状 (B, n_heads, n, n)
        Y: Block 输出，形状 (B, n, d_model)

    引导步骤：
        1. 取出当前序列长度 n = X.shape[1]（C++ 类比：二维矩阵的行数）
        2. 准备输入 X_in：如果 use_pos 为 True，就是 X + pe[:n]（自动广播到 batch 维）；否则直接用 X
        3. 准备掩码 blocked：如果 use_causal 为 True，调用 causal_blocked(n)；否则为 None
        4. 在 `with torch.no_grad():` 里调用 `A, Y = block(X_in, blocked=blocked)` 并返回 `(A, Y)`
    """

    n = X.shape[1]
    if use_pos:
        X_in = X + pe[:n]
    else:
        X_in = X

    if use_causal:
        blocked = causal_blocked(n)
    else:
        blocked = None

    with torch.no_grad():
        A, Y = block(X_in, blocked=blocked)

    return A, Y


def measure_permutation_error(block, X, perm, use_pos, use_causal, pe):
    """★ TODO 2（实验一）：打乱输入词序，测 max | Y_perm - Y_orig[:, perm, :] |。

    核心思想（对照 04-干预实验.md 第 1 节）：
        - 原句前向：先算 Y_orig（如果 use_pos=True，会在内部加上 pe[:n]）
        - 换序前向：必须【先把内容 X 的位置维按 perm 打乱】得到 X_perm = X[:, perm, :]，
          再把 X_perm 送进 forward_block（这样如果 use_pos=True，新排到第 0 格的词会拿到 pe[0]，
          而不是把旧位置的 pe 打包跟着搬走！）
        - 比较：用 max_err(Y_perm, Y_orig[:, perm, :]) 算出最大绝对误差并返回。

    参数：
        block, X, use_pos, use_causal, pe: 同上
        perm: 长度 n 的一维整数张量，例如 tensor([3, 0, 7, ...])

    返回：
        float：最大绝对误差 max | Y_perm - Y_orig[:, perm, :] |

    引导步骤：
        1. _, Y_orig = forward_block(block, X, use_pos, use_causal, pe)
        2. X_perm = X[:, perm, :]          # 沿着“序列位置”这一维（第 1 维）重新索引
        3. _, Y_perm = forward_block(block, X_perm, use_pos, use_causal, pe)
        4. return max_err(Y_perm, Y_orig[:, perm, :])
    """

    _, Y_orig = forward_block(block, X, use_pos, use_causal, pe)
    X_perm = X[:, perm, :]
    _, Y_perm = forward_block(block, X_perm, use_pos, use_causal, pe)
    return max_err(Y_perm, Y_orig[:, perm, :])


def measure_future_mod_error(block, X, new_last_token, use_pos, use_causal, pe):
    """★ TODO 3（实验二）：只替换最后一个位置，测前面 0 .. n-2 位置的输出最大变化。

    核心思想（对照 04-干预实验.md 第 2 节）：
        - 如果序列长度 n == 1，没有“前面位置”，直接返回 0.0
        - 复制一份 X_mod = X.clone()（千万别直接改 X，否则把原输入改坏了！）
        - 只把 X_mod 的最后一个位置 X_mod[:, -1, :] 替换成 new_last_token（形状 (B, d_model)）
          （注意：为什么替换成全新随机向量，而不是 += 5.0？因为 LayerNorm 会减均值把常数消掉）
        - 分别对 X 和 X_mod 调用 forward_block，拿到 Y_orig 和 Y_mod
        - 只比较前 n-1 个位置：return max_err(Y_orig[:, :-1, :], Y_mod[:, :-1, :])

    参数：
        block, X, use_pos, use_causal, pe: 同上
        new_last_token: 新随机向量，形状 (B, d_model)

    返回：
        float：前 n-1 个位置的输出最大绝对变化（开因果掩码时应严格等于 0.0）
    """

    n = X.shape[1]
    if n == 1:
        return 0.0

    X_mod = X.clone()
    X_mod[:, -1, :] = new_last_token

    _, Y_orig = forward_block(block, X, use_pos, use_causal, pe)
    _, Y_mod = forward_block(block, X_mod, use_pos, use_causal, pe)

    return max_err(Y_orig[:, :-1, :], Y_mod[:, :-1, :])


def measure_parallel_vs_prefix(block, X, use_causal, pe):
    """★ TODO 4（实验三）：整句一次并行前向 vs 长度 1..n 逐前缀前向对拍。

    核心思想（对照 04-干预实验.md 第 3 节）：
        - 方式 A（并行，模拟训练）：
          把整句 X (B, n, d_model) 一次性送进 forward_block(..., use_pos=True, use_causal=use_causal, pe=pe)
          拿到所有位置的并行输出 Y_parallel，形状 (B, n, d_model)。
        - 方式 B（逐前缀，模拟生成）：
          写一个循环 for t in range(n):
            1. 截取前 t+1 个位置作为前缀：X_prefix = X[:, : t + 1, :]
            2. 送进 forward_block(..., use_pos=True, use_causal=use_causal, pe=pe)，拿到 Y_prefix
            3. 只取这一步最后一个位置的输出 Y_prefix[:, -1, :]（对应位置 t）
            4. 和并行结果里第 t 个位置 Y_parallel[:, t, :] 用 max_err(...) 对比，把误差存进列表 per_pos_errs
        - 返回列表 per_pos_errs（长度为 n，每项都是 float）。

    预期现象：
        - use_causal=True  -> 所有位置误差都在 1e-15 左右（训练并行 == 生成逐步）
        - use_causal=False -> 位置 0 .. n-2 误差很大（因为并行时偷看了未来），只有最后一位 n-1 误差 ≈ 1e-15
    """

    n = X.shape[1]
    per_pos_errs = []

    # 方式 A：整句并行前向
    _, Y_parallel = forward_block(block, X, use_pos=True, use_causal=use_causal, pe=pe)

    # 方式 B：逐前缀前向
    for t in range(n):
        X_prefix = X[:, : t + 1, :]
        _, Y_prefix = forward_block(
            block, X_prefix, use_pos=True, use_causal=use_causal, pe=pe
        )
        err = max_err(Y_parallel[:, t, :], Y_prefix[:, -1, :])
        per_pos_errs.append(err)

    return per_pos_errs


# ==============================================================================
# 以下都是已经搭好的实验调度、校验打印与画图代码（不用改，读一下了解流程即可）
# ==============================================================================


def demo_wrong_permutation_way(block, X, perm, pe):
    """反面教材对照：先把 Z = X + PE 打包算出来，再一起重排 Z[:, perm, :]（错误测法）。"""
    n = X.shape[1]
    Z = X + pe[:n]
    with torch.no_grad():
        _, Y_orig = block(Z, blocked=None)
        _, Y_wrong = block(Z[:, perm, :], blocked=None)
    return max_err(Y_wrong, Y_orig[:, perm, :])


def run_eval_mode_sanity_check():
    """第 0 部分：验证 eval() 确实关掉了 Dropout（同一输入跑两次误差为 0）。"""
    print("== 0. 实验前提检查：CPU + float64 + eval() 确定性 ==")
    blk = make_block(
        dropout=0.1
    )  # 故意设 dropout=0.1，但 make_block 内部已切到 .eval()
    X = make_batch(B, 8)
    with torch.no_grad():
        _, y1 = blk(X, blocked=causal_blocked(8))
        _, y2 = blk(X, blocked=causal_blocked(8))
    err_eval = max_err(y1, y2)

    blk.train()  # 临时切回训练模式看反差
    torch.manual_seed(123)
    with torch.no_grad():
        _, y3 = blk(X, blocked=causal_blocked(8))
        _, y4 = blk(X, blocked=causal_blocked(8))
    err_train = max_err(y3, y4)
    blk.eval()

    print(
        f"设备: {X.device} | 精度: {X.dtype} | 形状规格: B={B}, d_model={D_MODEL}, h={N_HEADS}, d_ff={D_FF}"
    )
    print(
        f"同一输入连续跑两次：eval() 差异 = {err_eval:.2e}（稳定），train() 差异 = {err_train:.2e}（Dropout 噪声）"
    )
    print(f"前提校验 pass = {err_eval == 0.0 and err_train > 1e-3}")
    print()


def run_2x2_interventions():
    """第 1–2 部分：在 n = 1, 2, 8 上跑完整的 2×2（±位置 × ±因果）置换与修改未来实验。"""
    print("== 1 & 2. 2×2 干预实验（有/无位置编码 × 有/无因果掩码，n = 1, 2, 8）==")
    block = make_block(dropout=0.1)
    pe = sinusoidal_pos_encoding(max(LENGTHS), D_MODEL, dtype=DTYPE)

    configs = [
        (False, False, "无位置 + 无因果（Set）"),
        (True, False, "有位置 + 无因果（Encoder）"),
        (False, True, "无位置 + 有因果（NoPE）"),
        (True, True, "有位置 + 有因果（GPT）"),
    ]

    # 收集 n=8 的结果用于画图
    attn_grid = {}  # (use_pos, use_causal) -> A: (B, h, 8, 8)
    err_n8 = {}  # (use_pos, use_causal) -> (perm_err, future_err)
    all_pass = True

    for n in LENGTHS:
        X = make_batch(B, n)
        perm = make_perm(n)
        # 用不同种子生成新的最后一位向量（避免加常数被 LayerNorm 消掉）
        new_last = make_batch(B, 1, seed=99)[:, 0, :]

        print(
            f"\n--- 序列长度 n = {n}（输入 X: {tuple(X.shape)}，perm = {perm.tolist()}）---"
        )
        print(f"{'组合':<24} {'置换误差 max|Δ|':>16} {'改未来前缀误差':>16}  预期核对")

        for use_pos, use_causal, label in configs:
            A, Y = forward_block(block, X, use_pos, use_causal, pe)
            assert Y.shape == X.shape, f"输出形状应为 {X.shape}，实际 {Y.shape}"

            e_perm = measure_permutation_error(block, X, perm, use_pos, use_causal, pe)
            e_future = measure_future_mod_error(
                block, X, new_last, use_pos, use_causal, pe
            )

            if n == 1:
                # n=1 只有一个位置，置换和修改未来都没有意义，两者都应接近 0
                ok = e_perm < TOL and e_future == 0.0
                expect = "n=1 退化点（均为 0）"
            else:
                perm_should_hold = (not use_pos) and (not use_causal)
                ok_perm = (e_perm < TOL) if perm_should_hold else (e_perm > 1e-2)
                ok_future = (e_future == 0.0) if use_causal else (e_future > 1e-2)
                ok = ok_perm and ok_future
                expect = (
                    f"置换{'等变' if perm_should_hold else '打破'} / "
                    f"因果{'隔离' if use_causal else '泄露'}"
                )

            all_pass &= ok
            print(f"{label:<22} {e_perm:16.2e} {e_future:16.2e}  {expect}  pass={ok}")

            if n == 8:
                attn_grid[(use_pos, use_causal)] = A
                err_n8[(use_pos, use_causal)] = (e_perm, e_future)

        if n == 8:
            e_wrong = demo_wrong_permutation_way(block, X, perm, pe)
            print(
                f"  [反面教材对照] 若错把 Z=X+PE 打包后一起重排 Z[:, perm, :]："
                f"误差 = {e_wrong:.2e}（假零误差，没测出位置编码！）"
            )

    print(f"\n实验 1 & 2 全部通过 = {all_pass}\n")
    return attn_grid, err_n8


def run_parallel_vs_prefix_experiments():
    """第 3 部分：整句并行前向 vs 逐前缀前向（单层 Block + 2 层 MiniTransformer 双验证）。"""
    print("== 3. 整句并行前向（训练） vs 逐前缀前向（生成），n = 8 ==")
    n = 8
    block = make_block(dropout=0.1)
    pe = sinusoidal_pos_encoding(n, D_MODEL, dtype=DTYPE)
    X = make_batch(B, n)

    errs_causal = measure_parallel_vs_prefix(block, X, use_causal=True, pe=pe)
    errs_nocausal = measure_parallel_vs_prefix(block, X, use_causal=False, pe=pe)

    print(f"{'位置 t':>6} {'开因果掩码 max|Δ|':>20} {'关因果掩码 max|Δ|':>20}")
    for t in range(n):
        print(f"{t:6d} {errs_causal[t]:20.2e} {errs_nocausal[t]:20.2e}")

    max_causal = max(errs_causal)
    max_nocausal_prefix = max(errs_nocausal[:-1])
    ok_block = (
        max_causal < TOL and max_nocausal_prefix > 1e-2 and errs_nocausal[-1] < TOL
    )
    print(
        f"单层 Block 汇总：开因果最大误差 = {max_causal:.2e}，"
        f"关因果前 {n - 1} 位最大误差 = {max_nocausal_prefix:.2e}  pass = {ok_block}"
    )

    # 额外复核：2 层完整 MiniTransformer（含 tok_emb + PE + 2×Block + ln_final + lm_head）
    gpt = make_mini_gpt(vocab_size=32, n_layers=2, max_len=16)
    g = torch.Generator().manual_seed(7)
    token_ids = torch.randint(0, 32, (B, n), generator=g)
    with torch.no_grad():
        logits_par, _ = gpt(token_ids)
        step_errs = []
        for t in range(n):
            logits_pre, _ = gpt(token_ids[:, : t + 1])
            step_errs.append(max_err(logits_par[:, t, :], logits_pre[:, -1, :]))
    max_gpt = max(step_errs)
    ok_gpt = max_gpt < TOL
    print(
        f"2 层 MiniTransformer 复核（token_ids -> logits）：最大逐位置误差 = {max_gpt:.2e}  pass = {ok_gpt}\n"
    )

    return errs_causal, errs_nocausal


def _get_plt():
    """延迟导入 matplotlib，避免写 TODO 1–4 反复调试时每次等画图库加载。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = [
        "PingFang SC",
        "Heiti SC",
        "Noto Sans CJK SC",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def plot_intervention_heatmaps(attn_grid):
    """画图 1：2×2 注意力权重热力图（n = 8，展示第 0 样本第 0 头 + 标出上三角最大权重）。"""
    plt = _get_plt()

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 8.2), layout="constrained")
    panels = [
        ((False, False), axes[0, 0], "无位置 + 无因果（Set）"),
        ((False, True), axes[0, 1], "无位置 + 有因果（NoPE）"),
        ((True, False), axes[1, 0], "有位置 + 无因果（Encoder）"),
        ((True, True), axes[1, 1], "有位置 + 有因果（GPT）"),
    ]

    triu_mask = causal_blocked(8)
    im = None
    for key, ax, title in panels:
        A0 = attn_grid[key][0, 0]  # 第 0 条样本，第 0 个头：(8, 8)
        upper_max = A0[triu_mask].max().item()
        im = ax.imshow(A0.numpy(), cmap="Blues", vmin=0.0, vmax=0.65)
        ax.set_title(
            f"{title}\n上三角（未来位置）最大权重 = {upper_max:.2e}", fontsize=10.5
        )
        ax.set_xlabel("Key 位置 j（被看的词）", fontsize=9.5)
        ax.set_ylabel("Query 位置 i（当前词）", fontsize=9.5)
        ax.set_xticks(range(8))
        ax.set_yticks(range(8))
        for i in range(8):
            for j in range(8):
                val = A0[i, j].item()
                color = "white" if val > 0.35 else "#1E293B"
                ax.text(
                    j,
                    i,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color=color,
                )

    fig.colorbar(im, ax=axes, shrink=0.82, label="注意力权重 A[i, j]")
    fig.suptitle(
        "阶段 4 干预实验：2×2 注意力权重热力图（n=8，头 0，随机权重 eval 模式）\n"
        "注：随机权重的热力图只检验结构性质（掩码与位置），不代表语义理解",
        fontsize=11.5,
    )
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_HEATMAPS, dpi=150)
    plt.close(fig)
    rel = (
        FIG_HEATMAPS.relative_to(Path.cwd())
        if FIG_HEATMAPS.is_relative_to(Path.cwd())
        else FIG_HEATMAPS
    )
    print("热力图已保存:", rel)


def plot_error_summary(err_n8, errs_causal, errs_nocausal):
    """画图 2：误差量级对数对比图（左：2×2 置换与改未来误差；右：并行 vs 逐前缀误差）。"""
    plt = _get_plt()

    floor = 1e-17  # 严格 0.0 在对数坐标上画在 1e-17 底线处，便于肉眼看见
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), layout="constrained")

    # 左图：2×2 四组组合的置换误差 & 修改未来误差
    labels = ["无位置\n无因果", "有位置\n无因果", "无位置\n有因果", "有位置\n有因果"]
    keys = [(False, False), (True, False), (False, True), (True, True)]
    perm_vals = [max(err_n8[k][0], floor) for k in keys]
    fut_vals = [max(err_n8[k][1], floor) for k in keys]

    xs = range(len(keys))
    w = 0.36
    b1 = ax1.bar(
        [x - w / 2 for x in xs],
        perm_vals,
        width=w,
        color="#2563EB",
        label="打乱词序（置换误差）",
    )
    b2 = ax1.bar(
        [x + w / 2 for x in xs],
        fut_vals,
        width=w,
        color="#EA580C",
        label="改最后一位（前面变化）",
    )
    ax1.set_yscale("log")
    ax1.set_ylim(3e-18, 5e4)
    ax1.axhline(
        TOL, color="#64748B", linestyle="--", linewidth=1, label=f"容差 TOL = {TOL:.0e}"
    )
    ax1.set_xticks(list(xs), labels, fontsize=9.5)
    ax1.set_ylabel("最大绝对误差（对数坐标，底线 1e-17 表示严格 0）", fontsize=9.5)
    ax1.set_title("实验 1 & 2：2×2 结构性质对比（n = 8）", fontsize=11)
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(fontsize=8.5, loc="upper center", ncol=2, framealpha=0.95)

    for bars, raw_vals in [
        (b1, [err_n8[k][0] for k in keys]),
        (b2, [err_n8[k][1] for k in keys]),
    ]:
        for bar, raw in zip(bars, raw_vals):
            txt = "0" if raw == 0.0 else f"{raw:.1e}"
            y_pos = max(raw, floor) * 1.8
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                y_pos,
                txt,
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    # 右图：实验 3 整句并行 vs 逐前缀，逐位置误差
    pos = list(range(len(errs_causal)))
    ax2.plot(
        pos,
        [max(v, floor) for v in errs_causal],
        marker="o",
        linewidth=2,
        color="#0D9488",
        label="开因果掩码（与训练/生成一致）",
    )
    ax2.plot(
        pos,
        [max(v, floor) for v in errs_nocausal],
        marker="s",
        linewidth=2,
        color="#DC2626",
        label="关因果掩码（并行时偷看未来）",
    )
    ax2.set_yscale("log")
    ax2.set_ylim(3e-18, 10.0)
    ax2.axhline(
        TOL, color="#64748B", linestyle="--", linewidth=1, label=f"容差 TOL = {TOL:.0e}"
    )
    ax2.set_xticks(pos)
    ax2.set_xlabel("序列位置 t（0 .. 7）", fontsize=10)
    ax2.set_ylabel("max |并行输出[t] - 前缀输出[t]|", fontsize=10)
    ax2.set_title("实验 3：整句并行前向 vs 逐前缀前向", fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8.5, loc="center left")

    fig.suptitle(
        "阶段 4 干预实验数值汇总：0 / 1e-15（结构守恒） vs 0.1~1.0（性质被打破）",
        fontsize=11.5,
    )
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_ERRORS, dpi=150)
    plt.close(fig)
    rel = (
        FIG_ERRORS.relative_to(Path.cwd())
        if FIG_ERRORS.is_relative_to(Path.cwd())
        else FIG_ERRORS
    )
    print("误差汇总图已保存:", rel)


def run():
    torch.set_printoptions(precision=4, sci_mode=False)
    run_eval_mode_sanity_check()

    try:
        attn_grid, err_n8 = run_2x2_interventions()
    except NotImplementedError as e:
        print(f"\n[进度提示] 还没写完这一步 -> {e}")
        print("先补全这个函数后再运行一次，就能继续往下验！")
        return

    try:
        errs_causal, errs_nocausal = run_parallel_vs_prefix_experiments()
    except NotImplementedError as e:
        print(f"\n[进度提示] 实验 1 & 2 已经跑通！接下来 -> {e}")
        return

    plot_intervention_heatmaps(attn_grid)
    plot_error_summary(err_n8, errs_causal, errs_nocausal)


if __name__ == "__main__":
    run()
