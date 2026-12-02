"""阶段 1 对拍：PyTorch 版 core/attn.py vs basic 的 NumPy 版（标准答案）

运行（在 AI06-Transformer-Attention 目录下）：
    uv run python advance/my_solution/scripts/check_single_head.py | tee advance/my_solution/outputs/logs/stage1.txt
"""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]  # advance/my_solution
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.attn import attention, causal_blocked  # noqa: E402
from core.protocol import LENGTHS, TOL, make_weights, make_x  # noqa: E402

BASIC_DIR = ROOT.parents[1] / "basic" / "my_solution"
if str(BASIC_DIR) not in sys.path:
    sys.path.insert(0, str(BASIC_DIR))
import my_attention as np_attn  # noqa: E402


def compare_with_basic():
    print("== 单头对拍：PyTorch(attn.py) vs NumPy(basic) ==")
    print(f"{'n':>3} {'causal':>7} {'max|ΔA|':>10} {'max|ΔO|':>10}  pass")
    W_Q, W_K, W_V = make_weights()
    all_ok = True
    for n in LENGTHS:
        for causal in (False, True):
            X = make_x(n)
            Q, K, V = X @ W_Q, X @ W_K, X @ W_V
            blocked = causal_blocked(n) if causal else None
            _, A_t, O_t = attention(Q, K, V, blocked)

            Qn, Kn, Vn = np_attn.project(
                X.numpy(), W_Q.numpy(), W_K.numpy(), W_V.numpy()
            )
            _, A_n, O_n = np_attn.attention(Qn, Kn, Vn, causal=causal)

            err_A = np.abs(A_t.numpy() - A_n).max()
            err_O = np.abs(O_t.numpy() - O_n).max()
            ok = bool(err_A < TOL and err_O < TOL)
            all_ok = all_ok and ok
            print(f"{n:>3} {str(causal):>7} {err_A:10.2e} {err_O:10.2e}  {ok}")
    print("全部通过" if all_ok else "有失败！")
    print()


# 任务 6：在这里写 cross_attention_demo()
def cross_attention_demo():
    print("== 交叉注意力：3 个目标位置读 5 个源位置 ==")
    W_Q, W_K, W_V = make_weights()
    X_tgt = make_x(3, seed=3)  # 德文这边：3 个位置，Q 从这里来
    X_src = make_x(5, seed=4)  # 英文这边：5 个位置，K、V 从这里来
    # TODO:
    # 1. Q 从 X_tgt 投影；K、V 从 X_src 投影
    # 2. 调 attention（不加掩码）
    # 3. 打印 Q、K、V、S、A、O 的形状，和 A 的每行和
    # 4. 再把同样的 Q、K、V（.numpy()）交给 basic 的 np_attn.attention，用 try/except AssertionError 打印报错
    Q = X_tgt @ W_Q
    K = X_src @ W_K
    V = X_src @ W_V
    S, A, O = attention(Q, K, V)
    print("Q.shape =", Q.shape)
    print("K.shape =", K.shape)
    print("V.shape =", V.shape)
    print("S.shape =", S.shape)
    print("A.shape =", A.shape)
    print("O.shape =", O.shape)
    print("A 每行和 =", A.sum(dim=-1))
    try:
        _, A_n, O_n = np_attn.attention(Q.numpy(), K.numpy(), V.numpy())
    except AssertionError as e:
        print("np_attn.attention 报错：", e)


def run():
    torch.set_printoptions(precision=6, sci_mode=False)
    compare_with_basic()
    cross_attention_demo()


if __name__ == "__main__":
    run()
