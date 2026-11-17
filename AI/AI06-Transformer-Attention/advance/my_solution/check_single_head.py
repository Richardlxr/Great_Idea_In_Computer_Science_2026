"""阶段 1 对拍：PyTorch 版 attn.py vs basic 的 NumPy 版（标准答案）

运行（在 AI06-Transformer-Attention 目录下）：
    uv run python advance/my_solution/check_single_head.py | tee advance/my_solution/logs/stage1.txt
"""

import sys
from pathlib import Path

import numpy as np
import torch

from attn import attention, causal_blocked
from protocol import LENGTHS, TOL, make_weights, make_x

BASIC_DIR = Path(__file__).resolve().parents[2] / "basic" / "my_solution"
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


if __name__ == "__main__":
    torch.set_printoptions(precision=6, sci_mode=False)
    compare_with_basic()
    # 任务 6 写完后在这里调用 cross_attention_demo()
