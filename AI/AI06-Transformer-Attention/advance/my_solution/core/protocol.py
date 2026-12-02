"""实验协议（G2）：所有实验共用的尺寸、种子、容差和固定输入

规则：
- 权重只由 SEED_W 决定，与序列长度 n 无关；输入只由 SEED_X 和 n 决定（控制变量）。
- 对拍和干预实验一律用 DTYPE=float64、CPU；训练才用 GPU 和 float32/bf16。
- 权重乘 1/sqrt(d_model)，让 Q/K/V 的方差约为 1，softmax 不会一开始就饱和。
"""
import torch

D_MODEL = 32
N_HEADS = 4
D_HEAD = D_MODEL // N_HEADS  # 8
D_FF = 4 * D_MODEL  # 128（阶段 3：FFN 隐藏层宽度，沿用原论文 4×d_model）
LENGTHS = (1, 2, 8)
TOL = 1e-6
DTYPE = torch.float64
SEED_W = 0  # 参数种子
SEED_X = 1  # 输入种子


def get_device():
    """有 CUDA 用 CUDA（4060Ti），其次 Apple 的 MPS，否则 CPU。阶段 5 训练时用"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_weights(d_model=D_MODEL, d_k=D_HEAD, d_v=D_HEAD, seed=SEED_W):
    """固定的 W_Q, W_K, W_V，只由 seed 决定，乘 1/sqrt(d_model)。生成顺序固定为 Q、K、V"""
    g = torch.Generator().manual_seed(seed)
    scale = d_model ** -0.5
    W_Q = torch.randn(d_model, d_k, generator=g, dtype=DTYPE) * scale
    W_K = torch.randn(d_model, d_k, generator=g, dtype=DTYPE) * scale
    W_V = torch.randn(d_model, d_v, generator=g, dtype=DTYPE) * scale
    return W_Q, W_K, W_V


def make_x(n, d_model=D_MODEL, seed=SEED_X):
    """固定的输入 X:(n, d_model)，只由 seed 和 n 决定"""
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, d_model, generator=g, dtype=DTYPE)


# ---- 阶段 2 新增 ----


def make_mha_weights(d_model=D_MODEL, seed=SEED_W):
    """多头用的 W_Q, W_K, W_V, W_O，都是 (d_model, d_model)，乘 1/sqrt(d_model)。
    生成顺序固定为 Q、K、V、O。所有头的投影拼在一起：第 h 个头用第 h*D_HEAD 到 (h+1)*D_HEAD 列"""
    g = torch.Generator().manual_seed(seed)
    scale = d_model ** -0.5
    return tuple(
        torch.randn(d_model, d_model, generator=g, dtype=DTYPE) * scale
        for _ in range(4)
    )


def make_batch(B, n, d_model=D_MODEL, seed=SEED_X):
    """固定的一批输入 X:(B, n, d_model)。第 0 条和 make_x(n) 完全相同"""
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, n, d_model, generator=g, dtype=DTYPE)
