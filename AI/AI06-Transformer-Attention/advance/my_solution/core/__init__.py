"""核心接口统一出口（core 包）。

这里只放可复用的模型零件与实验协议，不直接作为主程序运行：
- protocol：实验尺寸、随机种子、容差与固定输入构造
- attn：阶段 1–2 的 softmax、因果/补齐掩码、单头与多头注意力
- block：阶段 3 的正弦位置编码、LayerNorm、MHA 模块、FFN、Pre-Norm TransformerBlock
- model：完整 Decoder-only Transformer（MiniTransformer，含 forward 与自回归 generate）
"""

from .attn import (
    attention,
    causal_blocked,
    merge_heads,
    multi_head_attention,
    padding_blocked,
    softmax_lastdim,
    split_heads,
)
from .block import (
    FeedForward,
    MultiHeadAttention,
    TransformerBlock,
    my_layer_norm,
    sinusoidal_pos_encoding,
)
from .model import MiniTransformer
from .protocol import (
    D_FF,
    D_HEAD,
    D_MODEL,
    DTYPE,
    LENGTHS,
    N_HEADS,
    SEED_W,
    SEED_X,
    TOL,
    get_device,
    make_batch,
    make_mha_weights,
    make_weights,
    make_x,
)

__all__ = [
    "D_MODEL",
    "N_HEADS",
    "D_HEAD",
    "D_FF",
    "LENGTHS",
    "TOL",
    "DTYPE",
    "SEED_W",
    "SEED_X",
    "get_device",
    "make_weights",
    "make_x",
    "make_mha_weights",
    "make_batch",
    "softmax_lastdim",
    "causal_blocked",
    "padding_blocked",
    "attention",
    "split_heads",
    "merge_heads",
    "multi_head_attention",
    "sinusoidal_pos_encoding",
    "my_layer_norm",
    "MultiHeadAttention",
    "FeedForward",
    "TransformerBlock",
    "MiniTransformer",
]
