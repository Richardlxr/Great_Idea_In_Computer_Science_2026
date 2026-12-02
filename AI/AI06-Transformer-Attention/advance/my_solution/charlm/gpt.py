"""阶段 5（G6-A）：字符级 Pre-Norm GPT 模型（支持 S / M / L / XL 逐档放大与 FlashAttention 加速）。

架构与 core/block.py、core/model.py 完全一致，为大规模 GPU 训练做了四处工程升级：
1. 注意力核心改用 F.scaled_dot_product_attention(is_causal=True)（阶段 2 已验证与手写 attention 误差 1e-16，
   但在 4090 上会自动走 FlashAttention，显存 O(n)、速度提升 5-10 倍）；
2. FFN 激活函数用 GELU（ReLU 的平滑版，GPT-2 标准配置）；
3. 位置表示用可学习位置嵌入 nn.Embedding(block_size, d_model)；
4. 词嵌入 tok_emb 与输出头 lm_head 共享权重（原论文 §3.4 Weight Tying），省参数且收敛更好。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class GPTConfig:
    vocab_size: int = 6000
    block_size: int = 512
    n_layers: int = 6
    n_heads: int = 6
    d_model: int = 384
    dropout: float = 0.0
    bias: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# 路线图逐档放大的标准档位（S -> M -> L -> XL，vocab_size=6000 时对应 ~13M / ~28M / ~90M / ~208M）
PRESETS: dict[str, dict[str, int | float]] = {
    "tiny": dict(n_layers=2, n_heads=4, d_model=64, block_size=64, dropout=0.0),
    "S": dict(n_layers=6, n_heads=6, d_model=384, block_size=512, dropout=0.05),
    "M": dict(n_layers=8, n_heads=8, d_model=512, block_size=512, dropout=0.05),
    "L": dict(n_layers=12, n_heads=12, d_model=768, block_size=512, dropout=0.05),
    "XL": dict(n_layers=16, n_heads=16, d_model=1024, block_size=512, dropout=0.05),
}


class CausalSelfAttention(nn.Module):
    """带因果掩码的多头自注意力（与 core/block.py 的 MultiHeadAttention 等价，支持 FlashAttention）。"""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_model // cfg.n_heads
        self.dropout = cfg.dropout

        # 一次矩阵乘法同时算出 Q, K, V（比拆成 3 个 Linear 减少内核启动开销）
        self.qkv_proj = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=cfg.bias)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        B, T, C = x.shape
        qkv = self.qkv_proj(x)
        q, k, v = qkv.split(C, dim=-1)

        # (B, T, C) -> (B, h, T, d_head)
        q = q.reshape(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.reshape(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.reshape(B, T, self.n_heads, self.d_head).transpose(1, 2)

        attn_weights = None
        if return_attn:
            # 专门用于训练后导出注意力热力图做可视化分析
            scale = 1.0 / math.sqrt(self.d_head)
            scores = (q @ k.transpose(-2, -1)) * scale
            mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
            scores = scores.masked_fill(mask, float("-inf"))
            attn_weights = F.softmax(scores, dim=-1)
            y = attn_weights @ v
        else:
            drop_p = self.dropout if self.training else 0.0
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, is_causal=True)

        # (B, h, T, d_head) -> (B, T, C)
        y = y.transpose(1, 2).contiguous().reshape(B, T, C)
        y = self.resid_drop(self.out_proj(y))
        return y, attn_weights


class MLP(nn.Module):
    """逐位置前馈网络：d_model -> 4*d_model -> GELU -> d_model。"""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.fc1 = nn.Linear(cfg.d_model, 4 * cfg.d_model, bias=cfg.bias)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(4 * cfg.d_model, cfg.d_model, bias=cfg.bias)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(self.act(self.fc1(x))))


class GPTBlock(nn.Module):
    """Pre-Norm Transformer 块：Y = X + Attn(LN1(X)), Z = Y + MLP(LN2(Y))。"""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        attn_out, attn_w = self.attn(self.ln1(x), return_attn=return_attn)
        y = x + attn_out
        z = y + self.mlp(self.ln2(y))
        return z, attn_w


class CharGPT(nn.Module):
    """完整字符级 Decoder-only GPT。"""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.d_model)
        self.emb_drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([GPTBlock(cfg) for _ in range(cfg.n_layers)])
        self.ln_final = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        # 权重共享（Weight Tying）：输入词嵌入矩阵与输出分类头共享同一份权重
        self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        # GPT-2 残差分支输出层按 1 / sqrt(2 * n_layers) 缩放，保证深层初始化方差稳定
        resid_std = 0.02 / math.sqrt(2 * cfg.n_layers)
        for name, param in self.named_parameters():
            if name.endswith("out_proj.weight") or name.endswith("fc2.weight"):
                nn.init.normal_(param, mean=0.0, std=resid_std)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self, non_embedding: bool = False) -> int:
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.pos_emb.weight.numel()
        return n_params

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        return_attn: bool = False,
    ):
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"Sequence length {T} exceeds block_size={self.cfg.block_size}"
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)

        x = self.emb_drop(self.tok_emb(idx) + self.pos_emb(pos))
        attn_maps = [] if return_attn else None
        for block in self.blocks:
            x, attn_w = block(x, return_attn=return_attn)
            if return_attn:
                attn_maps.append(attn_w)
        x = self.ln_final(x)

        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            return (logits, loss, attn_maps) if return_attn else (logits, loss)

        # 推理时只算最后一个位置的 logits，节省计算
        logits = self.lm_head(x[:, [-1], :])
        return (logits, None, attn_maps) if return_attn else (logits, None)

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int | None = 40,
        top_p: float | None = 0.95,
    ) -> torch.Tensor:
        """自回归采样生成：支持温度、top-k 与 top-p（nucleus sampling）。"""
        was_training = self.training
        self.eval()
        out = idx.clone()
        for _ in range(max_new_tokens):
            cond = out[:, -self.cfg.block_size :]
            logits, _ = self(cond)
            logits = logits[:, -1, :]  # (B, vocab_size)

            if temperature <= 0.0:
                next_id = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None and 0 < top_k < logits.size(-1):
                    v, _ = torch.topk(logits, top_k, dim=-1)
                    logits = logits.masked_fill(logits < v[:, [-1]], float("-inf"))
                probs = F.softmax(logits, dim=-1)
                if top_p is not None and 0.0 < top_p < 1.0:
                    sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                    cum_probs = torch.cumsum(sorted_probs, dim=-1)
                    # 保留使累计概率首次超过 top_p 的那个词
                    remove = (cum_probs - sorted_probs) > top_p
                    sorted_probs = sorted_probs.masked_fill(remove, 0.0)
                    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
                    sampled = torch.multinomial(sorted_probs, num_samples=1)
                    next_id = sorted_idx.gather(-1, sampled)
                else:
                    next_id = torch.multinomial(probs, num_samples=1)

            out = torch.cat([out, next_id], dim=-1)

        if was_training:
            self.train()
        return out
