"""完整 Decoder-only Transformer（GPT 风格）模型组装。

顺着这个文件读，就能看到单个 TransformerBlock 怎么叠成一个完整语言模型：
    token_ids (B, n)
        │
        ▼  1. 入口：查词表 + 加位置编码
    tok_emb(token_ids) + pe[:n]          -> (B, n, d_model)
        │
        ▼  2. 主体：连续经过 n_layers 个 Pre-Norm TransformerBlock（带因果掩码）
    Block 0 -> Block 1 -> ... -> Block N -> (B, n, d_model)
        │
        ▼  3. 出口：最后一次 LayerNorm + 线性映射回词表大小
    lm_head(ln_final(x))                 -> logits: (B, n, vocab_size)
"""

import torch
from torch import nn

from .attn import causal_blocked, softmax_lastdim
from .block import TransformerBlock, sinusoidal_pos_encoding


class MiniTransformer(nn.Module):
    """最小完整 Decoder-only Transformer（GPT 架构）。"""

    def __init__(self, vocab_size, d_model, n_heads, d_ff, n_layers, max_len=64, dropout=0.0):
        super().__init__()
        self.max_len = max_len

        # 1. 词嵌入表：把每个整数 token_id 查表变成一个 d_model 维向量
        self.tok_emb = nn.Embedding(vocab_size, d_model)

        # 2. 正弦位置编码：固定公式，不参与训练（register_buffer 会跟着 .to(device/dtype) 一起移动）
        self.register_buffer("pe", sinusoidal_pos_encoding(max_len, d_model))

        # 3. 叠 n_layers 个结构完全相同的 Pre-Norm TransformerBlock（各自拥有独立权重）
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff, dropout=dropout) for _ in range(n_layers)]
        )

        # 4. Pre-Norm 架构的收尾：最后一个 Block 出来还没经过 LN，这里统一归一化一次
        self.ln_final = nn.LayerNorm(d_model)

        # 5. 语言模型输出头：把 d_model 维向量投影成词表上每个词的打分（logits）
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, token_ids, return_trace=False):
        """整句并行前向传播。

        输入：token_ids，形状 (B, n) 的整数张量
        输出：
            - logits：(B, n, vocab_size)，第 i 个位置输出的是“预测第 i+1 个词”的打分
            - attn_list：长度为 n_layers 的列表，每层一张注意力权重 A: (B, n_heads, n, n)
            - （可选）trace：每一步的形状记录，方便阅读数据流
        """
        _, n = token_ids.shape
        assert n <= self.max_len, f"序列长度 {n} 超过上限 max_len={self.max_len}"

        # 步骤 1：词向量 + 位置向量（pe[:n] 形状 (n, d_model)，自动广播到 batch 维）
        x_tok = self.tok_emb(token_ids)
        x = x_tok + self.pe[:n]

        trace = [
            ("token_ids (输入词编号)", tuple(token_ids.shape)),
            ("tok_emb(token_ids) (词向量)", tuple(x_tok.shape)),
            ("x = x_tok + pe[:n] (加位置编码)", tuple(x.shape)),
        ]

        # 步骤 2：构造 n×n 因果掩码（每个位置只能看自己和之前，不能偷看未来）
        blocked = causal_blocked(n, device=token_ids.device)

        # 步骤 3：依次流过每一层 TransformerBlock
        attn_list = []
        for layer_idx, block in enumerate(self.blocks):
            A, x = block(x, blocked=blocked)
            attn_list.append(A)
            trace.append((f"Block {layer_idx} 输出 (注意力 + FFN)", tuple(x.shape)))

        # 步骤 4：最终归一化 + 投影到词表大小，得到每个位置的预测打分 logits
        x = self.ln_final(x)
        logits = self.lm_head(x)
        trace.append(("logits = lm_head(ln_final(x))", tuple(logits.shape)))

        if return_trace:
            return logits, attn_list, trace
        return logits, attn_list

    @torch.no_grad()
    def generate(self, prompt_ids, max_new_tokens):
        """自回归逐步生成：每次只吐 1 个新 token，拼回输入后再跑一遍。

        这里用贪心取最大值（argmax）演示流程；阶段 5 会加入温度和 top-k 采样。
        """
        ids = prompt_ids.clone()
        for _ in range(max_new_tokens):
            # 如果超过 max_len，只截取最近的 max_len 个 token 作为上下文
            context = ids[:, -self.max_len :]
            logits, _ = self(context)

            # 只取最后一个位置的 logits，经 softmax 变成词表概率分布，再选概率最大的词
            next_probs = softmax_lastdim(logits[:, -1, :])  # (B, vocab_size)
            next_id = next_probs.argmax(dim=-1, keepdim=True)  # (B, 1)

            # 把新生成的 token 拼到序列末尾，作为下一步的输入
            ids = torch.cat([ids, next_id], dim=-1)
        return ids
