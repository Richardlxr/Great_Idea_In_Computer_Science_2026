"""Transformer 主启动入口（从头到尾读完整个模型的数据流）。

运行（在 AI06-Transformer-Attention 目录下）：
    uv run python advance/my_solution/main.py

文件调用地图（每个函数/类住在哪里）：
    main.py                                      ← 你现在看的文件（总入口）
      ├── core/protocol.py                       ← 常量定义：D_MODEL=32, N_HEADS=4, D_FF=128
      ├── core/attn.py
      │     └── softmax_lastdim()                ← 自己写的 softmax（把打分转成概率）
      └── core/model.py
            └── MiniTransformer                  ← 完整 Decoder-only Transformer 类
                  ├── __init__()                 ← 组装词嵌入、位置编码、N 个 Block、输出头
                  ├── forward()                  ← 整句并行前向传播（main 里写 model(...) 就会调它）
                  │     └── core/block.py : TransformerBlock.forward()
                  │           ├── MultiHeadAttention -> core/attn.py : attention() / split_heads() / merge_heads()
                  │           └── FeedForward
                  └── generate()                 ← 自回归逐步生成（循环调用 forward，每次吐 1 个新字）
"""

import torch  # [第三方库 PyTorch] 张量运算、神经网络基础库

# 下面 3 行都是【我们自己写的文件】，在 advance/my_solution/core/ 目录下：
from core.attn import softmax_lastdim  # 来自 core/attn.py：把一排打分变成和为 1 的概率
from core.model import MiniTransformer  # 来自 core/model.py：完整的迷你 GPT 模型
from core.protocol import (
    D_FF,
    D_MODEL,
    N_HEADS,
)  # 来自 core/protocol.py：统一尺寸常量（128, 32, 4）


def main():
    # [PyTorch 自带] 固定随机种子（类似 C++ 的 srand(0)），保证每次运行生成的随机权重一模一样
    torch.manual_seed(0)

    # ============================================================
    # 第 1 步：把汉字变成数字编号（模型只认数字，不认汉字）
    # ============================================================
    vocab = ["我", "爱", "吃", "苹", "果", "猫", "狗", "。"]  # 只有 8 个字的小词表

    # 建两张查表字典（类似 C++ 的 unordered_map）：
    #   stoi = string to int：{"我": 0, "爱": 1, ...}，用来把字转成编号
    #   itos = int to string：{0: "我", 1: "爱", ...}，用来把编号转回字
    stoi = {ch: i for i, ch in enumerate(vocab)}
    itos = {i: ch for i, ch in enumerate(vocab)}

    text = "我爱吃苹果"
    # [PyTorch 自带] torch.tensor(...)：把 Python 二维列表 [[0, 1, 2, 3, 4]] 包装成张量
    # 外面多套一层方括号，是为了加上 batch 维：形状 (B=1 条句子, n=5 个字)
    token_ids = torch.tensor([[stoi[ch] for ch in text]])
    # .tolist()：把 PyTorch 张量转回普通 Python 列表方便打印；.shape：查看张量各维大小
    print(
        f"输入句子: {text!r}  ->  token_ids = {token_ids.tolist()}，形状 {tuple(token_ids.shape)}\n"
    )

    # ============================================================
    # 第 2 步：实例化完整 Transformer 模型
    # ============================================================
    # [自己写的：core/model.py -> MiniTransformer.__init__]
    # 构造函数里一口气建好了 5 样东西：
    #   1) tok_emb  词嵌入查表（8 个字，每个字对应 32 维向量）
    #   2) pe       正弦位置编码（调用 core/block.py -> sinusoidal_pos_encoding）
    #   3) blocks   2 个独立的 TransformerBlock（来自 core/block.py）
    #   4) ln_final 最后一层 LayerNorm
    #   5) lm_head  输出线性层（把 32 维向量映射成 8 个字的打分）
    model = MiniTransformer(
        vocab_size=len(vocab),  # 8：词表大小
        d_model=D_MODEL,  # 32：每个字用多少维向量表示（来自 core/protocol.py）
        n_heads=N_HEADS,  # 4：多头注意力的头数，每头 32/4 = 8 维
        d_ff=D_FF,  # 128：FFN 内部先扩宽到的维度（4 × d_model）
        n_layers=2,  # 2：把 TransformerBlock 叠 2 层
        max_len=64,  # 64：模型最多能处理多长的句子
    )

    # [PyTorch 自带：nn.Module.eval] 把模型切到“推理/演示模式”（关闭 dropout 的随机清零）
    model.eval()

    # [PyTorch 自带：nn.Module.parameters / Tensor.numel]
    # model.parameters() 遍历模型里所有可训练权重矩阵；p.numel() 是单个矩阵里的元素个数
    n_params = sum(p.numel() for p in model.parameters())
    print(f"模型已创建：2 层 Pre-Norm Transformer，总参数量 = {n_params:,}\n")

    # ============================================================
    # 第 3 步：整句前向传播（数据从头到尾走一遍模型）
    # ============================================================
    # [PyTorch 自带] with torch.no_grad(): 告诉 PyTorch 这里只做推理、不用算梯度（省内存、跑得快）
    with torch.no_grad():
        # [自己写的：core/model.py -> MiniTransformer.forward]
        # PyTorch 约定：写 model(...) 会自动调用 model.forward(...)（类似 C++ 重载了 operator()）
        # 内部做的事：
        #   token_ids -> 查词向量 + 加位置编码 -> 造因果掩码(core/attn.py)
        #   -> 依次过 Block 0 和 Block 1(core/block.py) -> ln_final -> lm_head
        # 返回 3 个值：
        #   logits    形状 (1, 5, 8)：5 个位置各自对词表 8 个字的打分
        #   attn_list 列表，含 2 层的注意力权重矩阵，每层形状 (1, 4, 5, 5)
        #   trace     每一步的名字和形状记录，专门用来下面打印看流程
        logits, attn_list, trace = model(token_ids, return_trace=True)

    print("== 前向传播逐层形状 ==")
    for step_name, shape in trace:
        print(f"  {step_name:<36} {shape}")
    print(
        f"  每层注意力权重 A 的形状:             {tuple(attn_list[0].shape)}  (B, 头数, n, n)\n"
    )

    # ============================================================
    # 第 4 步：把最后一个位置的打分变成“预测下一个字的概率”
    # ============================================================
    # logits 形状是 (B=1, n=5, vocab_size=8)：
    #   下标 [0, -1, :] 表示：取第 0 条句子、最后一个字（位置 4，“果”）输出的那 8 个打分
    #   为什么只取最后一个字？因为因果掩码下，最后一个字看完了整句“我爱吃苹果”，
    #   它的输出就是模型对“第 6 个字应该是什么”的预测！
    # [自己写的：core/attn.py -> softmax_lastdim] 把这 8 个可正可负的打分转成和为 1 的概率
    next_probs = softmax_lastdim(logits[0, -1, :])

    print('== 根据 "我爱吃苹果" 预测下一个字的概率（当前权重随机，尚未训练）==')
    # zip(vocab, ...) 把词表里的字和对应的概率两两配对打印
    for ch, p in zip(vocab, next_probs.tolist()):
        print(f"  {ch}: {p:.4f}")

    # ============================================================
    # 第 5 步：自回归逐步生成（GPT 写文章的真实工作方式）
    # ============================================================
    # [自己写的：core/model.py -> MiniTransformer.generate]
    # 内部是一个循环 3 次的 for 循环：
    #   第 1 轮：把“我爱吃苹果”喂进 forward() -> 取最后一个位置概率最大的字（比如“猫”）-> 拼成“我爱吃苹果猫”
    #   第 2 轮：把“我爱吃苹果猫”喂进 forward() -> 再吐 1 个字 -> 拼到末尾
    #   第 3 轮：再吐 1 个字 -> 返回最终编号序列，形状 (1, 5 + 3) = (1, 8)
    out_ids = model.generate(token_ids, max_new_tokens=3)

    # 用前面建的 itos 字典，把编号列表 [0, 1, 2, 3, 4, 5, 3, 1] 逐个翻译回汉字并拼成字符串
    out_text = "".join(itos[i] for i in out_ids[0].tolist())
    print("\n== 自回归续写 3 个字（随机权重演示流程）==")
    print(f"  {text!r}  ->  {out_text!r}")


# Python 惯例：只有直接运行本文件（python main.py）时才执行 main()；
# 如果是被别的脚本 import，则不会自动执行
if __name__ == "__main__":
    main()
