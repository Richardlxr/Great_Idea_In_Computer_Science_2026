"""阶段 5（G6-A）：加载训练好的 CharGPT checkpoint，按指定开头续写网络小说。

用法：
    uv run python advance/my_solution/charlm/sample.py \
        --ckpt /path/to/ckpt_best.pt \
        --data-dir /path/to/processed \
        --prompt "林尘睁开双眼，看着眼前悬浮的金色面板，" \
        --max-new-tokens 300 --temperature 0.8 --top-k 40
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from gpt import CharGPT, GPTConfig  # noqa: E402
from train import load_vocab  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sample text continuations from a trained CharGPT checkpoint")
    p.add_argument("--ckpt", type=Path, required=True, help="Checkpoint file (.pt)")
    p.add_argument("--data-dir", type=Path, required=True, help="Directory containing vocab.json")
    p.add_argument("--prompt", type=str, default="林尘睁开双眼，看着眼前悬浮的金色面板，", help="Prompt text")
    p.add_argument("--max-new-tokens", type=int, default=300, help="Number of characters to generate")
    p.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature (0 = greedy)")
    p.add_argument("--top-k", type=int, default=40, help="Top-k cutoff (0 = disabled)")
    p.add_argument("--top-p", type=float, default=0.95, help="Top-p nucleus threshold")
    p.add_argument("--num-samples", type=int, default=1, help="Number of samples to generate")
    p.add_argument("--seed", type=int, default=42, help="Sampling seed")
    return p.parse_args()


def main():
    args = parse_args()
    device = (
        torch.device("cuda")
        if torch.cuda.is_available()
        else torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    )
    stoi, itos = load_vocab(args.data_dir)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**ckpt["config"])
    model = CharGPT(cfg).to(device).eval()
    model.load_state_dict(ckpt["model"])

    unk_id = stoi.get("<unk>", 0)
    ids = [stoi.get(ch, unk_id) for ch in args.prompt]
    x = torch.tensor([ids], dtype=torch.long, device=device)

    print(
        f"[Sample] preset={ckpt.get('preset')} | step={ckpt.get('step')} | "
        f"val_loss={ckpt.get('val_loss', float('nan')):.4f} | device={device}\n"
    )
    for idx in range(args.num_samples):
        torch.manual_seed(args.seed + idx)
        out = model.generate(
            x,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k if args.top_k > 0 else None,
            top_p=args.top_p,
        )
        text = "".join(itos[i] if i < len(itos) else "" for i in out[0].tolist())
        print(f"--- 样例 {idx + 1} (temp={args.temperature}, top_k={args.top_k}) ---")
        print(text)
        print()


if __name__ == "__main__":
    main()
