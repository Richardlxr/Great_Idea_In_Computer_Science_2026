"""阶段 5（G6-A）：字符级 GPT 训练脚本（支持单卡、多卡 4×4090 DDP、bf16、梯度累积与断点续训）。

用法示例：
  # 1. 本地 CPU / 单卡快速冒烟测试
  uv run python advance/my_solution/charlm/train.py \
      --data-dir /path/to/processed --out-dir /path/to/run_s --preset S --max-steps 500

  # 2. 4×RTX 4090 多卡 DDP 训练（推荐使用 bf16 + torch.compile）
  torchrun --standalone --nproc_per_node=4 advance/my_solution/charlm/train.py \
      --data-dir /tmp/ai06_tmp/data/processed \
      --out-dir /tmp/ai06_tmp/runs/gpt_L \
      --preset L --max-steps 20000 --batch-size 64 --grad-accum 2 --compile
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

# 兼容直接按脚本路径运行
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from gpt import CharGPT, GPTConfig, PRESETS  # noqa: E402


def setup_distributed():
    """检测是否由 torchrun 启动；返回 (is_ddp, rank, local_rank, world_size, device)。"""
    is_ddp = int(os.environ.get("RANK", -1)) != -1
    if is_ddp:
        dist.init_process_group(backend="nccl")
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
    else:
        rank = 0
        local_rank = 0
        world_size = 1
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    return is_ddp, rank, local_rank, world_size, device


def get_batch(
    data: np.memmap,
    batch_size: int,
    block_size: int,
    device: torch.device,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """从 uint16 memmap 随机采一批连续片段；目标 y 是输入 x 右移 1 位（预测下一个字符）。"""
    max_start = len(data) - block_size - 1
    ix = rng.integers(0, max_start, size=batch_size)
    x_np = np.stack([data[i : i + block_size] for i in ix]).astype(np.int64)
    y_np = np.stack([data[i + 1 : i + 1 + block_size] for i in ix]).astype(np.int64)
    x = torch.from_numpy(x_np)
    y = torch.from_numpy(y_np)
    if device.type == "cuda":
        x = x.pin_memory().to(device, non_blocking=True)
        y = y.pin_memory().to(device, non_blocking=True)
    else:
        x = x.to(device)
        y = y.to(device)
    return x, y


@torch.no_grad()
def estimate_loss(
    model: CharGPT,
    train_data: np.memmap,
    val_data: np.memmap,
    eval_iters: int,
    batch_size: int,
    block_size: int,
    device: torch.device,
    amp_ctx,
    eval_seed: int = 12345,
) -> dict[str, float]:
    """用固定随机种子评估 train / val 损失，保证各步验证曲线平滑可比。"""
    model.eval()
    out: dict[str, float] = {}
    for split, data in (("train", train_data), ("val", val_data)):
        rng = np.random.default_rng(eval_seed)
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(data, batch_size, block_size, device, rng)
            with amp_ctx:
                _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = float(losses.mean().item())
    model.train()
    return out


def get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    """线性预热 + 余弦退火学习率调度。"""
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if step >= max_steps:
        return min_lr
    ratio = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return min_lr + coeff * (max_lr - min_lr)


def build_optimizer(model: CharGPT, lr: float, weight_decay: float, device: torch.device):
    """二维及以上权重施加 weight decay，LayerNorm / bias 不衰减（GPT 标准做法）。"""
    decay_params = []
    nodecay_params = []
    seen = set()
    for _, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.dim() >= 2:
            decay_params.append(p)
        else:
            nodecay_params.append(p)
    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    use_fused = device.type == "cuda"
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), fused=use_fused)


def load_vocab(data_dir: Path) -> tuple[dict[str, int], list[str]]:
    vocab_obj = json.loads((data_dir / "vocab.json").read_text(encoding="utf-8"))
    if isinstance(vocab_obj, dict) and "id2char" in vocab_obj:
        itos = vocab_obj["id2char"]
        stoi = vocab_obj.get("char2id", {ch: i for i, ch in enumerate(itos)})
    elif isinstance(vocab_obj, dict) and "char2id" in vocab_obj:
        stoi = vocab_obj["char2id"]
        itos = [ch for ch, _ in sorted(stoi.items(), key=lambda kv: kv[1])]
    elif isinstance(vocab_obj, dict) and "itos" in vocab_obj:
        itos = vocab_obj["itos"]
        stoi = vocab_obj.get("stoi", {ch: i for i, ch in enumerate(itos)})
    elif isinstance(vocab_obj, dict) and "stoi" in vocab_obj:
        stoi = vocab_obj["stoi"]
        itos = [ch for ch, _ in sorted(stoi.items(), key=lambda kv: kv[1])]
    elif isinstance(vocab_obj, list):
        itos = vocab_obj
        stoi = {ch: i for i, ch in enumerate(itos)}
    else:
        stoi = vocab_obj
        itos = [ch for ch, _ in sorted(stoi.items(), key=lambda kv: kv[1])]
    return stoi, itos


def sample_preview(
    model: CharGPT,
    stoi: dict[str, int],
    itos: list[str],
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 120,
    seed: int = 42,
) -> str:
    torch.manual_seed(seed)
    unk_id = stoi.get("<unk>", 0)
    ids = [stoi.get(ch, unk_id) for ch in prompt]
    if not ids:
        ids = [stoi.get("<bos>", 1)]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(x, max_new_tokens=max_new_tokens, temperature=0.8, top_k=40, top_p=0.95)
    return "".join(itos[i] if i < len(itos) else "" for i in out[0].tolist())


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train character-level Pre-Norm GPT on web-novel corpus")
    p.add_argument("--data-dir", type=Path, required=True, help="Directory containing train.bin/val.bin/vocab.json")
    p.add_argument("--train-file", type=str, default="train.bin", help="Training binary filename (e.g. train.bin or cooldown.bin)")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for checkpoints, metrics, samples")
    p.add_argument("--preset", choices=list(PRESETS.keys()), default="S", help="Model size preset")
    p.add_argument("--block-size", type=int, default=None, help="Override context length")
    p.add_argument("--dropout", type=float, default=None, help="Override dropout")
    p.add_argument("--batch-size", type=int, default=32, help="Micro-batch size per GPU")
    p.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps")
    p.add_argument("--max-steps", type=int, default=5000, help="Total optimizer update steps")
    p.add_argument("--warmup-steps", type=int, default=300, help="Linear LR warmup steps")
    p.add_argument("--lr", type=float, default=3e-4, help="Peak learning rate")
    p.add_argument("--min-lr", type=float, default=3e-5, help="Minimum cosine learning rate")
    p.add_argument("--weight-decay", type=float, default=0.1, help="AdamW weight decay")
    p.add_argument("--grad-clip", type=float, default=1.0, help="Global grad norm clip")
    p.add_argument("--eval-interval", type=int, default=250, help="Evaluate & save checkpoint every N steps")
    p.add_argument("--eval-iters", type=int, default=40, help="Number of batches per evaluation")
    p.add_argument("--log-interval", type=int, default=20, help="Print training stats every N steps")
    p.add_argument("--sample-prompt", type=str, default="林尘睁开双眼，看着眼前悬浮的金色面板，嘴角微微上扬：", help="Prompt for periodic generation")
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16", help="Compute dtype on CUDA")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile (CUDA)")
    p.add_argument("--resume", type=Path, default=None, help="Resume from checkpoint path")
    p.add_argument("--init-from", type=Path, default=None, help="Initialize weights only from checkpoint (e.g. for cooldown)")
    p.add_argument("--seed", type=int, default=42, help="Base random seed")
    return p.parse_args()


def main():
    args = parse_args()
    is_ddp, rank, local_rank, world_size, device = setup_distributed()
    is_master = rank == 0

    torch.manual_seed(args.seed + rank)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # 读取词表与二进制数据
    stoi, itos = load_vocab(args.data_dir)
    vocab_size = len(itos)
    train_data = np.memmap(args.data_dir / args.train_file, dtype=np.uint16, mode="r")
    val_data = np.memmap(args.data_dir / "val.bin", dtype=np.uint16, mode="r")

    # 构建模型配置
    preset_kw = dict(PRESETS[args.preset])
    if args.block_size is not None:
        preset_kw["block_size"] = args.block_size
    if args.dropout is not None:
        preset_kw["dropout"] = args.dropout
    cfg = GPTConfig(vocab_size=vocab_size, **preset_kw)

    start_step = 0
    best_val_loss = float("inf")
    ckpt = None
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        cfg = GPTConfig(**ckpt["config"])
        start_step = int(ckpt["step"])
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
    elif args.init_from is not None:
        ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
        cfg = GPTConfig(**ckpt["config"])

    raw_model = CharGPT(cfg).to(device)
    if ckpt is not None:
        raw_model.load_state_dict(ckpt["model"])

    optimizer = build_optimizer(raw_model, args.lr, args.weight_decay, device)
    if args.resume is not None and ckpt is not None:
        optimizer.load_state_dict(ckpt["optimizer"])

    # 混合精度上下文
    if device.type == "cuda" and args.dtype == "bf16" and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
        amp_ctx = torch.amp.autocast(device_type="cuda", dtype=amp_dtype)
        scaler = None
    elif device.type == "cuda" and args.dtype == "fp16":
        amp_dtype = torch.float16
        amp_ctx = torch.amp.autocast(device_type="cuda", dtype=amp_dtype)
        scaler = torch.amp.GradScaler("cuda")
    else:
        amp_dtype = torch.float32
        amp_ctx = nullcontext()
        scaler = None

    model: nn.Module = raw_model
    if args.compile and device.type == "cuda":
        model = torch.compile(model)
    if is_ddp:
        model = DDP(model, device_ids=[local_rank])

    tokens_per_step = args.batch_size * cfg.block_size * args.grad_accum * world_size
    if is_master:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        run_meta = {
            "preset": args.preset,
            "config": cfg.to_dict(),
            "n_params": raw_model.num_parameters(),
            "world_size": world_size,
            "device": str(device),
            "amp_dtype": str(amp_dtype),
            "batch_size_per_gpu": args.batch_size,
            "grad_accum": args.grad_accum,
            "tokens_per_step": tokens_per_step,
            "max_steps": args.max_steps,
            "total_train_tokens": tokens_per_step * args.max_steps,
            "train_file": args.train_file,
            "train_corpus_tokens": int(len(train_data)),
            "val_corpus_tokens": int(len(val_data)),
        }
        (args.out_dir / "run_meta.json").write_text(
            json.dumps(run_meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            f"[CharGPT-{args.preset}] params={raw_model.num_parameters():,} | "
            f"world_size={world_size} | dtype={amp_dtype} | "
            f"tokens/step={tokens_per_step:,} | total_tokens={tokens_per_step * args.max_steps / 1e6:.1f}M"
        )
        print(f"  train={args.train_file} ({len(train_data):,} tokens) | val=val.bin ({len(val_data):,} tokens)")

    rng = np.random.default_rng(args.seed + 1000 * rank + start_step)
    metrics_path = args.out_dir / "metrics.jsonl"
    samples_path = args.out_dir / "samples.txt"

    t0 = time.perf_counter()
    running_loss = 0.0
    log_steps = 0

    for step in range(start_step, args.max_steps + 1):
        # 定期评估、存 checkpoint、生成续写样例
        if step % args.eval_interval == 0 or step == args.max_steps:
            if is_master:
                losses = estimate_loss(
                    raw_model,
                    train_data,
                    val_data,
                    args.eval_iters,
                    args.batch_size,
                    cfg.block_size,
                    device,
                    amp_ctx,
                )
                seen_tokens = step * tokens_per_step
                val_ppl = math.exp(min(20.0, losses["val"]))
                lr_now = get_lr(step, args.warmup_steps, args.max_steps, args.lr, args.min_lr)
                print(
                    f"[eval step {step:6d}] tokens={seen_tokens/1e6:7.2f}M | "
                    f"train_loss={losses['train']:.4f} | val_loss={losses['val']:.4f} | "
                    f"val_ppl={val_ppl:.2f} | lr={lr_now:.2e}",
                    flush=True,
                )
                rec = {
                    "type": "eval",
                    "step": step,
                    "seen_tokens": seen_tokens,
                    "train_loss": losses["train"],
                    "val_loss": losses["val"],
                    "val_ppl": val_ppl,
                    "lr": lr_now,
                    "wall_time_s": round(time.perf_counter() - t0, 2),
                }
                with metrics_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

                if step > start_step or step == 0:
                    sample_text = sample_preview(raw_model, stoi, itos, args.sample_prompt, device)
                    with samples_path.open("a", encoding="utf-8") as f:
                        f.write(f"=== step {step} | val_loss={losses['val']:.4f} ===\n{sample_text}\n\n")

                state = {
                    "model": raw_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "config": cfg.to_dict(),
                    "step": step,
                    "best_val_loss": min(best_val_loss, losses["val"]),
                    "val_loss": losses["val"],
                    "preset": args.preset,
                }
                torch.save(state, args.out_dir / "ckpt_latest.pt")
                if losses["val"] < best_val_loss:
                    best_val_loss = losses["val"]
                    torch.save(state, args.out_dir / "ckpt_best.pt")

            if is_ddp:
                dist.barrier()

        if step == args.max_steps:
            break

        lr = get_lr(step, args.warmup_steps, args.max_steps, args.lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for micro in range(args.grad_accum):
            if is_ddp:
                model.require_backward_grad_sync = micro == args.grad_accum - 1
            x, y = get_batch(train_data, args.batch_size, cfg.block_size, device, rng)
            with amp_ctx:
                _, loss = model(x, y)
                loss = loss / args.grad_accum
            step_loss += float(loss.item())
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

        if scaler is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

        running_loss += step_loss
        log_steps += 1
        if is_master and (step + 1) % args.log_interval == 0:
            dt = time.perf_counter() - t0
            tok_s = (log_steps * tokens_per_step) / max(1e-6, dt)
            avg_loss = running_loss / log_steps
            print(
                f"step {step + 1:6d}/{args.max_steps} | loss={avg_loss:.4f} | "
                f"lr={lr:.2e} | {tok_s/1e3:6.1f}k tok/s",
                flush=True,
            )
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "type": "train",
                            "step": step + 1,
                            "seen_tokens": (step + 1) * tokens_per_step,
                            "loss": avg_loss,
                            "lr": lr,
                            "tok_per_sec": round(tok_s, 1),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            t0 = time.perf_counter()
            running_loss = 0.0
            log_steps = 0

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
