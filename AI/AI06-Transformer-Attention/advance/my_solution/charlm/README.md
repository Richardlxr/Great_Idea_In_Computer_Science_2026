# `charlm/`: Stage 5 (G6-A) Web-Novel Corpus Pipeline

Scripts for acquiring, cleaning, shuangwen-filtering, and tokenizing Chinese web novels for the character-level GPT.

> **Copyright & Git boundary**: Raw novels, cleaned texts, `.bin` arrays, and model checkpoints are NEVER committed to git (blocked by `.gitignore` and stored outside `repo/`).

## Directory layout on `pc-wsl`

- **Disposable raw + intermediate workspace** (on Windows D: with 500+ GB free; safe to delete completely after `tokenize` finishes):
  `/mnt/d/web-novels-materials/` (`D:\web-novels-materials\`)
  - `wdndev/` — `wdndev/webnovel-chinese` (10 JSONL shards, ~39 GB)
  - `ciweimao/` — `chenrm/webnovel-ciweimao` (49 Parquet shards, ~0.94 GB compressed)
  - `cleaned/` — intermediate filtered book shards & `book_manifest.tsv`
- **Standalone training dataset** (fast WSL ext4 SSD; ~9 GB total for 4B chars in `uint16`):
  `~/lxr/ai06/data/processed/`
  - `train.bin`, `val.bin`, `test.bin` — `np.uint16` memmap arrays, split strictly by book (zero cross-book leakage)
  - `cooldown.bin` — top high-`shuang_score` subset of `train` for optional Stage 5b final cooldown fine-tuning
  - `vocab.json` — character vocabulary built strictly from `train` (`0=<unk>`, `1=<bos>`, `2=<eos>`)
  - `meta.json`, `stats.json`, `selected_books.tsv`, `rejected_sample.tsv` — exact split & cleaning audit trail for G6-A/G7 reports

## Usage on `pc-wsl`

Run inside `tmux` from `~/lxr/ai06/repo/AI/AI06-Transformer-Attention`:

```bash
# 1. Download Scheme 2 raw datasets (resumable, hf-mirror direct with HF fallback)
uv run python advance/my_solution/charlm/download_corpus.py \
  --raw-dir /mnt/d/web-novels-materials \
  --workers 4

# 2. Clean, filter out romance/farming/NSFW/Traditional, score shuangwen, split & tokenize
uv run --with pyarrow python advance/my_solution/charlm/prepare_corpus.py all \
  --raw-dir /mnt/d/web-novels-materials \
  --out-dir ~/lxr/ai06/data/processed \
  --max-chars 4000000000 \
  --vocab-size 6000
```

Once `~/lxr/ai06/data/processed/meta.json` and `*.bin` are generated, `/mnt/d/web-novels-materials/` (`D:\web-novels-materials\`) is no longer needed and can be deleted anytime.

## Loading in Stage 5 training

```python
import json, numpy as np
from pathlib import Path

proc = Path.home() / "lxr/ai06/data/processed"
meta = json.loads((proc / "meta.json").read_text())
vocab = json.loads((proc / "vocab.json").read_text())
train_ids = np.memmap(proc / "train.bin", dtype=np.uint16, mode="r")
val_ids = np.memmap(proc / "val.bin", dtype=np.uint16, mode="r")
```
