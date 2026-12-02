"""各阶段验证与对拍脚本的统一运行器（测试调度器）。

用法（在 AI06-Transformer-Attention 目录下）：
    uv run python advance/my_solution/scripts/run_checks.py all            # 依次运行阶段 1–4 检查
    uv run python advance/my_solution/scripts/run_checks.py stage1         # 只运行阶段 1
    uv run python advance/my_solution/scripts/run_checks.py stage2         # 只运行阶段 2
    uv run python advance/my_solution/scripts/run_checks.py stage3         # 只运行阶段 3
    uv run python advance/my_solution/scripts/run_checks.py stage4         # 只运行阶段 4（G5 干预实验）
    uv run python advance/my_solution/scripts/run_checks.py all --save-logs  # 同步写入 outputs/logs/stage*.txt
"""

import argparse
import contextlib
import importlib
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # advance/my_solution
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LOG_DIR = ROOT / "outputs" / "logs"

STAGES = {
    "stage1": ("阶段 1：单头对拍与交叉注意力", "scripts.check_single_head", LOG_DIR / "stage1.txt"),
    "stage2": ("阶段 2：多头注意力与 padding", "scripts.check_multi_head", LOG_DIR / "stage2.txt"),
    "stage3": ("阶段 3：最小 Pre-Norm Transformer 块", "scripts.check_block", LOG_DIR / "stage3.txt"),
    "stage4": ("阶段 4：G5 干预实验（位置、掩码、并行与逐步）", "scripts.exp_interventions", LOG_DIR / "stage4.txt"),
}


def run_stage(name, save_logs=False):
    title, mod_name, log_path = STAGES[name]
    fn = importlib.import_module(mod_name).run
    print(f"==================== {title} ====================")
    if not save_logs:
        fn()
        return

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fn()
    text = buf.getvalue()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(text, encoding="utf-8")
    print(text, end="")
    rel = log_path.relative_to(Path.cwd()) if log_path.is_relative_to(Path.cwd()) else log_path
    print(f"[日志已写入] {rel}\n")


def main():
    parser = argparse.ArgumentParser(description="运行 AI06 Advance 各阶段验证与对拍脚本")
    parser.add_argument(
        "target",
        nargs="?",
        default="all",
        choices=["all", *STAGES.keys()],
        help="要运行的阶段（默认 all）",
    )
    parser.add_argument(
        "--save-logs",
        action="store_true",
        help="将各阶段标准输出同步保存到 outputs/logs/stage*.txt",
    )
    args = parser.parse_args()

    targets = list(STAGES.keys()) if args.target == "all" else [args.target]
    for name in targets:
        run_stage(name, save_logs=args.save_logs)


if __name__ == "__main__":
    main()
