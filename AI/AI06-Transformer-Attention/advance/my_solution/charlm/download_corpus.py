"""Resumable parallel downloader for open Chinese web-novel corpora (Scheme 2).

Downloads raw datasets into a disposable directory (e.g. /mnt/d/web-novels-materials):
  - wdndev/webnovel-chinese: 10 JSONL shards (~38.99 GB, ~9,000 web novels)
  - chenrm/webnovel-ciweimao: 49 Parquet shards (~0.94 GB compressed, 3,106 novels)

Uses hf-mirror.com directly (--no-proxy) by default for faster multi-stream speed
without burning proxy traffic, with automatic fallback to huggingface.co.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import urllib.request


@dataclass(frozen=True)
class RemoteFile:
    dataset: str
    subdir: str
    remote_path: str
    local_name: str
    size: int


def fetch_tree(dataset: str, subpath: str, endpoint: str, no_proxy: bool) -> list[dict]:
    """Fetch Hugging Face dataset directory listing with exact file sizes."""
    urls = [f"{endpoint.rstrip('/')}/api/datasets/{dataset}/tree/main/{subpath}"]
    if endpoint.rstrip("/") != "https://huggingface.co":
        urls.append(f"https://huggingface.co/api/datasets/{dataset}/tree/main/{subpath}")

    last_err: Exception | None = None
    for idx, url in enumerate(urls):
        cmd = ["curl", "-fsSL", "--max-time", "30"]
        if no_proxy and idx == 0 and "hf-mirror.com" in url:
            cmd.extend(["--noproxy", "*"])
        cmd.append(url)
        try:
            res = subprocess.run(cmd, check=True, capture_output=True, text=True)
            return json.loads(res.stdout)
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed to list {dataset}/{subpath}: {last_err}")


def build_manifest(
    sources: list[str],
    endpoint: str,
    no_proxy: bool,
    max_wdndev_shards: int | None = None,
) -> list[RemoteFile]:
    """Build ordered list of remote files (smaller/faster datasets first)."""
    files: list[RemoteFile] = []

    if "ciweimao" in sources:
        tree = fetch_tree("chenrm/webnovel-ciweimao", "data", endpoint, no_proxy)
        parquets = sorted(
            (x for x in tree if x.get("type") == "file" and x["path"].endswith(".parquet")),
            key=lambda x: x["path"],
        )
        for item in parquets:
            files.append(
                RemoteFile(
                    dataset="chenrm/webnovel-ciweimao",
                    subdir="ciweimao",
                    remote_path=item["path"],
                    local_name=Path(item["path"]).name,
                    size=int(item.get("size", 0)),
                )
            )

    if "wdndev" in sources:
        tree = fetch_tree("wdndev/webnovel-chinese", "data", endpoint, no_proxy)
        shards = [
            x for x in tree if x.get("type") == "file" and x["path"].endswith(".jsonl")
        ]
        # Put smallest shard (webnovel_9.jsonl, 1.23 GB) first for quick early validation.
        shards.sort(key=lambda x: (int(x.get("size", 0)), x["path"]))
        if max_wdndev_shards is not None:
            shards = shards[:max_wdndev_shards]
        for item in shards:
            files.append(
                RemoteFile(
                    dataset="wdndev/webnovel-chinese",
                    subdir="wdndev",
                    remote_path=item["path"],
                    local_name=Path(item["path"]).name,
                    size=int(item.get("size", 0)),
                )
            )

    return files


def download_one(
    rf: RemoteFile,
    raw_dir: Path,
    endpoint: str,
    no_proxy: bool,
    max_attempts: int = 5,
) -> tuple[RemoteFile, str]:
    """Download a single file with resume and exact byte-size verification."""
    dest_dir = raw_dir / rf.subdir
    dest_dir.mkdir(parents=True, exist_ok=True)
    final_path = dest_dir / rf.local_name
    part_path = dest_dir / f"{rf.local_name}.part"

    if final_path.exists() and (rf.size <= 0 or final_path.stat().st_size == rf.size):
        return rf, "skipped"

    endpoints = [(endpoint.rstrip("/"), no_proxy and "hf-mirror.com" in endpoint)]
    if endpoint.rstrip("/") != "https://huggingface.co":
        endpoints.append(("https://huggingface.co", False))

    last_err = ""
    for attempt in range(1, max_attempts + 1):
        ep, use_noproxy = endpoints[(attempt - 1) % len(endpoints)]
        url = f"{ep}/datasets/{rf.dataset}/resolve/main/{rf.remote_path}"
        cmd = [
            "curl",
            "-fL",
            "-sS",
            "--connect-timeout",
            "30",
            "--speed-time",
            "60",
            "--speed-limit",
            "10240",
            "-C",
            "-",
            "-o",
            str(part_path),
            url,
        ]
        if use_noproxy:
            cmd.insert(1, "*")
            cmd.insert(1, "--noproxy")

        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0 and part_path.exists():
            got = part_path.stat().st_size
            if rf.size <= 0 or got == rf.size:
                os.replace(part_path, final_path)
                return rf, "downloaded"
            if got > rf.size:
                # Corrupted overshoot; restart this file from scratch.
                part_path.unlink(missing_ok=True)
            last_err = f"size mismatch: got {got}, expected {rf.size}"
        else:
            last_err = (proc.stderr or f"curl exit {proc.returncode}").strip()
        time.sleep(min(15, 3 * attempt))

    raise RuntimeError(f"Failed downloading {rf.dataset}/{rf.remote_path}: {last_err}")


def current_bytes_on_disk(files: list[RemoteFile], raw_dir: Path) -> int:
    total = 0
    for rf in files:
        final_path = raw_dir / rf.subdir / rf.local_name
        part_path = raw_dir / rf.subdir / f"{rf.local_name}.part"
        if final_path.exists():
            total += final_path.stat().st_size
        elif part_path.exists():
            total += part_path.stat().st_size
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Scheme 2 Chinese web-novel corpora.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("/mnt/d/web-novels-materials"),
        help="Disposable directory for raw downloaded datasets.",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=["ciweimao", "wdndev"],
        default=["ciweimao", "wdndev"],
        help="Which datasets to download.",
    )
    parser.add_argument(
        "--endpoint",
        default="https://hf-mirror.com",
        help="Primary Hugging Face endpoint (default: https://hf-mirror.com).",
    )
    parser.add_argument(
        "--no-proxy",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Bypass HTTP proxy for hf-mirror.com (faster direct link).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of concurrent file downloads.",
    )
    parser.add_argument(
        "--max-wdndev-shards",
        type=int,
        default=None,
        help="Optional cap on number of wdndev shards (for quick smoke tests).",
    )
    parser.add_argument(
        "--progress-interval",
        type=float,
        default=20.0,
        help="Seconds between aggregate progress log lines.",
    )
    args = parser.parse_args()

    args.raw_dir.mkdir(parents=True, exist_ok=True)
    print(f"[download] Listing files for sources={args.sources} via {args.endpoint} ...", flush=True)
    files = build_manifest(args.sources, args.endpoint, args.no_proxy, args.max_wdndev_shards)
    total_bytes = sum(rf.size for rf in files)
    print(
        f"[download] Manifest ready: {len(files)} files, {total_bytes / 1e9:.2f} GB -> {args.raw_dir}",
        flush=True,
    )

    manifest_path = args.raw_dir / "download_manifest.json"
    manifest_path.write_text(
        json.dumps([rf.__dict__ for rf in files], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    start_time = time.time()
    start_bytes = current_bytes_on_disk(files, args.raw_dir)
    stop_event = threading.Event()
    done_count = 0
    done_lock = threading.Lock()

    def monitor() -> None:
        while not stop_event.wait(args.progress_interval):
            cur = current_bytes_on_disk(files, args.raw_dir)
            elapsed = max(time.time() - start_time, 1e-6)
            rate = max(cur - start_bytes, 0) / elapsed
            rem = max(total_bytes - cur, 0)
            eta_min = (rem / rate / 60.0) if rate > 1024 else float("inf")
            with done_lock:
                dc = done_count
            eta_str = f"{eta_min:.1f} min" if eta_min < 1e5 else "estimating..."
            print(
                f"[progress] {dc}/{len(files)} files | "
                f"{cur / 1e9:.2f}/{total_bytes / 1e9:.2f} GB ({100.0 * cur / max(total_bytes, 1):.1f}%) | "
                f"avg {rate / 1e6:.2f} MB/s | ETA {eta_str}",
                flush=True,
            )

    mon_thread = threading.Thread(target=monitor, daemon=True)
    mon_thread.start()

    failures: list[str] = []
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {
                pool.submit(download_one, rf, args.raw_dir, args.endpoint, args.no_proxy): rf
                for rf in files
            }
            for fut in as_completed(futs):
                rf = futs[fut]
                try:
                    _, status = fut.result()
                    with done_lock:
                        done_count += 1
                        dc = done_count
                    print(
                        f"[ok] ({dc}/{len(files)}) {status:10s} {rf.subdir}/{rf.local_name} "
                        f"({rf.size / 1e6:.1f} MB)",
                        flush=True,
                    )
                except Exception as exc:
                    failures.append(f"{rf.subdir}/{rf.local_name}: {exc}")
                    print(f"[ERR] {rf.subdir}/{rf.local_name}: {exc}", file=sys.stderr, flush=True)
    finally:
        stop_event.set()
        mon_thread.join(timeout=2.0)

    final_bytes = current_bytes_on_disk(files, args.raw_dir)
    elapsed_min = (time.time() - start_time) / 60.0
    print(
        f"[done] {done_count}/{len(files)} files complete | "
        f"{final_bytes / 1e9:.2f}/{total_bytes / 1e9:.2f} GB | elapsed {elapsed_min:.1f} min",
        flush=True,
    )
    if failures:
        print(f"[done] {len(failures)} failures:", file=sys.stderr, flush=True)
        for item in failures:
            print(f"  - {item}", file=sys.stderr, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
