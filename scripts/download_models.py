#!/usr/bin/env python3
import argparse
import os
import time
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download


def _retry(name: str, fn, attempts: int = 5, delay: float = 2.0):
    last_err = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as err:
            last_err = err
            wait = delay * (2 ** i)
            print(f"{name} failed (attempt {i+1}/{attempts}): {err}")
            print(f"Retrying in {wait:.1f}s...")
            time.sleep(wait)
    raise last_err


def download_stt(dest: Path, model_id: str):
    target = dest / "stt" / model_id.replace("/", "__")
    target.mkdir(parents=True, exist_ok=True)
    _retry(
        "STT snapshot_download",
        lambda: snapshot_download(
            repo_id=model_id,
            local_dir=target,
            local_dir_use_symlinks=False,
        ),
    )
    return target


def download_llm(dest: Path, repo_id: str, filename: str):
    target = dest / "llm"
    target.mkdir(parents=True, exist_ok=True)
    path = _retry(
        "LLM hf_hub_download",
        lambda: hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=target,
            local_dir_use_symlinks=False,
        ),
    )
    return Path(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        default=".cache/model",
        help="Root directory to store models (default: .cache/model)",
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

    stt_repo = "Systran/faster-whisper-small"
    llm_repo = "Qwen/Qwen2.5-3B-Instruct-GGUF"
    llm_file = "qwen2.5-3b-instruct-q5_k_m.gguf"
    stt_path = download_stt(root, stt_repo)
    llm_path = download_llm(root, llm_repo, llm_file)

    print("Downloaded models:")
    print(f"STT: {stt_path}")
    print(f"LLM: {llm_path}")


if __name__ == "__main__":
    main()
