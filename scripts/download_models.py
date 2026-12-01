"""
One-time model downloader for offline execution and Git LFS persistence.

Downloads:
  1. Chat LLM (default: Qwen/Qwen2.5-0.5B-Instruct) -> ./models/llm/
     Sharded with max_shard_size="1500MB" to stay safely below GitHub Free's
     2 GB per-file Git LFS limit even when scaling up to 1.5B/3B models.
  2. Sentence-Transformer embeddings (all-MiniLM-L6-v2) -> ./models/embeddings/

Usage:
  python scripts/download_models.py
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

MODEL_ID = os.getenv("MODEL_ID", "Qwen/Qwen2.5-0.5B-Instruct")
EMBEDDING_MODEL_ID = os.getenv(
    "EMBEDDING_MODEL_ID", "sentence-transformers/all-MiniLM-L6-v2"
)
LLM_DIR = BASE_DIR / os.getenv("LLM_MODEL_DIR", "models/llm")
EMBEDDING_DIR = BASE_DIR / os.getenv("EMBEDDING_MODEL_DIR", "models/embeddings")


def download_llm() -> None:
    LLM_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[1/2] Downloading LLM '{MODEL_ID}' -> {LLM_DIR} ...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype="auto",
        low_cpu_mem_usage=True,
    )

    tokenizer.save_pretrained(LLM_DIR)
    model.save_pretrained(
        LLM_DIR,
        max_shard_size="1500MB",
        safe_serialization=True,
    )
    print(f"      Saved LLM weights to {LLM_DIR}")


def download_embeddings() -> None:
    EMBEDDING_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[2/2] Downloading Embeddings '{EMBEDDING_MODEL_ID}' -> {EMBEDDING_DIR} ...")

    embedder = SentenceTransformer(EMBEDDING_MODEL_ID)
    embedder.save(str(EMBEDDING_DIR))
    print(f"      Saved embedding model to {EMBEDDING_DIR}")


def print_summary() -> None:
    print("\nDownloaded files under ./models:")
    for directory in (LLM_DIR, EMBEDDING_DIR):
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                size_mb = path.stat().st_size / (1024 * 1024)
                if size_mb >= 1.0:
                    print(f"  - {path.relative_to(BASE_DIR)} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    download_llm()
    download_embeddings()
    print_summary()
    print("\nDone! Next, build the FAISS index and commit weights with Git LFS.")
