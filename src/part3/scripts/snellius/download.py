"""Download every model and dataset Part 3 needs into $HF_HOME (run on a LOGIN node: compute nodes run offline).

    python scripts/snellius/download.py                 # everything
    python scripts/snellius/download.py --skip-llama    # without the gated Llama models
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).absolute().parents[2] / "src"))
from bib.llm import MODELS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--skip-llama", action="store_true")
ap.add_argument("--skip-data", action="store_true")
args = ap.parse_args()
print("HF_HOME =", os.environ.get("HF_HOME"))

from huggingface_hub import snapshot_download  # noqa: E402

PATTERNS = ["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "*.tiktoken", "tokenizer*", "*.py"]
extra = ["Helsinki-NLP/opus-mt-en-de", "Helsinki-NLP/opus-mt-de-en", "sentence-transformers/all-MiniLM-L6-v2"]
for name, repo in list(MODELS.items()) + [(r, r) for r in extra]:
    if args.skip_llama and "llama" in repo.lower():
        continue
    try:
        snapshot_download(repo, allow_patterns=PATTERNS + (["*.bin", "*.spm"] if "opus-mt" in repo else []))
        print(f"ok   {name:12s} {repo}")
    except Exception as e:  # noqa: BLE001
        msg = str(e).splitlines()[0][:160]
        print(f"FAIL {name:12s} {repo}: {msg}")
        if "llama" in repo.lower():
            print("     -> gated model: accept the licence on its Hugging Face page and run `hf auth login` first")

if not args.skip_data:
    from datasets import load_dataset
    for s in ("train", "dev", "test"):
        print("bias_in_bios", s, len(load_dataset("LabHC/bias_in_bios", split=s)))
    print("wiki_bio test", len(load_dataset("thoughtworks/wiki_bio", split="test")))
