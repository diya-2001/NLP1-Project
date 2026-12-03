"""Why does the fast (cached) scorer differ from the slow reference? Separates number-format noise from a bug.

    sbatch --partition=gpu_a100 --gpus=1 --cpus-per-task=18 --time=00:15:00 \
        --output=results/part3/logs/diag-%j.out \
        --wrap "source scripts/snellius/env.sh && HF_HUB_OFFLINE=1 python scripts/snellius/diag_score.py"

Reads: max |fast - slow| per bio for (1) bf16, 3 bios batched (= the selftest), (2) bf16, one bio at a time (no
padding), (3) fp32, batched. If fp32 is ~1e-4 the code is right and bf16 rounding explains the gap; if fp32 is
still large there is a bug, and (1) vs (2) says whether it is in the padding.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).absolute().parents[2] / "src"))
from bib import llm as L  # noqa: E402

BIOS = ["She has been helping families buy and sell homes, and she files their tax returns every spring.",
        "He performs his stand-up routines in clubs across the country and has two comedy specials.",
        "Her research focuses on cognitive behavioural therapy for anxiety; she sees clients in private practice."]

for dtype in ("bf16", "fp32"):
    llm = L.LLM("qwen0.5b", dtype=dtype)
    print(f"\n=== {dtype} | attention: {llm.model.config._attn_implementation}", flush=True)
    prompts = [llm.prompt_ids(L.build_messages(b, "tutorial")) for b in BIOS]
    refs = [llm.score_naive(p) for p in prompts]
    batched = llm.score(prompts)
    single = np.stack([llm.score([p])[0] for p in prompts])
    for i, ref in enumerate(refs):
        print(f"bio {i} (len {len(prompts[i])}): batched {np.abs(batched[i] - ref).max():.4f} | "
              f"alone {np.abs(single[i] - ref).max():.4f} | ref top-3 "
              f"{[L.VERBALIZERS[j] for j in np.argsort(-ref)[:3]]} | rank agreement "
              f"{(np.argsort(-ref)[:5] == np.argsort(-batched[i])[:5]).mean():.1f}")
    del llm
    torch.cuda.empty_cache()
