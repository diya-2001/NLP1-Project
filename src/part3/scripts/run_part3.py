"""Run Part 3 experiments (LLM prompting, LoRA fine-tuning, robustness sets) from a terminal or a Snellius job.

    python scripts/run_part3.py list                          # every group, its systems, and what is already done
    python scripts/run_part3.py selftest --model qwen0.5b     # checks scoring, parsing and one LoRA step (GPU, ~3 min)
    python scripts/run_part3.py run q1_models q1_instructions  # run groups in order (cached: finished parts are skipped)
    python scripts/run_part3.py run q1_shots --only similar   # only the systems whose name contains "similar"
    python scripts/run_part3.py run q1_models --limit 50      # quick test on 50 bios per split (nothing is cached)
    python scripts/run_part3.py classic                       # Parts 1-2 retrained on s0f0 -> robustness sets (CPU ok)

Groups and what they answer: see ``bib.part3.group`` and docs in scripts/snellius/README.md.
Results land in results/part3/ (see ``bib.part3``); copy that folder back to the laptop for the notebook.
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
import time
from pathlib import Path

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bib import llm as L, part3  # noqa: E402


class Log:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "a")

    def __call__(self, *a):
        msg = " ".join(str(x) for x in a)
        stamp = dt.datetime.now().strftime("%H:%M:%S")
        print(f"[{stamp}] {msg}", flush=True)
        self.f.write(f"[{stamp}] {msg}\n")
        self.f.flush()


def cmd_list(args):
    out = ROOT / "results" / "part3"
    for g in part3.GROUPS:
        print(f"\n== {g}")
        for kind, name, spec, where in part3.group(g, ROOT):
            if kind == "prompt":
                splits = part3.SPLITS if where == "cv" else ["s0f0" if where == "s0f0" else where]
                done = sum((out / "runs" / name / f"{s}.pkl").exists() for s in splits)
                status = f"{done}/{len(splits)}"
            elif kind == "train":
                splits = part3.SPLITS if where == "cv" else [where]
                done = sum((out / "adapters" / name / s / "train_meta.json").exists() for s in splits)
                status = f"{done}/{len(splits)}"
            else:
                status = "1/1" if (out / "data" / f"{name}.json").exists() else "0/1"
            print(f"  {status:>5}  {kind:6s} {name}  @ {where}")


def cmd_run(args):
    log = Log(ROOT / "results" / "part3" / "logs" / f"{'+'.join(args.groups)}-{dt.datetime.now():%m%d-%H%M}.log")
    need_texts = True
    ctx = part3.Ctx(ROOT, need_texts=need_texts)
    log(f"pool: {len(ctx.TEXTS):,} bios; dev {len(ctx.subsets['dev'])}; eval per split {ctx.subsets['eval_n']}")
    cache: dict = {}
    for g in args.groups:
        items = part3.group(g, ROOT)
        if args.only:
            items = [it for it in items if args.only in it[1]]
        log(f"=== group {g}: {len(items)} items")
        for kind, name, spec, where in items:
            t0 = time.time()
            try:
                if kind == "data":
                    cache.clear()
                    part3.build_dataset(ctx, name, rewriter=args.rewriter, limit=args.limit, log=log,
                                        rerun=args.rerun)
                elif kind == "train":
                    cache.clear()
                    part3.run_train(ctx, name, spec, where, rerun=args.rerun, limit=args.limit, log=log)
                else:
                    part3.run_prompt(ctx, name, spec, where, rerun=args.rerun, limit=args.limit, log=log, cache=cache)
            except Exception as e:  # noqa: BLE001 - one failing system must not stop the whole job
                import traceback
                log(f"!! {kind} {name} @ {where} failed: {e!r}\n{traceback.format_exc()}")
                if args.stop_on_error:
                    raise
            log(f"--- {kind} {name} @ {where}: {time.time() - t0:.0f}s")


def cmd_selftest(args):
    """Fast checks on the real model: (1) the cached scorer equals the slow reference, (2) parsing, (3) a short
    LoRA run moves the loss, (4) timing of 64 bios."""
    import numpy as np
    import torch
    print("torch", torch.__version__, "| CUDA", torch.version.cuda, "| GPU:",
          torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
    if not torch.cuda.is_available():
        print("WARNING: no GPU visible. In a job, check the nvidia-smi line above; on Snellius the CUDA build of "
              "torch must match the driver (scripts/snellius/setup_env.sh tries cu128, then cu126).")
    llm = L.LLM(args.model)
    print("answers as tokens:", {L.VERBALIZERS[i]: len(c) for i, c in enumerate(llm.cont)})
    bios = ["She has been helping families buy and sell homes, and she files their tax returns every spring.",
            "He performs his stand-up routines in clubs across the country and has two comedy specials.",
            "Her research focuses on cognitive behavioural therapy for anxiety; she sees clients in private practice."]
    prompts = [llm.prompt_ids(L.build_messages(b, "tutorial")) for b in bios]
    S = llm.score(prompts)
    for i, p in enumerate(prompts):
        ref = llm.score_naive(p)
        print(f"bio {i}: max |fast - slow| = {np.abs(S[i] - ref).max():.4f}; top-3 =",
              [L.VERBALIZERS[j] for j in np.argsort(-S[i])[:3]])
    print("generated:", llm.generate(prompts))
    print("example prompt:\n" + llm.render(L.build_messages(bios[0], "tutorial", [(bios[1], 4)])))
    ctx = part3.Ctx(ROOT)
    rows = np.array(ctx.subsets["dev"][:64])
    t0 = time.time()
    res = L.classify(llm, [ctx.TEXTS[i] for i in rows], part3.PROMPT)
    print(f"64 dev bios scored in {time.time() - t0:.1f}s; macro-F1 {part3.metrics(ctx.Y[rows], res['pred'])}")
    if not args.skip_train:
        tr, hold = ctx.train_rows("s0f0", 0.002, 0)
        spec = {**part3.TRAIN, "epochs": 1}
        meta = L.train_classifier(args.model, [ctx.TEXTS[i] for i in tr[:320]], ctx.Y[tr[:320]],
                                  [ctx.TEXTS[i] for i in hold[:100]], ctx.Y[hold[:100]], spec,
                                  ROOT / "results" / "part3" / "scratch" / "selftest-lora")
        print({k: meta[k] for k in ("trainable_params", "train_seconds", "peak_gpu_gb", "tokens_per_second")})


def cmd_classic(args):
    from bib import classic
    log = Log(ROOT / "results" / "part3" / "logs" / f"classic-{dt.datetime.now():%m%d-%H%M}.log")
    classic.run_classic(ROOT, list(part3.ROBUST_DATA), part1=tuple(args.part1), part2=tuple(args.part2), log=log)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    r = sub.add_parser("run")
    r.add_argument("groups", nargs="+", choices=part3.GROUPS)
    r.add_argument("--only", default=None, help="only systems whose name contains this text")
    r.add_argument("--limit", type=int, default=None, help="quick test: first N bios per split, nothing cached")
    r.add_argument("--rerun", action="store_true", help="ignore cached results")
    r.add_argument("--rewriter", default="phi3.5", help="model that writes paraphrases / style-shifted bios")
    r.add_argument("--stop-on-error", action="store_true")
    s = sub.add_parser("selftest")
    s.add_argument("--model", default="qwen0.5b")
    s.add_argument("--skip-train", action="store_true")
    c = sub.add_parser("classic")
    c.add_argument("--part1", nargs="*", default=["loglin", "mlp"])
    c.add_argument("--part2", nargs="*", default=["pool-mean-mlp256-finetune"])
    sub.add_parser("subsets")
    args = ap.parse_args()
    if args.cmd == "subsets":
        ctx = part3.Ctx(ROOT)
        print({k: (len(v) if isinstance(v, list) else v) for k, v in ctx.subsets.items() if k != "eval"})
        return
    {"list": cmd_list, "run": cmd_run, "selftest": cmd_selftest, "classic": cmd_classic}[args.cmd](args)


if __name__ == "__main__":
    main()
