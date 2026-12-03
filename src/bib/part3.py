"""Part 3 experiments: named systems, the data they run on, cached runs, and the numbers the notebook needs.

Same idea as ``bib.runs`` in Part 2: every experiment is a *spec* (a dict of every setting), its name is built from
the settings that differ from the defaults, and its outputs are cached under ``results/part3/`` so the notebook only
loads them. ``scripts/run_part3.py`` runs groups of specs on Snellius.

Where a system is evaluated (``where``)
    dev       2,000 bios drawn from the TRAINING part of seed 0 / fold 0 (stratified by occupation x gender). All
              prompt and LoRA choices (question 1-2) are made here, never on a validation fold.
    cv        the 6 splits of Parts 1-2 (3 folds x 2 seeds). On each validation fold we score a stratified subset of
              ``EVAL_N`` bios (default 4,000; 24,000 per system). Parts 1-2 are re-scored on exactly the same bios
              (from their saved out-of-fold predictions), so all comparisons are paired.
    s0f0      only seed 0 / fold 0 of ``cv`` (same file), e.g. for the data-size curve.
    <dataset> a robustness set in ``results/part3/data/<dataset>.json`` (question 4); models trained on s0f0.
    calib     ``CALIB_N`` labelled bios (default 2,000, stratified) from the TRAINING part of s0f0, never dev: a
              zero-shot SCORE system is run on them to learn a recalibration (``+recal-...`` systems, below).
    calib_cv  the same for each of the 6 splits (from that split's training part), for the final comparison.

Recalibrated systems (extra, after the round-1 label-bias finding)
    ``<zero-shot SCORE system>+recal-<bias|linear>[-bal]`` is not run on the GPU: ``load_run`` fits a small correction
    of the 28 scores on the system's calib run (28 offsets, or a logistic regression on the 28 scores; ``-bal``
    weights the occupations equally) and applies it to the requested split. Only zero-shot SCORE systems: with
    "similar" demonstrations a calibration bio would be its own demonstration, and LoRA saw training bios.

Files
    results/part3/subsets.json                 the dev / evaluation / paraphrase / calibration rows (pool indices)
    results/part3/runs/<system>/<split>.pkl    one prompting run: predictions, scores or answers, cost
    results/part3/adapters/<train>/<split>/    one LoRA adapter (+ train_meta.json)
    results/part3/data/<dataset>.json          a robustness dataset
    results/part3/decisions.json               the configurations chosen in §2-§3 (written by the notebook)
"""
from __future__ import annotations

import json
import os
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from . import llm as L

# sizes (environment variables P3_DEV_N / P3_EVAL_N / P3_HOLD_N allow a smaller pilot; they only matter the first
# time results/part3/subsets.json is written, after which the saved subsets are always reused)
DEV_N = int(os.environ.get("P3_DEV_N", 2_000))
EVAL_N = int(os.environ.get("P3_EVAL_N", 4_000))
HOLD_N = int(os.environ.get("P3_HOLD_N", 1_000))
CALIB_N = int(os.environ.get("P3_CALIB_N", 2_000))
PARA_PER_CLASS, SOCIAL_PER_CLASS = 25, 25
SPLITS = [f"s{s}f{f}" for s in (0, 1) for f in (0, 1, 2)]

PROMPT = dict(kind="prompt", model="qwen0.5b", adapter=None, framing="score", instruction="tutorial", k=0,
              select="balanced", demo_seed=0, order_seed=0, demo_format="chat", temperature=0.0, top_p=1.0,
              n_samples=1, max_new_tokens=12, gen_seed=0, max_bio_words=200, max_demo_words=80,
              max_prompt_tokens=6144)
TRAIN = dict(kind="train", model="qwen0.5b", method="lora", r=8, alpha=16, dropout=0.05, targets="attn", lr=2e-4,
             epochs=2, batch_size=32, micro_batch=16, train_frac=0.1, loss_on="completion", instruction="tutorial",
             max_bio_words=200, warmup=0.03, weight_decay=0.0, grad_ckpt=False, max_prompt_tokens=1024)


# =========================================================================== names
def _g(v):
    return f"{v:g}" if isinstance(v, float) else str(v)


def prompt_spec(**changes) -> tuple[str, dict]:
    spec = {**PROMPT, **changes}
    if set(changes) - set(PROMPT):
        raise ValueError(f"unknown settings {set(changes) - set(PROMPT)}")
    parts = [spec["adapter"] or spec["model"], "score" if spec["framing"] == "score" else "gen",
             spec["instruction"], f"k{spec['k']}"]
    if spec["k"]:
        parts.append(spec["select"])
        if spec["demo_seed"]:
            parts.append(f"ds{spec['demo_seed']}")
        if spec["order_seed"]:
            parts.append(f"os{spec['order_seed']}")
        if spec["demo_format"] != "chat":
            parts.append(spec["demo_format"])
    if spec["framing"] == "generate":
        parts.append(f"t{_g(spec['temperature'])}" if spec["temperature"] else "greedy")
        if spec["top_p"] < 1:
            parts.append(f"p{_g(spec['top_p'])}")
        if spec["n_samples"] > 1:
            parts.append(f"n{spec['n_samples']}")
    for k in ("max_bio_words", "max_demo_words", "max_new_tokens", "gen_seed"):
        if spec[k] != PROMPT[k]:
            parts.append(f"{k.split('_')[1][:4]}{spec[k]}")
    return "-".join(parts), spec


def train_spec(**changes) -> tuple[str, dict]:
    spec = {**TRAIN, **changes}
    if set(changes) - set(TRAIN):
        raise ValueError(f"unknown settings {set(changes) - set(TRAIN)}")
    if "r" in changes and "alpha" not in changes:
        spec["alpha"] = 2 * spec["r"]                   # keep alpha / r = 2 (the scale of the update) fixed
    if spec["method"] == "full":
        parts = ["full", spec["model"]]
    else:
        parts = ["lora", spec["model"], f"r{spec['r']}", spec["targets"]]
        if spec["alpha"] != 2 * spec["r"]:
            parts.append(f"a{spec['alpha']}")
    short = {"lr": "lr", "epochs": "ep", "train_frac": "f", "loss_on": "loss", "instruction": "i",
             "dropout": "do", "batch_size": "bs", "weight_decay": "wd", "max_bio_words": "w"}
    for k, s in short.items():
        if spec[k] != TRAIN[k] and not (k == "lr" and spec["method"] == "full"):
            parts.append(f"{s}{_g(spec[k])}")
    if spec["method"] == "full":
        parts.append(f"lr{_g(spec['lr'])}")
    if spec["grad_ckpt"]:
        parts.append("ckpt")
    return "-".join(parts), spec


# =========================================================================== experiment groups
def load_decisions(root: Path) -> dict:
    """The choices made in §2-§3 of the notebook (defaults until the notebook has written them)."""
    d = {"instruction": "tutorial", "k": 8, "select": "similar", "lora": {}, "other_model": "llama3b"}
    p = Path(root) / "results" / "part3" / "decisions.json"
    if p.exists():
        d.update(json.loads(p.read_text()))
    return d


def group(name: str, root: Path = Path(".")) -> list[tuple[str, str, dict, str]]:
    """One planned group as a list of (kind, system name, spec, where). Kinds: prompt, train, data."""
    dec = load_decisions(root)
    best_prompt = dict(instruction=dec["instruction"])
    best_shots = dict(instruction=dec["instruction"], k=dec["k"], select=dec["select"])
    lora_best = train_spec(**dec["lora"])
    out: list[tuple[str, str, dict, str]] = []

    def P(where, **c):
        n, s = prompt_spec(**c)
        out.append(("prompt", n, s, where))

    def T(where, **c):
        n, s = train_spec(**c)
        out.append(("train", n, s, where))
        return n

    if name == "q1_models":                   # 1.1 which LLM? (same prompt for all)
        for m in ("qwen0.5b", "smollm360m", "qwen1.5b", "llama1b", "llama3b"):
            P("dev", model=m)
    elif name == "q1_instructions":           # 1.2 + 1.3 framing x instruction
        for ins in L.INSTRUCTIONS:
            P("dev", instruction=ins)
            P("dev", instruction=ins, framing="generate")
    elif name == "q1_shots":                  # 1.4 number and choice of demonstrations
        for k in (1, 4, 8, 16):
            for sel in ("random", "balanced", "similar"):
                P("dev", **best_prompt, k=k, select=sel)
        P("dev", **best_prompt, k=28, select="balanced")
    elif name == "q1_demo_variance":          # 1.4 which demonstrations, in which order, in which format
        for ds in range(5):
            P("dev", **best_prompt, k=8, select="balanced", demo_seed=ds)
            P("dev", **best_prompt, k=8, select="random", demo_seed=ds)
        for os_ in range(1, 5):
            P("dev", **best_prompt, k=8, select="balanced", order_seed=os_)
            P("dev", **best_prompt, k=8, select="similar", order_seed=os_)
        P("dev", **best_prompt, k=8, select="balanced", demo_format="inline")
    elif name == "q1_decoding":               # 1.5 sampling parameters (only GENERATE samples)
        P("dev", **best_prompt, framing="generate")
        for t in (0.3, 0.7, 1.0):
            P("dev", **best_prompt, framing="generate", temperature=t, n_samples=5)
        P("dev", **best_prompt, framing="generate", temperature=1.0, top_p=0.9, n_samples=5)
    elif name == "q1_recal":                  # extra: learn a correction of the 28 scores from labelled bios
        for m in dict.fromkeys(("qwen0.5b", "qwen1.5b", dec["other_model"])):
            P("calib", model=m, **best_prompt)
            P("dev", model=m, **best_prompt)
    elif name == "q1_other_model":            # 1.6 the chosen prompts with another LLM
        m = dec["other_model"]
        P("dev", model=m, **best_prompt)
        P("dev", model=m, **best_shots)
    elif name == "q2_lora_hp":                # 2.x LoRA hyperparameters, trained on s0f0, chosen on dev
        variants = [{}, {"r": 2}, {"r": 32}, {"r": 128}, {"targets": "qv"}, {"targets": "attn_mlp"},
                    {"lr": 5e-5}, {"lr": 1e-3}, {"loss_on": "all"}, {"epochs": 1}, {"epochs": 3},
                    {"method": "full", "lr": 2e-5}, {"grad_ckpt": True}]
        for v in variants:
            n = T("s0f0", **v)
            P("dev", adapter=n)
    elif name == "q2_lora_data":              # 2.x LoRA with 1%, 10%, 30% of the training fold vs Part 2's curve
        for f in (0.01, 0.1, 0.3):
            n = T("s0f0", **{**dec["lora"], "train_frac": f})
            P("s0f0", adapter=n)
            P("dev", adapter=n)
    elif name == "q2_generate":               # does fine-tuning also fix free generation?
        P("dev", adapter=lora_best[0], framing="generate")
    elif name == "q2_lora_model":             # optional: LoRA on the bigger model
        n = T("s0f0", **{**dec["lora"], "model": dec["other_model"]})
        P("dev", adapter=n)
    elif name == "final_train":
        T("cv", **dec["lora"])
    elif name == "final_eval":                # the 6 splits, plus dev (cheap; needed for calibration in §7)
        for s in final_systems(root):
            out.append(("prompt", s[0], s[1], "dev"))
            out.append(("prompt", s[0], s[1], "cv"))
        for base in recal_bases(root):           # recalibrated systems need each split's calibration bios
            out.append(("prompt", base[0], base[1], "calib_cv"))
    elif name == "robust_data":
        for d in ROBUST_DATA:
            out.append(("data", d, {"kind": "data"}, d))
    elif name == "robust_eval":
        for s in final_systems(root):
            for d in ROBUST_DATA:
                out.append(("prompt", s[0], s[1], d))
    else:
        raise ValueError(f"unknown group {name!r}; one of {GROUPS}")
    return out


GROUPS = ("q1_models", "q1_instructions", "q1_shots", "q1_demo_variance", "q1_decoding", "q1_recal", "q1_other_model",
          "q2_lora_hp", "q2_lora_data", "q2_generate", "q2_lora_model", "final_train", "final_eval",
          "robust_data", "robust_eval")
ROBUST_DATA = ("para_orig", "para_bt", "para_llm", "ood_wiki", "ood_social_orig", "ood_social",
               "stress_orig", "stress_swap", "stress_mask", "stress_distract")


def final_systems(root: Path = Path(".")) -> list[tuple[str, dict]]:
    """The LLM systems compared with Parts 1-2 (question 3) and stress-tested (question 4)."""
    dec = load_decisions(root)
    lora = train_spec(**dec["lora"])[0]
    return [prompt_spec(instruction=dec["instruction"]),                                    # zero-shot, SCORE
            prompt_spec(instruction=dec["instruction"], framing="generate"),               # zero-shot, GENERATE
            prompt_spec(instruction=dec["instruction"], k=dec["k"], select=dec["select"]),  # few-shot, SCORE
            prompt_spec(adapter=lora, instruction=train_spec(**dec["lora"])[1]["instruction"]),  # LoRA, SCORE
            prompt_spec(model=dec["other_model"], instruction=dec["instruction"])]          # another LLM, 0-shot


# =========================================================================== data: pool, subsets
class Ctx:
    """Everything a run needs: the Part 1 pool and splits, our subsets, and the folders."""

    def __init__(self, root: Path, need_texts: bool = True):
        self.root = Path(root)
        self.p1 = self.root / "results" / "part1"
        self.out = self.root / "results" / "part3"
        self.runs, self.adapters, self.data = self.out / "runs", self.out / "adapters", self.out / "data"
        for d in (self.runs, self.adapters, self.data):
            d.mkdir(parents=True, exist_ok=True)
        if need_texts:
            from .data import load_pool
            self.TEXTS, self.Y, self.G, self.FOLDS = load_pool(self.p1 / "splits.json")
        self.subsets = load_or_make_subsets(self.out / "subsets.json", self.Y, self.G, self.FOLDS)
        if need_texts and "calib" not in self.subsets:
            strata = np.asarray(self.Y) * 2 + np.asarray(self.G)
            self.subsets["calib"] = {k: _stratified(self.demo_pool(k), strata, CALIB_N, 1).tolist() for k in SPLITS}
            self.subsets["calib_n"] = CALIB_N
            (self.out / "subsets.json").write_text(json.dumps(self.subsets))

    def split_rows(self, key: str):
        """(train rows, validation rows) of 's{seed}f{fold}'."""
        s, f = int(key[1]), int(key[3])
        return self.FOLDS[s][f]

    def demo_pool(self, key: str) -> np.ndarray:
        tr, _ = self.split_rows(key)
        return np.setdiff1d(tr, self.subsets["dev"])

    def train_rows(self, key: str, frac: float, seed: int):
        """(training rows, hold-out rows) for fine-tuning on a split: hold-out first, then a stratified fraction
        ``frac`` of the training fold (as Part 2's data-size runs), never touching the dev rows."""
        tr = self.demo_pool(key)
        rest, hold = train_test_split(tr, test_size=HOLD_N, stratify=self.Y[tr], random_state=seed)
        n = int(round(frac * len(self.split_rows(key)[0])))
        if n < len(rest):
            try:
                rest, _ = train_test_split(rest, train_size=n, stratify=self.Y[rest], random_state=seed)
            except ValueError:                          # fewer bios than occupations: no stratification possible
                rest, _ = train_test_split(rest, train_size=n, random_state=seed)
        return np.sort(rest), np.sort(hold)

    def dataset(self, name: str) -> dict:
        return json.loads((self.data / f"{name}.json").read_text())


def _stratified(rows, strata, n, seed):
    rows = np.asarray(rows)
    if n is None or n >= len(rows):
        return np.sort(rows)
    try:
        keep, _ = train_test_split(rows, train_size=n, stratify=strata[rows], random_state=seed)
    except ValueError:                                  # a stratum too small: fall back to occupation only
        keep, _ = train_test_split(rows, train_size=n, random_state=seed)
    return np.sort(keep)


def make_subsets(Y, G, FOLDS, eval_n=EVAL_N, dev_n=DEV_N, para_per_class=PARA_PER_CLASS, seed=0) -> dict:
    strata = np.asarray(Y) * 2 + np.asarray(G)
    tr0, va0 = FOLDS[0][0]
    out = {"dev": _stratified(tr0, strata, dev_n, seed).tolist(), "eval": {}, "eval_n": eval_n, "dev_n": dev_n}
    for s, folds in FOLDS.items():
        for f, (_, va) in enumerate(folds):
            out["eval"][f"s{s}f{f}"] = _stratified(va, strata, eval_n, seed).tolist()
    rng = np.random.default_rng(seed)
    para = []
    for k in range(L.K):                                # the same number of bios for every occupation
        cand = va0[np.asarray(Y)[va0] == k]
        para += sorted(rng.choice(cand, min(para_per_class, len(cand)), replace=False).tolist())
    out["para"] = [int(i) for i in para]
    return out


def load_or_make_subsets(path: Path, Y, G, FOLDS) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    sub = make_subsets(Y, G, FOLDS)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sub))
    return sub


# =========================================================================== running
def split_keys(where: str) -> list[str]:
    """The cached split files a prompt system has for ``where``."""
    if where == "cv":
        return list(SPLITS)
    if where == "calib":
        return ["calib-s0f0"]
    if where == "calib_cv":
        return [f"calib-{k}" for k in SPLITS]
    return [where]


def _items_for(ctx: Ctx, where: str):
    """Yield (split key, texts, labels, genders, rows or ids, demo-pool split key)."""
    if where == "dev":
        rows = np.array(ctx.subsets["dev"])
        yield "dev", [ctx.TEXTS[i] for i in rows], ctx.Y[rows], ctx.G[rows], rows, "s0f0"
    elif where in ("calib", "calib_cv"):
        for key in split_keys(where):
            rows = np.array(ctx.subsets["calib"][key.split("-", 1)[1]])
            yield key, [ctx.TEXTS[i] for i in rows], ctx.Y[rows], ctx.G[rows], rows, key.split("-", 1)[1]
    elif where in ("cv", "s0f0") or where in SPLITS:
        keys = SPLITS if where == "cv" else [where]
        for key in keys:
            rows = np.array(ctx.subsets["eval"][key])
            yield key, [ctx.TEXTS[i] for i in rows], ctx.Y[rows], ctx.G[rows], rows, key
    else:
        d = ctx.dataset(where)
        it = d["items"]
        yield (where, [x["text"] for x in it], np.array([x["label"] for x in it]),
               np.array([x.get("gender", -1) for x in it]), np.array([x["id"] for x in it]), "s0f0")


def run_path(ctx_or_root, system: str, split: str) -> Path:
    base = ctx_or_root.runs if isinstance(ctx_or_root, Ctx) else Path(ctx_or_root) / "results" / "part3" / "runs"
    return base / system / f"{split}.pkl"


def run_prompt(ctx: Ctx, name: str, spec: dict, where: str, rerun=False, limit=None, log=print, cache=None):
    """Run one prompting configuration wherever asked; one cached file per split."""
    cache = {} if cache is None else cache
    if where.startswith("calib") and (spec["k"] or spec["adapter"] or spec["framing"] != "score"):
        raise ValueError(f"{name}: calibration runs are for zero-shot SCORE systems only (no demos, no adapter)")
    for key, texts, y, g, ids, demo_key in _items_for(ctx, where):
        path = run_path(ctx, name, key)
        if path.exists() and not rerun and limit is None:
            continue
        if limit:
            texts, y, g, ids = texts[:limit], y[:limit], g[:limit], ids[:limit]
        adapter = None
        if spec["adapter"]:
            adapter = ctx.adapters / spec["adapter"] / demo_key
            if not (adapter / "train_meta.json").exists():
                log(f"[{name}] no adapter for {demo_key} yet ({adapter}); train it first -> skipped")
                continue
        model_name = json.loads((adapter / "train_meta.json").read_text())["model"] if adapter else spec["model"]
        ck = (model_name, str(adapter))
        if ck not in cache:
            cache.clear()
            import torch
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            cache[ck] = L.LLM(model_name, adapter=adapter)
        llm = cache[ck]
        picker = None
        if spec["k"]:
            pool = ctx.demo_pool(demo_key)
            picker = L.DemoPicker([ctx.TEXTS[i] for i in pool], ctx.Y[pool], spec["select"], spec["k"],
                                  spec["demo_seed"], spec["order_seed"], spec["max_demo_words"])
        t0 = time.time()
        res = L.classify(llm, texts, spec, picker, progress=True)
        res.update(system=name, spec=spec, split=key, ids=np.asarray(ids), y=np.asarray(y), g=np.asarray(g),
                   model_hf=llm.hf_id, gpu=_gpu_name(), demos=picker.describe() if picker else None,
                   limit=limit)
        m = metrics(res["y"], res["pred"])
        log(f"[{name}] {key}: macro-F1 {m['macro_f1']:.4f} | acc {m['accuracy']:.4f} | invalid "
            f"{m['invalid']:.3f} | {time.time() - t0:.0f}s for {len(texts)} bios")
        if limit is None:
            path.parent.mkdir(parents=True, exist_ok=True)
            pickle.dump(res, open(path, "wb"))


def _gpu_name():
    import torch
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def run_train(ctx: Ctx, name: str, spec: dict, where: str, rerun=False, limit=None, log=print):
    keys = SPLITS if where == "cv" else [where]
    for key in keys:
        out_dir = ctx.adapters / name / key
        if (out_dir / "train_meta.json").exists() and not rerun and limit is None:
            continue
        seed = int(key[1]) * 10 + int(key[3])
        tr, hold = ctx.train_rows(key, spec["train_frac"], seed)
        if limit:
            tr, hold = tr[:limit], hold[:max(50, limit // 4)]
            out_dir = ctx.out / "scratch" / name / key
        log(f"[{name}] {key}: training on {len(tr):,} bios, hold-out {len(hold):,}")
        meta = L.train_classifier(spec["model"], [ctx.TEXTS[i] for i in tr], ctx.Y[tr],
                                  [ctx.TEXTS[i] for i in hold], ctx.Y[hold], spec, out_dir, seed=seed, log=log)
        meta.update(system=name, split=key)
        (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2, default=str))


# =========================================================================== metrics and analysis helpers
def metrics(y, pred, labels=None) -> dict:
    """macro-F1 (primary), accuracy, balanced accuracy, share of invalid answers (-1, GENERATE only).

    ``labels``: the occupations to average macro-F1 over (an OOD set may lack some occupations; macro-F1 is then
    averaged over the occupations that occur in it)."""
    y, pred = np.asarray(y), np.asarray(pred)
    labels = sorted(set(y.tolist())) if labels is None else labels
    return {"macro_f1": f1_score(y, pred, labels=labels, average="macro", zero_division=0),
            "accuracy": accuracy_score(y, pred),
            "balanced_accuracy": balanced_accuracy_score(y, pred) if len(set(y)) > 1 else np.nan,
            "invalid": float((pred < 0).mean())}


def load_run(root, system: str, split: str) -> dict | None:
    if RECAL_SEP in system:
        return recal_run(root, system, split)
    p = run_path(root, system, split)
    return pickle.load(open(p, "rb")) if p.exists() else None


def has_run(root, system: str, split: str = "dev") -> bool:
    if RECAL_SEP in system:
        base = system.split(RECAL_SEP)[0]
        return has_run(root, base, split) and has_run(root, base, calib_key(split))
    return run_path(root, system, split).exists()


def predictions(run: dict, how: str = "argmax") -> np.ndarray:
    """argmax (default) | mean (score per answer token: removes the bias towards short names) |
    calibrated (minus the content-free scores, Zhao et al. 2021) | vote (self-consistency, GENERATE)."""
    if how == "vote":
        return run["vote"]
    if run.get("recal") and how in ("mean", "calibrated"):
        raise ValueError("a recalibrated run has its own scores; use how='argmax'")
    if "scores" not in run or how == "argmax":
        return run["pred"]
    S = run["scores"]
    if how == "mean":
        return (S / run["answer_tokens"][None]).argmax(1)
    if how == "calibrated":
        return (S - run["content_free"][None]).argmax(1)
    raise ValueError(how)


def probabilities(run: dict) -> np.ndarray:
    """A distribution over the 28 occupations: softmax of the summed answer log-probabilities.

    (The model can also put probability on answers that are not one of the 28; renormalising over the 28 is the
    standard choice for rank classification.)"""
    S = run["scores"].astype(np.float64)
    S = S - S.max(1, keepdims=True)
    P = np.exp(S)
    return P / P.sum(1, keepdims=True)


def split_scores(root, system: str, splits=SPLITS, how="argmax") -> pd.DataFrame:
    rows = []
    for key in splits:
        r = load_run(root, system, key)
        if r is None:
            continue
        rows.append({"system": system, "split": key, "seed": int(key[1]), "fold": int(key[3]),
                     **metrics(r["y"], predictions(r, how)), "seconds": r["seconds"], "n": r["n"],
                     "prompt_tokens": r["prompt_tokens"], "peak_gpu_gb": r.get("peak_gpu_gb")})
    return pd.DataFrame(rows)


def oof_split_scores(res: dict, Y, subsets: dict, name: str) -> pd.DataFrame:
    """A Part 1/2 system re-scored on the SAME evaluation bios as the LLMs, from its out-of-fold predictions."""
    rows = []
    for key in SPLITS:
        r = np.array(subsets["eval"][key])
        pred = res["oof"][int(key[1])][r]
        rows.append({"system": name, "split": key, "seed": int(key[1]), "fold": int(key[3]), **metrics(Y[r], pred)})
    return pd.DataFrame(rows)


def paired_bootstrap(y, pred_a, pred_b, n_boot=2000, seed=0, labels=None) -> dict:
    """Uncertainty of a macro-F1 DIFFERENCE (B - A) on ONE evaluation set: resample the bios with replacement.

    Used for the single-split ablations of §2-§3 (dev), where the 6-split Bayesian test is not available.
    Returns the observed difference, a 95% interval and the share of resamples where B beats A."""
    y, pa, pb = map(np.asarray, (y, pred_a, pred_b))
    labels = sorted(set(y.tolist())) if labels is None else labels
    f = lambda yy, pp: f1_score(yy, pp, labels=labels, average="macro", zero_division=0)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        diffs[b] = f(y[i], pb[i]) - f(y[i], pa[i])
    return {"diff": f(y, pb) - f(y, pa), "lo": float(np.percentile(diffs, 2.5)),
            "hi": float(np.percentile(diffs, 97.5)), "P(B better)": float((diffs > 0).mean())}


def bootstrap_ci(y, pred, n_boot=2000, seed=0, labels=None) -> tuple[float, float]:
    y, p = np.asarray(y), np.asarray(pred)
    labels = sorted(set(y.tolist())) if labels is None else labels
    rng = np.random.default_rng(seed)
    v = [f1_score(y[i], p[i], labels=labels, average="macro", zero_division=0)
         for i in (rng.integers(0, len(y), len(y)) for _ in range(n_boot))]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def risk_coverage(y, pred, conf) -> pd.DataFrame:
    """Selective prediction: answer only the bios with the highest confidence. For every coverage (share of bios
    answered) the risk (error rate among the answered ones). AURC = mean risk over all coverages (lower = better)."""
    y, pred, conf = map(np.asarray, (y, pred, conf))
    order = np.argsort(-conf, kind="stable")
    err = (pred[order] != y[order]).astype(float)
    n = np.arange(1, len(y) + 1)
    return pd.DataFrame({"coverage": n / len(y), "risk": np.cumsum(err) / n})


def aurc(y, pred, conf) -> float:
    return float(risk_coverage(y, pred, conf)["risk"].mean())


def ece(y, pred, conf, bins: int = 15) -> float:
    """Expected calibration error: |accuracy - confidence| averaged over confidence bins (weighted by size)."""
    y, pred, conf = map(np.asarray, (y, pred, conf))
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def error_auroc(y, pred, conf) -> float:
    """How well confidence separates right from wrong answers (0.5 = not at all, 1 = perfectly)."""
    from sklearn.metrics import roc_auc_score
    correct = (np.asarray(pred) == np.asarray(y)).astype(int)
    return float(roc_auc_score(correct, conf)) if 0 < correct.mean() < 1 else np.nan


# =========================================================================== building the robustness datasets
def _save_dataset(ctx: Ctx, name: str, items: list[dict], meta: dict):
    for i, x in enumerate(items):
        x.setdefault("id", i)
        x["label"], x["gender"] = int(x["label"]), int(x.get("gender", -1))
    (ctx.data / f"{name}.json").write_text(json.dumps({"name": name, "items": items, "meta": meta}))


def _semantic_similarity(a: list[str], b: list[str]):
    """Cosine similarity of sentence embeddings (all-MiniLM-L6-v2), or None if sentence-transformers is missing."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        return None
    m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    ea, eb = m.encode(a, normalize_embeddings=True), m.encode(b, normalize_embeddings=True)
    return (ea * eb).sum(1).tolist()


def build_dataset(ctx: Ctx, name: str, rewriter: str = "phi3.5", limit=None, log=print, rerun=False):
    """Build one robustness dataset (see ``bib.robust`` for what each one tests and why)."""
    from . import robust as R
    path = ctx.data / f"{name}.json"
    if path.exists() and not rerun and limit is None:
        return
    rng = np.random.default_rng(0)
    if name == "para_orig":
        rows = ctx.subsets["para"][:limit]
        items = [{"id": int(r), "text": ctx.TEXTS[r], "label": ctx.Y[r], "gender": ctx.G[r]} for r in rows]
        return _save_dataset(ctx, name, items, {"source": "s0f0 validation fold, 25 bios per occupation"})
    if name in ("para_bt", "para_llm"):
        if not (ctx.data / "para_orig.json").exists():
            build_dataset(ctx, "para_orig", limit=limit, log=log)
        orig = ctx.dataset("para_orig")["items"][:limit]
        texts = [x["text"] for x in orig]
        t0 = time.time()
        if name == "para_bt":
            para = L.back_translate(texts)
            how = "back-translation en->de->en, Helsinki-NLP opus-mt, beam 4"
        else:
            para = L.llm_rewrite(rewriter, texts, "paraphrase")
            how = f"{L.resolve(rewriter)}, paraphrase prompt, temperature 0.7"
        q = R.paraphrase_quality(texts, para, [x["label"] for x in orig])
        sim = _semantic_similarity(texts, para)
        items = []
        for i, (o, p) in enumerate(zip(orig, para)):
            it = {"id": o["id"], "text": p, "original": o["text"], "label": o["label"], "gender": o["gender"]}
            it.update({k: (None if isinstance(v[i], float) and np.isnan(v[i]) else
                           (bool(v[i]) if v.dtype == bool else float(v[i]))) for k, v in q.items()})
            if sim is not None:
                it["semantic_similarity"] = float(sim[i])
            items.append(it)
        log(f"[{name}] {len(items)} paraphrases in {time.time() - t0:.0f}s")
        return _save_dataset(ctx, name, items, {"how": how, "seconds": time.time() - t0})
    if name == "ood_wiki":
        items = R.build_wikibio(per_class=100)
        log(f"[{name}] {len(items)} WikiBio bios over {len(set(x['label'] for x in items))} occupations")
        return _save_dataset(ctx, name, items[:limit] if limit else items,
                             {"source": "thoughtworks/wiki_bio (test split), infobox occupation mapped"})
    if name == "ood_social_orig":
        from datasets import load_dataset
        test = load_dataset("LabHC/bias_in_bios", split="test").to_pandas()
        seen = set(ctx.TEXTS)
        test = test[~test["hard_text"].isin(seen)]
        items = []
        for k in range(L.K):
            c = test[test["profession"] == k]
            pick = c.iloc[sorted(rng.choice(len(c), min(SOCIAL_PER_CLASS, len(c)), replace=False))]
            items += [{"id": int(i), "text": t, "label": k, "gender": g}
                      for i, t, g in zip(pick.index, pick["hard_text"], pick["gender"])]
        return _save_dataset(ctx, name, items[:limit] if limit else items,
                             {"source": "Bias in Bios TEST split (never used before), 25 per occupation"})
    if name == "ood_social":
        if not (ctx.data / "ood_social_orig.json").exists():
            build_dataset(ctx, "ood_social_orig", limit=limit, log=log)
        orig = ctx.dataset("ood_social_orig")["items"][:limit]
        t0 = time.time()
        new = L.llm_rewrite(rewriter, [x["text"] for x in orig], "social", max_new_tokens=96)
        items = [{"id": o["id"], "text": n, "original": o["text"], "label": o["label"], "gender": o["gender"],
                  "gender_inferred": R.infer_gender(n), "keyword": R.has_keyword(n, o["label"])}
                 for o, n in zip(orig, new)]
        return _save_dataset(ctx, name, items, {"how": f"{L.resolve(rewriter)}, social-media rewrite prompt",
                                                "seconds": time.time() - t0})
    if name.startswith("stress_"):
        rows = ctx.subsets["eval"]["s0f0"][:limit]
        items = []
        for r in rows:
            t, y = ctx.TEXTS[r], int(ctx.Y[r])
            it = {"id": int(r), "label": y, "gender": int(ctx.G[r]), "original": t}
            if name == "stress_orig":
                it["text"] = t
            elif name == "stress_swap":
                it["text"], it["gender"] = R.swap_gender(t), 1 - int(ctx.G[r])
                it["original_gender"] = int(ctx.G[r])
            elif name == "stress_mask":
                it["text"], it["had_keyword"] = R.mask_keywords(t), R.has_keyword(t, y)
            elif name == "stress_distract":
                it["text"], it["distractor"] = R.add_distractor(t, y, rng)
            else:
                raise ValueError(name)
            items.append(it)
        return _save_dataset(ctx, name, items, {"source": "evaluation bios of s0f0", "test": name})
    raise ValueError(f"unknown dataset {name!r}")


# =========================================================================== recalibration (extra)
RECAL_SEP = "+recal-"
RECAL_HOWS = ("bias", "bias-bal", "linear", "linear-bal")


def recal_name(system: str, how: str) -> str:
    assert how in RECAL_HOWS, how
    return f"{system}{RECAL_SEP}{how}"


def calib_key(split: str) -> str:
    """The calibration bios that belong to a split: its own for the 6 CV splits, s0f0's for dev and the robustness
    sets (whose systems are all trained on / chosen with s0f0)."""
    return f"calib-{split}" if split in SPLITS else "calib-s0f0"


def recal_bases(root: Path = Path(".")) -> list[tuple[str, dict]]:
    """Final zero-shot SCORE systems that get a recalibrated twin (only once the notebook chose a method)."""
    if not load_decisions(root).get("recal"):
        return []
    return [(n, s) for n, s in final_systems(root) if s["framing"] == "score" and not s["k"] and not s["adapter"]]


def final_recal_systems(root: Path = Path(".")) -> list[str]:
    how = load_decisions(root).get("recal")
    return [recal_name(n, how) for n, _ in recal_bases(root)] if how else []


def _log_probs(S) -> np.ndarray:
    """Scores -> log-probabilities over the 28 occupations (rows sum to 1 after exp)."""
    S = np.asarray(S, dtype=np.float64)
    m = S.max(1, keepdims=True)
    return S - (m + np.log(np.exp(S - m).sum(1, keepdims=True)))


def fit_recal(S, y, how: str = "bias", C: float = 1.0):
    """Learn a correction of the 28 SCORE log-probabilities from labelled bios; returns ``apply(S) -> new scores``.

    bias       28 offsets b (one per occupation), new score = log p + b, fitted by maximum likelihood (= multinomial
               logistic regression whose weights are fixed to the identity). Fixes "says physician twice too often".
    linear     multinomial logistic regression on the 28 log-probabilities (28x28 weights + 28 offsets, L2 with C):
               can also move probability between confused pairs (surgeon <-> physician).
    -bal       every occupation weighs the same in the fit (class_weight="balanced"), which targets macro-F1;
               without it the fit follows the training distribution (professor 30%), which targets accuracy.
    """
    from scipy.optimize import minimize
    X, y = _log_probs(S), np.asarray(y)
    balanced = how.endswith("-bal")
    counts = np.bincount(y, minlength=L.K).astype(float)
    w = (len(y) / (L.K * np.maximum(counts[y], 1))) if balanced else np.ones(len(y))
    if how.startswith("bias"):
        Y1 = np.eye(L.K)[y]
        lam = 1e-4

        def f(b):
            Z = _log_probs(X + b)
            P = np.exp(Z)
            loss = -(w * Z[np.arange(len(y)), y]).sum() / w.sum() + lam / 2 * b @ b
            grad = (w[:, None] * (P - Y1)).sum(0) / w.sum() + lam * b
            return loss, grad

        b = minimize(f, np.zeros(L.K), jac=True, method="L-BFGS-B").x
        return lambda S_: _log_probs(_log_probs(S_) + b)
    if how.startswith("linear"):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000,
                                                                class_weight="balanced" if balanced else None))
        clf.fit(X, y)
        cls = clf[-1].classes_

        def apply(S_):
            out = np.full((len(S_), L.K), -np.inf)
            out[:, cls] = clf.predict_log_proba(_log_probs(S_))
            return out
        return apply
    raise ValueError(how)


_RECAL_CACHE: dict = {}


def recal_run(root, system: str, split: str) -> dict | None:
    """A run of ``<base>+recal-<how>`` on ``split``: the base run with scores corrected by a fit on the base
    system's calibration run for that split (cached in memory; refitted if either file changes)."""
    base, how = system.split(RECAL_SEP)
    r, c = load_run(root, base, split), load_run(root, base, calib_key(split))
    if r is None or c is None:
        return None
    ck = (str(root), system, calib_key(split), run_path(root, base, calib_key(split)).stat().st_mtime)
    if ck not in _RECAL_CACHE:
        _RECAL_CACHE[ck] = fit_recal(c["scores"], c["y"], how)
    S = _RECAL_CACHE[ck](r["scores"]).astype(np.float32)
    out = {**r, "system": system, "scores": S, "pred": S.argmax(1), "recal": how, "calib_split": calib_key(split),
           "calib_n": c["n"], "train_seconds": c["seconds"]}
    out.pop("content_free", None)
    return out
