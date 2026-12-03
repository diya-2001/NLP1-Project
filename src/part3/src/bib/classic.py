"""Parts 1-2's best systems, retrained on seed 0 / fold 0, so they can classify NEW texts (question 4).

Parts 1-2 saved out-of-fold predictions for the pool, which is all §4 (comparisons) needs. The robustness sets of
§5 (WikiBio, paraphrases, gender-swapped bios, ...) are new texts, so the old models must exist again: we retrain
them on the training part of seed 0 / fold 0 with exactly their saved settings (``hp``), as the LoRA adapters and
the few-shot demonstrations of §5 also come from seed 0 / fold 0. A sanity check compares the retrained model's
predictions on the s0f0 evaluation bios with the saved out-of-fold predictions (they should agree almost always;
small differences come from training randomness).

Runs on the Mac (CPU, a few minutes per system) or Snellius: ``python scripts/run_part3.py classic``.
Needs results/part1/{splits.json, bpe_lower_punct_v10000_mf5.json, <arch>_tfidf.pkl} and, for Part 2,
results/part2/{emb_ft_crawl.npz, ids_ft_crawl.npz, <system>.pkl}.
"""
from __future__ import annotations

import pickle
import time
from pathlib import Path

import numpy as np

P1_TOKENIZER = "bpe_lower_punct_v10000_mf5.json"


class Part1Model:
    """TF-IDF + log-linear or MLP (Part 1). ``arch`` in {loglin, mlp, deep}."""

    def __init__(self, root: Path, arch: str, rep: str = "tfidf", seed: int = 0):
        from tokenizers import Tokenizer
        self.root, self.arch, self.rep_name, self.seed = Path(root), arch, rep, seed
        self.name = f"part1-{arch}_{rep}"
        self.tok = Tokenizer.from_file(str(self.root / "results" / "part1" / P1_TOKENIZER))
        self.V = self.tok.get_vocab_size()
        self.hp = pickle.load(open(self.root / "results" / "part1" / f"{arch}_{rep}.pkl", "rb"))["hp"]

    def _counts(self, texts):
        from . import encoders, tokenizer
        return encoders.count_matrix(tokenizer.encode_all(self.tok, list(texts)), self.V)

    def fit(self, texts, y):
        from . import encoders, models
        C = self._counts(texts)
        self.rep = encoders.make(self.rep_name).fit(C)
        self.clf = models.Classifier(self.arch, num_classes=28, seed=self.seed, **self.hp).fit(self.rep.transform(C),
                                                                                               np.asarray(y))
        return self

    def logprobs(self, texts) -> np.ndarray:
        P = self.clf.predict_proba(self.rep.transform(self._counts(texts)))
        return np.log(np.clip(P, 1e-12, None)).astype(np.float32)


class Part2Model:
    """A Part 2 system by name (e.g. ``pool-mean-mlp256-finetune``, or an ``rnn-...`` system), retrained."""

    def __init__(self, root: Path, name: str, Y, G, FOLDS, seed: int = 0):
        from . import runs
        self.root, self.seed = Path(root), seed
        self.name = f"part2-{name}"
        self.p2 = self.root / "results" / "part2"
        self.spec = runs.load(name, self.p2)["hp"]
        self.data = runs.Data(Y, G, FOLDS, self.p2)
        self.Y = np.asarray(Y)

    def fit_rows(self, train_rows):
        from . import neural, runs
        spec = self.spec
        tr = np.asarray(train_rows)
        if spec.get("train_frac", 1.0) < 1:
            tr = runs._subsample(tr, self.Y, spec["train_frac"], self.seed)
        neural.DEVICE = neural.device_for(spec)
        self.model, inputs = runs.build(spec, self.data, tr, self.seed)
        self.model, self.history = neural.fit(self.model, inputs, self.Y, tr, seed=self.seed, **spec)
        d = np.load(self.p2 / f"emb_{spec['emb']}.npz", allow_pickle=True)
        self.index, _ = neural.build_table(list(d["words"]), d["vectors"])
        return self

    def logprobs(self, texts) -> np.ndarray:
        from . import embeddings as emb, neural
        spec = self.spec
        ids = neural.to_ids([emb.tokenize(t) for t in texts], self.index)
        if spec["kind"] == "pool" and spec["embeddings"] == "frozen":
            table, _ = self.data.table_ids(spec["emb"], spec["dims"])
            inputs = neural.Inputs(X=neural.pool_features(ids, table, spec["pooling"]))
        else:
            inputs = neural.Inputs(ids=ids)
        return neural.predict_logprobs(self.model, inputs, np.arange(len(ids)))


def run_classic(root: Path, datasets: list[str], part1=("loglin", "mlp"), part2=("pool-mean-mlp256-finetune",),
                log=print):
    """Retrain each system on s0f0 and save its predictions on every robustness dataset (and the s0f0 check)."""
    from . import part3
    ctx = part3.Ctx(root)
    tr, va = ctx.FOLDS[0][0]
    check_rows = np.array(ctx.subsets["eval"]["s0f0"])
    systems = [Part1Model(root, a) for a in part1] + [Part2Model(root, n, ctx.Y, ctx.G, ctx.FOLDS) for n in part2]
    for sysm in systems:
        t0 = time.time()
        log(f"[{sysm.name}] training on s0f0 ({len(tr):,} bios)")
        if isinstance(sysm, Part1Model):
            sysm.fit([ctx.TEXTS[i] for i in tr], ctx.Y[tr])
        else:
            sysm.fit_rows(tr)
        train_s = time.time() - t0
        sets = {"s0f0-check": ([ctx.TEXTS[i] for i in check_rows], ctx.Y[check_rows], ctx.G[check_rows], check_rows)}
        for d in datasets:
            p = ctx.data / f"{d}.json"
            if not p.exists():
                log(f"  {d}: not built yet -> skipped")
                continue
            it = ctx.dataset(d)["items"]
            sets[d] = ([x["text"] for x in it], np.array([x["label"] for x in it]),
                       np.array([x.get("gender", -1) for x in it]), np.array([x["id"] for x in it]))
        for key, (texts, y, g, ids) in sets.items():
            t1 = time.time()
            lp = sysm.logprobs(texts)
            res = {"system": sysm.name, "split": key, "ids": ids, "y": y, "g": g, "scores": lp,
                   "pred": lp.argmax(1), "n": len(texts), "seconds": time.time() - t1, "train_seconds": train_s,
                   "prompt_tokens": 0, "kind": "classic"}
            path = part3.run_path(ctx, sysm.name, key)
            path.parent.mkdir(parents=True, exist_ok=True)
            pickle.dump(res, open(path, "wb"))
            log(f"  {key}: macro-F1 {part3.metrics(y, res['pred'])['macro_f1']:.4f} ({len(texts)} bios)")
