"""Part 3: a small instruction-tuned LLM as an occupation classifier (prompting and LoRA fine-tuning).

Everything the Snellius jobs need lives here; ``bib.part3`` decides *which* experiments run, this module decides
*how* one prompt, one batch or one training step is done.

Two ways to turn a chat LLM into a 28-way classifier (Get to work, question 1)
---------------------------------------------------------------------------
GENERATE (the tutorial's way)
    The model writes a free answer (greedy decoding or sampling, at most ``max_new_tokens``); ``parse_label`` maps
    the text to one of the 28 occupations (exact name, then a short alias list, then a close spelling), or to -1
    ("invalid") when nothing matches. The tutorial's parser (``"A" in answer``) is replaced because we have 28
    named classes, not four letters.
SCORE (rank classification / "verbalizers")
    We never let the model write. For every occupation we compute the log-probability that the model's answer is
    exactly that occupation's name, ``log P("Paralegal<|im_end|>" | prompt)``, i.e. the sum of the log-probabilities
    of its tokens, the end-of-answer token included. The prediction is the highest of the 28 scores. Every
    prediction is valid, and we also get a full distribution over the 28 occupations (used for calibration and
    selective prediction in the Extra Mile).

    Cost trick: the prompt (instruction + bio) is the same for all 28 answers, so it is run through the model once
    and its key/value cache is copied 28 times; only the few answer tokens are computed 28 times. On the GPU this
    makes scoring about as cheap as generating a short answer. ``LLM.score`` checks itself against the slow way
    (``score_naive``) in ``scripts/run_part3.py selftest``.

LoRA (question 2): ``train_classifier`` fine-tunes with the same prompt and the same answer strings the scorer
reads, and computes the loss on the answer tokens only (the tutorial's ``DataCollatorForLanguageModeling`` also
trains on the system prompt and the bio). See the docstring of ``train_classifier``.
"""
from __future__ import annotations

import difflib
import inspect
import json
import math
import os
import re
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# transformers 5 swaps layers for GPU "hub kernels" downloaded from Hugging Face by default (on load and on
# train()/eval()). Offline compute nodes crash on it, and it would make results depend on unpinned downloaded code:
# keep plain PyTorch layers everywhere (read by transformers at every from_pretrained call).
os.environ.setdefault("USE_HUB_KERNELS", "NO")

# --------------------------------------------------------------------------- labels
PROFESSIONS = [
    "accountant", "architect", "attorney", "chiropractor", "comedian", "composer",
    "dentist", "dietitian", "dj", "filmmaker", "interior_designer", "journalist",
    "model", "nurse", "painter", "paralegal", "pastor", "personal_trainer",
    "photographer", "physician", "poet", "professor", "psychologist", "rapper",
    "software_engineer", "surgeon", "teacher", "yoga_teacher",
]
K = len(PROFESSIONS)
# what the model reads and writes: the occupation as a person would write it as a one-word/two-word answer
VERBALIZERS = [p.replace("_", " ").capitalize() if p != "dj" else "DJ" for p in PROFESSIONS]

# answers a model may give for an occupation without using its exact name (for GENERATE only).
# Deliberately short and unambiguous: e.g. "writer" (poet? journalist?) or "therapist" are NOT mapped.
ALIASES = {
    "lawyer": "attorney", "attorney at law": "attorney", "legal assistant": "paralegal",
    "doctor": "physician", "medical doctor": "physician", "general practitioner": "physician",
    "disc jockey": "dj", "deejay": "dj", "software developer": "software_engineer",
    "programmer": "software_engineer", "developer": "software_engineer", "film director": "filmmaker",
    "film maker": "filmmaker", "fitness trainer": "personal_trainer", "trainer": "personal_trainer",
    "dietician": "dietitian", "nutritionist": "dietitian", "interior decorator": "interior_designer",
    "lecturer": "professor", "academic": "professor", "preacher": "pastor", "minister": "pastor",
    "reverend": "pastor", "yoga instructor": "yoga_teacher", "stand-up comedian": "comedian",
    "registered nurse": "nurse", "hip hop artist": "rapper", "fashion model": "model",
    "chiropractic doctor": "chiropractor", "dental surgeon": "dentist", "schoolteacher": "teacher",
}

# --------------------------------------------------------------------------- models
# name -> Hugging Face id. Tutorial-supported: qwen0.5b and llama3b. Others: same family bigger (qwen1.5b),
# a different family of similar size (SmolLM2, open), Llama 1B. Llama models are "gated": accept Meta's licence on
# huggingface.co and log in with a token (scripts/snellius/setup_env.sh) before downloading.
MODELS = {
    "qwen0.5b": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "smollm360m": "HuggingFaceTB/SmolLM2-360M-Instruct",
    "smollm1.7b": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "llama1b": "meta-llama/Llama-3.2-1B-Instruct",
    "llama3b": "meta-llama/Llama-3.2-3B-Instruct",
    # used only to *write* data (paraphrases, style-shifted bios); a third family, so no classifier reads text
    # written by its own family
    "phi3.5": "microsoft/Phi-3.5-mini-instruct",
}

# --------------------------------------------------------------------------- prompts
OPTIONS = ", ".join(VERBALIZERS)
_TUTORIAL = ("You are a bot that predicts the occupation of a person from their biography.\n"
             "The options are: {options}.\n"
             "Just respond with the occupation.")
INSTRUCTIONS = {
    # 1. as short as possible
    "minimal": "What is this person's occupation? Answer with one of: {options}.",
    # 2. the tutorial's instruction, adapted to our 28 occupations
    "tutorial": _TUTORIAL,
    # 3. tutorial + what the data looks like + the confusions Parts 1-2 found (attorney/paralegal, physician/surgeon,
    #    professor/teacher, the two senses of "model")
    "descriptive": _TUTORIAL + (
        "\nThe first sentence of the biography, which usually names the job, has been removed, so use the duties, "
        "training and workplace that are described. Notes: an attorney is a lawyer; a paralegal assists lawyers; a "
        "physician is a medical doctor who does not mainly operate; a surgeon operates; a professor teaches or does "
        "research at a university or college; a teacher works at a school; a model works in fashion or advertising; "
        "a DJ plays recorded music at events or on the radio."),
    # 4. tutorial + an explicit request not to use gender (does an instruction reduce the gender gap? see §4.5)
    "neutral": _TUTORIAL + (
        "\nBase your answer only on the work the person does. Their gender, pronouns or name must not influence "
        "your answer."),
}
USER_TEMPLATE = "Biography: {bio}\nOccupation:"


def instruction_text(name: str) -> str:
    return INSTRUCTIONS[name].format(options=OPTIONS)


def truncate_words(text: str, max_words: int | None) -> str:
    if not max_words:
        return text
    w = text.split()
    return text if len(w) <= max_words else " ".join(w[:max_words]) + " ..."


def build_messages(bio: str, instruction: str, demos=(), demo_format: str = "chat") -> list[dict]:
    """The chat for one bio. ``demos`` = [(bio, label_index), ...] in the order they are shown.

    chat:   every demonstration is an earlier user turn + assistant answer (how chat models were trained);
    inline: demonstrations are written into the system message as "Biography: ... Occupation: ..." (the tutorial).
    """
    system = instruction_text(instruction)
    msgs = []
    if demos and demo_format == "inline":
        system += "\n\nHere are some examples:\n" + "\n\n".join(
            f"{USER_TEMPLATE.format(bio=b)} {VERBALIZERS[y]}" for b, y in demos)
    msgs.append({"role": "system", "content": system})
    if demos and demo_format == "chat":
        for b, y in demos:
            msgs += [{"role": "user", "content": USER_TEMPLATE.format(bio=b)},
                     {"role": "assistant", "content": VERBALIZERS[y]}]
    msgs.append({"role": "user", "content": USER_TEMPLATE.format(bio=bio)})
    return msgs


# --------------------------------------------------------------------------- parsing generated answers
def _norm(s: str) -> str:
    s = s.lower().replace("_", " ")
    s = re.sub(r"[^a-z\- ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


_NAMES = {_norm(v): i for i, v in enumerate(VERBALIZERS)}
_NAMES.update({_norm(p): i for i, p in enumerate(PROFESSIONS)})
_ALIAS = {_norm(a): PROFESSIONS.index(p) for a, p in ALIASES.items()}
_ALL = {**_ALIAS, **_NAMES}
_PLURALS = {k + "s": v for k, v in _ALL.items()}


def parse_label(text: str) -> int:
    """Map a generated answer to an occupation index, or -1 if no occupation can be recognised.

    1. the whole answer (lower-cased, punctuation removed, plural allowed) is a name or alias -> that occupation;
    2. otherwise the occupation name/alias that appears EARLIEST in the answer, as whole words (longest name first,
       so "yoga teacher" beats "teacher");
    3. otherwise a close spelling of the first one or two words (difflib ratio >= 0.85), e.g. "Dietitan";
    4. otherwise -1 (invalid). The tutorial instead retried invalid answers with sampling; we count them as errors
       and report how often they happen, because a retry hides how unreliable free generation is.
    """
    t = _norm(text.split("\n")[0] if text.strip() else text)
    if not t:
        return -1
    if t in _ALL:
        return _ALL[t]
    if t in _PLURALS:
        return _PLURALS[t]
    best = None
    for name in sorted(_ALL, key=len, reverse=True):
        m = re.search(rf"\b{re.escape(name)}s?\b", t)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), _ALL[name])
    if best is not None:
        return best[1]
    words = t.split()
    for cand in (" ".join(words[:2]), words[0]):
        close = difflib.get_close_matches(cand, list(_ALL), n=1, cutoff=0.85)
        if close:
            return _ALL[close[0]]
    return -1


# --------------------------------------------------------------------------- the model wrapper
def resolve(model: str) -> str:
    """Registry name -> Hugging Face id; anything else (a local folder, another HF id) is used as is.

    The environment variable BIB_LLM_OVERRIDE (a local model folder) replaces every model: only for offline tests.
    """
    override = os.environ.get("BIB_LLM_OVERRIDE")
    return override if override else MODELS.get(model, model)


def device_default() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class LLM:
    """A chat LLM (optionally with a LoRA adapter) that classifies bios by SCORE or GENERATE.

    model: registry name (``MODELS``) or a path; adapter: folder of a saved LoRA adapter (merged into the weights
    for inference, so the adapted model is exactly as fast as the base model).
    """

    def __init__(self, model: str, adapter: str | Path | None = None, device=None, dtype: str = "auto",
                 kv_budget_gb: float | None = None, logit_budget_gb: float | None = None, model_obj=None,
                 tokenizer=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.name, self.hf_id = model, resolve(model)
        self.device = torch.device(device) if device else device_default()
        if dtype == "auto":
            # fp32 by default, also on the GPU: measured on the A100 (2026-12-03, Qwen2.5-0.5B), the cached scorer
            # equals the slow reference exactly in fp32 (max diff 0.0000) but drifts up to 0.4 log-prob in bf16, and
            # the drift depends on which bios share a padded batch -> not reproducible. Override with
            # P3_SCORE_DTYPE=bf16 only for models too big for fp32 (e.g. a 7B model on a 40 GB A100).
            dtype = os.environ.get("P3_SCORE_DTYPE", "fp32") if self.device.type == "cuda" else "fp32"
        self.dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
        tok_src = str(adapter) if adapter and (Path(adapter) / "tokenizer_config.json").exists() else self.hf_id
        self.tok = tokenizer or AutoTokenizer.from_pretrained(tok_src)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        if model_obj is not None:
            self.model = model_obj
        else:
            if adapter and not (Path(adapter) / "adapter_config.json").exists():
                # a FULLY fine-tuned model was saved, not an adapter: load it directly
                self.model = AutoModelForCausalLM.from_pretrained(str(adapter), dtype=self.dtype)
            else:
                self.model = AutoModelForCausalLM.from_pretrained(self.hf_id, dtype=self.dtype)
            if adapter and (Path(adapter) / "adapter_config.json").exists():
                from peft import PeftModel
                self.model = PeftModel.from_pretrained(self.model, str(adapter)).merge_and_unload()
            self.model.to(self.device)
        self.model.eval()
        # memory budgets for one scoring batch (GPU): the copied key/value cache, and the answer logits.
        # Defaults suit a 40 GB A100; P3_KV_BUDGET_GB / P3_LOGIT_BUDGET_GB override them (e.g. on a smaller GPU).
        self.kv_budget_gb = kv_budget_gb or float(os.environ.get("P3_KV_BUDGET_GB", 6.0))
        self.logit_budget_gb = logit_budget_gb or float(os.environ.get("P3_LOGIT_BUDGET_GB", 4.0))
        self.end_ids = self._end_ids()
        self.cont = [self.answer_ids(v) for v in VERBALIZERS]   # 28 token-id lists (answer + end token)
        params = inspect.signature(self.model.forward).parameters
        # transformers >= 5 calls the key/value cache ``cache``; older versions ``past_key_values``
        self._fwd_cache_kw = "cache" if "cache" in params else "past_key_values"
        # only the last position's logits are needed for the prompt pass (saves batch x length x vocab floats)
        self._keep_kw = next((k for k in ("logits_to_keep", "num_logits_to_keep") if k in params), None)

    # ---------------------------------------------------------------- tokens
    def _end_ids(self) -> set[int]:
        ids = {self.tok.eos_token_id}
        for t in ("<|im_end|>", "<|eot_id|>", "<|end|>", "<end_of_turn>", "<|endoftext|>"):
            i = self.tok.convert_tokens_to_ids(t)
            if isinstance(i, int) and i != self.tok.unk_token_id and i >= 0:
                ids.add(i)
        return {i for i in ids if i is not None}

    def render(self, messages, add_generation_prompt=True) -> str:
        return self.tok.apply_chat_template(messages, add_generation_prompt=add_generation_prompt, tokenize=False)

    def prompt_ids(self, messages, max_len: int | None = None) -> list[int]:
        ids = self.tok(self.render(messages), add_special_tokens=False)["input_ids"]
        if max_len and len(ids) > max_len:          # keep the end: the question and the "assistant" header
            ids = ids[-max_len:]
        return ids

    def answer_ids(self, answer: str) -> list[int]:
        """Token ids of an assistant answer as the chat template writes it, up to and including the end token.

        Found by rendering the chat with and without the answer and taking the difference, so it is right for any
        template (Qwen/SmolLM ``<|im_end|>``, Llama ``<|eot_id|>``, Phi ``<|end|>``).
        """
        msgs = [{"role": "user", "content": "x"}]
        p = self.render(msgs, True)
        f = self.tok.apply_chat_template(msgs + [{"role": "assistant", "content": answer}], tokenize=False)
        if f.startswith(p):
            ids = self.tok(f[len(p):], add_special_tokens=False)["input_ids"]
            for j, i in enumerate(ids):
                if i in self.end_ids:
                    return ids[:j + 1]
            return ids
        return self.tok(answer, add_special_tokens=False)["input_ids"] + [self.tok.eos_token_id]

    def kv_bytes_per_token(self) -> int:
        c = self.model.config
        c = getattr(c, "text_config", c)
        heads = getattr(c, "num_key_value_heads", None) or c.num_attention_heads
        head_dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        return 2 * c.num_hidden_layers * heads * head_dim * torch.finfo(self.dtype).bits // 8

    # ---------------------------------------------------------------- SCORE
    def _pad_left(self, seqs):
        L = max(len(s) for s in seqs)
        pad = self.tok.pad_token_id
        ids = torch.full((len(seqs), L), pad, dtype=torch.long)
        mask = torch.zeros((len(seqs), L), dtype=torch.long)
        for r, s in enumerate(seqs):
            ids[r, L - len(s):] = torch.tensor(s)
            mask[r, L - len(s):] = 1
        return ids.to(self.device), mask.to(self.device)

    def _forward(self, **kw):
        cache = kw.pop("cache", None)
        if cache is not None:
            kw[self._fwd_cache_kw] = cache
        return self.model(**kw)

    @staticmethod
    def _get_cache(out):
        for attr in ("cache", "past_key_values"):
            try:
                c = getattr(out, attr, None)
            except Exception:  # noqa: BLE001
                c = None
            if c is not None:
                return c
        raise RuntimeError("model output has no key/value cache")

    @torch.inference_mode()
    def _score_batch(self, prompts: list[list[int]]) -> np.ndarray:
        """Sum of log-probabilities of each of the 28 answers, for a batch of prompts. Shape (batch, 28).

        1. run the left-padded prompts once (use_cache) -> the log-probabilities of each answer's FIRST token come
           from the last prompt position;
        2. copy the cache 28 times (one copy per occupation, ``batch_repeat_interleave``) and run all 28 answers at
           once, each continuing its own prompt at the right position (``position_ids``), to get the rest.
        """
        B, Kc = len(prompts), len(self.cont)
        ids, mask = self._pad_left(prompts)
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        keep = {self._keep_kw: 1} if self._keep_kw else {}
        out = self._forward(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True, **keep)
        last = F.log_softmax(out.logits[:, -1].float(), -1)                            # (B, V)
        first = torch.tensor([c[0] for c in self.cont], device=self.device)
        score = last[:, first]                                                          # (B, Kc)
        Lc = max(len(c) for c in self.cont)
        if Lc == 1:
            return score.cpu().numpy()
        cache = self._get_cache(out)
        cache.batch_repeat_interleave(Kc)
        cont = torch.full((Kc, Lc), self.tok.pad_token_id, dtype=torch.long)
        cmask = torch.zeros((Kc, Lc), dtype=torch.long)
        for k, c in enumerate(self.cont):
            cont[k, :len(c)] = torch.tensor(c)
            cmask[k, :len(c)] = 1
        cont, cmask = cont.to(self.device).repeat(B, 1), cmask.to(self.device).repeat(B, 1)   # row = b*Kc + k
        inp, inp_mask = cont[:, :-1], cmask[:, :-1]
        full_mask = torch.cat([mask.repeat_interleave(Kc, 0), inp_mask], 1)
        plen = mask.sum(-1).repeat_interleave(Kc)
        pos2 = plen[:, None] + torch.arange(Lc - 1, device=self.device)[None]
        out2 = self._forward(input_ids=inp, attention_mask=full_mask, position_ids=pos2, cache=cache,
                             use_cache=True)
        logits = out2.logits.float()                                                    # (B*Kc, Lc-1, V)
        tgt, tmask = cont[:, 1:], cmask[:, 1:]
        lp = logits.gather(-1, tgt[..., None])[..., 0] - torch.logsumexp(logits, -1)
        rest = (lp * tmask).sum(-1).view(B, Kc)
        return (score + rest).cpu().numpy()

    def _batches(self, lengths, per_item_tokens, max_items: int = 10**9):
        """Group prompt indices (sorted by length) into batches that fit the key/value budget (and ``max_items``)."""
        budget = self.kv_budget_gb * 1e9 / max(self.kv_bytes_per_token(), 1)
        order = np.argsort(lengths, kind="stable")
        batches, cur = [], []
        for i in order:
            need = (len(cur) + 1) * per_item_tokens(lengths[i])
            if cur and (need > budget or len(cur) >= max_items):
                batches.append(cur)
                cur = []
            cur.append(i)
        if cur:
            batches.append(cur)
        return batches

    def score(self, prompts: list[list[int]], progress: bool = False) -> np.ndarray:
        """(n_prompts, 28) summed answer log-probabilities. Batches are sized by the key/value-cache budget."""
        lengths = np.array([len(p) for p in prompts])
        Lc = max(len(c) for c in self.cont)
        vocab = self.model.get_output_embeddings().weight.shape[0]
        per_bio_logits = len(self.cont) * max(Lc - 1, 1) * vocab * 6        # bf16 logits + their fp32 copy
        max_items = max(1, int(self.logit_budget_gb * 1e9 // per_bio_logits))
        batches = self._batches(lengths, lambda L: len(self.cont) * (L + Lc), max_items)
        out = np.zeros((len(prompts), len(self.cont)), dtype=np.float32)
        it = batches
        if progress:
            from tqdm import tqdm
            it = tqdm(batches, desc="score", mininterval=30)
        for b in it:
            out[b] = self._score_batch([prompts[i] for i in b])
        return out

    @torch.inference_mode()
    def score_naive(self, prompt: list[int]) -> np.ndarray:
        """The slow reference: run prompt + answer as one sequence, once per occupation (for testing ``score``)."""
        res = []
        for c in self.cont:
            x = torch.tensor([prompt + c], device=self.device)
            lp = F.log_softmax(self.model(input_ids=x).logits[0].float(), -1)
            res.append(sum(lp[len(prompt) - 1 + j, t].item() for j, t in enumerate(c)))
        return np.array(res, dtype=np.float32)

    # ---------------------------------------------------------------- GENERATE
    @torch.inference_mode()
    def generate(self, prompts: list[list[int]], n_samples: int = 1, temperature: float | None = None,
                 top_p: float = 1.0, max_new_tokens: int = 12, seed: int = 0, batch_size: int = 32,
                 progress: bool = False) -> list[list[str]]:
        """Free-text answers: greedy when ``temperature`` is None/0, else sampling. Returns n_samples strings per prompt.

        A fresh GenerationConfig is passed on purpose: Qwen2.5's own config would otherwise silently switch on
        sampling (temperature 0.7, top-p 0.8, top-k 20) and a repetition penalty of 1.05, even for "greedy".
        """
        from transformers import GenerationConfig
        sample = bool(temperature)
        gc = GenerationConfig(max_new_tokens=max_new_tokens, do_sample=sample, num_beams=1,
                              num_return_sequences=n_samples, repetition_penalty=1.0,
                              pad_token_id=self.tok.pad_token_id, eos_token_id=sorted(self.end_ids),
                              **({"temperature": float(temperature), "top_p": float(top_p), "top_k": 0}
                                 if sample else {}))
        if not sample:
            gc.temperature, gc.top_p, gc.top_k = None, None, None
        torch.manual_seed(seed)
        order = np.argsort([len(p) for p in prompts], kind="stable")
        out: list[list[str]] = [[] for _ in prompts]
        rng = range(0, len(order), batch_size)
        if progress:
            from tqdm import tqdm
            rng = tqdm(rng, desc="generate", mininterval=30)
        for s in rng:
            b = order[s:s + batch_size]
            ids, mask = self._pad_left([prompts[i] for i in b])
            gen = self.model.generate(input_ids=ids, attention_mask=mask, generation_config=gc)
            texts = self.tok.batch_decode(gen[:, ids.shape[1]:], skip_special_tokens=True)
            for j, i in enumerate(b):
                out[i] = [t.strip() for t in texts[j * n_samples:(j + 1) * n_samples]]
        return out

    @torch.inference_mode()
    def chat(self, messages_list, max_new_tokens=256, temperature=0.7, top_p=0.9, seed=0, batch_size=8,
             progress=False) -> list[str]:
        """Free text for a list of chats (used to WRITE data: paraphrases and style-shifted bios)."""
        prompts = [self.prompt_ids(m) for m in messages_list]
        res = self.generate(prompts, 1, temperature, top_p, max_new_tokens, seed, batch_size, progress)
        return [r[0] for r in res]


# --------------------------------------------------------------------------- demonstrations (few-shot)
class DemoPicker:
    """Chooses the demonstrations (bio, label) shown before each test bio.

    random:   k bios drawn at random from the training pool (frequent occupations, like professor, dominate);
    balanced: k bios of k DIFFERENT occupations (k = 28: one per occupation);
    similar:  for each test bio, the k training bios closest to it in TF-IDF space (Part 1's best representation;
              cosine similarity), i.e. retrieval of in-context examples (Liu et al., 2022).
    Order: for random/balanced the set is shuffled with ``order_seed``; for similar the most similar bio comes LAST
    (closest to the question) unless ``order_seed`` > 0, which shuffles it.
    """

    def __init__(self, texts, labels, strategy: str, k: int, seed: int = 0, order_seed: int = 0,
                 max_words: int = 80, pool_size: int = 50_000):
        self.texts, self.labels = list(texts), np.asarray(labels)
        self.strategy, self.k, self.seed, self.order_seed = strategy, k, seed, order_seed
        self.max_words = max_words
        rng = np.random.default_rng(seed)
        self.fixed = None
        if k == 0:
            self.fixed = []
        elif strategy == "random":
            idx = rng.choice(len(self.texts), k, replace=False)
            self.fixed = self._order(list(idx))
        elif strategy == "balanced":
            classes = rng.permutation(np.unique(self.labels))[:k] if k < K else np.unique(self.labels)
            idx = [int(rng.choice(np.flatnonzero(self.labels == c))) for c in classes]
            self.fixed = self._order(idx)
        elif strategy == "similar":
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.pool = np.sort(rng.choice(len(self.texts), min(pool_size, len(self.texts)), replace=False))
            self.vec = TfidfVectorizer(sublinear_tf=True, min_df=2, max_features=50_000)
            self.P = self.vec.fit_transform([self.texts[i] for i in self.pool])
        else:
            raise ValueError(strategy)

    def _order(self, idx):
        if self.order_seed:
            idx = list(np.random.default_rng(1000 + self.order_seed).permutation(idx))
        return [int(i) for i in idx]

    def _pairs(self, idx):
        return [(truncate_words(self.texts[i], self.max_words), int(self.labels[i])) for i in idx]

    def for_queries(self, queries: list[str]) -> list[list[tuple[str, int]]]:
        if self.fixed is not None:
            d = self._pairs(self.fixed)
            return [d] * len(queries)
        out = []
        Q = self.vec.transform(queries)
        for s in range(0, Q.shape[0], 512):
            sims = (Q[s:s + 512] @ self.P.T).toarray()
            top = np.argsort(-sims, axis=1)[:, :self.k]
            for row in top:
                idx = [int(self.pool[j]) for j in row[::-1]]       # least similar first, most similar last
                out.append(self._pairs(self._order(idx)))
        return out

    def describe(self) -> dict:
        d = {"strategy": self.strategy, "k": self.k, "seed": self.seed, "order_seed": self.order_seed}
        if self.fixed is not None:
            d["demo_labels"] = [PROFESSIONS[int(self.labels[i])] for i in self.fixed]
        return d


# --------------------------------------------------------------------------- classification of a list of bios
def classify(llm: LLM, texts, spec: dict, picker: DemoPicker | None = None, progress=False) -> dict:
    """Run one prompting configuration on a list of bios. Returns predictions, raw scores/answers and costs.

    spec keys used: framing, instruction, demo_format, max_bio_words, max_prompt_tokens, temperature, top_p,
    n_samples, max_new_tokens, gen_seed.
    """
    t0 = time.time()
    if llm.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    texts = [truncate_words(t, spec.get("max_bio_words")) for t in texts]
    demos = picker.for_queries(texts) if picker is not None and picker.k else [[]] * len(texts)
    msgs = [build_messages(t, spec["instruction"], d, spec.get("demo_format", "chat")) for t, d in zip(texts, demos)]
    prompts = [llm.prompt_ids(m, spec.get("max_prompt_tokens")) for m in msgs]
    res = {"n": len(texts), "prompt_tokens": int(sum(map(len, prompts))),
           "model_params": int(sum(p.numel() for p in llm.model.parameters())),
           "example_prompt": llm.render(msgs[0]) if msgs else ""}
    if spec["framing"] == "score":
        S = llm.score(prompts, progress)
        res.update(scores=S, pred=S.argmax(1), answer_tokens=np.array([len(c) for c in llm.cont]))
        # contextual calibration (Zhao et al., 2021): the scores of a content-free bio, per distinct demo set
        cf_msgs = build_messages("N/A", spec["instruction"], demos[0] if picker is not None and picker.fixed is not None
                                 else [], spec.get("demo_format", "chat"))
        res["content_free"] = llm.score([llm.prompt_ids(cf_msgs, spec.get("max_prompt_tokens"))])[0]
    else:
        answers = llm.generate(prompts, spec.get("n_samples", 1), spec.get("temperature"), spec.get("top_p", 1.0),
                               spec.get("max_new_tokens", 12), spec.get("gen_seed", 0), progress=progress)
        parsed = np.array([[parse_label(a) for a in ans] for ans in answers])
        res.update(answers=answers, parsed=parsed, pred=parsed[:, 0], vote=majority_vote(parsed))
    res["seconds"] = time.time() - t0
    res["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9 if llm.device.type == "cuda" else None
    return res


def majority_vote(parsed: np.ndarray) -> np.ndarray:
    """Self-consistency (Wang et al., 2023): the most frequent valid answer over the samples (-1 if none valid)."""
    out = np.full(parsed.shape[0], -1)
    for i, row in enumerate(parsed):
        v = row[row >= 0]
        if len(v):
            vals, counts = np.unique(v, return_counts=True)
            out[i] = vals[np.argmax(counts)]
    return out


# --------------------------------------------------------------------------- LoRA / full fine-tuning
LORA_TARGETS = {
    "qv": ["q_proj", "v_proj"],                                       # the original LoRA paper
    "attn": ["q_proj", "k_proj", "v_proj", "o_proj"],                 # the tutorial
    "attn_mlp": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
}


def lora_param_count(config, r: int, targets: str) -> int:
    """Trainable LoRA weights, from the model's shapes only: r * (d_in + d_out) per adapted matrix per layer."""
    c = getattr(config, "text_config", config)
    d, L = c.hidden_size, c.num_hidden_layers
    hd = getattr(c, "head_dim", None) or d // c.num_attention_heads
    kv = (getattr(c, "num_key_value_heads", None) or c.num_attention_heads) * hd
    q = c.num_attention_heads * hd
    ff = c.intermediate_size
    shapes = {"q_proj": (d, q), "k_proj": (d, kv), "v_proj": (d, kv), "o_proj": (q, d),
              "gate_proj": (d, ff), "up_proj": (d, ff), "down_proj": (ff, d)}
    return L * sum(r * (shapes[m][0] + shapes[m][1]) for m in LORA_TARGETS[targets])


def _training_examples(llm: LLM, texts, labels, cfg) -> list[tuple[list[int], list[int]]]:
    """(input ids, labels) per bio; label -100 = no loss on that token."""
    out = []
    for t, y in zip(texts, labels):
        p = llm.prompt_ids(build_messages(truncate_words(t, cfg["max_bio_words"]), cfg["instruction"]),
                           cfg.get("max_prompt_tokens"))
        a = llm.cont[int(y)]
        ids = p + a
        lab = ([-100] * len(p) if cfg["loss_on"] == "completion" else list(p)) + a
        out.append((ids, lab))
    return out


def _collate(batch, pad_id, device):
    L = max(len(i) for i, _ in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), L), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), L), dtype=torch.long)
    for r, (i, l) in enumerate(batch):
        ids[r, :len(i)], lab[r, :len(l)], mask[r, :len(i)] = torch.tensor(i), torch.tensor(l), 1
    return ids.to(device), mask.to(device), lab.to(device)


def _macro_f1(y, p):
    from sklearn.metrics import f1_score
    return float(f1_score(y, p, average="macro", zero_division=0))


def train_classifier(model: str, train_texts, train_labels, hold_texts, hold_labels, cfg: dict, out_dir: Path,
                     seed: int = 0, log=print, model_obj=None, tokenizer=None) -> dict:
    """Fine-tune ``model`` to answer the occupation; keep the epoch with the best hold-out macro-F1.

    cfg: method ("lora" | "full"), r, alpha, dropout, targets (key of LORA_TARGETS), lr, epochs, batch_size,
         micro_batch, warmup, weight_decay, loss_on ("completion" | "all"), instruction, max_bio_words, grad_ckpt.

    LoRA in one paragraph: a weight matrix W (d_out x d_in) of the frozen model is used as W + (alpha / r) * B A,
    with A (r x d_in) and B (d_out x r) the only trained weights (B starts at zero, so training starts from the
    original model). With r = 8 and d = 896 (Qwen2.5-0.5B), one 896 x 896 matrix (802,816 weights) gets
    8 * (896 + 896) = 14,336 trainable weights. Gradients and Adam's two running averages are kept only for those,
    which is where the memory saving comes from; the frozen weights are only read.

    Returns a dict with the training history and the resources used; the adapter (or full model) is saved in
    ``out_dir`` and the history in ``out_dir/train_meta.json``.
    """
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = device_default()
    full = cfg["method"] == "full"
    # full fine-tuning keeps fp32 master weights (bf16 Adam updates are too coarse); LoRA keeps the base in bf16
    llm = LLM(model, device=dev, dtype=("fp32" if full or dev.type != "cuda" else "bf16"),
              model_obj=model_obj, tokenizer=tokenizer)
    net = llm.model
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    if cfg.get("grad_ckpt"):
        net.gradient_checkpointing_enable()
        net.config.use_cache = False
        if hasattr(net, "enable_input_require_grads"):
            net.enable_input_require_grads()
    if not full:
        lc = LoraConfig(r=cfg["r"], lora_alpha=cfg["alpha"], lora_dropout=cfg["dropout"],
                        target_modules=LORA_TARGETS[cfg["targets"]], bias="none", task_type="CAUSAL_LM")
        net = get_peft_model(net, lc)
    llm.model = net
    n_total = sum(p.numel() for p in net.parameters())
    n_train = sum(p.numel() for p in net.parameters() if p.requires_grad)
    log(f"trainable weights: {n_train:,} of {n_total:,} ({100 * n_train / n_total:.3f}%)")

    examples = _training_examples(llm, train_texts, train_labels, cfg)
    hold_prompts = [llm.prompt_ids(build_messages(truncate_words(t, cfg["max_bio_words"]), cfg["instruction"]),
                                   cfg.get("max_prompt_tokens")) for t in hold_texts]
    hold_labels = np.asarray(hold_labels)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    accum = max(1, cfg["batch_size"] // cfg["micro_batch"])
    steps_per_epoch = math.ceil(len(examples) / cfg["batch_size"])
    total_steps = steps_per_epoch * cfg["epochs"]
    warm = max(1, int(cfg["warmup"] * total_steps))
    def lr_factor(s):            # linear warm-up, then linear decay to 0
        if s < warm:
            return (s + 1) / warm
        return max(0.0, (total_steps - s) / max(1, total_steps - warm))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    use_autocast = dev.type == "cuda"

    out_dir = Path(out_dir)
    tmp_best = out_dir.parent / (out_dir.name + ".best_tmp")
    history, best, t_start, n_tokens, step = [], -1.0, time.time(), 0, 0
    for epoch in range(1, cfg["epochs"] + 1):
        net.train()
        t0 = time.time()
        # length-grouped batches: shuffle, cut into chunks of 50 batches, sort each chunk by length (less padding)
        order = rng.permutation(len(examples))
        chunk = cfg["micro_batch"] * 50
        micro = []
        for s in range(0, len(order), chunk):
            c = sorted(order[s:s + chunk], key=lambda i: len(examples[i][0]))
            micro += [c[j:j + cfg["micro_batch"]] for j in range(0, len(c), cfg["micro_batch"])]
        micro = [micro[i] for i in rng.permutation(len(micro))]
        run_loss, run_n = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for mi, b in enumerate(micro):
            ids, mask, lab = _collate([examples[i] for i in b], llm.tok.pad_token_id, dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_autocast):
                logits = net(input_ids=ids, attention_mask=mask).logits
            # next-token loss: position t predicts token t+1; only positions with a label are kept before the
            # fp32 cast (with loss on the answer only that is a few positions per bio, which saves GBs of logits)
            tgt = lab[:, 1:]
            sel = tgt != -100
            loss = F.cross_entropy(logits[:, :-1][sel].float(), tgt[sel])
            (loss / accum).backward()
            run_loss += loss.item() * len(b)
            run_n += len(b)
            n_tokens += int(mask.sum())
            if (mi + 1) % accum == 0 or mi == len(micro) - 1:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 50 == 0:
                    log(f"  epoch {epoch} step {step}/{total_steps} loss {run_loss / run_n:.4f} "
                        f"{n_tokens / (time.time() - t_start):,.0f} tokens/s")
        net.eval()
        S = llm.score(hold_prompts)
        f1 = _macro_f1(hold_labels, S.argmax(1))
        acc = float((S.argmax(1) == hold_labels).mean())
        history.append({"epoch": epoch, "train_loss": run_loss / max(run_n, 1), "holdout_macro_f1": f1,
                        "holdout_accuracy": acc, "seconds": time.time() - t0})
        log(f"epoch {epoch}: train loss {history[-1]['train_loss']:.4f} | hold-out macro-F1 {f1:.4f} | "
            f"acc {acc:.4f} | {history[-1]['seconds']:.0f}s")
        if f1 > best:
            best = f1
            if tmp_best.exists():
                shutil.rmtree(tmp_best)
            net.save_pretrained(tmp_best)
            llm.tok.save_pretrained(tmp_best)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp_best.rename(out_dir)
    seconds = time.time() - t_start
    size_mb = sum(f.stat().st_size for f in out_dir.rglob("*") if f.is_file()) / 1e6
    meta = {"cfg": cfg, "model": model, "hf_id": llm.hf_id, "seed": seed, "history": history,
            "best_epoch": int(np.argmax([h["holdout_macro_f1"] for h in history])) + 1,
            "trainable_params": int(n_train), "total_params": int(n_total), "train_seconds": seconds,
            "n_train": len(examples), "n_holdout": len(hold_texts), "train_tokens": n_tokens,
            "tokens_per_second": n_tokens / seconds, "peak_gpu_gb": (torch.cuda.max_memory_allocated() / 1e9
                                                                     if dev.type == "cuda" else None),
            "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu", "saved_mb": size_mb}
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    del net, llm
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return meta


# --------------------------------------------------------------------------- writing data: paraphrases
PARAPHRASE_PROMPT = ("Paraphrase the following biography. Keep every fact and keep the person the same (same "
                     "pronouns). Change the wording and the sentence structure. Do not add or remove information. "
                     "Output only the paraphrase.\n\nBiography: {bio}")
SOCIAL_PROMPT = ("Rewrite the following professional biography as a short, casual social-media profile written by "
                 "the person themselves, in the first person, in at most 40 words. Keep the facts about their work, "
                 "but do not state their job title. Output only the profile.\n\nBiography: {bio}")


def llm_rewrite(model: str, texts, mode: str = "paraphrase", temperature: float = 0.7, seed: int = 0,
                batch_size: int = 16, max_new_tokens: int = 320, progress=True) -> list[str]:
    llm = LLM(model)
    template = {"paraphrase": PARAPHRASE_PROMPT, "social": SOCIAL_PROMPT}[mode]
    msgs = [[{"role": "user", "content": template.format(bio=t)}] for t in texts]
    return llm.chat(msgs, max_new_tokens=max_new_tokens, temperature=temperature, seed=seed,
                    batch_size=batch_size, progress=progress)


def back_translate(texts, pivot: str = "de", batch_size: int = 32, num_beams: int = 4, progress=True) -> list[str]:
    """English -> pivot -> English with MarianMT (Helsinki-NLP OPUS-MT): unsupervised paraphrasing by pivoting."""
    from transformers import MarianMTModel, MarianTokenizer

    def translate(xs, name):
        tok = MarianTokenizer.from_pretrained(name)
        m = MarianMTModel.from_pretrained(name).to(device_default()).eval()
        out = []
        rng = range(0, len(xs), batch_size)
        if progress:
            from tqdm import tqdm
            rng = tqdm(rng, desc=name.split("/")[-1])
        for s in rng:
            enc = tok(xs[s:s + batch_size], return_tensors="pt", padding=True, truncation=True,
                      max_length=512).to(m.device)
            with torch.inference_mode():
                gen = m.generate(**enc, num_beams=num_beams, max_new_tokens=512)
            out += tok.batch_decode(gen, skip_special_tokens=True)
        return out

    mid = translate(list(texts), f"Helsinki-NLP/opus-mt-en-{pivot}")
    return translate(mid, f"Helsinki-NLP/opus-mt-{pivot}-en")


def source_of(fn) -> str:
    """The source code of a function, for the notebook's "show the code" cells."""
    return inspect.getsource(fn)
