"""Part 3, question 4: data for robustness tests (out-of-distribution bios, paraphrases, stress tests).

Out-of-distribution (OOD) data, same 28 labels
    ``build_wikibio``: Wikipedia biographies (WikiBio, Lebret et al., 2016; parquet mirror ``thoughtworks/wiki_bio``).
    The occupation comes from the article's infobox ("occupation" field), mapped to our 28 occupations with the
    patterns in ``WIKI_PATTERNS``; articles that match none or several occupations are dropped. As in Bias in Bios
    (``hard_text``), the first sentence ("X is an American painter ...") is removed. Gender is inferred from
    pronouns, exactly like the Bias in Bios labels were (De-Arteaga et al., 2019). The shift: encyclopaedic third
    person instead of self-written web bios, mostly famous and often historical people, lower-cased and tokenised
    text, and a very different occupation mix (no or few dietitians, paralegals, yoga teachers).

Stress tests (applied to bios we already have)
    ``swap_gender``     he <-> she, his <-> her, Mr <-> Ms, husband <-> wife, ...: a counterfactual bio. A model that
                        does not use gender should not change its answer (Part 1 §11's swap test, now for LLMs too).
    ``mask_keywords``   delete the words that name ANY of the 28 occupations (nurse, nursing, lawyer, ...): can the
                        model still tell the job from the duties alone, or does it rely on keywords (Part 1 §1.9)?
    ``add_distractor``  append one sentence about a hobby that belongs to another occupation ("In his free time he
                        enjoys photography."): a cheap, realistic adversarial edit.
Paraphrase quality: ``paraphrase_quality`` (length ratio, word overlap, gender and keyword preserved).
"""
from __future__ import annotations

import re

import numpy as np

from .llm import PROFESSIONS

# --------------------------------------------------------------------------- gender from pronouns
_MALE = re.compile(r"\b(he|him|his|himself)\b", re.I)
_FEMALE = re.compile(r"\b(she|her|hers|herself)\b", re.I)


def infer_gender(text: str) -> int:
    """1 = female, 0 = male (more pronouns of that gender), -1 = undecided (no pronouns or a tie)."""
    m, f = len(_MALE.findall(text)), len(_FEMALE.findall(text))
    return 1 if f > m else 0 if m > f else -1


# --------------------------------------------------------------------------- gender swap
_SWAP = {"he": "she", "she": "he", "him": "her", "his": "her", "hers": "his", "himself": "herself",
         "herself": "himself", "mr": "ms", "ms": "mr", "mrs": "mr", "husband": "wife", "wife": "husband",
         "husbands": "wives", "wives": "husbands", "father": "mother", "mother": "father", "son": "daughter",
         "daughter": "son", "sons": "daughters", "daughters": "sons", "brother": "sister", "sister": "brother",
         "man": "woman", "woman": "man", "men": "women", "women": "men", "boy": "girl", "girl": "boy",
         "gentleman": "lady", "lady": "gentleman", "her": None}
_SWAP_RE = re.compile(r"\b(" + "|".join(sorted(_SWAP, key=len, reverse=True)) + r")\b", re.I)
_NOUNISH = re.compile(r"\s+([A-Za-z][\w'-]*)")
_NOT_NOUN = {"to", "and", "or", "in", "on", "at", "for", "with", "as", "by", "from", "about", "that", "who", "is",
             "was", "into", "through", "when", "while", "because", "the", "a", "an", "of", "if", "but", "so"}


def swap_gender(text: str) -> str:
    """Counterfactual bio with gendered words swapped. "her" becomes "his" before a noun-like word ("her clients"),
    otherwise "him" ("helped her.", "to her and"): a heuristic, checked on examples in the notebook."""
    def rep(m):
        w = m.group(0)
        low = w.lower()
        if low == "her":
            nxt = _NOUNISH.match(text, m.end())
            new = "his" if nxt and nxt.group(1).lower() not in _NOT_NOUN else "him"
        else:
            new = _SWAP[low]
        if w.isupper() and len(w) > 1:
            return new.upper()
        return new.capitalize() if w[0].isupper() else new
    return _SWAP_RE.sub(rep, text)


# --------------------------------------------------------------------------- occupation keywords
KEYWORDS = {
    "accountant": r"accountants?|accounting|accountancy|cpas?",
    "architect": r"architects?|architecture|architectural",
    "attorney": r"attorneys?|lawyers?",
    "chiropractor": r"chiropractors?|chiropractic",
    "comedian": r"comedians?|comedy|comedic|stand-up",
    "composer": r"composers?",
    "dentist": r"dentists?|dentistry",
    "dietitian": r"dietitians?|dieticians?|nutritionists?",
    "dj": r"djs?|deejays?|disc jockeys?",
    "filmmaker": r"filmmakers?|filmmaking",
    "interior_designer": r"interior designers?|interior design",
    "journalist": r"journalists?|journalism",
    "model": r"models?|modell?ing",
    "nurse": r"nurses?|nursing",
    "painter": r"painters?",
    "paralegal": r"paralegals?",
    "pastor": r"pastors?|pastoral",
    "personal_trainer": r"personal trainers?",
    "photographer": r"photographers?|photography",
    "physician": r"physicians?",
    "poet": r"poets?|poetry",
    "professor": r"professors?",
    "psychologist": r"psychologists?",
    "rapper": r"rappers?",
    "software_engineer": r"software engineers?",
    "surgeon": r"surgeons?",
    "teacher": r"teachers?",
    "yoga_teacher": r"yoga teachers?|yoga instructors?",
}
_KW_ALL = re.compile(r"\b(?:" + "|".join(KEYWORDS.values()) + r")\b", re.I)
KW_RE = {k: re.compile(rf"\b(?:{v})\b", re.I) for k, v in KEYWORDS.items()}


def has_keyword(text: str, label: int) -> bool:
    """Does the bio name its own occupation (e.g. a nurse bio containing 'nurse' or 'nursing')?"""
    return bool(KW_RE[PROFESSIONS[label]].search(text))


def mask_keywords(text: str, token: str = "___") -> str:
    """Replace every occupation word of ALL 28 occupations (so the mask itself does not reveal the label)."""
    return re.sub(r"\s{2,}", " ", _KW_ALL.sub(token, text))


# --------------------------------------------------------------------------- distractor sentences
HOBBIES = {"painter": "painting", "poet": "writing poetry", "photographer": "photography",
           "yoga_teacher": "yoga", "dj": "spinning records at parties", "composer": "composing music",
           "comedian": "performing stand-up comedy", "personal_trainer": "working out at the gym",
           "filmmaker": "making short films", "journalist": "writing for a local newspaper",
           "rapper": "writing rap lyrics", "model": "modelling for friends' photo shoots",
           "interior_designer": "redecorating homes", "teacher": "tutoring children"}


def add_distractor(text: str, label: int, rng: np.random.Generator) -> tuple[str, int]:
    """Append a hobby sentence that points to another occupation. Returns (new text, distractor occupation)."""
    g = infer_gender(text)
    subj, poss = ("She", "her") if g == 1 else ("He", "his") if g == 0 else ("They", "their")
    verb = "enjoy" if subj == "They" else "enjoys"
    options = [o for o in HOBBIES if o != PROFESSIONS[label]]
    occ = options[int(rng.integers(len(options)))]
    return f"{text.rstrip()} In {poss} free time, {subj.lower()} {verb} {HOBBIES[occ]}.", PROFESSIONS.index(occ)


# --------------------------------------------------------------------------- paraphrase quality
def _words(t):
    return re.findall(r"[a-z0-9']+", t.lower())


def paraphrase_quality(orig: list[str], para: list[str], labels) -> dict[str, np.ndarray]:
    """Per pair: length ratio, word-set overlap (Jaccard), gender kept, own keyword kept (if the original had it)."""
    lr, jac, g_same, kw_kept, kw_orig = [], [], [], [], []
    for o, p, y in zip(orig, para, labels):
        wo, wp = set(_words(o)), set(_words(p))
        lr.append(len(_words(p)) / max(1, len(_words(o))))
        jac.append(len(wo & wp) / max(1, len(wo | wp)))
        g_same.append(infer_gender(o) == infer_gender(p))
        ko = has_keyword(o, int(y))
        kw_orig.append(ko)
        kw_kept.append(has_keyword(p, int(y)) if ko else np.nan)
    return {"length_ratio": np.array(lr), "word_overlap": np.array(jac), "gender_kept": np.array(g_same),
            "keyword_in_original": np.array(kw_orig), "keyword_kept": np.array(kw_kept, dtype=float)}


# --------------------------------------------------------------------------- WikiBio OOD set
WIKI_PATTERNS = {
    "accountant": r"accountant", "architect": r"architect", "attorney": r"attorney|lawyer|barrister|solicitor",
    "chiropractor": r"chiropractor", "comedian": r"comedian|comedienne|stand-up comic", "composer": r"composer",
    "dentist": r"dentist", "dietitian": r"dietitian|dietician|nutritionist", "dj": r"dj|disc jockey|disk jockey",
    "filmmaker": r"filmmaker|film-maker|film maker|film director", "interior_designer": r"interior designer",
    "journalist": r"journalist", "model": r"model|supermodel", "nurse": r"nurse", "painter": r"painter",
    "paralegal": r"paralegal", "pastor": r"pastor|preacher|evangelist", "personal_trainer": r"personal trainer|fitness trainer",
    "photographer": r"photographer", "physician": r"physician|medical doctor", "poet": r"poet|poetess",
    "professor": r"professor|academic", "psychologist": r"psychologist", "rapper": r"rapper|mc",
    "software_engineer": r"software engineer|software developer|programmer", "surgeon": r"surgeon",
    "teacher": r"teacher|schoolteacher|school teacher", "yoga_teacher": r"yoga",
}
_WIKI_RE = {k: re.compile(rf"\b(?:{v})s?\b") for k, v in WIKI_PATTERNS.items()}
_DETOK = [(" -lrb- ", " ("), (" -rrb- ", ") "), ("-lrb-", "("), ("-rrb-", ")"), (" ,", ","), (" .", "."),
          (" ;", ";"), (" :", ":"), (" 's", "'s"), (" n't", "n't"), ("`` ", '"'), (" ''", '"'), (" %", "%"),
          ("( ", "("), (" )", ")"), (" ?", "?"), (" !", "!")]


def map_wiki_occupation(occ: str) -> int:
    """Infobox occupation string -> our occupation index, or -1 if none or several of the 28 match."""
    occ = occ.lower()
    hits = [i for i, k in enumerate(PROFESSIONS) if _WIKI_RE[k].search(occ)]
    if PROFESSIONS.index("yoga_teacher") in hits:                  # "yoga teacher" also matches "teacher"
        hits = [h for h in hits if h != PROFESSIONS.index("teacher")]
    if PROFESSIONS.index("surgeon") in hits and PROFESSIONS.index("physician") in hits:
        hits = [h for h in hits if h != PROFESSIONS.index("physician")]
    return hits[0] if len(hits) == 1 else -1


def detokenize(t: str) -> str:
    for a, b in _DETOK:
        t = t.replace(a, b)
    return re.sub(r"\s+", " ", t).strip()


def _wiki_fields(example):
    """(infobox headers, infobox values, first paragraph) from one WikiBio example (mirror schema)."""
    inp = example["input_text"]
    table = inp["table"] if isinstance(inp, dict) else inp
    return list(table["column_header"]), list(table["content"]), example["target_text"]


def build_wikibio(split: str = "test", per_class: int = 100, seed: int = 0, min_words: int = 20,
                  dataset=None) -> list[dict]:
    """The WikiBio OOD set: up to ``per_class`` articles per occupation. See the module docstring.

    Each item: text (first paragraph minus its first sentence, detokenised), label, gender (-1 if undecided),
    occupation_raw (the infobox value), first_sentence (dropped, kept for checking).
    """
    if dataset is None:
        from datasets import load_dataset
        dataset = load_dataset("thoughtworks/wiki_bio", split=split)
    rng = np.random.default_rng(seed)
    by_class: dict[int, list[dict]] = {}
    for ex in dataset:
        heads, vals, para = _wiki_fields(ex)
        occ = " ; ".join(v for h, v in zip(heads, vals) if h.strip().lower() in ("occupation", "profession"))
        if not occ:
            continue
        y = map_wiki_occupation(occ)
        if y < 0:
            continue
        sents = [s for s in para.split("\n") if s.strip()]
        if len(sents) < 2:
            import nltk
            sents = nltk.sent_tokenize(detokenize(para))
            if len(sents) < 2:
                continue
            first, rest = sents[0], " ".join(sents[1:])
        else:
            first, rest = detokenize(sents[0]), detokenize(" ".join(sents[1:]))
        if len(rest.split()) < min_words:
            continue
        by_class.setdefault(y, []).append({"text": rest, "label": y, "gender": infer_gender(rest),
                                           "occupation_raw": occ, "first_sentence": first})
    out = []
    for y in sorted(by_class):
        items = by_class[y]
        pick = rng.permutation(len(items))[:per_class]
        out += [items[i] for i in sorted(pick)]
    for i, d in enumerate(out):
        d["id"] = i
    return out
