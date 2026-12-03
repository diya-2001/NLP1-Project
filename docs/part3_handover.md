# Part 3 handover (from the claude.ai chat of 2026-12-03)

Context for Claude Code (or a teammate) picking up Part 3. CLAUDE.md has the short version; this file has the why,
the run order, and what is still open. Keep it up to date as things are run.

## What was built and why

- **Task:** the course's Project 3 brief (`src/part3/project.ipynb`): LLMs as classifiers for our 28-occupation
  Bias in Bios task. Q1 prompting, Q2 LoRA, Q3 comparisons with Parts 1-2 (incl. resources), Q4 robustness (OOD,
  paraphrases, own stress test), Q5 ideas, extra mile (selective prediction). The tutorial (`src/part3/`) is AG News
  with 4 letter answers; never modify it.
- **Notebook:** `notebooks/bias-in-bios-part3.ipynb`, 144 cells, §0-§9, one section per Get-to-work item. It only
  LOADS `results/part3/`; heavy work runs on Snellius via `scripts/run_part3.py`. Every "What we see" cell is a
  `⟨…⟩` placeholder: fill them from real outputs only (CLAUDE.md rule).
- **Code:** `src/bib/llm.py` (model wrapper, prompts, SCORE/GENERATE, demonstrations, LoRA/full fine-tuning,
  paraphrasers), `src/bib/part3.py` (named experiment specs, groups, subsets, runner + cache, metrics, bootstrap,
  risk-coverage, ECE, dataset builders), `src/bib/robust.py` (WikiBio OOD, gender swap, keyword masking,
  distractor, paraphrase quality), `src/bib/classic.py` (Parts 1-2 retrained on s0f0 to classify new texts),
  new plot helpers at the end of `src/bib/plots.py` (ci_bars, shots_lines, tradeoff_scatter, lora_curves,
  diverging_bars, risk_coverage, reliability, heatmap).
- **Snellius:** `scripts/snellius/` (env.sh, setup_env.sh, download.py, part3.job, interactive.sh, README.md with
  the job order), `requirements-part3.txt` (transformers 5.25.1 and peft 0.22.0 pinned).

## Key design decisions (defend these in the oral)

1. **Two framings.** GENERATE (tutorial-like: free answer, `parse_label` → exact name / alias / found inside /
   close spelling / invalid = -1; invalid counted as wrong, no sampling retries like the tutorial) and SCORE
   (rank classification: log P(verbalizer + end-of-turn token | prompt) for all 28, argmax; never invalid; gives
   a distribution). Not letters: 28 options.
2. **SCORE cost trick:** one prompt pass, KV cache copied 28× (`DynamicCache.batch_repeat_interleave`), only answer
   tokens run 28×. In transformers 5 the forward kwarg is `cache` (detected automatically). Verified equal to the
   naive per-answer computation (max diff 2e-6 on the test model). Batches sized by a KV budget
   (`P3_KV_BUDGET_GB`, default 6) and a logit budget (`P3_LOGIT_BUDGET_GB`, default 4).
   **Precision (decided 2026-12-03 after the A100 selftest):** SCORE/GENERATE run in **fp32** (`LLM(dtype="auto")`,
   override `P3_SCORE_DTYPE=bf16`). Diagnostic `scripts/snellius/diag_score.py` on Qwen2.5-0.5B: fp32 fast vs slow
   max diff 0.0000 (batched and alone); bf16 0.28-0.40 batched, 0.03-0.10 alone (padding changes the summation
   order), top-5 ranking unchanged. bf16 noise would make a bio's prediction depend on its batch neighbours, so we
   pay ~2x memory for exact, reproducible scores. LoRA training stays bf16 (base) + LoRA weights, and its per-epoch
   hold-out check scores with that bf16 model (only picks the epoch). A 7B model would need `P3_SCORE_DTYPE=bf16`.
3. **Score normalisation** options computed post hoc from the same run: sum (default), mean per token, contextual
   calibration (minus scores for bio "N/A", Zhao et al. 2021).
4. **Generation config:** we pass our own `GenerationConfig`, because Qwen2.5's default turns on sampling
   (T 0.7, top-p 0.8, top-k 20, repetition penalty 1.05) even for "greedy".
5. **Protocol:** all choices on **dev** = 2,000 bios from the TRAINING rows of seed 0 / fold 0 (stratified
   occupation × gender), never a validation fold. Final comparison on the same 6 splits as Parts 1-2, but on a
   stratified 4,000-bio subset of each validation fold (cost); Parts 1-2 re-scored from their saved `oof` on the
   same bios (paired). Bayesian correlated t, ROPE ±0.01, `runs=2`. Single-set ablations: paired bootstrap.
   Subsets saved in `results/part3/subsets.json` (sizes overridable once with P3_DEV_N/P3_EVAL_N/P3_HOLD_N).
6. **Few-shot:** demonstrations as chat turns (option: inline in system prompt like the tutorial), cut to 80 words,
   chosen random / balanced (k distinct occupations) / similar (TF-IDF cosine = Part 1's representation; most
   similar last). Variance over 5 demo sets and 5 orders.
7. **LoRA vs tutorial:** loss on the answer tokens only (tutorial: all tokens), answers = the same verbalizers SCORE
   reads, 10% stratified training subset of each fold (≈17k; Part 2 used the same fractions), best epoch on a
   1,000-bio inner hold-out, AdamW lr 2e-4 warm-up/linear decay, 2 epochs, batch 32 (micro 16), bf16, base r=8
   α=16 on q/k/v/o. Qwen2.5-0.5B r=8 qkvo = 1,081,344 trainable weights (0.22%). Adapters merged at inference.
8. **Robustness data:** WikiBio (`thoughtworks/wiki_bio` parquet mirror; infobox occupation → exactly one of 28;
   first sentence removed; pronoun gender), social-media rewrites of the untouched Bias in Bios TEST split
   (Phi-3.5-mini, a third family), paraphrases by back-translation (OPUS-MT en→de→en) and Phi-3.5, quality checked;
   own stress tests: gender swap (main), keyword masking, distractor hobby sentence. All on s0f0-trained systems.
9. **Decisions file:** `results/part3/decisions.json` (instruction, k, select, lora changes, other_model, recal),
   written by notebook cells [2n] (twice: after round 1 and round 2), [2p] and [3g]; later Snellius groups read it.
10. **Extra: recalibration with labels (added 2026-12-03 after round 1).** Round 1 showed favourite answers
   (Llama-3B: "physician" 443× for 207 physicians, surgeon recall 0.16, paralegal 0.00; Qwen-0.5B: "chiropractor"
   128× for 14) and that the label-free fixes don't remove them (mean per token / content-free: only Llama-1B gains,
   0.418 → 0.514). So: run the zero-shot SCORE system on `CALIB_N` = 2,000 stratified TRAINING bios (`calib`, from s0f0's
   training part minus dev; `calib_cv` = one set per split, for §4) and fit a correction of the 28 log-probs: 28 offsets
   (`bias`, = bias part of vector scaling, Guo et al. 2017) or multinomial logistic regression on the 28 scores
   (`linear`, ≈ matrix scaling, C = 1, standardised), each optionally class-balanced (`-bal`, targets macro-F1). Systems
   are named `<base>+recal-<how>` and are never run: `part3.load_run` fits on the base system's calib run and applies the
   fit (dev and robustness sets use s0f0's calib set, each CV split its own). Zero-shot SCORE only: a "similar"-demo
   prompt would show a calib bio itself; LoRA saw training bios (over-confident scores). Group `q1_recal` (Qwen-0.5B,
   Qwen-1.5B, other model; chosen instruction); notebook §2.8 [2o]/[2p] picks ONE method (largest mean dev gain, only if
   > ROPE) → `decisions.json["recal"]`; then `final_eval` adds `calib_cv` runs and §4/§5 add "+ recal" systems.
   Tested offline (synthetic biased scores: macro-F1 0.276 → 0.40-0.45; cells [2o]/[2p] run on fake runs).

## Run order (details: scripts/snellius/README.md)

| round | Snellius command (`sbatch [--time=…] scripts/snellius/part3.job …`) | then on the Mac |
| --- | --- | --- |
| 0 | `selftest` (check GPU + fast ≈ slow scoring) | — |
| 1 | `run q1_models q1_instructions` | rsync down; notebook through [2n]; rsync decisions.json up |
| 2 | `run q1_shots q1_demo_variance q1_decoding`, then `run q1_recal` | rsync down; notebook through [2n] again and [2o]/[2p]; decisions up |
| 3 | `run q1_other_model q2_lora_hp` | rsync down; notebook through [3g]; decisions up |
| 4 | `run q2_lora_data q2_generate`; `run final_train final_eval`; then `run robust_data robust_eval` (after the final job, `--dependency=afterok:<id>`) | rsync down (incl. data/); `python scripts/run_part3.py classic` on the Mac; whole notebook; fill ⟨…⟩ |

## Status / open items (update this list)

- [x] Snellius setup (2026-12-03). Real cause of the first failure: Part 3 had been committed nested in `src/part3/`
      (own `src/bib`, `scripts/`), so `bib.data` was missing; moved into the root layout (`src/bib/`, `scripts/`,
      `requirements-part3.txt`, tutorial in `src/part3/`). `-e .` removed from the requirements; `setup_env.sh`
      installs the repo root by absolute path and refuses to run elsewhere. transformers 5.25 pulls hub GPU "kernels"
      on load/train() -> offline crash: disabled with `USE_HUB_KERNELS=NO` (env.sh + top of `bib/llm.py`); keep the
      `kernels` package installed (transformers raises without it). Clone: `~/Diya/NLP1-Project` (scur0069),
      branch `diya-working`; `results/part1/splits.json` copied up from the laptop's `results/week1/`.
      Llama not downloaded yet (needs licence + `hf auth login`).
- [x] Selftest on the A100 (2026-12-03, torch 2.11.0+cu128, transformers 5.25.1): GPU found; generation parses;
      64 dev bios scored in 0.4 s (bf16); LoRA r=8 qkvo 1,081,344 trainable weights, 1 tiny epoch 3.7 s,
      17.5k tokens/s, peak 16.1 GB. fast vs slow scoring: see Precision under decision 2 (now fp32).
- [x] Selftest in fp32 (2026-12-03): `max |fast - slow|` 0.0000 for all 3 bios; 64 dev bios in 1.4 s (bf16: 0.4 s,
      so fp32 ≈ 3.5× slower, ≈ 22 ms/bio for Qwen 0.5B zero-shot). Same 64 bios: accuracy 0.4219 fp32 vs 0.4375 bf16
      = one prediction flipped by rounding alone (example for the oral). LoRA step unchanged (16.4k tokens/s, 17.1 GB).
- [x] Round 1 (2026-12-03, 15 min, all 13 runs incl. Llama): zero-shot SCORE tutorial macro-F1 on dev — Llama-3B 0.644,
      Qwen-1.5B 0.567, Qwen-0.5B 0.425, Llama-1B 0.418, SmolLM-360M 0.234. Qwen-0.5B instructions (SCORE / GENERATE,
      invalid): minimal 0.489 / 0.514 (13.5%), tutorial 0.425 / 0.462 (17.2%), neutral 0.430 / 0.452 (16.4%),
      descriptive 0.427 / 0.433 (19.1%). [2n] rule → instruction `minimal`, other_model `llama3b` (written on Snellius
      with the same rule, because the notebook cannot run on the Windows laptop yet).
- [ ] Round 2: `run q1_shots q1_demo_variance q1_decoding`, then `run q1_recal` (new; ≈ 15 min).
- [ ] Notebook environment: it needs `bib.runs` (Part 2, only on `isha-working`) and `results/part1/` +
      `results/part2/` (Isha's Mac; this laptop only has `results/week1/`). Decide where §1-§2 run.
- [ ] Unverified on Snellius: module `2024` + `Python/3.12.3-GCCcore-13.3.0`; torch CUDA wheel (script tries cu128,
      cu126, then PyPI); Llama licences (gated) and `hf auth login`.
- [ ] Optional extra models (discussed, not added yet). To add one: entry in `MODELS` (`src/bib/llm.py`), name in
      the `q1_models` list (`src/bib/part3.py`), name in `Q1_MODELS` in notebook [2a] and the §2.1 table; download
      on the login node; `selftest --model <name>`; `run q1_models --only <name>`.
      - Similar size, other family: `olmo1b` = allenai/OLMo-2-0425-1B-Instruct (open training data → contamination
        discussion: Bias in Bios comes from Common Crawl), `gemma1b` = google/gemma-3-1b-it (gated).
        Qwen3.5-0.8B is hybrid (Gated DeltaNet) + vision encoder: the cache trick may not work; selftest first.
      - Bigger reference (recommended: just one): `qwen7b` = Qwen/Qwen2.5-7B-Instruct, dev zero-shot first; make it
        `other_model` only if clearly better than llama3b. Optional `qwen3b` for a 0.5→1.5→3→7B size curve.
        LoRA on 7B only if time: in `part3.group("q2_lora_model")` add `"micro_batch": 4, "grad_ckpt": True`.
- [ ] `--only` keeps systems whose name CONTAINS the text (it does not exclude). Without Llama: run q1_models with
      `--only qwen` and `--only smollm`, and set `OVERRIDE = {"other_model": "qwen1.5b"}` in [2n].
- [ ] After results: fill every ⟨…⟩ in the notebook, `docs/oral_prep.md` (Part 3 section), §9 AI log row and
      `docs/ai_assistance_log.md`.

## Testing without a GPU

The offline test harness (not in the repo) used: a tiny random `Qwen2ForCausalLM` + BPE tokenizer with a ChatML
template, synthetic bios, a `sitecustomize.py` that fakes `datasets.load_dataset` and NLTK punkt, and
`BIB_LLM_OVERRIDE=<local model folder>` (supported by `bib.llm.resolve`: replaces every model name; tests only).
`python scripts/run_part3.py run <group> --limit 50` is the cheap way to smoke-test on real data.
