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
9. **Decisions file:** `results/part3/decisions.json` (instruction, k, select, lora changes, other_model), written
   by notebook cells [2n] (twice: after round 1 and round 2) and [3g]; later Snellius groups read it.

## Run order (details: scripts/snellius/README.md)

| round | Snellius command (`sbatch [--time=…] scripts/snellius/part3.job …`) | then on the Mac |
| --- | --- | --- |
| 0 | `selftest` (check GPU + fast ≈ slow scoring) | — |
| 1 | `run q1_models q1_instructions` | rsync down; notebook through [2n]; rsync decisions.json up |
| 2 | `run q1_shots q1_demo_variance q1_decoding` | rsync down; notebook through [2n] again; decisions up |
| 3 | `run q1_other_model q2_lora_hp` | rsync down; notebook through [3g]; decisions up |
| 4 | `run q2_lora_data q2_generate`; `run final_train final_eval`; then `run robust_data robust_eval` (after the final job, `--dependency=afterok:<id>`) | rsync down (incl. data/); `python scripts/run_part3.py classic` on the Mac; whole notebook; fill ⟨…⟩ |

## Status / open items (update this list)

- [ ] Snellius setup. First attempt failed: `pip install -r requirements-part3.txt` was run from `src/part3`, so
      `-e .` pointed there. Fixed: `-e .` removed from `requirements-part3.txt`; `setup_env.sh` now runs
      `pip install -e "$REPO"` with the absolute repo path and refuses to run outside the repo. Run it from the
      repo root: `bash scripts/snellius/setup_env.sh`. (Clone on Snellius: `~/Diya/NLP1-Project`, user scur0069.)
- [ ] Selftest on the real GPU (never run yet: everything was tested offline only, with a tiny random Qwen2 model
      and synthetic bios; no Hugging Face access or GPU in that sandbox).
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
