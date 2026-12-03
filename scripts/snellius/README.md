# Part 3 on Snellius

Heavy work (LLM prompting, LoRA training, building the robustness sets) runs on a Snellius A100; the notebook
(`notebooks/bias-in-bios-part3.ipynb`) only loads the results, on the laptop.

## 0 · One-time setup (login node)

First put the Part 3 files into the repository (commit and push them from the laptop), so Snellius can pull them.

```bash
ssh <user>@snellius.surf.nl
git clone -b isha-working https://github.com/diya-2001/NLP1-Project.git && cd NLP1-Project   # or: git pull
# optional: export NLP1_STORE=/projects/0/gusr0466/$USER   (course project space; default /scratch-shared/$USER/nlp1)
hf auth login            # only for the gated Llama models (accept Meta's licence on huggingface.co first)
bash scripts/snellius/setup_env.sh
```

`results/` is not in git. Copy what Part 3 needs **from the laptop** (run on the Mac, in the repo):

```bash
rsync -av results/part1/splits.json <user>@snellius.surf.nl:NLP1-Project/results/part1/
```

## 1 · Check the GPU and the code (~5 min)

```bash
mkdir -p results/part3/logs
sbatch --time=00:20:00 scripts/snellius/part3.job selftest
```

The log must show `max |fast - slow|` ≈ 0 (0.0000 on the A100 in fp32, our default for scoring) for the three bios:
the cached scorer agrees with the slow reference. (With `P3_SCORE_DTYPE=bf16` expect up to ~0.4: rounding noise.) It also prints the LoRA trainable-weight count and how many tokens per second training runs.

## 2 · The experiments, in order

Copy `decisions.json` up with `rsync -av results/part3/decisions.json <user>@snellius.surf.nl:NLP1-Project/results/part3/`.
`python scripts/run_part3.py list` shows every group and what is done. Every finished system is cached, so a job
that times out can simply be resubmitted. Time requests below are generous guesses: run a group once with
`--limit 50` in `interactive.sh` to measure.

| step | command (after `sbatch [--time=…] scripts/snellius/part3.job`) | notebook § | ask for |
| --- | --- | --- | --- |
| 1 | `run q1_models q1_instructions` | 2.1-2.3 | 2 h |
| — | **notebook up to §2.7 ([2n]): chooses the instruction → writes `results/part3/decisions.json`; copy it to Snellius** | | |
| 2 | `run q1_shots q1_demo_variance q1_decoding` (they use the chosen instruction) | 2.4-2.5 | 3 h |
| 2b | `run q1_recal` (extra: zero-shot runs on 2,000 labelled training bios, to learn a score correction) | 2.8 | 30 min |
| — | **notebook §2.7 again: now also chooses k and the demonstrations; §2.8 ([2p]) the correction; copy `decisions.json` to Snellius** | | |
| 3 | `run q1_other_model q2_lora_hp` | 2.6, 3.2-3.4 | 6 h |
| — | **notebook §3.6: choose the LoRA settings → updates `decisions.json`; copy it to Snellius** | | |
| 4 | `run q2_lora_data q2_generate` | 3.5 | 3 h |
| 5 | `run final_train final_eval` (final systems on the 6 splits and on dev) | 4 | 4 h |
| 6 | `run robust_data robust_eval` | 5 | 3 h |
| 7 | optional `run q2_lora_model` (LoRA on Llama 3B) | 3.4 | 3 h |

Parts 1-2 on the robustness sets need their saved models' settings and word vectors, which live on the laptop:
run `python scripts/run_part3.py classic` **on the Mac** after copying `results/part3/data/` back (a few minutes,
CPU), or copy `results/part1/` and `results/part2/{emb,ids}_ft_crawl.npz` + `results/part2/pool-*.pkl` up and
run it on Snellius.

## 3 · Bring the results back (on the Mac)

```bash
rsync -av --exclude 'adapters/*/*/*.safetensors' --exclude scratch \
      <user>@snellius.surf.nl:NLP1-Project/results/part3/ results/part3/
```

(Adapters' weights are not needed by the notebook; their `train_meta.json` files are.)

## Notes

- **Budget:** check `accinfo` / `budget-overview` before step 3. One GPU on `gpu_a100` is ¼ node (18 cores) and
  is charged per hour in SBU (check the current rate in the SURF docs). Steps 1-6 are a rough guess of 15-20
  GPU-hours in total; measure with `--limit` first.
- **Smaller pilot:** `P3_EVAL_N=1000 P3_DEV_N=500 python scripts/run_part3.py subsets` *before anything else*
  makes every evaluation set smaller (the sizes are frozen in `results/part3/subsets.json` once written).
- **Out of memory?** set `P3_KV_BUDGET_GB=3` (and/or `P3_LOGIT_BUDGET_GB=2`) in the job; scoring then uses smaller
  batches. For LoRA, add `grad_ckpt=True` to the spec.
- **Llama not accessible?** remove it from `q1_models` and set `"other_model": "qwen1.5b"` in `decisions.json`.
