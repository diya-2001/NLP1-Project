#!/bin/bash
# A GPU shell for debugging (max 1 hour), from the repository root:  bash scripts/snellius/interactive.sh
# then:  source scripts/snellius/env.sh && python scripts/run_part3.py run q1_models --limit 50
salloc --partition=gpu_a100 --gpus=1 --cpus-per-task=18 --time=01:00:00
