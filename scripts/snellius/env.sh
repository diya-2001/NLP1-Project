#!/bin/bash
# Sourced by every Part 3 job (and by setup_env.sh): modules, virtual environment, caches.
#   source scripts/snellius/env.sh               -> load modules, set caches, activate the venv
#   source scripts/snellius/env.sh --no-activate -> same without activating (used while creating the venv)
module purge
module load 2024
module load Python/3.12.3-GCCcore-13.3.0     # if this fails: `module avail Python` and pick the 3.12 build

# Big files (models, datasets) go OUTSIDE the 200 GB home: the course project space if you have one
# (the tutorial used /projects/0/gusr0466/<user>), otherwise scratch-shared (cleaned after ~14 days unused).
export NLP1_STORE=${NLP1_STORE:-/scratch-shared/$USER/nlp1}
export HF_HOME=$NLP1_STORE/hf_cache          # Hugging Face models + datasets
export NLTK_DATA=$NLP1_STORE/nltk_data
export VENV=${VENV:-$HOME/venvs/nlp1-part3}
export TOKENIZERS_PARALLELISM=false
export USE_HUB_KERNELS=NO     # no Hub GPU kernels (transformers 5 default): offline nodes crash, plain PyTorch layers
export PYTHONUNBUFFERED=1
mkdir -p "$HF_HOME" "$NLTK_DATA"
if [ "${1:-}" != "--no-activate" ]; then
  source "$VENV/bin/activate"
fi
