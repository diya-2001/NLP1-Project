#!/bin/bash
# ONE-TIME setup on a Snellius LOGIN node (has internet), from the repository root:
#     bash scripts/snellius/setup_env.sh
# Creates the virtual environment, installs the packages, downloads models + datasets into $HF_HOME.
# Takes ~20-30 minutes (mostly downloads: ~15 GB with Phi-3.5, ~22 GB with the Llama models).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
# Refuse to run anywhere but the repository root (a first attempt from src/part3 installed the wrong folder).
if [ ! -f "$REPO/pyproject.toml" ] || [ ! -f "$REPO/src/bib/llm.py" ] || [ ! -f "$REPO/requirements-part3.txt" ]; then
  echo "ERROR: $REPO is not the NLP1-Project repository root (needs pyproject.toml, src/bib/llm.py)." >&2
  exit 1
fi
cd "$REPO"
source scripts/snellius/env.sh --no-activate

if [ ! -d "$VENV" ]; then
  python -m venv "$VENV"
fi
source "$VENV/bin/activate"
pip install --upgrade pip wheel
# PyTorch with CUDA 12.8 (works with the A100/H100 drivers on Snellius); check below that CUDA is found.
pip install torch --index-url https://download.pytorch.org/whl/cu128 \
  || pip install torch --index-url https://download.pytorch.org/whl/cu126 \
  || pip install torch
pip install -r requirements-part3.txt
pip install -e "$REPO"          # our code (src/bib), so `import bib` works from anywhere
# transformers 5 installs `kernels`, which swaps layers for GPU kernels downloaded from the Hub when a model goes
# into train()/eval(). Compute nodes are offline (crash), and it would add unpinned code: use plain PyTorch layers.
pip uninstall -y kernels
python - <<'PY'
import torch, transformers, peft
print("torch", torch.__version__, "built for CUDA", torch.version.cuda)
print("transformers", transformers.__version__, "| peft", peft.__version__)
print("(no GPU on the login node is normal; scripts/snellius/part3.job selftest checks the GPU)")
PY
python -c "import nltk, os; [nltk.download(p, download_dir=os.environ['NLTK_DATA'], quiet=True) for p in ('punkt', 'punkt_tab')]"

# Llama 3.2 is gated: accept Meta's licence on huggingface.co (model page -> "Agree"), create a READ token
# (Settings -> Access Tokens), then once:  hf auth login   (older hub versions: huggingface-cli login).
# Without it the Llama downloads are skipped with a message.
python scripts/snellius/download.py
echo "Done. Next: copy results/part1/splits.json here (see scripts/snellius/README.md) and run the selftest job."
