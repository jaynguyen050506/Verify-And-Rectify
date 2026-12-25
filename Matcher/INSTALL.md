# Installation (VAR + Matcher)

## Requirements

- Linux or Windows with **Python 3.10** (Python $\ge$ 3.8 supported)
- **PyTorch** and **torchvision** matching your CUDA version (tested with PyTorch 2.0.1 + CUDA 11.7 and PyTorch 2.6 + CUDA 12.4)
- Dependencies listed in `../env.yml` or `requirements.txt`

> **Note:** `detectron2` and `Semantic-SAM` are **not required** for running VAR (`var_for_matcher.py`) or the PR-MaGIC baseline (`pr_magic_for_matcher.py`).

---

## Option 1: Unified Conda Environment (Recommended)

From the repository root:

```bash
conda env create -f env.yml
conda activate var
```

---

## Option 2: Manual `conda` / `venv` + `pip`

```bash
conda create -n var python=3.10 -y
conda activate var

# Install PyTorch & torchvision matching your CUDA toolkit
# Example (CUDA 11.7):
pip install torch==2.0.1+cu117 torchvision==0.15.2+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
# Or install the latest CUDA build from https://pytorch.org/get-started/locally/

# Install Matcher + VAR Python dependencies
pip install -r Matcher/requirements.txt
```

Optional (Linux + CUDA only, for faster DINOv2 attention):

```bash
pip install xformers
```

---

## Weights & Data

Download SAM ViT-H and DINOv2 ViT-L/14 weights into `weights/` from the repository root:

```bash
bash scripts/download_weights.sh
```

Prepare datasets into `data/` following:

```bash
bash scripts/prepare_data.sh
```

---

## Verify Installation

From the `Matcher/` directory (no dataset or checkpoints needed):

```bash
python var_for_matcher.py --run_unit_tests
```

Next, see [GETTING_STARTED.md](GETTING_STARTED.md) for evaluation commands.
