# VAR: Rethinking Test-Time Prompt Refinement via Verification and Rectification for In-Context Visual Segmentation

Official implementation of **VAR (Verify-And-Rectify)**, a training-free, closed-loop test-time prompt refinement framework for in-context visual segmentation.

---

## Overview

Existing auto-prompting in-context segmentation pipelines (e.g., PerSAM-F, Matcher) and test-time prompt refiners (e.g., PR-MaGIC) operate in an **open-loop** manner without verifying whether predicted masks leak onto background distractors. Unconditionally adding negative prompts risks over-suppressing valid foreground targets, whereas omitting background cues leaves predictions vulnerable to distractor leakage.

**VAR** closes this loop at every test-time refinement iteration with frozen foundation models:

1. **Background-Aware Contrastive Evidence**: Computes target prototype similarity $S^{fg}$ alongside background representative similarity $S^{bg}$ (derived from query features below the 20th percentile of $S^{fg}$, enriched with non-target support features for part segmentation) to form the contrastive margin $M^{sc} = S^{fg} - S^{bg}$.
2. **Leak Verification & Conditional Negative Prompting**: Audits the positive-only pilot mask $M^{\text{pilot}}$ to separate suspect leakage $\mathcal{L}$ ($M^{sc} < 0$, outside the protected positive prompt neighborhood $\Omega^+$) from the estimated target core $\mathcal{C}$. If $\mathcal{L} = \emptyset$, VAR abstains and preserves $M^{\text{pilot}}$. Otherwise, it places interior negative point prompts $\mathcal{P}^-$ at Euclidean distance transform maxima inside $\mathcal{L}$.
3. **Differential Validation Gate**: Commits the rectified candidate mask $M^{\text{val}}$ only when leakage reduction over $\mathcal{L}$ strictly exceeds incidental erosion over $\mathcal{C}$ without lowering prototype alignment $s(\cdot)$; otherwise it safely falls back to $M^{\text{pilot}}$.
4. **Iterative Refinement & Prototype Alignment Selection**: Couples verified masks with test-time Langevin gradient flow over query embeddings and selects the final mask $M^\star$ by top-1 cosine alignment with the support prototype using cached initial query features.

---

## Results

Quantitative comparison (mIoU, %) on five benchmarks. **B** = Iteration-0 baseline, **T** = Top-1 prototype-alignment selection, **O\*** = Oracle upper bound over $T=6$ refinement iterations.

| Backbone | Method | FSS-1000 (B / T / O\*) | COCO-20$^i$ (B / T / O\*) | LVIS-92$^i$ (B / T / O\*) | PACO-Part (B / T / O\*) | PASCAL-Part (B / T / O\*) |
|---|---|---|---|---|---|---|
| PerSAM-F (1-shot) | PR-MaGIC | 85.91 / 87.32 / 91.69 | 52.37 / 54.99 / 62.94 | 48.35 / 51.22 / 56.83 | 44.64 / 47.31 / 53.65 | 43.73 / 46.77 / 51.27 |
| PerSAM-F (1-shot) | **VAR (ours)** | **86.72** / **89.10** / **92.18** | **53.81** / **56.10** / **63.44** | **49.91** / **53.45** / **58.50** | **47.23** / **50.20** / **55.17** | **46.00** / **48.46** / **52.89** |
| Matcher (1-shot) | PR-MaGIC | 92.07 / 92.06 / 93.62 | 67.72 / 69.53 / 74.68 | 58.90 / 60.80 / 64.07 | 49.50 / 52.86 / 55.86 | 50.29 / 53.84 / 55.83 |
| Matcher (1-shot) | **VAR (ours)** | **92.13** / **92.36** / **93.81** | **70.12** / **71.00** / **75.60** | **64.97** / **65.68** / **69.02** | **55.09** / **56.96** / **61.62** | **56.30** / **58.89** / **62.77** |
| Matcher (5-shot) | PR-MaGIC | 92.82 / 93.05 / 94.21 | 70.94 / 72.98 / 78.49 | 62.90 / 66.66 / 70.66 | 55.32 / 58.49 / 62.78 | 57.30 / 60.46 / 63.48 |
| Matcher (5-shot) | **VAR (ours)** | **93.18** / **93.30** / **94.58** | **72.53** / **74.41** / **80.18** | **64.07** / **67.60** / **71.22** | **55.65** / **59.20** / **63.14** | **57.76** / **61.75** / **64.69** |

---

## Installation

### Option 1: Conda Environment (Recommended)

```bash
conda env create -f env.yml
conda activate var
```

This creates a **Python 3.10 / PyTorch 2.0.1 / CUDA 11.7** environment with all dependencies for both `Personalize-SAM` and `Matcher`.

### Option 2: Manual `conda` or `venv` + `pip`

```bash
# Using conda (or python -m venv .venv)
conda create -n var python=3.10 -y
conda activate var

# Install PyTorch & torchvision matching your CUDA version (see https://pytorch.org/get-started/locally/)
pip install torch torchvision

# Install dependencies for PerSAM-F + VAR and Matcher + VAR
pip install -r Personalize-SAM/requirements.txt
pip install -r Matcher/requirements.txt
```

> **Note:** On Linux with CUDA, installing `xformers` is optional and accelerates DINOv2 attention in Matcher. `detectron2` and `Semantic-SAM` are **not** required to run VAR.

### Verify Installation

Run the self-contained unit tests (no dataset or weights required):

```bash
python Personalize-SAM/var_for_persam.py --run_unit_tests
python Matcher/var_for_matcher.py --run_unit_tests
```

For backbone-specific setup details, see [Personalize-SAM/README.md](Personalize-SAM/README.md) and [Matcher/INSTALL.md](Matcher/INSTALL.md).

---

## Weights

```bash
bash scripts/download_weights.sh          # download SAM ViT-H + DINOv2 ViT-L/14
# or individually:
bash scripts/download_weights.sh --sam
bash scripts/download_weights.sh --dinov2
```

Weights are saved to `weights/`:

```
weights/
├── sam_vit_h_4b8939.pth
└── dinov2_vitl14_pretrain.pth
```

---

## Data Preparation

Run the following to view download instructions for the supported datasets:

```bash
bash scripts/prepare_data.sh
```

Expected `data/` structure:

```
data/
├── COCO2014/
│   ├── train2014/  val2014/
│   └── annotations/{train2014,val2014}/  splits/
├── FSS-1000/
│   └── data/{class}/  splits/{trn,val,test}.txt
├── LVIS/
│   └── coco/{train2017,val2017}/  lvis_{train,val}.pkl
├── PACO-Part/
│   └── coco/{train2017,val2017}/  paco/paco_part_{train,val}.pkl
└── Pascal-Part/
    └── VOCdevkit/VOC2010/
```

---

## Running VAR

### PerSAM-F + VAR

```bash
# Single run (from Personalize-SAM/)
cd Personalize-SAM
python var_for_persam.py \
    --benchmark fss --fold 0 --seed 42 \
    --points_num 5 --num_neg_prompts 4 --nested 6 \
    --eta 1e-3 --gamma 1e-1 \
    --repair_mode audit_full --bg_quantile 0.20 \
    --alpha_list 0.0 --beta_list 0.0 \
    --log-root ../results/persam_var/fss/f0_s42

# Multi-benchmark launcher (from repository root)
python scripts/launch_persam_var.py --benchmarks fss coco lvis paco_part pascal_part --gpus 0,1,2
```

### Matcher + VAR

```bash
# Single run (from Matcher/)
cd Matcher
python var_for_matcher.py \
    --benchmark fss --fold 0 --seed 42 \
    --nshot 1 --nested 6 \
    --eta 1e-3 --gamma 1e-1 \
    --alpha 0.8 --beta 0.2 --exp 1.0 \
    --num_merging_mask 10 --num_centers 8 --num_neg_prompts 4 \
    --sample-range "(4,6)" --box_nms_thresh 1.0 --multimask_output 0 \
    --repair_mode audit_full --bg_quantile 0.12 \
    --retention_thresh 0.95 --reduction_thresh 0.25 --pad_box_ratio 0.15 \
    --pure_base 1 --native_sampling 1 \
    --alpha_list 0.0 --beta_list 0.0 \
    --log-root ../results/matcher_var/fss/f0_n1_s42

# Multi-benchmark launcher (from repository root)
python scripts/launch_matcher_var.py --benchmarks fss coco lvis paco_part pascal_part --gpus 0,1,2
```

### Self-Contained Unit Tests

```bash
python Personalize-SAM/var_for_persam.py --run_unit_tests
python Matcher/var_for_matcher.py --run_unit_tests
```

### Hyperparameters

| Setting | $\eta$ | $\gamma$ | $T$ | Positive Prompts (PerSAM-F) | Centers (Matcher) | Max Negative Prompts (PerSAM-F / Matcher) |
|---|---|---|---|---|---|---|
| Semantic (FSS-1000, COCO-20$^i$, LVIS-92$^i$) | $10^{-3}$ | $0.1$ | $6$ | $5$ | $8$ | $4$ / $4$ |
| Part (PACO-Part, PASCAL-Part) | $10^{-4}$ | $0.1$ | $6$ | $3$ | $5$ | $2$ / $3$ |

---

## PR-MaGIC Baseline Comparison

For direct side-by-side reproduction against PR-MaGIC, the original PR-MaGIC entrypoints are preserved untouched:

- `Personalize-SAM/pr_magic_for_persam.py`
- `Matcher/pr_magic_for_matcher.py`

---

## Acknowledgements

This repository is built upon [PR-MaGIC](https://github.com/POSTECH-MinjaeLee/PR-MaGIC) (CVPR 2026), as well as [PerSAM](https://github.com/ZrrSkywalker/Personalize-SAM), [Matcher](https://github.com/aim-uofa/Matcher), [Segment Anything (SAM)](https://github.com/facebookresearch/segment-anything), and [DINOv2](https://github.com/facebookresearch/dinov2). Specifically, our test-time Langevin gradient flow formulation, benchmark evaluation pipelines, and preserved PR-MaGIC baseline scripts (`pr_magic_for_persam.py`, `pr_magic_for_matcher.py`) are adapted from the official PR-MaGIC codebase. We sincerely thank Minjae Lee, Sungwoo Hur, Soojin Hwang, Won Hwa Kim, and the authors of PerSAM and Matcher for releasing their code.

If you use the PR-MaGIC gradient-flow baseline or evaluation framework from this repository, please also cite PR-MaGIC:

```bibtex
@inproceedings{lee2026prmagic,
  title     = {PR-MaGIC: Prompt Refinement Via Mask Decoder Gradient Flow For In-Context Segmentation},
  author    = {Lee, Minjae and Hur, Sungwoo and Hwang, Soojin and Kim, Won Hwa},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2026}
}
```
