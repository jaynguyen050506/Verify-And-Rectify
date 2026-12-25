# VAR — PerSAM-F Backbone

This directory contains the **PerSAM-F** (frozen SAM ViT-H + mask-weights tuner) backbone integration for **VAR (Verify-And-Rectify)**, along with the preserved PR-MaGIC baseline for direct comparison.

For full project documentation and benchmark results, see the root [README.md](../README.md).

## Key Entrypoints

- `var_for_persam.py`: **VAR + PerSAM-F** closed-loop test-time verification, conditional negative prompting, differential validation gate, and Langevin gradient flow refinement.
- `pr_magic_for_persam.py`: Preserved original **PR-MaGIC + PerSAM-F** baseline (kept unmodified for reproduction).

---

## Installation

### Option 1: Unified Conda Environment (Recommended)

From the repository root:

```bash
conda env create -f env.yml
conda activate var
```

### Option 2: Manual `conda` / `venv` + `pip`

```bash
conda create -n var python=3.10 -y
conda activate var

# Install PyTorch & torchvision matching your CUDA toolkit
pip install torch torchvision

# Install PerSAM-F + VAR Python dependencies
pip install -r Personalize-SAM/requirements.txt
```

### Verify Installation

From the `Personalize-SAM/` directory (no dataset or checkpoints needed):

```bash
python var_for_persam.py --run_unit_tests
```

---

## Weights & Data Preparation

From the repository root:

```bash
bash scripts/download_weights.sh --sam   # saves weights/sam_vit_h_4b8939.pth
bash scripts/prepare_data.sh             # dataset setup instructions for data/
```

---

## Running VAR on PerSAM-F

Run from the `Personalize-SAM/` directory.

### Semantic Segmentation (FSS-1000, COCO-20$^i$, LVIS-92$^i$)

Hyperparameters: `--eta 1e-3`, `--gamma 1e-1`, `--nested 6`, `--points_num 5`, `--num_neg_prompts 4`.

```bash
python var_for_persam.py \
    --benchmark fss --fold 0 --seed 42 \
    --points_num 5 --num_neg_prompts 4 --nested 6 \
    --eta 1e-3 --gamma 1e-1 \
    --repair_mode audit_full --bg_quantile 0.20 \
    --alpha_list 0.0 --beta_list 0.0 \
    --log-root ../results/persam_var/fss/f0_s42
```

### Part Segmentation (PACO-Part, PASCAL-Part)

Hyperparameters: `--eta 1e-4`, `--gamma 1e-1`, `--nested 6`, `--points_num 3`, `--num_neg_prompts 2`.

```bash
python var_for_persam.py \
    --benchmark pascal_part --fold 0 --seed 42 \
    --points_num 3 --num_neg_prompts 2 --nested 6 \
    --eta 1e-4 --gamma 1e-1 \
    --repair_mode audit_full --bg_quantile 0.20 \
    --alpha_list 0.0 --beta_list 0.0 \
    --log-root ../results/persam_var/pascal_part/f0_s42
```

### Multi-GPU Batch Launcher

From the repository root:

```bash
python scripts/launch_persam_var.py --benchmarks fss coco lvis paco_part pascal_part --gpus 0,1,2
```

---

## PR-MaGIC Baseline Comparison

To run the unmodified PR-MaGIC baseline on PerSAM-F for comparison:

```bash
python pr_magic_for_persam.py \
    --benchmark fss --fold 0 --seed 42 \
    --points_num 5 --nested 6 \
    --eta 1e-3 --gamma 1e-1 \
    --alpha_list 0.0 --beta_list 0.0 \
    --log-root ../results/persam/fss/f0_s42
```

---

## License & Upstream Acknowledgement

This module builds upon [PR-MaGIC](https://github.com/POSTECH-MinjaeLee/PR-MaGIC) (CVPR 2026), [Personalize-SAM](https://github.com/ZrrSkywalker/Personalize-SAM) (ICLR 2024), and [Segment Anything](https://github.com/facebookresearch/segment-anything). The preserved baseline script `pr_magic_for_persam.py` and test-time Langevin gradient flow pipeline originate from PR-MaGIC. See [LICENSE.txt](LICENSE.txt).

```bibtex
@inproceedings{lee2026prmagic,
  title     = {PR-MaGIC: Prompt Refinement Via Mask Decoder Gradient Flow For In-Context Segmentation},
  author    = {Lee, Minjae and Hur, Sungwoo and Hwang, Soojin and Kim, Won Hwa},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2026}
}

@inproceedings{zhang2024persam,
  title     = {Personalize Segment Anything Model with One Shot},
  author    = {Zhang, Renrui and Jiang, Zhengkai and Guo, Ziyu and Yan, Shilin and Pan, Junting and Dong, Hao and Gao, Peng and Li, Hongsheng},
  booktitle = {ICLR},
  year      = {2024}
}
```
