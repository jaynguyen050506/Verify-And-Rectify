# Getting Started with VAR + Matcher

## 1. Prepare Weights

From the repository root, download SAM ViT-H and DINOv2 ViT-L/14 checkpoints into `weights/`:

```bash
bash scripts/download_weights.sh
```

Expected layout:

```
weights/
├── sam_vit_h_4b8939.pth
└── dinov2_vitl14_pretrain.pth
```

## 2. Prepare Datasets

Follow the dataset preparation instructions from the repository root:

```bash
bash scripts/prepare_data.sh
```

Datasets are expected under `../data/` (i.e., `data/` at repository root).

---

## 3. Run VAR on Matcher

Run from the `Matcher/` directory.

### Semantic Segmentation (FSS-1000, COCO-20$^i$, LVIS-92$^i$)

Hyperparameters: `--eta 1e-3`, `--gamma 0.1`, `--nested 6`, `--num_centers 8`, `--num_neg_prompts 4`, `--bg_quantile 0.12`.

**FSS-1000 (1-shot):**

```bash
python var_for_matcher.py \
    --benchmark fss --fold 0 --seed 42 \
    --nshot 1 --nested 6 \
    --eta 1e-3 --gamma 0.1 \
    --alpha 0.8 --beta 0.2 --exp 1.0 \
    --num_merging_mask 10 --num_centers 8 --num_neg_prompts 4 \
    --repair_mode audit_full --bg_quantile 0.12 \
    --retention_thresh 0.95 --reduction_thresh 0.25 --pad_box_ratio 0.15 \
    --pure_base 1 --native_sampling 1 \
    --box_nms_thresh 1.0 --sample-range "(4,6)" --multimask_output 0 \
    --alpha_list 0.0 --beta_list 0.0 \
    --log-root ../results/matcher_var/fss/f0_n1_s42
```

**COCO-20$^i$ (1-shot):**

```bash
python var_for_matcher.py \
    --benchmark coco --fold 0 --seed 42 \
    --nshot 1 --nested 6 \
    --eta 1e-3 --gamma 0.1 \
    --alpha 1.0 --beta 0.0 --exp 0.0 \
    --num_merging_mask 10 --num_centers 8 --num_neg_prompts 4 \
    --repair_mode audit_full --bg_quantile 0.12 \
    --retention_thresh 0.90 --reduction_thresh 0.25 --pad_box_ratio 0.10 \
    --pure_base 1 --native_sampling 0 \
    --use_score_filter --box_nms_thresh 0.65 \
    --sample-range "(2,5)" --multimask_output 0 \
    --alpha_list 0.0 --beta_list 0.0 \
    --log-root ../results/matcher_var/coco/f0_n1_s42
```

> Use `scripts/launch_matcher_var.py` for full per-benchmark and per-shot configurations across FSS-1000, COCO-20$^i$, LVIS-92$^i$, PACO-Part, and PASCAL-Part.

### Part Segmentation (PACO-Part, PASCAL-Part)

Hyperparameters: `--eta 1e-4`, `--gamma 0.1`, `--nested 6`, `--num_centers 5`, `--num_neg_prompts 3`, `--bg_quantile 0.12`.

```bash
python var_for_matcher.py \
    --benchmark pascal_part --fold 0 --seed 42 \
    --nshot 1 --nested 6 \
    --eta 1e-4 --gamma 0.1 \
    --alpha 0.5 --beta 0.5 --exp 0.0 \
    --num_merging_mask 5 --num_centers 5 --num_neg_prompts 3 \
    --repair_mode audit_full --bg_quantile 0.12 \
    --retention_thresh 0.85 --reduction_thresh 0.20 --pad_box_ratio 0.08 \
    --pure_base 1 --native_sampling 0 \
    --use_score_filter --box_nms_thresh 0.65 \
    --sample-range "(2,4)" --multimask_output 0 \
    --alpha_list 0.0 --beta_list 0.0 \
    --log-root ../results/matcher_var/pascal_part/f0_n1_s42
```

> Replace `--benchmark pascal_part` with `--benchmark paco_part` for PACO-Part.

### Multi-GPU Batch Launcher

From the repository root:

```bash
python scripts/launch_matcher_var.py --benchmarks fss coco lvis paco_part pascal_part --gpus 0,1,2
```

---

## 4. PR-MaGIC Baseline Comparison

To run the unmodified PR-MaGIC baseline on Matcher for comparison:

```bash
python pr_magic_for_matcher.py \
    --benchmark fss --fold 0 --seed 42 \
    --nshot 1 --nested 6 \
    --eta 1e-3 --gamma 0.1 \
    --alpha 0.8 --beta 0.2 --exp 1.0 \
    --num_merging_mask 10 \
    --alpha_list 0.0 --beta_list 0.0 \
    --log-root ../results/matcher/fss/f0_n1_s42
```
