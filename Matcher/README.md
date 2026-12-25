# VAR — Matcher Backbone

This directory contains the **Matcher** (DINOv2 + SAM) backbone integration for **VAR (Verify-And-Rectify)**, along with the preserved PR-MaGIC baseline for direct comparison.

For full project documentation and benchmark results, see the root [README.md](../README.md).

## Key Entrypoints

- `var_for_matcher.py`: **VAR + Matcher** closed-loop test-time verification, conditional negative prompting, differential validation gate, and Langevin gradient flow refinement.
- `pr_magic_for_matcher.py`: Preserved original **PR-MaGIC + Matcher** baseline (kept unmodified for reproduction).

## Setup & Usage

- **Installation**: See [INSTALL.md](INSTALL.md) (or install the unified environment via `conda env create -f ../env.yml`).
- **Weights & Datasets**: Run `bash ../scripts/download_weights.sh` and `bash ../scripts/prepare_data.sh` from the repository root.
- **Running Experiments**: See [GETTING_STARTED.md](GETTING_STARTED.md) or run the multi-GPU launcher from the repository root:
  ```bash
  python scripts/launch_matcher_var.py --benchmarks fss coco lvis paco_part pascal_part --gpus 0,1,2
  ```
- **Unit Tests**:
  ```bash
  python var_for_matcher.py --run_unit_tests
  ```

## License & Upstream Acknowledgement

This module builds upon [PR-MaGIC](https://github.com/POSTECH-MinjaeLee/PR-MaGIC) (CVPR 2026), [Matcher](https://github.com/aim-uofa/Matcher) (ICLR 2024), [SAM](https://github.com/facebookresearch/segment-anything), and [DINOv2](https://github.com/facebookresearch/dinov2). The preserved baseline script `pr_magic_for_matcher.py`, `matcher/Matcher_PR.py`, and test-time Langevin gradient flow pipeline originate from PR-MaGIC. See [LICENSE](LICENSE).

```bibtex
@inproceedings{lee2026prmagic,
  title     = {PR-MaGIC: Prompt Refinement Via Mask Decoder Gradient Flow For In-Context Segmentation},
  author    = {Lee, Minjae and Hur, Sungwoo and Hwang, Soojin and Kim, Won Hwa},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2026}
}

@inproceedings{liu2024matcher,
  title     = {Matcher: Segment Anything with One Shot Using All-Purpose Feature Matching},
  author    = {Liu, Yang and Zhu, Muzhi and Li, Hengtao and Chen, Hao and Wang, Xinlong and Shen, Chunhua},
  booktitle = {ICLR},
  year      = {2024}
}
```
