import os
import argparse
import warnings
from datetime import datetime
import random
from tqdm import tqdm

import numpy as np
import cv2
import pandas as pd
import scipy.ndimage as ndi
import torch
import torch.nn as nn
from torch.nn import functional as F

import_error_msg = ""
try:
    from per_segment_anything import sam_model_registry, SamPredictor
    from evaluation import Evaluator
    from datasets.dataset import FSSDataset
except ImportError as e:
    sam_model_registry = None
    SamPredictor = None
    Evaluator = None
    FSSDataset = None
    import_error_msg = str(e)


# =========================================
# Reproducibility & Arguments
# =========================================
def fix_randseed(seed):
    if seed is None:
        seed = int(random.random() * 1e5)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_arguments():
    parser = argparse.ArgumentParser(
        description="VAR: Verify-And-Rectify Test-Time Prompt Refinement for PerSAM-F"
    )

    # Dataset
    parser.add_argument('--datapath', type=str, default='../data')
    parser.add_argument('--benchmark', type=str, default='coco', choices=['fss', 'coco', 'pascal', 'lvis', 'paco_part', 'pascal_part', 'dis'])
    parser.add_argument('--bsz', type=int, default=1)
    parser.add_argument('--nworker', type=int, default=0)
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--nshot', type=int, default=1)
    parser.add_argument('--img-size', type=int, default=518)
    parser.add_argument('--use_original_imgsize', action='store_true')
    parser.add_argument('--points_num', '--num_points', dest='points_num', type=int, default=0)
    parser.add_argument('--num_shards', type=int, default=1, help='sample-wise sharding: total number of shards')
    parser.add_argument('--shard_id', type=int, default=0, help='sample-wise sharding: this process shard index [0, num_shards)')

    # SAM
    parser.add_argument('--ckpt', type=str, default='../weights/sam_vit_h_4b8939.pth')
    parser.add_argument('--sam_type', type=str, default='vit_h')
    parser.add_argument('--seed', type=int, default=42)

    # Refinement (Langevin Gradient Flow)
    parser.add_argument('--nested', type=int, default=6)
    parser.add_argument('--eta', type=float, default=1e-3)
    parser.add_argument('--gamma', type=float, default=1e-1)
    parser.add_argument('--f', type=str, default='KL', choices=['KL', 'kl', 'cos', 'COS'])
    parser.add_argument('--device', type=str, default='0')
    parser.add_argument('--tracking', type=int, default=1)

    # Mask-weights tuner
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--train_epoch', type=int, default=1000)
    parser.add_argument('--log_epoch', type=int, default=200)
    parser.add_argument('--ref_idx', type=str, default='1')

    # IL selection score weights & grid sweep
    parser.add_argument('--score_alpha', type=float, default=0.0)
    parser.add_argument('--score_beta',  type=float, default=0.0)
    parser.add_argument('--alpha_list', type=str, default="")
    parser.add_argument('--beta_list',  type=str, default="")

    # SCDS: Support-Contrastive Distractor Suppression Parameters
    parser.add_argument('--enable_scds', action='store_true', default=False,
                        help='Enable Support-Contrastive Distractor Suppression (SCDS)')
    parser.add_argument('--intervention_stage', type=str, default='call1_all',
                        choices=['call1_only', 'call1_all', 'call1', 'call2_only', 'call2_all', 'call2', 'call3_only', 'call3', 'none'],
                        help='Intervention stage in SAM decoder cascade')
    parser.add_argument('--decision_rule', type=str, default='trifactor',
                        choices=['trifactor', 'margin_only', 'margin_abstain', 'distance_heuristic'],
                        help='Prompt decision rule')
    parser.add_argument('--num_bg_modes', type=int, default=3,
                        help='Number of multimodal query background modes (K_b)')
    parser.add_argument('--tau_fg', type=float, default=0.25,
                        help='Foreground similarity threshold for distractor candidates')
    parser.add_argument('--tau_margin', type=float, default=0.0,
                        help='Contrastive margin threshold (M_sc <= tau_margin identifies distractors)')
    parser.add_argument('--tau_abstain', type=float, default=0.15,
                        help='Adaptive abstention threshold. Abstains if distractor evidence mass < tau_abstain')
    parser.add_argument('--lambda_risk', type=float, default=0.20,
                        help='Risk weight for target-erasure penalty in Tri-Factor utility rule')
    parser.add_argument('--min_point_dist', type=float, default=16.0,
                        help='Minimum spatial Euclidean pixel distance between positive and negative prompts')

    # VAR: Verify-And-Rectify Framework
    parser.add_argument('--repair_mode', type=str, default='audit_full',
                        choices=['none', 'robust_box_lcc', 'audit_click', 'audit_full', 'oracle_box'],
                        help='VAR verification and rectification mode (default: audit_full)')
    parser.add_argument('--num_neg_prompts', '--num_neg_points', dest='num_neg_prompts', type=int, default=2,
                        help='Maximum number of negative prompts to deploy in VAR rectification (default: 2)')
    parser.add_argument('--min_island_area', type=int, default=16,
                        help='Minimum pixel area to consider a disconnected mask island suspect')
    parser.add_argument('--retention_thresh', type=float, default=0.95,
                        help='Minimum Core retention threshold to verify-and-commit negative repair (default: 0.95)')
    parser.add_argument('--reduction_thresh', type=float, default=0.25,
                        help='Minimum Suspect area reduction threshold to verify-and-commit negative repair (default: 0.25)')
    parser.add_argument('--bg_quantile', type=float, default=0.20,
                        help='Quantile threshold of S_+ to define certified query background candidate pool (default: 0.20)')
    parser.add_argument('--pad_box_ratio', type=float, default=0.08,
                        help='Soft padding ratio applied to tightly-cropped Core box (default: 0.08)')
    parser.add_argument('--per_episode_seed', action='store_true', default=False,
                        help='re-seed torch at the start of every episode (results independent of sharding)')
    parser.add_argument('--run_unit_tests', action='store_true', default=False,
                        help='Run self-contained unit tests verifying VAR mathematical correctness')

    # I/O & Visualization
    parser.add_argument('--log-root', type=str, default='',
                        help='Output directory (overrides auto-generated path if set)')
    parser.add_argument('--outdir', type=str, default='persam_f')
    parser.add_argument('--class_ids', type=str, default='',
                        help='Comma-separated list of class IDs to process (e.g. 838,786,980...)')
    parser.add_argument('--episode_ids', type=str, default='',
                        help='Comma-separated list of episode indices (batch_idx) to process (e.g. 115)')
    parser.add_argument('--max_episodes_per_class', type=int, default=-1,
                        help='Maximum episodes to process per target class (-1 for all)')

    args = parser.parse_args()

    if args.enable_scds and '--repair_mode' not in os.sys.argv:
        args.repair_mode = 'none'
    elif args.repair_mode != 'none':
        args.enable_scds = False

    if args.log_root:
        args.outdir = args.log_root
    else:
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        method_prefix = f"var_{args.repair_mode}" if args.repair_mode != 'none' else ("scds" if args.enable_scds else "baseline")
        args.outdir = os.path.join('./save', args.benchmark, f"{ts}-{method_prefix}-eta{args.eta}-gamma{args.gamma}")
    os.makedirs(args.outdir, exist_ok=True)
    return args


class Mask_Weights(nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = nn.Parameter(torch.ones(2, 1, requires_grad=True) / 3)


def _mask_to_box(mask: np.ndarray):
    try:
        y, x = np.nonzero(mask)
        return np.array([x.min(), y.min(), x.max(), y.max()])
    except Exception:
        return None


def _ci(v, hi: int) -> int:
    """Round a coordinate and clamp it to [0, hi]."""
    return min(max(int(round(float(v))), 0), hi)


def _draw_disk(mask_bool: np.ndarray, cx: int, cy: int, r: int):
    h, w = mask_bool.shape
    y0, y1 = max(0, cy - r), min(h, cy + r + 1)
    x0, x1 = max(0, cx - r), min(w, cx + r + 1)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    mask_bool[y0:y1, x0:x1] |= (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2


def _filter_cc_min_size(mask_bool: np.ndarray, min_sz: int, structure: np.ndarray) -> np.ndarray:
    cc, num = ndi.label(mask_bool, structure=structure)
    return np.isin(cc, [k for k in range(1, num + 1) if int(np.sum(cc == k)) >= min_sz])


def _parse_int_set(s: str) -> set:
    out = set()
    for tok in (s or '').split(','):
        try:
            out.add(int(tok.strip()))
        except ValueError:
            pass
    return out


def _safe_mean(xs):
    return float(sum(xs) / len(xs)) if xs else 0.0


def _fps_select_modes(feats_norm: torch.Tensor, num_modes: int, first_idx: int = 0) -> list:
    """Farthest-Point Sampling (FPS) over L2-normalized feature vectors."""
    n_cand = feats_norm.shape[0]
    if num_modes <= 0 or n_cand == 0:
        return []
    if n_cand <= num_modes:
        return [feats_norm[i:i + 1] for i in range(n_cand)]

    selected = [first_idx]
    dists = torch.norm(feats_norm - feats_norm[first_idx:first_idx + 1], dim=-1)
    for _ in range(1, num_modes):
        next_idx = torch.argmax(dists).item()
        selected.append(next_idx)
        dists = torch.minimum(dists, torch.norm(feats_norm - feats_norm[next_idx:next_idx + 1], dim=-1))
    return [feats_norm[idx:idx + 1] for idx in selected]


def point_selection(mask_sim, device, num_extra, topk=1, core_prior_mask=None, explore_step: int = 0):
    """
    Positive-only prompt selection via top-1 and quantile bands.
    When core_prior_mask is provided, top-1 and lower-quantile candidates are anchored inside Core.
    When explore_step > 0, progressively diversifies top-1 and quantile bands across iterations.
    """
    w, h = mask_sim.shape

    if core_prior_mask is not None and np.any(core_prior_mask > 0):
        prior_t = torch.from_numpy(core_prior_mask > 0).to(mask_sim.device)
        masked_sim = torch.where(prior_t, mask_sim, mask_sim.min() - 10.0)
        valid_prior_sims = mask_sim[prior_t]
    else:
        prior_t = None
        masked_sim = mask_sim
        valid_prior_sims = mask_sim.view(-1)

    _, top1_idx = masked_sim.view(-1).max(0)
    if explore_step >= 2:
        # Explore distinct local maxima inside the top-98.5% foreground core across refinement iterations
        core_q = torch.quantile(valid_prior_sims, 0.985)
        high_cands = torch.nonzero(masked_sim >= core_q, as_tuple=False)
        if high_cands.shape[0] > 1:
            t_r, t_c = top1_idx.item() // h, top1_idx.item() % h
            d2 = (high_cands[:, 0] - t_r) ** 2 + (high_cands[:, 1] - t_c) ** 2
            far_mask = d2 >= 64
            if far_mask.any():
                far_cands = high_cands[far_mask]
                far_sims = masked_sim[far_cands[:, 0], far_cands[:, 1]]
                best_far = far_cands[torch.argmax(far_sims)]
                top1_idx = best_far[0] * h + best_far[1]

    top1_xy = torch.tensor([[top1_idx.item() % h, top1_idx.item() // h]], device=device)

    if explore_step <= 0 or explore_step % 3 == 0:
        quantiles = [(0.99, num_extra), (0.90, num_extra)]
    elif explore_step % 3 == 1:
        quantiles = [(0.995, num_extra), (0.92, num_extra)]
    else:
        quantiles = [(0.985, num_extra), (0.87, num_extra)]

    selected_indices = {top1_idx.item()}
    selected_xy = []

    for q, num_points in quantiles:
        if q >= 0.985 or prior_t is None:
            sim_source = mask_sim
            threshold = torch.quantile(mask_sim.view(-1), q)
        else:
            sim_source = masked_sim
            threshold = torch.quantile(valid_prior_sims, q)

        mask = sim_source >= threshold
        r_grid = max(14, int(min(w, h) * 0.032)) if q >= 0.98 else max(26, int(min(w, h) * 0.06))
        for _ in range(num_points):
            cur_mask = mask.clone()
            for idx in selected_indices:
                ir, ic = idx // h, idx % h
                r0, r1 = max(0, ir - r_grid), min(w, ir + r_grid + 1)
                c0, c1 = max(0, ic - r_grid), min(h, ic + r_grid + 1)
                cur_mask[r0:r1, c0:c1] = False
            candidates = torch.nonzero(cur_mask, as_tuple=False)
            if candidates.shape[0] == 0:
                cur_mask = mask.clone()
                for idx in selected_indices:
                    cur_mask[idx // h, idx % h] = False
                candidates = torch.nonzero(cur_mask, as_tuple=False)
            if candidates.shape[0] == 0:
                break
            pick_idx = torch.randint(0, candidates.shape[0], (1,)).item()
            row, col = candidates[pick_idx].tolist()
            all_idx = row * h + col
            if all_idx not in selected_indices:
                selected_xy.append([col, row])
                selected_indices.add(all_idx)

    if selected_xy:
        all_xy = torch.cat((top1_xy, torch.tensor(selected_xy, device=device)), dim=0)
    else:
        all_xy = top1_xy

    return all_xy.cpu().numpy(), np.ones(all_xy.shape[0], dtype=int)


def calculate_dice_loss(inputs, targets, num_masks=1):
    inputs = inputs.sigmoid().flatten(1)
    numerator = 2 * (inputs * targets).sum(-1)
    denominator = inputs.sum(-1) + targets.sum(-1)
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss.sum() / num_masks


def calculate_sigmoid_focal_loss(inputs, targets, num_masks=1, alpha: float = 0.25, gamma: float = 2):
    prob = inputs.sigmoid()
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = prob * targets + (1 - prob) * (1 - targets)
    loss = ce_loss * ((1 - p_t) ** gamma)
    if alpha >= 0:
        loss = (alpha * targets + (1 - alpha) * (1 - targets)) * loss
    return loss.mean(1).sum() / num_masks


@torch.no_grad()
def _compute_sim_from_features(predictor, target_feat, cur_feat_bchw):
    feat = cur_feat_bchw.squeeze(0)
    C, h, w = feat.shape
    feat = feat / (feat.norm(dim=0, keepdim=True) + 1e-8)
    sim = (target_feat @ feat.reshape(C, h * w)).reshape(1, 1, h, w)
    sim = F.interpolate(sim, scale_factor=4, mode="bilinear")
    return predictor.model.postprocess_masks(sim, predictor.input_size, predictor.original_size).squeeze()


# =========================================================================
# Background-Aware Contrastive Evidence Modules
# =========================================================================
def extract_support_modes(ref_feat_hwC: torch.Tensor, ref_mask_pad: torch.Tensor, num_bg: int = 3):
    """Extracts normalized target foreground prototype f_+ and multimodal background modes B_s."""
    h, w, C = ref_feat_hwC.shape
    fg_mask = ref_mask_pad > 0
    bg_mask = ~fg_mask

    if fg_mask.any():
        fg_feats = ref_feat_hwC[fg_mask]
        target_feat = (0.5 * fg_feats.mean(dim=0) + 0.5 * fg_feats.max(dim=0)[0]).unsqueeze(0)
    else:
        target_feat = ref_feat_hwC.reshape(h * w, C).mean(dim=0).unsqueeze(0)
    target_feat = target_feat / (target_feat.norm(dim=-1, keepdim=True) + 1e-8)

    bg_modes = []
    if bg_mask.any() and num_bg > 0:
        bg_feats = ref_feat_hwC[bg_mask]
        bg_feats_norm = bg_feats / (bg_feats.norm(dim=-1, keepdim=True) + 1e-8)
        bg_modes = _fps_select_modes(bg_feats_norm, num_bg, first_idx=0)

    return target_feat, bg_modes


def extract_query_background_modes(
    cur_feat_bchw: torch.Tensor,
    s_pos_feat: torch.Tensor,
    num_bg: int = 3,
    bg_quantile: float = 0.20,
    input_size: tuple = None
):
    feat = cur_feat_bchw.squeeze(0)
    _, h, w = feat.shape
    s_val = s_pos_feat.squeeze()

    if input_size is not None:
        H_in, W_in = input_size
        h_valid = min(h, max(1, int(round(float(h) * float(H_in) / 1024.0))))
        w_valid = min(w, max(1, int(round(float(w) * float(W_in) / 1024.0))))
        valid_mask = torch.zeros((h, w), dtype=torch.bool, device=cur_feat_bchw.device)
        valid_mask[:h_valid, :w_valid] = True
        tau = torch.quantile(s_val[:h_valid, :w_valid], bg_quantile)
        cert_bg_mask = (s_val <= tau) & valid_mask
    else:
        tau = torch.quantile(s_val, bg_quantile)
        cert_bg_mask = s_val <= tau

    bg_feats = feat.permute(1, 2, 0)[cert_bg_mask]
    bg_feats_norm = bg_feats / (bg_feats.norm(dim=-1, keepdim=True) + 1e-8)
    first_idx = torch.argmin(s_val[cert_bg_mask]).item() if bg_feats_norm.shape[0] > num_bg else 0
    return _fps_select_modes(bg_feats_norm, num_bg, first_idx=first_idx)


@torch.no_grad()
def compute_contrastive_margin(predictor, target_feat: torch.Tensor, bg_modes: list, cur_feat_bchw: torch.Tensor):
    feat = cur_feat_bchw.squeeze(0)
    C, h, w = feat.shape
    feat_flat = (feat / (feat.norm(dim=0, keepdim=True) + 1e-8)).reshape(C, h * w)

    s_pos = (target_feat @ feat_flat).reshape(1, 1, h, w)
    if len(bg_modes) > 0:
        s_bg = (torch.cat(bg_modes, dim=0) @ feat_flat).max(dim=0, keepdim=True)[0].reshape(1, 1, h, w)
    else:
        s_bg = torch.zeros_like(s_pos)
    m_sc = s_pos - s_bg

    s_pos_high = predictor.model.postprocess_masks(
        F.interpolate(s_pos, scale_factor=4, mode="bilinear"),
        predictor.input_size, predictor.original_size
    ).squeeze()
    m_sc_high = predictor.model.postprocess_masks(
        F.interpolate(m_sc, scale_factor=4, mode="bilinear"),
        predictor.input_size, predictor.original_size
    ).squeeze()
    return s_pos_high, m_sc_high


def select_scds_prompts(
    predictor,
    target_feat: torch.Tensor,
    bg_modes: list,
    cur_feat_bchw: torch.Tensor,
    device: str,
    num_extra: int,
    tau_fg: float = 0.25,
    tau_margin: float = 0.0,
    tau_abstain: float = 0.15,
    lambda_risk: float = 0.20,
    min_dist: float = 16.0,
    decision_rule: str = 'trifactor',
    pos_prompts_override: tuple = None
):
    s_pos, m_sc = compute_contrastive_margin(predictor, target_feat, bg_modes, cur_feat_bchw)
    if pos_prompts_override is not None:
        all_xy_pos, all_labels_pos = pos_prompts_override
    else:
        all_xy_pos, all_labels_pos = point_selection(s_pos, device, num_extra, topk=1)

    distractor_mask = (s_pos >= tau_fg) & (m_sc <= tau_margin)
    did_abstain = True
    selected_neg_xy = []

    if distractor_mask.any() and len(bg_modes) > 0:
        pos_pts = all_xy_pos.copy()
        min_x, max_x = pos_pts[:, 0].min(), pos_pts[:, 0].max()
        min_y, max_y = pos_pts[:, 1].min(), pos_pts[:, 1].max()
        area_prompt = max(float((max_x - min_x) * (max_y - min_y)), 16.0)

        max_s_pos = float(s_pos.max().item()) + 1e-8
        max_evidence = float(s_pos[distractor_mask].max().item())

        if not (decision_rule == 'margin_abstain' and max_evidence < tau_abstain):
            cand_indices = torch.nonzero(distractor_mask, as_tuple=False)
            best_utility, best_cand = -1e9, None

            for cand in cand_indices:
                row, col = cand.tolist()
                s_val = float(s_pos[row, col].item())
                dists = np.linalg.norm(pos_pts - np.array([col, row]), axis=1)

                if decision_rule == 'trifactor':
                    area_new = float((max(max_x, col) - min(min_x, col)) * (max(max_y, row) - min(min_y, row)))
                    i_cascade = (area_new - area_prompt) / area_prompt
                    utility = s_val * (1.0 + i_cascade) - lambda_risk * (s_val / max_s_pos)
                elif decision_rule == 'distance_heuristic':
                    spatial_risk = float(np.exp(-(float(np.min(dists)) ** 2) / (2.0 * (16.0 ** 2))))
                    utility = s_val - lambda_risk * spatial_risk
                else:
                    utility = s_val

                if np.all(dists >= min_dist) and utility > best_utility:
                    best_utility = utility
                    best_cand = [col, row]

            min_utility_threshold = 0.0 if decision_rule in ('trifactor', 'distance_heuristic') else -1e9
            if best_cand is not None and best_utility > min_utility_threshold:
                selected_neg_xy.append(best_cand)
                did_abstain = False

    if selected_neg_xy:
        neg_coords = np.array(selected_neg_xy, dtype=float)
        all_xy = np.concatenate((all_xy_pos, neg_coords), axis=0)
        all_labels = np.concatenate((all_labels_pos, np.zeros(neg_coords.shape[0], dtype=int)), axis=0)
    else:
        all_xy, all_labels = all_xy_pos, all_labels_pos

    return all_xy, all_labels, did_abstain


def _route_stage_prompts(topk_xy, topk_label, pos_xy, pos_label, enable_scds: bool, stage: str):
    p = (pos_xy, pos_label)
    t = (topk_xy, topk_label)
    if not enable_scds or stage == 'none':
        return p, p, p
    stage_map = {
        'call1_only': (t, p, p),
        'call1_all':  (t, t, t),
        'call1':      (t, t, t),
        'call2_only': (p, t, p),
        'call2_all':  (p, t, t),
        'call2':      (p, t, t),
        'call3_only': (p, p, t),
        'call3':      (p, p, t),
    }
    return stage_map.get(stage, (t, t, t))


# =========================================================================
# VAR: Verify-And-Rectify Framework (Closed-Loop Verification & Rectification)
# =========================================================================
def _pad_box_xyxy(box: np.ndarray, h: int, w: int, pad_ratio: float = 0.0, min_pad: int = 3) -> np.ndarray:
    """Applies safety padding to a tightly-cropped Core box so boundary pixels aren't clipped."""
    if box is None or pad_ratio <= 0.0:
        return box
    x0, y0, x1, y1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    px = max(int(round(max(x1 - x0, 1.0) * pad_ratio)), min_pad)
    py = max(int(round(max(y1 - y0, 1.0) * pad_ratio)), min_pad)
    return np.array([max(0, int(x0) - px), max(0, int(y0) - py), min(w - 1, int(x1) + px), min(h - 1, int(y1) + py)])


def _sanitize_lowres_logit(pilot_logit, suspect_mask: np.ndarray, predictor, box_xyxy: np.ndarray = None):
    """Suppresses low-res logits exclusively at confirmed suspect regions without clipping outside Core box."""
    if pilot_logit is None or suspect_mask is None or not np.any(suspect_mask > 0):
        return pilot_logit
    try:
        H_orig, W_orig = getattr(predictor, 'original_size', suspect_mask.shape)
        suppress_full = (suspect_mask > 0).astype(np.uint8)

        if box_xyxy is not None:
            pad_far = max(24, int(max(H_orig, W_orig) * 0.08))
            outside_far = np.ones((H_orig, W_orig), dtype=np.uint8)
            x0, y0 = max(0, int(box_xyxy[0]) - pad_far), max(0, int(box_xyxy[1]) - pad_far)
            x1, y1 = min(W_orig, int(box_xyxy[2]) + pad_far + 1), min(H_orig, int(box_xyxy[3]) + pad_far + 1)
            outside_far[y0:y1, x0:x1] = 0
            suppress_full |= (outside_far & suppress_full)

        H_l, W_l = int(pilot_logit.shape[-2]), int(pilot_logit.shape[-1])
        H_in, W_in = getattr(predictor, 'input_size', (H_l, W_l))
        suppress_in = cv2.resize(suppress_full, (W_in, H_in), interpolation=cv2.INTER_NEAREST)
        if H_l == 256 and max(H_in, W_in) <= 1024:
            suppress_pad = np.pad(suppress_in, ((0, 1024 - H_in), (0, 1024 - W_in)), mode='constant')
            suppress_low = cv2.resize(suppress_pad, (W_l, H_l), interpolation=cv2.INTER_NEAREST) > 0
        else:
            suppress_low = cv2.resize(suppress_in, (W_l, H_l), interpolation=cv2.INTER_NEAREST) > 0

        if torch.is_tensor(pilot_logit):
            s_t = torch.from_numpy(suppress_low).to(pilot_logit.device)
            neg_val = torch.tensor(-6.0, dtype=pilot_logit.dtype, device=pilot_logit.device)
            return torch.where(s_t, torch.minimum(pilot_logit, neg_val), pilot_logit)
        return np.where(suppress_low, np.minimum(pilot_logit, -6.0), pilot_logit)
    except Exception:
        return pilot_logit


def audit_and_repair_call1(
    predictor: SamPredictor,
    pos_pts: np.ndarray,
    pos_lbls: np.ndarray,
    weights: torch.Tensor,
    weights_np: torch.Tensor,
    repair_mode: str = 'none',
    gt_mask: np.ndarray = None,
    min_island_area: int = 16,
    retention_thresh: float = 0.95,
    reduction_thresh: float = 0.25,
    margin_map: np.ndarray = None,
    tau_margin: float = 0.0,
    num_neg_prompts: int = 2,
    sim_map: np.ndarray = None,
    pad_box_ratio: float = 0.0,
    explore_boundary: bool = False
):
    """
    Closed-Loop Verify-And-Rectify (VAR):
    1. Pilot Call 1 (positive-only) to inspect mask M^(1) and logits.
    2. Similarity & contrastive-margin topological decomposition.
    3. Interior negative prompt placement (EDT + Contrastive Margin) inside verified leakage.
    4. Differential validation gate + sanitized low-res logit & padded Core box for Calls 2 & 3.
    """
    eight_conn = np.ones((3, 3), dtype=int)
    predictor._last_atr_neg_pts = []
    predictor._last_atr_drifted_pts = []

    def _record_episode_suspect(new_leak: np.ndarray):
        prev_ep = getattr(predictor, '_episode_suspect_mask', None)
        predictor._episode_suspect_mask = (
            (prev_ep | new_leak) if (prev_ep is not None and prev_ep.shape == new_leak.shape) else new_leak.copy()
        )

    only_pos_mask = (pos_lbls == 1)
    pure_pos_pts = pos_pts[only_pos_mask] if np.any(only_pos_mask) else pos_pts

    # 2. Similarity map normalization & Otsu threshold + entropy uncertainty weight
    sim_norm, uncertainty_w, fg_thresh = None, None, 0.38
    if sim_map is not None:
        s_min, s_max = float(sim_map.min()), float(sim_map.max())
        sim_norm = np.clip((sim_map - s_min) / (s_max - s_min + 1e-8), 0.0, 1.0)
        otsu_val, _ = cv2.threshold((sim_norm * 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        fg_thresh = min(max(float(otsu_val) / 255.0, 0.30), 0.50)
        p_val = np.clip(sim_norm, 1e-7, 1.0 - 1e-7)
        uncertainty_w = -(p_val * np.log2(p_val) + (1.0 - p_val) * np.log2(1.0 - p_val))

    # 1. Initial Pilot Call 1 Forward Pass (also audits counterfactual Quantile Prompt Drift)
    _, pilot_scores_np, logits_t, high_logits_t = predictor.predict(
        point_coords=pos_pts, point_labels=pos_lbls, multimask_output=True
    )
    pilot_best_iou = float(np.max(pilot_scores_np))
    logit_high_np = (high_logits_t * weights.unsqueeze(-1)).sum(0).detach().cpu().numpy()
    pilot_mask = (logit_high_np > 0).astype(np.uint8)
    pilot_logit = (logits_t * weights_np[..., None]).sum(0)
    raw_pilot_mask = pilot_mask.copy()
    drift_leak_mask = np.zeros_like(pilot_mask, dtype=bool)

    # Audit secondary quantile positive prompts for Quantile Prompt Drift
    if repair_mode not in ('none', 'oracle_box') and sim_norm is not None and len(pure_pos_pts) > 1:
        h_s, w_s = sim_norm.shape
        if margin_map is not None:
            anchor_scores = [
                float(sim_norm[_ci(pt[1], h_s - 1), _ci(pt[0], w_s - 1)])
                + 0.80 * float(margin_map[_ci(pt[1], h_s - 1), _ci(pt[0], w_s - 1)])
                for pt in pure_pos_pts
            ]
            best_anchor_idx = int(np.argmax(anchor_scores))
            if best_anchor_idx != 0:
                reordered = [best_anchor_idx] + [i for i in range(len(pure_pos_pts)) if i != best_anchor_idx]
                pure_pos_pts = pure_pos_pts[reordered].astype(np.float32)

        px0, py0 = _ci(pure_pos_pts[0, 0], w_s - 1), _ci(pure_pos_pts[0, 1], h_s - 1)
        s0 = float(sim_norm[py0, px0])
        m0 = float(margin_map[py0, px0]) if margin_map is not None else 0.0

        fg_core_band = ndi.binary_dilation(sim_norm >= max(fg_thresh * 0.90, 0.62 * s0), structure=np.ones((5, 5)))
        fg_cc, _ = ndi.label(fg_core_band, structure=eight_conn)
        c0 = int(fg_cc[py0, px0])
        raw_pilot_cc, num_raw_cc = ndi.label(raw_pilot_mask > 0, structure=eight_conn)
        r_c0 = int(raw_pilot_cc[py0, px0])

        suspicious_secondary = (num_raw_cc > 1)
        if not suspicious_secondary:
            for idx_p in range(1, len(pure_pos_pts)):
                px, py = _ci(pure_pos_pts[idx_p, 0], w_s - 1), _ci(pure_pos_pts[idx_p, 1], h_s - 1)
                s_p = float(sim_norm[py, px])
                m_p = float(margin_map[py, px]) if margin_map is not None else 0.0
                c_p, r_cp = int(fg_cc[py, px]), int(raw_pilot_cc[py, px])
                if (
                    s_p < max(fg_thresh * 0.85, 0.55 * s0)
                    or (margin_map is not None and m_p < tau_margin - 0.02)
                    or (r_c0 > 0 and r_cp != r_c0)
                    or (c0 > 0 and c_p != c0 and (s_p < 0.78 * s0 or (margin_map is not None and m_p < m0 - 0.08)))
                ):
                    suspicious_secondary = True
                    break

        if suspicious_secondary:
            _, _, _, seed_high_t = predictor.predict(
                point_coords=pure_pos_pts[0:1], point_labels=np.ones(1, dtype=int), multimask_output=True
            )
            seed_logit_np = (seed_high_t * weights.unsqueeze(-1)).sum(0).detach().cpu().numpy()
            seed_mask = (seed_logit_np > 0).astype(np.uint8)
            seed_cc, _ = ndi.label(seed_mask > 0, structure=eight_conn)
            s_c0 = int(seed_cc[py0, px0])
            if s_c0 > 0:
                seed_mask = (seed_cc == s_c0).astype(np.uint8)
            seed_core_dil = ndi.binary_dilation(seed_mask > 0, structure=np.ones((9, 9)))

            keep_pos_indices = [0]
            drifted_pts = []
            for idx_p in range(1, len(pure_pos_pts)):
                px, py = _ci(pure_pos_pts[idx_p, 0], w_s - 1), _ci(pure_pos_pts[idx_p, 1], h_s - 1)
                s_p = float(sim_norm[py, px])
                m_p = float(margin_map[py, px]) if margin_map is not None else 0.0
                c_p, r_cp = int(fg_cc[py, px]), int(raw_pilot_cc[py, px])
                in_seed_core = (
                    bool(seed_core_dil[py, px])
                    and s_p >= max(fg_thresh * 0.75, 0.50 * s0)
                    and (margin_map is None or m_p >= tau_margin - 0.02)
                )
                is_drifted = (not in_seed_core) and (
                    s_p < max(fg_thresh * 0.90, 0.75 * s0)
                    or (margin_map is not None and (m_p < tau_margin + 0.01 or m_p < m0 - 0.06))
                    or (r_c0 > 0 and (r_cp == 0 or r_cp == r_c0))
                    or (c0 > 0 and c_p != c0 and (s_p < 0.80 * s0 or (margin_map is not None and m_p < m0 - 0.06)))
                )
                if is_drifted:
                    drifted_pts.append([float(pure_pos_pts[idx_p, 0]), float(pure_pos_pts[idx_p, 1])])
                else:
                    keep_pos_indices.append(idx_p)

            if drifted_pts:
                predictor._last_atr_drifted_pts = drifted_pts
                pure_pos_pts = pure_pos_pts[keep_pos_indices].astype(np.float32)
                pos_pts = pure_pos_pts
                pos_lbls = np.ones(len(pos_pts), dtype=int)

                _, pilot_scores_np, logits_t, high_logits_t = predictor.predict(
                    point_coords=pos_pts, point_labels=pos_lbls, multimask_output=True
                )
                pilot_best_iou = float(np.max(pilot_scores_np))
                logit_high_np = (high_logits_t * weights.unsqueeze(-1)).sum(0).detach().cpu().numpy()
                pilot_mask = (logit_high_np > 0).astype(np.uint8)
                pilot_logit = (logits_t * weights_np[..., None]).sum(0)

                clean_dil = ndi.binary_dilation(pilot_mask > 0, structure=np.ones((15, 15)))
                raw_union_m = (raw_pilot_mask > 0)
                pre_leak_m = getattr(predictor, '_last_before_repair_mask', None)
                if pre_leak_m is not None and pre_leak_m.shape == clean_dil.shape:
                    raw_union_m = raw_union_m | (pre_leak_m > 0)
                min_leak_sz = max(min_island_area, int(0.025 * float(np.sum(pilot_mask > 0))))
                cand_drift_leak = _filter_cc_min_size(
                    ndi.binary_opening(raw_union_m & (~clean_dil), structure=np.ones((5, 5))), min_leak_sz, eight_conn
                )
                if int(np.sum(cand_drift_leak)) >= min_island_area:
                    drift_leak_mask = cand_drift_leak
                    _record_episode_suspect(drift_leak_mask)

    predictor._last_atr_pos_pts = pure_pos_pts

    h_m, w_m = pilot_mask.shape
    baseline_box = _mask_to_box(pilot_mask)

    def _points_survive(m_2d: np.ndarray, pts) -> bool:
        return all(
            np.any(m_2d[max(0, int(round(float(pt[1]))) - 1):min(h_m, int(round(float(pt[1]))) + 2),
                        max(0, int(round(float(pt[0]))) - 1):min(w_m, int(round(float(pt[0]))) + 2)] > 0)
            for pt in pts
        )

    if repair_mode == 'none' or baseline_box is None:
        return pilot_mask, baseline_box, pilot_logit, pos_pts, pos_lbls, True, 'baseline_none'

    if repair_mode == 'oracle_box' and gt_mask is not None:
        oracle_box = _mask_to_box(gt_mask > 0)
        if oracle_box is not None:
            return pilot_mask, oracle_box, pilot_logit, pos_pts, pos_lbls, False, 'oracle_box'
        return pilot_mask, baseline_box, pilot_logit, pos_pts, pos_lbls, True, 'oracle_empty_fallback'

    # Build positive-prompt protection balls
    r_pos_moat = max(12, int(min(h_m, w_m) * 0.03))
    pos_protect = np.zeros((h_m, w_m), dtype=bool)
    for idx_pt, pt in enumerate(pure_pos_pts):
        px, py = int(round(float(pt[0]))), int(round(float(pt[1])))
        if idx_pt > 0 and margin_map is not None:
            if margin_map[_ci(py, h_m - 1), _ci(px, w_m - 1)] < tau_margin - 0.02:
                continue
        _draw_disk(pos_protect, px, py, r_pos_moat)

    # 3. Similarity & Contrastive-Margin Gated Core / Suspect Split
    audit_mask = pilot_mask.copy()
    distractor_bleed = np.zeros((h_m, w_m), dtype=bool)

    pre_leak_m_early = getattr(predictor, '_last_before_repair_mask', None)
    if pre_leak_m_early is not None and pre_leak_m_early.shape == pilot_mask.shape and np.any(pilot_mask > 0):
        p_dil15 = ndi.binary_dilation(pilot_mask > 0, structure=np.ones((15, 15)))
        min_pl_early = max(min_island_area, int(0.025 * float(np.sum(pilot_mask > 0))))
        cand_pl_early = _filter_cc_min_size(
            ndi.binary_opening((pre_leak_m_early > 0) & (~p_dil15), structure=np.ones((5, 5))), min_pl_early, eight_conn
        )
        if int(np.sum(cand_pl_early)) >= min_island_area:
            drift_leak_mask = drift_leak_mask | cand_pl_early

    if sim_norm is not None:
        weak_logit = (logit_high_np < np.percentile(logit_high_np[pilot_mask > 0], 55)) if np.any(pilot_mask > 0) else True
        bleed_gate = (margin_map < tau_margin) if margin_map is not None else weak_logit
        raw_bleed = (pilot_mask > 0) & (~pos_protect) & (sim_norm < fg_thresh * 0.92) & bleed_gate
        distractor_bleed = ndi.binary_opening(raw_bleed, structure=np.ones((5, 5)))
    elif margin_map is not None:
        distractor_bleed = ndi.binary_opening((pilot_mask > 0) & (~pos_protect) & (margin_map < tau_margin), structure=np.ones((3, 3)))
    if np.sum(distractor_bleed) >= min_island_area:
        audit_mask = np.where(distractor_bleed, 0, audit_mask).astype(np.uint8)
    need_sever = True

    severed_mask = ndi.binary_opening(audit_mask, structure=np.ones((3, 3))).astype(np.uint8) if need_sever else audit_mask
    if np.sum(severed_mask) == 0:
        severed_mask = audit_mask

    labeled, num_features = ndi.label(severed_mask, structure=eight_conn)
    if num_features == 0:
        labeled, num_features = ndi.label(pilot_mask, structure=eight_conn)

    # Identify Core components certified by positive prompts
    core_labels = set()
    for idx_pt, pt in enumerate(pure_pos_pts):
        px, py = _ci(pt[0], w_m - 1), _ci(pt[1], h_m - 1)
        if idx_pt > 0 and margin_map is not None and margin_map[py, px] < tau_margin - 0.02:
            continue
        lbl = int(labeled[py, px])
        if lbl > 0:
            core_labels.add(lbl)
        else:
            core_labels.update(set(np.unique(labeled[max(0, py - 2):min(h_m, py + 3), max(0, px - 2):min(w_m, px + 3)])) - {0})

    if not core_labels and num_features > 0:
        sizes = [np.sum(labeled == i) for i in range(1, num_features + 1)]
        core_labels.add(int(np.argmax(sizes) + 1))

    # Protect thin tips / feathers of the Core component that were pinched or detached near the boundary
    if num_features > 1 and core_labels:
        audit_cc, _ = ndi.label(audit_mask > 0, structure=eight_conn)
        core_init_mask = np.isin(labeled, list(core_labels))
        core_audit_ids = set(np.unique(audit_cc[core_init_mask])) - {0}
        core_dil15_init = ndi.binary_dilation(core_init_mask, structure=np.ones((15, 15)))
        for i in range(1, num_features + 1):
            if i not in core_labels:
                comp_i = (labeled == i)
                if np.any(comp_i & core_dil15_init) and bool(set(np.unique(audit_cc[comp_i])) & core_audit_ids):
                    core_labels.add(i)

    # Protect legitimate multi-part / occluded foreground islands
    if sim_norm is not None:
        core_pixels_init = np.isin(labeled, list(core_labels))
        core_sim_median = float(np.median(sim_norm[core_pixels_init])) if np.any(core_pixels_init) else fg_thresh
        sim_gate = max(fg_thresh, core_sim_median * 0.82)
        drifted_list_cur = getattr(predictor, '_last_atr_drifted_pts', [])
        for i in range(1, num_features + 1):
            if i not in core_labels:
                comp_pixels = (labeled == i)
                if np.sum(comp_pixels) < min_island_area:
                    continue
                if any(comp_pixels[_ci(dp[1], h_m - 1), _ci(dp[0], w_m - 1)] for dp in drifted_list_cur):
                    continue
                comp_sim = float(np.percentile(sim_norm[comp_pixels], 75))
                comp_margin_ok = (float(np.median(margin_map[comp_pixels])) > tau_margin + 0.02) if margin_map is not None else True
                if comp_sim >= sim_gate and comp_margin_ok:
                    core_labels.add(i)

    # Reconstruct un-eroded core mask
    core_seed = np.isin(labeled, list(core_labels))
    core_mask = (ndi.binary_dilation(core_seed, structure=np.ones((5, 5))) & (pilot_mask > 0) & (~distractor_bleed)).astype(np.uint8)
    if np.sum(core_mask) == 0:
        core_mask = core_seed.astype(np.uint8)

    # Incorporate counterfactual Quantile Prompt Drift leak or persistent episode suspect region
    core_dil15 = ndi.binary_dilation(core_mask > 0, structure=np.ones((15, 15)))
    min_pre_leak_sz = max(min_island_area, int(0.025 * float(np.sum(core_mask > 0))))
    pre_leak_m = getattr(predictor, '_last_before_repair_mask', None)
    if pre_leak_m is not None and pre_leak_m.shape == distractor_bleed.shape:
        cand_pre_leak = _filter_cc_min_size(
            ndi.binary_opening((pre_leak_m > 0) & (~core_dil15), structure=np.ones((5, 5))), min_pre_leak_sz, eight_conn
        )
        if int(np.sum(cand_pre_leak)) >= min_island_area:
            drift_leak_mask = drift_leak_mask | cand_pre_leak
            _record_episode_suspect(cand_pre_leak)

    if np.any(drift_leak_mask):
        distractor_bleed = distractor_bleed | _filter_cc_min_size(drift_leak_mask & (~core_dil15), min_pre_leak_sz, eight_conn)
    else:
        ep_susp = getattr(predictor, '_episode_suspect_mask', None)
        if ep_susp is not None and ep_susp.shape == distractor_bleed.shape:
            rem_ep_susp = _filter_cc_min_size(ep_susp & (~core_dil15), min_pre_leak_sz, eight_conn)
            if int(np.sum(rem_ep_susp)) >= min_island_area:
                distractor_bleed = distractor_bleed | rem_ep_susp

    min_susp_island_sz = min_island_area
    suspect_labels = [
        i for i in range(1, num_features + 1)
        if i not in core_labels and np.sum(labeled == i) >= min_susp_island_sz
    ]
    has_islands = len(suspect_labels) > 0
    has_bleed = int(np.sum(distractor_bleed)) >= min_island_area

    # True exact abstention on clean images, with optional Safe Exploratory Boundary Audit at t >= 1
    if not has_islands and not has_bleed:
        tag = 'exact_abstain_single_component' if num_features <= 1 else 'exact_abstain_clean'
        if (
            explore_boundary
            and repair_mode not in ('none', 'robust_box_lcc')
            and sim_norm is not None
            and margin_map is not None
            and uncertainty_w is not None
        ):
            k_sz = max(15, int(min(h_m, w_m) * 0.03) | 1)
            k_el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
            c_moat = cv2.dilate(core_mask, k_el, iterations=1) > 0
            f_moat = cv2.dilate((sim_norm >= fg_thresh).astype(np.uint8), k_el, iterations=1) > 0
            excl = c_moat | f_moat | pos_protect
            halo_band = (
                ndi.binary_dilation(pilot_mask > 0, structure=np.ones((15, 15)))
                & (~excl)
                & (margin_map < tau_margin - 0.01)
                & (sim_norm < fg_thresh)
                & (uncertainty_w >= 0.60)
            )
            if np.sum(halo_band) >= min_island_area:
                halo_score = np.where(halo_band, uncertainty_w * (-margin_map), -1e9).astype(np.float32)
                exp_neg_pts = []
                r_sup = 24.0
                while len(exp_neg_pts) < min(2, num_neg_prompts) and halo_score.max() > 0.0:
                    by, bx = np.unravel_index(np.argmax(halo_score), halo_score.shape)
                    exp_neg_pts.append([float(bx), float(by)])
                    y0, y1 = max(0, int(by - r_sup)), min(h_m, int(by + r_sup + 1))
                    x0, x1 = max(0, int(bx - r_sup)), min(w_m, int(bx + r_sup + 1))
                    yy, xx = np.ogrid[y0:y1, x0:x1]
                    halo_score[y0:y1, x0:x1][(xx - bx) ** 2 + (yy - by) ** 2 <= r_sup ** 2] = -1e9

                if exp_neg_pts:
                    predictor._last_atr_neg_pts = exp_neg_pts
                    rep_pts_exp = np.concatenate([pos_pts, np.array(exp_neg_pts)], axis=0)
                    rep_lbl_exp = np.concatenate([pos_lbls, np.zeros(len(exp_neg_pts), dtype=int)], axis=0)
                    _, v_scores_exp, v_logits_exp, v_high_exp = predictor.predict(
                        point_coords=rep_pts_exp, point_labels=rep_lbl_exp, multimask_output=True
                    )
                    v_mask_exp = ((v_high_exp * weights.unsqueeze(-1)).sum(0) > 0).detach().cpu().numpy().astype(np.uint8)
                    v_logit_exp = (v_logits_exp * weights_np[..., None]).sum(0)
                    core_ref_exp = (core_mask > 0)
                    core_kept_exp = float(np.sum((v_mask_exp > 0) & core_ref_exp) / max(np.sum(core_ref_exp), 1))
                    pilot_fg_m = float(np.mean(margin_map[pilot_mask > 0])) if np.any(pilot_mask > 0) else 0.0
                    v_fg_m = float(np.mean(margin_map[v_mask_exp > 0])) if np.any(v_mask_exp > 0) else -1.0
                    if (
                        core_kept_exp >= max(retention_thresh, 0.96)
                        and _points_survive(v_mask_exp, pure_pos_pts)
                        and float(np.max(v_scores_exp)) >= pilot_best_iou
                        and v_fg_m > pilot_fg_m + 0.004
                    ):
                        raw_b_exp = _mask_to_box(v_mask_exp)
                        box_exp = _pad_box_xyxy(raw_b_exp, h_m, w_m, pad_ratio=pad_box_ratio) if raw_b_exp is not None else baseline_box
                        return v_mask_exp, box_exp, v_logit_exp, rep_pts_exp, rep_lbl_exp, False, 'verified_commit'
        return pilot_mask, baseline_box, pilot_logit, pos_pts, pos_lbls, True, tag

    suspect_mask = (np.isin(labeled, suspect_labels) | distractor_bleed).astype(np.uint8)
    suspect_area_before = int(np.sum(suspect_mask))
    predictor._last_atr_suspect_mask = suspect_mask.copy()

    # Tier A: Robust Box Repair with safety boundary padding
    raw_core_box = _mask_to_box(core_mask)
    robust_core_box = _pad_box_xyxy(raw_core_box, h_m, w_m, pad_ratio=pad_box_ratio) if raw_core_box is not None else baseline_box
    sanitized_pilot_logit = _sanitize_lowres_logit(pilot_logit, suspect_mask, predictor, box_xyxy=robust_core_box)

    if repair_mode == 'robust_box_lcc':
        return core_mask, robust_core_box, sanitized_pilot_logit, pos_pts, pos_lbls, False, 'robust_box_lcc'

    # Tier B: Inaccessibility-Anchored Negative Prompt Selection
    k_size = max(19, int(min(h_m, w_m) * 0.038) | 1)
    kernel_ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    core_moat = cv2.dilate(core_mask, kernel_ellipse, iterations=1) > 0
    fg_moat = cv2.dilate(((sim_norm >= fg_thresh) & (core_mask > 0)).astype(np.uint8), kernel_ellipse, iterations=1) > 0 if sim_norm is not None else np.zeros_like(core_moat)
    exclusion_zone = core_moat | fg_moat | pos_protect

    neg_pts_list = []

    def _select_interior_anchor(region_mask: np.ndarray):
        if sim_norm is None and margin_map is not None and np.any(margin_map[region_mask] <= tau_margin):
            sy, sx = np.nonzero(region_mask)
            min_idx = np.argmin(margin_map[sy, sx])
            return [float(sx[min_idx]), float(sy[min_idx])]
        work_mask = region_mask.copy()
        if h_m > 2 and w_m > 2 and np.any(work_mask[1:-1, 1:-1]):
            work_mask[0, :] = work_mask[-1, :] = False
            work_mask[:, 0] = work_mask[:, -1] = False
        dt = ndi.distance_transform_edt(work_mask)
        dt_norm = dt / (dt.max() + 1e-8)
        w_map = (0.5 + 0.5 * uncertainty_w) * (1.0 - 0.5 * sim_norm) if (sim_norm is not None and uncertainty_w is not None) else np.ones_like(dt_norm)
        if margin_map is not None:
            m_vals = margin_map[work_mask] if np.any(work_mask) else margin_map[region_mask]
            m_min, m_max = float(m_vals.min()), float(m_vals.max())
            m_inv = np.clip((m_max - margin_map) / (m_max - m_min + 1e-8), 0.0, 1.0)
            w_map = w_map * (0.5 + 0.5 * m_inv)
        score = np.where(work_mask, dt_norm * w_map, -1.0)
        by, bx = np.unravel_index(np.argmax(score), score.shape)
        return [float(bx), float(by)]

    # Priority 1 & 2: Sort verified suspect regions (islands + bleed) by area descending, 1 anchor per region
    susp_cand = (suspect_mask > 0) & (~exclusion_zone)
    if np.sum(susp_cand) == 0:
        susp_cand = (suspect_mask > 0) & (~pos_protect)
    if np.sum(susp_cand) > 0:
        bridged_susp = ndi.binary_closing(suspect_mask > 0, structure=np.ones((9, 9)))
        susp_lbl, num_susps = ndi.label(bridged_susp, structure=eight_conn)
        s_ids = sorted(
            [b for b in range(1, num_susps + 1) if np.sum((susp_lbl == b) & susp_cand) >= min_susp_island_sz],
            key=lambda b: np.sum((susp_lbl == b) & susp_cand), reverse=True
        )
        if not s_ids:
            neg_pts_list.append(_select_interior_anchor(susp_cand))
        else:
            for b_id in s_ids:
                if len(neg_pts_list) >= num_neg_prompts:
                    break
                anc = _select_interior_anchor((susp_lbl == b_id) & susp_cand)
                if not any(np.hypot(anc[0] - p[0], anc[1] - p[1]) < 16.0 for p in neg_pts_list):
                    neg_pts_list.append(anc)

    # Priority 3: Contrastive-margin minimum in the immediate suspect halo
    if not neg_pts_list and (margin_map is not None or uncertainty_w is not None):
        leak_halo = ndi.binary_dilation(suspect_mask > 0, structure=np.ones((21, 21))) & (~exclusion_zone)
        if np.any(leak_halo):
            if margin_map is not None:
                halo_score = np.where(leak_halo & (margin_map < tau_margin), -margin_map, -1e9).astype(np.float32)
            else:
                halo_score = np.where(leak_halo & (sim_norm < fg_thresh), uncertainty_w, -1e9).astype(np.float32)
            if halo_score.max() > -1e8:
                by, bx = np.unravel_index(np.argmax(halo_score), halo_score.shape)
                neg_pts_list.append([float(bx), float(by)])

    if not neg_pts_list:
        return core_mask, robust_core_box, sanitized_pilot_logit, pos_pts, pos_lbls, False, 'fallback_robust_box'

    # Filter out corrupted secondary positive points that landed inside suspect_mask
    active_pos_pts, active_pos_lbls, active_pure_pos = pos_pts, pos_lbls, pure_pos_pts
    if len(pos_pts) > 1:
        keep_p = [0] + [
            idx_p for idx_p in range(1, len(pos_pts))
            if suspect_mask[_ci(pos_pts[idx_p, 1], h_m - 1), _ci(pos_pts[idx_p, 0], w_m - 1)] == 0
        ]
        active_pos_pts = pos_pts[keep_p]
        active_pos_lbls = pos_lbls[keep_p]
        active_pure_pos = active_pos_pts[active_pos_lbls == 1] if np.any(active_pos_lbls == 1) else active_pos_pts

    predictor._last_atr_pos_pts = active_pure_pos
    predictor._last_atr_neg_pts = neg_pts_list

    repaired_pts = np.concatenate([active_pos_pts, np.array(neg_pts_list)], axis=0)
    repaired_lbls = np.concatenate([active_pos_lbls, np.zeros(len(neg_pts_list), dtype=int)], axis=0)

    # 4. Certified Core Verify-Then-Commit Safeguard
    _, v_scores_np, v_logits_t, v_high = predictor.predict(
        point_coords=repaired_pts, point_labels=repaired_lbls, multimask_output=True
    )
    v_mask = ((v_high * weights.unsqueeze(-1)).sum(0) > 0).detach().cpu().numpy().astype(np.uint8)
    v_logit = (v_logits_t * weights_np[..., None]).sum(0)

    core_ref = (core_mask > 0)
    core_kept = float(np.sum((v_mask > 0) & core_ref) / max(np.sum(core_ref), 1))
    suspect_reduction = 1.0 - (float(np.sum((v_mask > 0) & (suspect_mask > 0))) / max(suspect_area_before, 1)) if suspect_area_before > 0 else 1.0
    pos_survived = _points_survive(v_mask, active_pure_pos)

    if core_kept >= retention_thresh and suspect_reduction >= reduction_thresh and pos_survived:
        valid_fg = (((v_mask > 0) & (~(suspect_mask > 0))) | (core_mask > 0)).astype(np.uint8)
        raw_box = _mask_to_box(valid_fg)
        committed_box = _pad_box_xyxy(raw_box, h_m, w_m, pad_ratio=pad_box_ratio) if raw_box is not None else robust_core_box
        v_logit_sanitized = _sanitize_lowres_logit(v_logit, suspect_mask, predictor, box_xyxy=committed_box)
        return valid_fg, committed_box, v_logit_sanitized, repaired_pts, repaired_lbls, False, 'verified_commit'

    if repair_mode == 'audit_full':
        return core_mask, robust_core_box, sanitized_pilot_logit, active_pos_pts, active_pos_lbls, False, 'fallback_robust_box'
    return pilot_mask, baseline_box, pilot_logit, active_pos_pts, active_pos_lbls, True, 'revert_to_baseline'


# =========================================
# Pixel-Masked Re-encoding Utilities (IL)
# =========================================
def _mask_image_uint8(image_hwc_uint8: np.ndarray, mask_hw: np.ndarray, bg_value: int = 0) -> np.ndarray:
    m = (mask_hw > 0).astype(np.uint8)
    if m.sum() == 0:
        return image_hwc_uint8.copy()
    out = image_hwc_uint8.copy()
    out[~m.astype(bool)] = bg_value
    return out


@torch.no_grad()
def _encode_masked_image_vector(predictor: SamPredictor, image_uint8: np.ndarray, mask_hw: np.ndarray, preserve_features: bool = True):
    saved_features = predictor.features if preserve_features else None
    masked = _mask_image_uint8(image_uint8, mask_hw, bg_value=0)
    emb = predictor.encode_image(masked)
    v = emb.mean(dim=(2, 3))
    v_norm = v / (v.norm(dim=-1, keepdim=True) + 1e-8)
    p = torch.softmax(v, dim=-1)
    if preserve_features and saved_features is not None:
        predictor.features = saved_features
    return v_norm, p


def _mask_margin_from_logit(logit_high_2d, mask_np):
    p = torch.sigmoid(logit_high_2d)
    mask_t = torch.from_numpy(mask_np.astype(np.float32)).to(p.device)
    if (mask_t > 0).any() and (mask_t == 0).any():
        return float(p[mask_t > 0].mean() - p[mask_t == 0].mean())
    return 0.0


def _parse_float_list(s: str, fallback: float):
    s = (s or "").strip()
    if not s:
        return [fallback]
    uniq = []
    for tok in s.split(','):
        if tok.strip():
            v = float(tok.strip())
            if v not in uniq:
                uniq.append(v)
    return uniq


# =========================================================================
# Core Refinement Loop: VAR (Verify-And-Rectify) for PerSAM-F
# =========================================================================
def persam_f(args, obj_name, batch, output_path, sam=None, grid=None):
    device = f'cuda:{args.device}' if torch.cuda.is_available() else "cpu"

    T = args.nested
    eta = args.eta
    gamma = args.gamma
    num_extra = (args.points_num or 2) // 2
    noise_factor = np.sqrt(gamma)
    grid = grid or [(args.score_alpha, args.score_beta)]
    K = len(grid)

    use_atr = (getattr(args, 'repair_mode', 'none') != 'none')
    if getattr(args, 'per_episode_seed', False):
        ep_seed = args.seed * 100003 + int(obj_name.split('_')[0])
        torch.manual_seed(ep_seed)
        torch.cuda.manual_seed_all(ep_seed)
    repair_tags = []

    # 1. Load support and query
    ref_image = (batch['support_imgs'].squeeze().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    ref_mask_3c = 255 * batch['support_masks'].squeeze(0).permute(1, 2, 0).repeat(1, 1, 3).numpy().astype(np.uint8)
    gt_mask_flat = batch['support_masks'].squeeze().flatten()[None, ...].to(device)

    for _, p in sam.named_parameters():
        p.requires_grad = False
    predictor = SamPredictor(sam)

    # 2. Encode support image & extract prototypes
    ref_mask_pad = predictor.set_image(ref_image, ref_mask_3c)
    ref_feat_hwC = predictor.features.squeeze().permute(1, 2, 0)
    ref_mask_pad = F.interpolate(ref_mask_pad, size=ref_feat_hwC.shape[0:2], mode="bilinear").squeeze()[0]

    need_sup_bg = bool(args.enable_scds or use_atr)
    target_feat, bg_modes = extract_support_modes(
        ref_feat_hwC, ref_mask_pad, num_bg=getattr(args, 'num_bg_modes', 3) if need_sup_bg else 0
    )

    support_mask_bin = batch['support_masks'].squeeze().detach().cpu().numpy().astype(np.uint8)
    with torch.no_grad():
        support_vec, _ = _encode_masked_image_vector(predictor, ref_image, support_mask_bin, preserve_features=True)

    # 3. PerSAM-F mask weight fine-tuning
    sim = _compute_sim_from_features(predictor, target_feat, predictor.features)
    topk_xy, topk_label = point_selection(sim, device, num_extra, topk=1)

    mask_weights = Mask_Weights().to(device)
    mask_weights.train()
    optimizer = torch.optim.AdamW(mask_weights.parameters(), lr=args.lr, eps=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.train_epoch)

    _, _, _, logits_high = predictor.predict(point_coords=topk_xy, point_labels=topk_label, multimask_output=True)
    logits_high_flat = logits_high.flatten(1).detach()
    for _ in range(args.train_epoch):
        weights = torch.cat((1 - mask_weights.weights.sum(0).unsqueeze(0), mask_weights.weights), dim=0)
        logits_high_w = (logits_high_flat * weights).sum(0).unsqueeze(0)
        loss = calculate_dice_loss(logits_high_w, gt_mask_flat) + calculate_sigmoid_focal_loss(logits_high_w, gt_mask_flat)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

    mask_weights.eval()
    weights = torch.cat((1 - mask_weights.weights.sum(0).unsqueeze(0), mask_weights.weights), dim=0)
    weights_np = weights.detach()

    # 4. First Prompt Selection on Query
    test_image = (batch['query_img'].squeeze().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    predictor.set_image(test_image)
    clean_query_features = predictor.features.detach().clone()

    sim = _compute_sim_from_features(predictor, target_feat, clean_query_features)
    pos_xy_base, pos_label_base = point_selection(sim, device, num_extra, topk=1)

    if args.enable_scds and not use_atr:
        topk_xy, topk_label, _ = select_scds_prompts(
            predictor=predictor, target_feat=target_feat, bg_modes=bg_modes,
            cur_feat_bchw=clean_query_features, device=device, num_extra=num_extra,
            tau_fg=args.tau_fg, tau_margin=args.tau_margin, tau_abstain=args.tau_abstain,
            lambda_risk=args.lambda_risk, min_dist=args.min_point_dist,
            decision_rule=getattr(args, 'decision_rule', 'trifactor'),
            pos_prompts_override=(pos_xy_base, pos_label_base)
        )
    else:
        topk_xy, topk_label = pos_xy_base, pos_label_base

    # 5. Iterative Refinement Loop
    grad_map = torch.zeros_like(clean_query_features)
    miou_list = []
    best_miou, best_iteration_oracle = -np.inf, 0
    best_scores = [-1e9 for _ in range(K)]
    best_iters = [0 for _ in range(K)]
    audited_core_prior = None

    def _query_contrastive_maps(feat_bchw: torch.Tensor, include_sup_bg: bool):
        fc = feat_bchw.squeeze(0)
        C_f, h_f, w_f = fc.shape
        fc_norm = fc / (fc.norm(dim=0, keepdim=True) + 1e-8)
        s_pos_f = (target_feat @ fc_norm.reshape(C_f, h_f * w_f)).reshape(1, 1, h_f, w_f)
        q_bg = extract_query_background_modes(
            cur_feat_bchw=feat_bchw, s_pos_feat=s_pos_f,
            num_bg=getattr(args, 'num_bg_modes', 3),
            bg_quantile=getattr(args, 'bg_quantile', 0.20),
            input_size=getattr(predictor, 'input_size', None)
        )
        active_bg = (q_bg + bg_modes) if include_sup_bg else q_bg
        if active_bg:
            return compute_contrastive_margin(predictor, target_feat, active_bg, feat_bchw)
        return None, None

    predictor._episode_suspect_mask = None
    predictor._last_atr_suspect_mask = None

    for t in range(T):
        with torch.no_grad():
            predictor.features = (clean_query_features + grad_map).detach().clone()

        predictor._last_before_repair_mask = None

        pos_mask = (topk_label == 1)
        pos_xy, pos_label = topk_xy[pos_mask], topk_label[pos_mask]
        stage = getattr(args, 'intervention_stage', 'call1_all')
        (call1_pts, call1_lbl), (call2_pts, call2_lbl), (call3_pts, call3_lbl) = _route_stage_prompts(
            topk_xy, topk_label, pos_xy, pos_label, args.enable_scds, stage
        )

        # (1) Call 1: Closed-Loop Audit & Repair
        abstained = True
        m_sc_np, s_pos_np = None, None
        with torch.no_grad():
            repair_mode = getattr(args, 'repair_mode', 'none')
            repair_tag = 'baseline_none'

            if repair_mode != 'none':
                gt_qmask = batch['query_mask'].squeeze().detach().cpu().numpy() if 'query_mask' in batch else None
                s_pos_cur, m_sc_cur = _query_contrastive_maps(clean_query_features + grad_map, use_atr)
                if m_sc_cur is not None:
                    m_sc_np = m_sc_cur.detach().cpu().numpy()
                    s_pos_np = s_pos_cur.detach().cpu().numpy()

                mask, input_box, logit, call1_pts_out, call1_lbl_out, _, repair_tag = audit_and_repair_call1(
                    predictor=predictor, pos_pts=pos_xy, pos_lbls=pos_label,
                    weights=weights, weights_np=weights_np, repair_mode=repair_mode,
                    gt_mask=gt_qmask, min_island_area=getattr(args, 'min_island_area', 16),
                    retention_thresh=getattr(args, 'retention_thresh', 0.90),
                    reduction_thresh=getattr(args, 'reduction_thresh', 0.25),
                    margin_map=m_sc_np, tau_margin=getattr(args, 'tau_margin', 0.0),
                    num_neg_prompts=getattr(args, 'num_neg_prompts', 2),
                    sim_map=s_pos_np, pad_box_ratio=getattr(args, 'pad_box_ratio', 0.08),
                    explore_boundary=(t >= 1)
                )

                # Update positive prompts to VAR-verified core positive prompts (filtering out drifted quantile points)
                if hasattr(predictor, '_last_atr_pos_pts') and predictor._last_atr_pos_pts is not None and len(predictor._last_atr_pos_pts) > 0:
                    pos_xy = np.asarray(predictor._last_atr_pos_pts)
                    pos_label = np.ones(len(pos_xy), dtype=int)

                abstained = repair_tag in (
                    'baseline_none', 'exact_abstain_single_component',
                    'exact_abstain_clean', 'revert_to_baseline', 'oracle_empty_fallback'
                )
                if (not abstained) and mask is not None and np.any(mask > 0):
                    audited_core_prior = ndi.binary_dilation(mask > 0, structure=np.ones((15, 15))).astype(np.uint8)
                else:
                    audited_core_prior = None

                if repair_tag == 'verified_commit' and stage in ('call1_all', 'call1'):
                    call2_pts, call2_lbl = call1_pts_out, call1_lbl_out
                    call3_pts, call3_lbl = call1_pts_out, call1_lbl_out
                else:
                    call2_pts, call2_lbl = pos_xy, pos_label
                    call3_pts, call3_lbl = pos_xy, pos_label
            else:
                _, _, logits_t, high_logits_t = predictor.predict(
                    point_coords=call1_pts, point_labels=call1_lbl, multimask_output=True
                )
                mask = ((high_logits_t * weights.unsqueeze(-1)).sum(0) > 0).detach().cpu().numpy()
                logit = (logits_t * weights_np[..., None]).sum(0)
                input_box = _mask_to_box(mask)

            # (2) Call 2: Box + mask-prompted refinement
            _, scores_np2, logits_t2, _ = predictor.predict(
                point_coords=call2_pts, point_labels=call2_lbl,
                box=input_box[None, :] if input_box is not None else None,
                mask_input=logit[None, :, :], multimask_output=True
            )
            best_idx = int(np.argmax(scores_np2))
            atr_active = use_atr and not abstained
            repair_tags.append(repair_tag)

            if atr_active and repair_tag == 'fallback_robust_box':
                logit2_blended = (logits_t2 * weights_np[..., None]).sum(0)
                logit2_input = _sanitize_lowres_logit(logit2_blended, None, predictor, box_xyxy=input_box)[None, :, :]
            else:
                logit2_input = logits_t2[best_idx:best_idx + 1, :, :]

        # (3) Call 3: Gradient Path & Highest-IoU Leak-Safe Mask Selection
        predictor.features = predictor.features.detach().requires_grad_(True)
        masks_np3, scores_np3, logits_t3, high_logits_t3 = predictor.predict(
            point_coords=call3_pts, point_labels=call3_lbl,
            box=input_box[None, :] if input_box is not None else None,
            mask_input=logit2_input, multimask_output=True
        )
        best_idx = int(np.argmax(scores_np3))

        chosen_blend = False
        sam_score_t = float(scores_np3[best_idx])
        run_call3_audit = atr_active and (mask is not None) and np.any(mask > 0)

        if run_call3_audit:
            w_vec = weights.detach().reshape(-1).cpu().numpy()
            mask3_blended = ((high_logits_t3 * weights.unsqueeze(-1)).sum(0) > 0).detach().cpu().numpy()
            candidates_m3 = [masks_np3[0], masks_np3[1], masks_np3[2], mask3_blended]
            candidates_s3 = [
                float(scores_np3[0]), float(scores_np3[1]), float(scores_np3[2]),
                float(np.dot(w_vec, np.asarray(scores_np3, dtype=np.float64)))
            ]

            best_audit_score, chosen, pred_mask_t = -1e9, best_idx, masks_np3[best_idx]
            core_bool = (mask > 0)
            core_area = float(np.sum(core_bool)) + 1e-8

            for c_idx, cand_m in enumerate(candidates_m3):
                cand_bool = (cand_m > 0)
                if not np.any(cand_bool):
                    continue
                core_recall = float(np.sum(cand_bool & core_bool)) / core_area
                expansion_mask = cand_bool & (~core_bool)
                leak_penalty = 0.0
                if np.any(expansion_mask) and m_sc_np is not None:
                    leak_penalty = 0.25 * float(np.sum(expansion_mask & (m_sc_np < 0.0))) / float(np.sum(cand_bool) + 1e-8)

                margin_bonus = 0.10 * float(np.mean(m_sc_np[cand_bool])) if m_sc_np is not None else 0.0

                # Prioritize SAM's highest predicted IoU while blocking negative-margin re-leakage
                cand_score = 0.85 * candidates_s3[c_idx] + 0.15 * core_recall + margin_bonus - leak_penalty

                if cand_score > best_audit_score:
                    best_audit_score = cand_score
                    pred_mask_t = cand_bool
                    chosen = c_idx
            if chosen == 3:
                chosen_blend = True
            else:
                best_idx = chosen
            sam_score_t = candidates_s3[chosen]
        else:
            # When abstained (clean object), always select the hypothesis with the highest SAM predicted IoU
            pred_mask_t = masks_np3[best_idx]

        target_logit_t3 = (logits_t3 * weights_np[..., None]).sum(0, keepdim=True) if chosen_blend else logits_t3[best_idx:best_idx + 1, :, :]
        gradient_feature = torch.autograd.grad(
            outputs=target_logit_t3, inputs=predictor.features,
            grad_outputs=torch.ones_like(target_logit_t3),
            create_graph=False, retain_graph=False
        )[0]

        # (4) Test-Time Langevin Dynamics Update (PR-MaGIC gradient flow)
        with torch.no_grad():
            v = torch.clamp(gradient_feature, min=-0.1, max=0.1)
            grad_map = grad_map + eta * v + np.sqrt(2 * eta) * noise_factor * torch.randn_like(clean_query_features)
            test_feat_bchw = clean_query_features + grad_map
            sim = _compute_sim_from_features(predictor, target_feat, test_feat_bchw)

            sim_for_sampling = sim
            if atr_active and (t < max(2, T // 2)):
                _, m_sc_next = _query_contrastive_maps(test_feat_bchw, use_atr)
                if m_sc_next is not None:
                    sim_for_sampling = sim + 0.10 * m_sc_next

        # (5) Resample Prompts for Next Iteration
        if args.enable_scds and not use_atr:
            topk_xy, topk_label, _ = select_scds_prompts(
                predictor=predictor, target_feat=target_feat, bg_modes=bg_modes,
                cur_feat_bchw=test_feat_bchw, device=device, num_extra=num_extra,
                tau_fg=args.tau_fg, tau_margin=args.tau_margin, tau_abstain=args.tau_abstain,
                min_dist=args.min_point_dist
            )
        else:
            use_prior_now = audited_core_prior if (atr_active and t < max(2, T // 2)) else None
            topk_xy, topk_label = point_selection(
                sim_for_sampling, device, num_extra, topk=1, core_prior_mask=use_prior_now, explore_step=t + 1
            )

        # (6) Evaluate mIoU on Repaired Call-3 Prediction
        try:
            area_intersection, area_union = Evaluator.classify_prediction(
                torch.tensor(pred_mask_t, dtype=torch.float32).unsqueeze(0), batch
            )
            miou = (area_intersection.float() / (area_union.float() + 1e-10)).mean().item()
        except Exception:
            miou = 0.0

        miou_list.append(miou)
        if miou > best_miou:
            best_miou = miou
            best_iteration_oracle = t

        # (7) Selection Score Update (IL) on Repaired Mask pred_mask_t
        with torch.no_grad():
            curr_mask = (pred_mask_t > 0).astype(np.uint8)
            q_vec, _ = _encode_masked_image_vector(predictor, test_image, curr_mask, preserve_features=True)

            sam_score = sam_score_t
            logit3_high = (high_logits_t3 * weights.unsqueeze(-1)).sum(0)
            margin = _mask_margin_from_logit(logit3_high, curr_mask.astype(np.float32))

            purity_bonus = 0.0
            if use_atr and m_sc_np is not None and np.any(curr_mask > 0):
                in_margin = float(np.mean(m_sc_np[curr_mask > 0]))
                purity_bonus = 0.15 * in_margin + 0.10 * sam_score + 0.05 * margin

            base = float(torch.sum(support_vec * q_vec).item()) + purity_bonus
            for k, (alpha, beta) in enumerate(grid):
                sel_score = base + alpha * float(sam_score) + beta * float(margin)
                if sel_score > best_scores[k]:
                    best_scores[k] = sel_score
                    best_iters[k] = t

    return miou_list, repair_tags, None, best_iteration_oracle, best_iters[0], best_iters


# =========================================
# Self-Contained Unit Tests
# =========================================
def run_var_unit_tests():
    print("\n" + "=" * 65)
    print("RUNNING VAR VERIFICATION UNIT TESTS (PerSAM-F)")
    print("=" * 65)

    torch.manual_seed(42)
    np.random.seed(42)
    device = "cpu"
    h, w, C = 16, 16, 64

    # Test 1: Support Mode Extraction
    synthetic_ref_feat = torch.randn(h, w, C)
    synthetic_mask = torch.zeros(h, w)
    synthetic_mask[4:12, 4:12] = 1.0
    target_feat, bg_modes = extract_support_modes(synthetic_ref_feat, synthetic_mask, num_bg=3)
    assert target_feat.shape == (1, C) and torch.isclose(target_feat.norm(), torch.tensor(1.0), atol=1e-5)
    assert len(bg_modes) == 3 and all(b.shape == (1, C) and torch.isclose(b.norm(), torch.tensor(1.0), atol=1e-5) for b in bg_modes)
    print("  [PASS] Test 1: Support mode extraction verified (target fg & FPS bg modes).")

    class MockModel(nn.Module):
        def postprocess_masks(self, masks, input_size, original_size):
            return masks

    class MockPredictor:
        def __init__(self):
            self.model = MockModel()
            self.input_size = (64, 64)
            self.original_size = (64, 64)

    mock_predictor = MockPredictor()

    # Test 2: Contrastive Margin Computation
    query_feat = torch.randn(1, C, h, w)
    s_pos, m_sc = compute_contrastive_margin(mock_predictor, target_feat, bg_modes, query_feat)
    assert s_pos.shape == (64, 64) and m_sc.shape == (64, 64)
    print("  [PASS] Test 2: Support-Contrastive Margin computation verified.")

    # Test 3: Adaptive Abstention on Clean Query
    clean_query = -target_feat.squeeze(0).view(1, C, 1, 1).repeat(1, 1, 16, 16)
    clean_query[0, :, 8, 8] = target_feat.squeeze(0)
    _, all_labels_clean, did_abstain_clean = select_scds_prompts(
        mock_predictor, target_feat, bg_modes, clean_query, device, 0,
        tau_fg=0.25, tau_margin=0.0, tau_abstain=0.15, min_dist=4.0
    )
    assert did_abstain_clean is True and np.all(all_labels_clean == 1)
    print("  [PASS] Test 3: Adaptive Abstention on clean query verified.")

    # Test 4: Hard Distractor Mining & Negative Prompt Placement
    distractor_query = clean_query.clone()
    distractor_vec = target_feat.squeeze(0) + 1.2 * bg_modes[0].squeeze(0)
    distractor_vec = distractor_vec / distractor_vec.norm()
    distractor_query[0, :, 2, 2] = distractor_vec
    _, all_labels_dist, did_abstain_dist = select_scds_prompts(
        mock_predictor, target_feat, bg_modes, distractor_query, device, 0,
        tau_fg=0.20, tau_margin=0.0, tau_abstain=0.10, min_dist=2.0
    )
    assert did_abstain_dist is False and (0 in all_labels_dist) and (1 in all_labels_dist)
    print("  [PASS] Test 4: Hard distractor detected and negative prompt deployed.")

    # Test 5: Anti-Degeneracy Spatial Collision Rejection
    collide_query = clean_query.clone()
    collide_query[0, :, 8, 9] = distractor_vec
    _, all_labels_col, did_abstain_col = select_scds_prompts(
        mock_predictor, target_feat, bg_modes, collide_query, device, 0,
        tau_fg=0.20, tau_margin=0.0, tau_abstain=0.10, min_dist=4.0
    )
    assert did_abstain_col is True and np.all(all_labels_col == 1)
    print("  [PASS] Test 5: Anti-degeneracy collision rejection verified.")

    # Test 6: Decision Rule Modes Ablation
    for rule in ['trifactor', 'margin_only', 'margin_abstain', 'distance_heuristic']:
        _, all_lbl_r, _ = select_scds_prompts(
            mock_predictor, target_feat, bg_modes, distractor_query, device, 0,
            tau_fg=0.20, tau_margin=0.0, tau_abstain=0.10, min_dist=2.0, decision_rule=rule
        )
        assert len(all_lbl_r) >= 1
    print("  [PASS] Test 6: All 4 decision-rule ablation modes verified.")

    # Test 7: Stage Prompt Routing Integrity
    all_pts_mock = np.array([[8, 8], [2, 2]], dtype=float)
    all_lbl_mock = np.array([1, 0], dtype=int)
    p_xy, p_lb = all_pts_mock[:1], all_lbl_mock[:1]
    c1_1, c1_2, c1_3 = _route_stage_prompts(all_pts_mock, all_lbl_mock, p_xy, p_lb, True, 'call1_only')
    c2_1, c2_2, c2_3 = _route_stage_prompts(all_pts_mock, all_lbl_mock, p_xy, p_lb, True, 'call2_all')
    assert (0 in c1_1[1]) and (0 not in c1_2[1]) and (0 not in c1_3[1])
    assert (0 not in c2_1[1]) and (0 in c2_2[1]) and (0 in c2_3[1])
    print("  [PASS] Test 7: Stage-specific prompt routing verified across decoder cascade.")

    class MockATRPredictor:
        def __init__(self, mode='normal'):
            self.mode = mode
            self.input_size = (100, 100)
            self.original_size = (100, 100)

        def predict(self, point_coords, point_labels, multimask_output=True):
            mask = np.zeros((100, 100), dtype=np.float32)
            if not (point_labels == 0).any():
                if self.mode == 'clean':
                    mask[30:51, 30:51] = 5.0
                else:
                    mask[20:41, 20:41] = 5.0
                    mask[70:91, 70:91] = 5.0
            else:
                mask[20:41, 20:41] = -5.0 if self.mode == 'over_suppress' else 5.0
                mask[70:91, 70:91] = -5.0
            t_mask = torch.from_numpy(mask).unsqueeze(0).repeat(3, 1, 1)
            return t_mask.numpy() > 0, np.array([0.95, 0.85, 0.75]), t_mask, t_mask

    pos_pts_atr = np.array([[30.0, 30.0]])
    pos_lbl_atr = np.array([1], dtype=int)
    mock_weights = torch.ones(3, 1) / 3.0
    atr_pred = MockATRPredictor(mode='normal')

    # Test 8: Tier 1 - Robust Box Repair (LCC)
    _, box_lcc, _, pts_lcc, _, abstain_lcc, tag_lcc = audit_and_repair_call1(
        atr_pred, pos_pts_atr, pos_lbl_atr, mock_weights, mock_weights.clone(),
        repair_mode='robust_box_lcc', min_island_area=16, pad_box_ratio=0.0
    )
    assert tag_lcc == 'robust_box_lcc' and len(pts_lcc) == 1 and np.array_equal(box_lcc, [20, 20, 40, 40]) and not abstain_lcc
    print("  [PASS] Test 8: Tier 1 Robust Box (LCC) shrinks dilated box back to core.")

    # Test 9: Tier 2 - Anchored Negative Click Placement
    _, _, _, pts_full, lbl_full, _, tag_full = audit_and_repair_call1(
        atr_pred, pos_pts_atr, pos_lbl_atr, mock_weights, mock_weights.clone(),
        repair_mode='audit_full', min_island_area=16, pad_box_ratio=0.0
    )
    assert len(pts_full) == 2 and lbl_full[-1] == 0 and np.allclose(pts_full[-1], [80.0, 80.0], atol=1.0) and tag_full == 'verified_commit'
    print("  [PASS] Test 9: Tier 2 Anchored Negative Click placed at false-positive island centroid.")

    # Test 10: Verify-Then-Commit Safeguard
    _, box_rev, _, pts_rev, _, _, tag_rev = audit_and_repair_call1(
        MockATRPredictor(mode='over_suppress'), pos_pts_atr, pos_lbl_atr, mock_weights, mock_weights.clone(),
        repair_mode='audit_full', min_island_area=16, retention_thresh=0.95, pad_box_ratio=0.0
    )
    assert tag_rev == 'fallback_robust_box' and len(pts_rev) == 1 and np.array_equal(box_rev, [20, 20, 40, 40])
    print("  [PASS] Test 10: Verify-Then-Commit Safeguard catches over-suppression and falls back to Core Box.")

    # Test 11: Exact Abstention on Clean Query
    _, _, _, pts_cln, lbl_cln, abstain_cln, tag_cln = audit_and_repair_call1(
        MockATRPredictor(mode='clean'), np.array([[40.0, 40.0]]), pos_lbl_atr, mock_weights, mock_weights.clone(),
        repair_mode='audit_full', min_island_area=16, pad_box_ratio=0.0
    )
    assert abstain_cln is True and tag_cln == 'exact_abstain_single_component' and len(pts_cln) == 1 and lbl_cln[0] == 1
    print("  [PASS] Test 11: Exact Abstention guarantees zero prompt distortion on clean scenes.")

    # Test 12: Query-Inherent Background Extraction & Minimum-Margin Click Selection
    query_synth_feat = torch.randn(1, C, 16, 16)
    s_pos_synth = torch.zeros(1, 1, 16, 16)
    s_pos_synth[0, 0, 4:8, 4:8] = 0.8
    q_bg_modes = extract_query_background_modes(query_synth_feat, s_pos_synth, num_bg=3, bg_quantile=0.20)
    assert len(q_bg_modes) == 3 and all(qb.shape == (1, C) and torch.isclose(qb.norm(), torch.tensor(1.0), atol=1e-5) for qb in q_bg_modes)

    synth_margin = np.zeros((100, 100), dtype=np.float32)
    synth_margin[70:91, 70:91] = -0.2
    synth_margin[75, 75] = -0.85
    _, _, _, pts_mm, _, _, _ = audit_and_repair_call1(
        atr_pred, pos_pts_atr, pos_lbl_atr, mock_weights, mock_weights.clone(),
        repair_mode='audit_full', min_island_area=16, margin_map=synth_margin, pad_box_ratio=0.0
    )
    assert len(pts_mm) == 2 and np.allclose(pts_mm[-1], [75.0, 75.0], atol=0.1)
    print("  [PASS] Test 12: Query-Inherent Background Extraction (FPS) and Minimum-Margin Click verified.")

    # Test 13: FSS-1000 Clean Object with Similarity/Logit Gradient Must Trigger 100% Exact Abstention
    class MockFSSCleanPredictor:
        def __init__(self):
            self.input_size = (100, 100)
            self.original_size = (100, 100)

        def predict(self, point_coords, point_labels, multimask_output=True):
            logit = np.full((100, 100), -5.0, dtype=np.float32)
            logit[15:85, 15:85] = 0.8
            logit[35:65, 35:65] = 6.0
            t_mask = torch.from_numpy(logit).unsqueeze(0).repeat(3, 1, 1)
            return t_mask.numpy() > 0, np.array([0.96, 0.88, 0.78]), t_mask, t_mask

    fss_sim = np.zeros((100, 100), dtype=np.float32)
    fss_sim[15:85, 15:85] = 0.32
    fss_sim[35:65, 35:65] = 0.95
    fss_margin = np.full((100, 100), -0.3, dtype=np.float32)
    fss_margin[15:85, 15:85] = 0.15

    m_fss, box_fss, _, _, _, abstain_fss, tag_fss = audit_and_repair_call1(
        MockFSSCleanPredictor(), np.array([[50.0, 50.0]]), np.array([1], dtype=int),
        mock_weights, mock_weights.clone(), repair_mode='audit_full', min_island_area=16,
        margin_map=fss_margin, sim_map=fss_sim, pad_box_ratio=0.06
    )
    assert abstain_fss is True and tag_fss == 'exact_abstain_single_component'
    assert int(np.sum(m_fss > 0)) == 70 * 70 and np.array_equal(box_fss, [15, 15, 84, 84])
    print("  [PASS] Test 13: FSS-1000 clean object with limb similarity/logit gradient triggers 100% Exact Abstention.")

    print("\n" + "=" * 65)
    print("ALL VAR VERIFICATION UNIT TESTS PASSED SUCCESSFULLY!")
    print("=" * 65 + "\n")


# =========================================
# Main Entrypoint
# =========================================
def main():
    args = get_arguments()
    fix_randseed(args.seed)

    if args.run_unit_tests:
        run_var_unit_tests()
        return

    if FSSDataset is None or sam_model_registry is None:
        raise ImportError(f"Full repository dependencies required for benchmark execution. Details: {import_error_msg}")

    img_size = None if args.use_original_imgsize else args.img_size
    FSSDataset.initialize(img_size=img_size, datapath=args.datapath, use_original_imgsize=args.use_original_imgsize)
    dataloader_test = FSSDataset.build_dataloader(args.benchmark, args.bsz, args.nworker, args.fold, 'test', args.nshot)

    os.makedirs(args.outdir, exist_ok=True)
    p_bar = tqdm(dataloader_test, total=len(dataloader_test))

    total_mious, per_sample_best_iters, all_tags = {}, {}, {}
    baseline0_mious, mean_after0_list, oracle_after0_list = [], [], []

    alpha_list = _parse_float_list(args.alpha_list, args.score_alpha)
    beta_list = _parse_float_list(args.beta_list, args.score_beta)
    grid = [(a, b) for a in alpha_list for b in beta_list] or [(args.score_alpha, args.score_beta)]
    K = len(grid)

    il_mious_grid = [[] for _ in range(K)]
    il_iters_grid = [[] for _ in range(K)]

    if args.repair_mode != 'none':
        mode_str = f"VAR (Mode: {args.repair_mode}, Neg Prompts: {args.num_neg_prompts}, RetThresh: {args.retention_thresh})"
    elif args.enable_scds:
        mode_str = "SCDS (Legacy Baseline)"
    else:
        mode_str = "Baseline (No Rectification)"
    print(f"\n[Execution Mode: {mode_str}]")
    for i, (a, b) in enumerate(grid, start=1):
        print(f"  Selection VAR-{i}: alpha={a}, beta={b}")

    device = f'cuda:{args.device}' if torch.cuda.is_available() else "cpu"
    if args.sam_type not in sam_model_registry:
        raise ValueError(f"Unknown sam_type: {args.sam_type}. Supported: {list(sam_model_registry.keys())}")
    sam = sam_model_registry[args.sam_type](checkpoint=args.ckpt).to(device)
    sam.eval()

    target_class_ids = _parse_int_set(getattr(args, 'class_ids', ''))
    if getattr(args, 'class_ids', ''):
        print(f"Filtering {len(target_class_ids)} target class IDs: {sorted(target_class_ids)}")

    target_episode_ids = _parse_int_set(getattr(args, 'episode_ids', ''))
    if getattr(args, 'episode_ids', ''):
        print(f"Filtering {len(target_episode_ids)} target episode IDs: {sorted(target_episode_ids)}")

    class_episode_count = {}

    if target_episode_ids:
        from torch.utils.data._utils.collate import default_collate
        episode_iter = [
            (ep_id, default_collate([dataloader_test.dataset[ep_id]]))
            for ep_id in sorted(target_episode_ids)
            if 0 <= ep_id < len(dataloader_test.dataset)
        ]
    else:
        episode_iter = enumerate(p_bar)

    for batch_idx, batch in episode_iter:
        if batch_idx % args.num_shards != args.shard_id:
            continue
        class_id = batch['class_id'].item()
        if target_class_ids and class_id not in target_class_ids:
            continue
        if args.max_episodes_per_class > 0:
            count = class_episode_count.get(class_id, 0)
            if count >= args.max_episodes_per_class:
                continue
            class_episode_count[class_id] = count + 1

        class_name = batch.get('class_name', [''])[0] if isinstance(batch.get('class_name'), (list, tuple)) else str(batch.get('class_name', ''))
        if not class_name and args.benchmark == 'paco_part':
            class_name = f"class_{class_id}"
        obj_name = f"{class_id}_{class_name}_ep{batch_idx}" if class_name else f"{batch_idx}_class-{class_id}"

        try:
            miou_list, tag_list, _, _, _, best_iter_list = persam_f(
                args, obj_name, batch, args.outdir, sam=sam, grid=grid
            )
            all_tags[obj_name] = tag_list
        except Exception as e:
            warnings.warn(f"Error at {obj_name}: {e}")
            continue

        total_mious[obj_name] = miou_list
        if len(miou_list) >= 1:
            baseline0_mious.append(miou_list[0])
        if len(miou_list) > 1:
            mean_after0_list.append(sum(miou_list[1:]) / (len(miou_list) - 1))
            oracle_after0_list.append(max(miou_list))

        per_sample_best_iters[obj_name] = best_iter_list
        for k, it in enumerate(best_iter_list):
            if 0 <= it < len(miou_list):
                il_mious_grid[k].append(miou_list[it])
                il_iters_grid[k].append(it)

        if getattr(args, 'max_episodes_per_class', -1) > 0:
            classes_to_check = target_class_ids if target_class_ids else set(getattr(dataloader_test.dataset, 'class_ids', []))
            if classes_to_check and all(class_episode_count.get(c, 0) >= args.max_episodes_per_class for c in classes_to_check):
                print(f"All {len(classes_to_check)} classes reached max_episodes_per_class={args.max_episodes_per_class}. Done.")
                break

        if batch_idx % 100 == 0:
            print(f"\n[{batch_idx}/{len(dataloader_test)}]")
            print(f"  (1) Baseline@0    : {_safe_mean(baseline0_mious):.4f}")
            print(f"  (2) Mean(1..T)   : {_safe_mean(mean_after0_list):.4f}")
            print(f"  (3) Oracle(0..T) : {_safe_mean(oracle_after0_list):.4f}")
            for i in range(K):
                print(f"  (4) VAR-{i+1}         : {_safe_mean(il_mious_grid[i]):.4f} | Avg iter {_safe_mean(il_iters_grid[i]):.2f}")

    print(f"\n--- Final Results (seed:{args.seed}, mode:{mode_str})---")
    print(f"1) Baseline (no refinement, iter 0): Avg mIoU = {_safe_mean(baseline0_mious):.4f}")
    print(f"2) Avg of per-sample mean mIoU over iters 1..T: {_safe_mean(mean_after0_list):.4f}")
    print(f"3) Oracle (best over iters 0..T): Avg mIoU = {_safe_mean(oracle_after0_list):.4f}")
    for i, (a, b) in enumerate(grid):
        print(f"4-{i+1}) VAR-{i+1} (alpha={a}, beta={b}): Avg mIoU = {_safe_mean(il_mious_grid[i]):.4f} | Avg stop iter = {_safe_mean(il_iters_grid[i]):.2f}")

    csv_dir = os.path.join(args.outdir, f'{args.fold}/csvs')
    os.makedirs(csv_dir, exist_ok=True)

    df_miou = pd.DataFrame.from_dict(total_mious, orient='index')
    df_miou.index.name = 'obj_name'
    df_miou.columns = [f'iter_{i}' for i in range(df_miou.shape[1])]
    path_miou = os.path.join(csv_dir, 'miou_per_iter.csv')
    df_miou.reset_index().to_csv(path_miou, index=False)
    print(f"Saved: {path_miou}")

    if per_sample_best_iters:
        col_names = [f'VAR_{i+1}_best_iter' for i in range(K)]
        rows = [
            {'obj_name': obj, **{col_names[i]: (bests[i] if i < len(bests) else -1) for i in range(K)}}
            for obj, bests in per_sample_best_iters.items()
        ]
        path_best = os.path.join(csv_dir, 'best_iters_grid.csv')
        pd.DataFrame(rows, columns=['obj_name'] + col_names).to_csv(path_best, index=False)
        print(f"Saved: {path_best}")

    if all_tags:
        df_tag = pd.DataFrame.from_dict(all_tags, orient='index')
        df_tag.columns = [f'iter_{i}' for i in range(df_tag.shape[1])]
        df_tag.index.name = 'obj_name'
        df_tag.reset_index().to_csv(os.path.join(csv_dir, 'var_tags.csv'), index=False)
        counts = pd.Series(df_tag.values.ravel()).value_counts()
        print("\n--- VAR decisions over all iterations ---")
        for k, v in counts.items():
            print(f"  {k:<32}: {v:6d} ({v / counts.sum() * 100:5.1f}%)")


if __name__ == '__main__':
    main()
    