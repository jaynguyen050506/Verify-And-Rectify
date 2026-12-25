r"""
VAR: Verify-And-Rectify Test-Time Prompt Refinement for Matcher
In-Context Visual Segmentation with Closed-Loop Leak Verification and Conditional Rectification.
Optimized for Prototype Alignment Cosine Similarity Selection (alpha=0.0, beta=0.0).
- t = 0: High-Precision Zero-Risk VAR Intervention (Target Disconnected Islands & Verified Clicks, No Core Erosion)
- t >= 1: Full Auxiliary & Exploration Mechanisms (Core Label Pruning, Vote-Consensus Bleed, Boundary Exploration, Top-IoU Submask & Steered Grad)
"""

import argparse
import ast
import os
import random
import sys
from contextlib import contextmanager
from datetime import datetime

import cv2
import numpy as np
try:
    import ot
except ImportError:
    ot = None
import pandas as pd
import scipy.ndimage as ndi
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torchvision import transforms
from tqdm import tqdm

sys.path.append('./')

import_error_msg = ""
try:
    from dinov2.data.transforms import MaybeToTensor, make_normalize_transform
    from dinov2.models import vision_transformer as vits
    import dinov2.utils.utils as dinov2_utils
    from matcher.common import utils
    from matcher.common.evaluation import Evaluator
    from matcher.common.logger import AverageMeter, Logger
    from matcher.data.dataset import FSSDataset
    from matcher.k_means import kmeans_pp
    from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
except ImportError as e:
    MaybeToTensor = None
    make_normalize_transform = None
    vits = None
    dinov2_utils = None
    utils = None
    Evaluator = None
    AverageMeter = None
    Logger = None
    FSSDataset = None
    kmeans_pp = None
    SamAutomaticMaskGenerator = None
    sam_model_registry = None
    import_error_msg = str(e)


# =========================================================================
# Reproducibility & Context Utilities
# =========================================================================
@contextmanager
def _preserve_rng_state():
    """Preserves Python, NumPy, and PyTorch (CPU + CUDA) RNG states during internal VAR checks."""
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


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


def _ci(v, hi: int) -> int:
    """Round a coordinate and clamp it to [0, hi]."""
    return min(max(int(round(float(v))), 0), hi)


def _labeled_pts(pts, label: int):
    if pts is None or len(pts) == 0:
        return np.zeros((0, 2), dtype=float), np.zeros((0,), dtype=int)
    p = np.asarray(pts, dtype=float)
    return p, np.full(len(p), label, dtype=int)


def _mask_to_box(mask: np.ndarray):
    try:
        y, x = np.nonzero(mask)
        if len(x) == 0 or len(y) == 0:
            return None
        return np.array([x.min(), y.min(), x.max(), y.max()])
    except Exception:
        return None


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
        next_idx = int(torch.argmax(dists).item())
        selected.append(next_idx)
        dists = torch.minimum(dists, torch.norm(feats_norm - feats_norm[next_idx:next_idx + 1], dim=-1))
    return [feats_norm[idx:idx + 1] for idx in selected]


def _mask_image_uint8(image_hwc_uint8: np.ndarray, mask_hw: np.ndarray, bg_value: int = 0) -> np.ndarray:
    m = (mask_hw > 0).astype(np.uint8)
    if m.sum() == 0:
        return image_hwc_uint8.copy()
    out = image_hwc_uint8.copy()
    out[~m.astype(bool)] = bg_value
    return out


def _mask_margin_from_logit(logit_2d: torch.Tensor, mask_np: np.ndarray) -> float:
    p = torch.sigmoid(logit_2d)
    mask_t = torch.from_numpy(mask_np.astype(np.float32)).to(p.device)
    if (mask_t > 0).any() and (mask_t == 0).any():
        return float((p[mask_t > 0].mean() - p[mask_t == 0].mean()).item())
    return 0.0


@contextmanager
def _preserve_sam_predictor_features(generator):
    """Prevents SamAutomaticMaskGenerator.generate() from resetting predictor.features during autograd."""
    predictor = getattr(generator, 'predictor', None)
    if predictor is None:
        yield
        return

    orig_set_image = predictor.set_image
    orig_reset_image = getattr(predictor, 'reset_image', None)
    try:
        if getattr(predictor, 'is_image_set', False) and getattr(predictor, 'features', None) is not None:
            predictor.set_image = lambda *args, **kwargs: None
            if orig_reset_image is not None:
                predictor.reset_image = lambda *args, **kwargs: None
        yield
    finally:
        predictor.set_image = orig_set_image
        if orig_reset_image is not None:
            predictor.reset_image = orig_reset_image


# =========================================================================
# VAR Mathematical Operators
# =========================================================================
def _pad_box_xyxy(box: np.ndarray, h: int, w: int, pad_ratio: float = 0.10) -> np.ndarray:
    """Soft box padding around the certified Core region."""
    if box is None or pad_ratio <= 0.0:
        return box
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    px = max(int(round(max(x2 - x1, 1.0) * pad_ratio)), 3)
    py = max(int(round(max(y2 - y1, 1.0) * pad_ratio)), 3)
    return np.array([
        max(0, int(x1) - px), max(0, int(y1) - py),
        min(w - 1, int(x2) + px), min(h - 1, int(y2) + py)
    ], dtype=np.int64)


def _sanitize_lowres_logit(
    pilot_logit_low: np.ndarray,
    suspect_mask: np.ndarray,
    input_size: tuple,
    box_xyxy: np.ndarray = None,
    outside_val: float = -6.0
) -> np.ndarray:
    """Suppresses false-positive logits inside verified suspect regions on the 256x256 low-res logit map."""
    if pilot_logit_low is None:
        return pilot_logit_low
    try:
        H_orig, W_orig = input_size
        suppress_full = np.zeros((H_orig, W_orig), dtype=np.uint8)
        if suspect_mask is not None and np.any(suspect_mask > 0):
            suppress_full |= (suspect_mask > 0).astype(np.uint8)
        if box_xyxy is not None:
            outside_box = np.ones((H_orig, W_orig), dtype=np.uint8)
            x0, y0 = max(0, int(box_xyxy[0])), max(0, int(box_xyxy[1]))
            x1, y1 = min(W_orig, int(box_xyxy[2]) + 1), min(H_orig, int(box_xyxy[3]) + 1)
            outside_box[y0:y1, x0:x1] = 0
            suppress_full |= outside_box

        if not np.any(suppress_full > 0):
            return pilot_logit_low

        H_l, W_l = pilot_logit_low.shape[-2], pilot_logit_low.shape[-1]
        suppress_low = cv2.resize(suppress_full, (W_l, H_l), interpolation=cv2.INTER_NEAREST) > 0
        return np.where(suppress_low, np.minimum(pilot_logit_low, outside_val), pilot_logit_low).astype(np.float32)
    except Exception:
        return pilot_logit_low


def _select_interior_anchor(
    comp_pixels: np.ndarray,
    edt_map: np.ndarray,
    uncertainty_map: np.ndarray,
    sim_norm: np.ndarray,
    inv_margin_norm: np.ndarray
) -> tuple:
    """Picks the inaccessibility-anchored interior negative click inside a suspect component."""
    pts = np.argwhere(comp_pixels)
    if len(pts) == 0:
        return None
    comp_edt = edt_map[comp_pixels]
    max_d = comp_edt.max()
    if max_d <= 0:
        center = pts[len(pts) // 2]
        return float(center[1]), float(center[0])

    edt_norm = comp_edt / (max_d + 1e-8)
    u_vals = uncertainty_map[comp_pixels] if uncertainty_map is not None else np.ones_like(comp_edt)
    s_vals = sim_norm[comp_pixels] if sim_norm is not None else np.zeros_like(comp_edt)
    m_inv_vals = inv_margin_norm[comp_pixels] if inv_margin_norm is not None else np.ones_like(comp_edt)

    score = edt_norm * (0.5 + 0.5 * u_vals) * (1.0 - 0.5 * s_vals) * (0.5 + 0.5 * m_inv_vals)
    best_pt = pts[int(np.argmax(score))]
    return float(best_pt[1]), float(best_pt[0])


@torch.no_grad()
def extract_query_background_modes(
    cur_feat_bchw: torch.Tensor,
    s_pos_feat: torch.Tensor,
    num_bg: int = 3,
    bg_quantile: float = 0.20,
    input_size: tuple = None
):
    """Extracts multimodal background modes from query image embeddings via FPS."""
    feat = cur_feat_bchw.squeeze(0)
    _, h, w = feat.shape
    s_val = s_pos_feat.squeeze()

    if input_size is not None:
        H_in, W_in = input_size
        h_valid = min(h, max(1, int(round(float(h) * float(H_in) / 518.0))))
        w_valid = min(w, max(1, int(round(float(w) * float(W_in) / 518.0))))
        valid_mask = torch.zeros((h, w), dtype=torch.bool, device=cur_feat_bchw.device)
        valid_mask[:h_valid, :w_valid] = True
        tau = torch.quantile(s_val[:h_valid, :w_valid], bg_quantile)
        cert_bg_mask = (s_val <= tau) & valid_mask
    else:
        tau = torch.quantile(s_val, bg_quantile)
        cert_bg_mask = s_val <= tau

    bg_feats = feat.permute(1, 2, 0)[cert_bg_mask]
    bg_feats_norm = bg_feats / (bg_feats.norm(dim=-1, keepdim=True) + 1e-8)
    first_idx = int(torch.argmin(s_val[cert_bg_mask]).item()) if bg_feats_norm.shape[0] > num_bg else 0
    return _fps_select_modes(bg_feats_norm, num_bg, first_idx=first_idx)


@torch.no_grad()
def compute_query_similarity_map(ref_feats, tar_tokens, ref_masks_pool, feat_size, input_size):
    """Computes continuous 2D similarity map on query image from DINOv2 features."""
    tokens_norm = F.normalize(tar_tokens, dim=-1, p=2)
    ref_fg_mask = ref_masks_pool.flatten().bool()
    ref_fg_feats = ref_feats[ref_fg_mask] if ref_fg_mask.any() else ref_feats

    S_fg = ref_fg_feats @ tokens_norm.t()
    sim_tokens = 0.5 * S_fg.max(dim=0)[0] + 0.5 * S_fg.mean(dim=0)
    sim_2d = sim_tokens.view(1, 1, feat_size, feat_size)
    return F.interpolate(sim_2d, size=input_size, mode='bilinear', align_corners=False).squeeze(0).squeeze(0)


@torch.no_grad()
def compute_contrastive_margin_dino(
    target_feat: torch.Tensor,
    bg_modes: list,
    tar_tokens: torch.Tensor,
    feat_size: int,
    input_size: tuple,
    ref_feats: torch.Tensor = None,
    ref_masks_pool: torch.Tensor = None,
):
    """Computes foreground similarity S_+ and Multimodal Background Contrastive Margin M_sc = S_+ - S_bg."""
    tokens_norm = F.normalize(tar_tokens, dim=-1, p=2)
    s_pos = (target_feat @ tokens_norm.t()).view(1, 1, feat_size, feat_size)
    s_pos_2d = F.interpolate(s_pos, size=input_size, mode='bilinear', align_corners=False).squeeze()

    if bg_modes is not None and len(bg_modes) > 0:
        s_bg_all = torch.cat(list(bg_modes), dim=0) @ tokens_norm.t()
        s_bg = s_bg_all.max(dim=0, keepdim=True)[0].view(1, 1, feat_size, feat_size)
        s_bg_2d = F.interpolate(s_bg, size=input_size, mode='bilinear', align_corners=False).squeeze()
    elif ref_feats is not None and ref_masks_pool is not None:
        ref_bg_mask = (~ref_masks_pool.flatten().bool())
        if ref_bg_mask.any():
            ref_bg_proto = F.normalize(ref_feats[ref_bg_mask].mean(dim=0, keepdim=True), dim=-1, p=2)
            s_bg = (ref_bg_proto @ tokens_norm.t()).view(1, 1, feat_size, feat_size)
            s_bg_2d = F.interpolate(s_bg, size=input_size, mode='bilinear', align_corners=False).squeeze()
        else:
            s_bg_2d = torch.zeros_like(s_pos_2d)
    else:
        s_bg_2d = torch.zeros_like(s_pos_2d)

    return s_pos_2d, s_pos_2d - s_bg_2d


# =========================================================================
# RobustPromptSampler with Deterministic Subsets & Unbiased Scoring
# =========================================================================
class RobustPromptSampler_ATR:
    def __init__(self, encoder_feat_size, sample_range, max_iterations, native_sampling=False):
        self.encoder_feat_size = encoder_feat_size
        self.sample_range = sample_range
        self.max_iterations = max_iterations
        # native_sampling=True: exact original Matcher behaviour
        #   (max_iterations subsets PER k, all combinations when <=8 points, full-resolution EMD)
        self.native_sampling = bool(native_sampling)

    def combinations(self, n, k):
        if k > n:
            return []
        if k == 0:
            return [[]]
        if k == n:
            return [[i for i in range(n)]]
        res = []
        for i in range(n):
            for j in self.combinations(i, k - 1):
                res.append(j + [i])
        return res

    def sample_points(self, points, neg_points=None, cached_pos_samples=None):
        """Generates positive prompt subsets or reuses cached_pos_samples for deterministic Verify passes."""
        sample_list, label_list = [], []
        if cached_pos_samples is not None:
            pos_only_cache = cached_pos_samples
        else:
            pos_only_cache = []
            range_start = min(self.sample_range[0], len(points))
            range_end = min(self.sample_range[1], len(points))
            num_ranges = max(1, range_end - range_start + 1)
            max_iters_per_k = max(1, self.max_iterations // num_ranges)
            for i in range(range_start, range_end + 1):
                if self.native_sampling:
                    if len(points) > 8:
                        index = [random.sample(range(len(points)), i) for _ in range(self.max_iterations)]
                    else:
                        index = self.combinations(len(points), i)
                elif len(points) > 8:
                    index = [random.sample(range(len(points)), i) for _ in range(max_iters_per_k)]
                else:
                    all_combs = self.combinations(len(points), i)
                    if len(all_combs) > max_iters_per_k:
                        index = random.sample(all_combs, max_iters_per_k)
                    else:
                        index = all_combs
                pos_only_cache.append(np.take(points, index, axis=0))

        has_neg = neg_points is not None and len(neg_points) > 0
        if has_neg:
            neg_arr = np.asarray(neg_points, dtype=points.dtype)
            k_neg = neg_arr.shape[0]

        for pos_sample in pos_only_cache:
            if has_neg and pos_sample.shape[0] > 12:
                step_neg = max(1, pos_sample.shape[0] // 10)
                pos_sample = pos_sample[::step_neg]
            num_comb, i, _ = pos_sample.shape
            pos_label = np.ones((num_comb, i), dtype=np.int32)
            if has_neg:
                neg_sample = np.broadcast_to(neg_arr[None, :, :], (num_comb, k_neg, 2)).copy()
                neg_label = np.zeros((num_comb, k_neg), dtype=np.int32)
                sample_list.append(np.concatenate([pos_sample, neg_sample], axis=1))
                label_list.append(np.concatenate([pos_label, neg_label], axis=1))
            else:
                sample_list.append(pos_sample)
                label_list.append(pos_label)

        return sample_list, label_list, pos_only_cache

    def get_mask_scores(self, masks, all_points, emd_cost, ref_masks_pool):
        """Computes native Matcher purity (37x37 patch-grid), coverage, and EMD scores."""
        def is_in_mask(point, mask):
            if point is None or len(point) == 0:
                return np.zeros((0,), dtype=bool)
            h, w = mask.shape
            point = np.clip(point.astype(np.int64)[:, ::-1], 0, [h - 1, w - 1])
            return mask[point[:, 0], point[:, 1]]

        masks_small = cv2.resize(
            masks[0].astype(np.float32),
            (self.encoder_feat_size, self.encoder_feat_size),
            interpolation=cv2.INTER_AREA
        )
        thres = 0 if masks_small.max() > 0 else (masks_small.max() - 1e-6)
        masks_small = masks_small > thres

        fg_pool_mask = ref_masks_pool.flatten().bool()
        target_flat_mask = masks_small.flatten()
        if fg_pool_mask.any() and target_flat_mask.any():
            fg_indices = fg_pool_mask.nonzero()[:, 0]
            if len(fg_indices) > 120:
                step = max(1, (len(fg_indices) + 99) // 100)
                fg_indices = fg_indices[::step]
            target_indices = target_flat_mask.nonzero()[0]
            if len(target_indices) > 120:
                t_step = max(1, (len(target_indices) + 99) // 100)
                target_indices = target_indices[::t_step]
            emd_cost_pool = emd_cost[fg_indices, :][:, target_indices]
            n_src, n_dst = int(emd_cost_pool.shape[0]), int(emd_cost_pool.shape[1])
            if ot is not None:
                emd = ot.emd2(
                    a=[1. / n_src for _ in range(n_src)],
                    b=[1. / n_dst for _ in range(n_dst)],
                    M=emd_cost_pool.detach().cpu().numpy()
                )
            else:
                emd = float(emd_cost_pool.mean().item())
            emd_score = 1.0 - float(emd)
        else:
            emd_score = 0.0

        mask_area = max(float(masks_small.sum()), 1.0)
        pts_in = is_in_mask(all_points, masks[0]).sum()
        purity = torch.tensor([pts_in / mask_area], dtype=torch.float32) + 1e-6
        coverage = torch.tensor([pts_in / (len(all_points) + 1e-6)], dtype=torch.float32) + 1e-6
        return purity, coverage, emd_score


# =========================================================================
# Matcher with Verify-And-Rectify (VAR)
# =========================================================================
class Matcher_VAR:
    def __init__(
        self,
        encoder,
        eta,
        gamma,
        generator=None,
        input_size=518,
        num_centers=8,
        use_box=False,
        use_points_or_centers=True,
        sample_range=(4, 6),
        max_sample_iterations=30,
        alpha=1.,
        beta=0.,
        exp=0.,
        score_filter_cfg=None,
        num_merging_mask=10,
        device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        il_metric='cos',
        il_alpha=0.0,
        il_beta=0.0,
        repair_mode='audit_full',
        num_bg_modes=3,
        tau_fg=0.25,
        tau_margin=0.0,
        tau_abstain=0.15,
        num_neg_prompts=2,
        min_island_area=32,
        retention_thresh=0.85,
        reduction_thresh=0.20,
        bg_quantile=0.20,
        pad_box_ratio=0.08,
        pure_base=True,
    ):
        self.encoder = encoder
        self.generator = generator
        self.rps = None
        self.input_size = input_size if isinstance(input_size, tuple) else (input_size, input_size)

        self.encoder_transform = transforms.Compose([
            MaybeToTensor(),
            make_normalize_transform(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])

        self.num_centers = num_centers
        self.use_box = use_box
        self.use_points_or_centers = use_points_or_centers
        self.sample_range = sample_range
        self.max_sample_iterations = max_sample_iterations

        self.alpha, self.beta, self.exp = alpha, beta, exp
        assert score_filter_cfg is not None
        self.score_filter_cfg = score_filter_cfg
        self.num_merging_mask = num_merging_mask

        self.device = device
        self.eta = 0.0 if eta is None else float(eta)
        self.gamma = 0.0 if gamma is None else float(gamma)

        self.il_metric = str(il_metric).lower()
        self.il_alpha = float(il_alpha)
        self.il_beta = float(il_beta)

        self.repair_mode = repair_mode
        self.num_bg_modes = num_bg_modes
        self.tau_fg = tau_fg
        self.tau_margin = tau_margin
        self.tau_abstain = tau_abstain
        self.num_neg_prompts = num_neg_prompts
        self.min_island_area = min_island_area
        self.retention_thresh = retention_thresh
        self.reduction_thresh = reduction_thresh
        self.bg_quantile = bg_quantile
        self.pad_box_ratio = pad_box_ratio
        self.pure_base = bool(pure_base)
        self._reset_state()

    def _reset_state(self):
        """Clears all per-episode state."""
        self.tar_img = None
        self.tar_img_np = None
        self.ref_imgs = None
        self.ref_masks_pool = None
        self.nshot = None
        self.encoder_img_size = None
        self.encoder_feat_size = None
        self.grad_map = None
        self.clean_query_features = None
        self.ref_feats = None
        self.tar_feat = None
        self.target_fg_prototype = None
        self.support_bg_modes = []
        self.sup_img_np = None
        self.sup_mask_raw = None
        self.support_vec = None
        self.support_dist = None
        self.temporal_core_mask = None
        self.temporal_core_score = -1e9

    def set_reference(self, imgs, masks):
        def reference_masks_verification(masks):
            if masks.sum() == 0:
                _, _, sh, sw = masks.shape
                masks[..., (sh // 2 - 7):(sh // 2 + 7), (sw // 2 - 7):(sw // 2 + 7)] = 1
            return masks

        masks_raw_copy = masks.detach().clone()
        mflat = masks_raw_copy.reshape(-1, masks_raw_copy.shape[-2], masks_raw_copy.shape[-1])
        self.sup_mask_raw = (mflat[0].detach().cpu().numpy() > 0).astype(np.uint8)
        self.raw_masks_all = (mflat.detach().cpu().numpy() > 0).astype(np.uint8)

        imgs = imgs.flatten(0, 1)
        img_size = imgs.shape[-1]
        assert img_size == self.input_size[-1]
        self.sup_img_np = (imgs[0].detach().cpu().permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)

        self.encoder_img_size = img_size
        self.encoder_feat_size = img_size // self.encoder.patch_size

        masks = reference_masks_verification(masks).permute(1, 0, 2, 3)
        ref_masks_pool = F.avg_pool2d(masks, (self.encoder.patch_size, self.encoder.patch_size))
        nshot = ref_masks_pool.shape[0]

        th = getattr(self.generator.predictor.model, 'mask_threshold', 0.0) \
            if hasattr(self.generator, 'predictor') and hasattr(self.generator.predictor, 'model') else 0.0
        self.ref_imgs = imgs
        self.ref_masks_pool = (ref_masks_pool > th).float().reshape(-1)
        self.nshot = nshot
        self._build_support_vector_with_raw_mask()

    def set_target(self, img):
        img_h, img_w = img.shape[-2:]
        assert img_h == self.input_size[0] and img_w == self.input_size[1]

        self.tar_img = img
        self.tar_img_np = img.mul(255).byte().squeeze(0).permute(1, 2, 0).cpu().numpy()

        with torch.no_grad():
            self.generator.predictor.set_image(self.tar_img_np)
            self.clean_query_features = self.generator.predictor.features.detach().clone()
        self.temporal_core_mask = None
        self.temporal_core_score = -1e9

    def set_rps(self):
        if self.rps is None:
            assert self.encoder_feat_size is not None
            self.rps = RobustPromptSampler_ATR(
                encoder_feat_size=self.encoder_feat_size,
                sample_range=self.sample_range,
                max_iterations=self.max_sample_iterations,
                native_sampling=getattr(self, 'native_sampling', False),
            )

    @torch.no_grad()
    def extract_img_feats(self):
        with _preserve_rng_state():
            ref_imgs = torch.cat([self.encoder_transform(rimg)[None, ...] for rimg in self.ref_imgs], dim=0)
            tar_img = torch.cat([self.encoder_transform(timg)[None, ...] for timg in self.tar_img], dim=0)

            ref_feats = self.encoder.forward_features(ref_imgs.to(self.device))["x_prenorm"][:, 1:]
            tar_feat = self.encoder.forward_features(tar_img.to(self.device))["x_prenorm"][:, 1:]

            ref_feats = F.normalize(ref_feats.reshape(-1, self.encoder.embed_dim), dim=1, p=2)
            tar_feat = F.normalize(tar_feat.reshape(-1, self.encoder.embed_dim), dim=1, p=2)

            ref_fg_mask = self.ref_masks_pool.flatten().bool()
            if ref_fg_mask.any():
                fg_feats = ref_feats[ref_fg_mask]
                proto = 0.5 * fg_feats.mean(dim=0, keepdim=True) + 0.5 * fg_feats.max(dim=0, keepdim=True)[0]
                self.target_fg_prototype = F.normalize(proto, dim=-1, p=2)
            else:
                self.target_fg_prototype = F.normalize(ref_feats.mean(dim=0, keepdim=True), dim=-1, p=2)

            # Extract support non-target background / sibling-part modes via FPS
            self.support_bg_modes = []
            ref_bg_mask = ~ref_fg_mask
            num_sup_bg = max(1, int(self.num_bg_modes))
            if ref_bg_mask.any() and num_sup_bg > 0:
                bg_feats = F.normalize(ref_feats[ref_bg_mask], dim=-1, p=2)
                first_idx = int(torch.argmax((self.target_fg_prototype @ bg_feats.t()).squeeze(0)).item()) if bg_feats.shape[0] > num_sup_bg else 0
                self.support_bg_modes = _fps_select_modes(bg_feats, num_sup_bg, first_idx=first_idx)

        return ref_feats, tar_feat

    @torch.no_grad()
    def _encode_masked_image_vector_dino(self, image_uint8: np.ndarray, mask_hw: np.ndarray):
        """
        Foreground-Dominant Masked Representation:
        Prioritizes active foreground patch pooling (0.70) over black-background global average (0.30)
        to eliminate area dilution when selecting via pure cosine similarity (alpha=0, beta=0).
        """
        masked = _mask_image_uint8(image_uint8, mask_hw, bg_value=0)
        img_t = torch.from_numpy(masked).permute(2, 0, 1).float() / 255.0
        enc_in = self.encoder_transform(img_t)[None, ...].to(self.device)
        feat = self.encoder.forward_features(enc_in)["x_prenorm"][:, 1:]
        v_global = F.normalize(feat.mean(dim=1), dim=1, p=2)

        if self.pure_base:
            # Pure PR-MaGIC encoding: global mean over all patch tokens
            return v_global, torch.softmax(feat.mean(dim=1), dim=1)

        ps = getattr(self.encoder, 'patch_size', 14)
        m_float = torch.from_numpy((mask_hw > 0).astype(np.float32))[None, None, ...].to(self.device)
        v = v_global
        if m_float.shape[-2] >= ps and m_float.shape[-1] >= ps:
            m_pool = F.avg_pool2d(m_float, kernel_size=(ps, ps), stride=(ps, ps)).flatten(1)
            if m_pool.shape[1] == feat.shape[1]:
                fg_weights = (m_pool > 0.05).float() * m_pool
                if fg_weights.sum() > 1e-5:
                    fg_weights = fg_weights / (fg_weights.sum(dim=1, keepdim=True) + 1e-8)
                    v_fg = F.normalize((feat * fg_weights.unsqueeze(-1)).sum(dim=1), dim=1, p=2)
                    v = 0.30 * v_global + 0.70 * v_fg

        return F.normalize(v, dim=1, p=2), torch.softmax(feat.mean(dim=1), dim=1)

    @torch.no_grad()
    def _build_support_vector_with_raw_mask(self):
        if self.ref_imgs is None or self.ref_masks_pool is None:
            self.support_vec, self.support_dist = None, None
            return
        n = min(len(self.ref_imgs), self.nshot)
        if n <= 1:
            self.support_vec, self.support_dist = self._encode_masked_image_vector_dino(self.sup_img_np, self.sup_mask_raw)
            return
        enc_list, mask_list = [], []
        for s in range(n):
            s_img = (self.ref_imgs[s].detach().cpu().permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
            s_mask = self.raw_masks_all[s]
            masked = _mask_image_uint8(s_img, s_mask, bg_value=0)
            img_t = torch.from_numpy(masked).permute(2, 0, 1).float() / 255.0
            enc_list.append(self.encoder_transform(img_t)[None, ...])
            mask_list.append(torch.from_numpy((s_mask > 0).astype(np.float32))[None, None, ...])
        enc_batch = torch.cat(enc_list, dim=0).to(self.device)
        feat = self.encoder.forward_features(enc_batch)["x_prenorm"][:, 1:]  # (n, N, C)
        v_global = F.normalize(feat.mean(dim=1), dim=1, p=2)
        ps = getattr(self.encoder, 'patch_size', 14)
        m_float = torch.cat(mask_list, dim=0).to(self.device)
        v = v_global
        if not self.pure_base:
            if m_float.shape[-2] >= ps and m_float.shape[-1] >= ps:
                m_pool = F.avg_pool2d(m_float, kernel_size=(ps, ps), stride=(ps, ps)).flatten(1)
                if m_pool.shape[1] == feat.shape[1]:
                    fg_w = (m_pool > 0.05).float() * m_pool
                    valid = fg_w.sum(dim=1, keepdim=True) > 1e-5
                    fg_w_norm = fg_w / (fg_w.sum(dim=1, keepdim=True) + 1e-8)
                    v_fg = F.normalize((feat * fg_w_norm.unsqueeze(-1)).sum(dim=1), dim=1, p=2)
                    v = torch.where(valid, 0.30 * v_global + 0.70 * v_fg, v_global)
        v_each = F.normalize(v, dim=1, p=2)
        d_each = torch.softmax(feat.mean(dim=1), dim=1)
        self.support_vec = F.normalize(v_each.mean(dim=0, keepdim=True), dim=1, p=2)
        self.support_dist = d_each.mean(dim=0, keepdim=True)

    def _compute_il_base_score(self, q_vec: torch.Tensor, q_dist: torch.Tensor) -> float:
        if self.il_metric == 'kl' and self.support_dist is not None and q_dist is not None:
            p = self.support_dist.clamp_min(1e-8)
            q = q_dist.clamp_min(1e-8)
            return float((-torch.sum(p * (torch.log(p) - torch.log(q)), dim=1)).item())
        return float(torch.sum(self.support_vec * q_vec, dim=1).item())

    def _map_sam_grad_to_dino(self, grad_sam):
        if grad_sam is None or grad_sam.dim() != 4:
            return None
        _, C_sam, _, _ = grad_sam.shape
        Hd = Wd = self.encoder_feat_size
        Cd = self.encoder.embed_dim

        g_sp = F.interpolate(grad_sam, size=(Hd, Wd), mode='bilinear', align_corners=False)
        g_flat = g_sp.view(1, C_sam, -1).permute(0, 2, 1).squeeze(0)
        if C_sam < Cd:
            pad = torch.zeros(g_flat.size(0), Cd - C_sam, device=g_flat.device, dtype=g_flat.dtype)
            return torch.cat([g_flat, pad], dim=1)
        return g_flat[:, :Cd]

    def patch_level_matching(self, ref_feats, tar_feat):
        S = ref_feats @ tar_feat.t()
        C = (1 - S) / 2

        def lsa(M):
            return [torch.as_tensor(idx, dtype=torch.int64, device=self.device)
                    for idx in linear_sum_assignment(M.detach().cpu(), maximize=True)]

        nshot = int(self.nshot)
        pool_flat = self.ref_masks_pool.flatten().bool()
        if nshot > 1:
            # Uniformly stride foreground & background tokens across nshot support images
            # so Hungarian assignment matches 1-shot token scale (~250 fg, ~1369 total)
            # instead of solving a (1500 x 6845) assignment that spills into background and takes 6s/ep.
            fg_all = pool_flat.nonzero()[:, 0]
            fg_sub = fg_all[::nshot] if len(fg_all) >= nshot else fg_all
            S_forward = S[fg_sub]
            indices_forward = lsa(S_forward)
            sim_scores_f = S_forward[indices_forward[0], indices_forward[1]]

            bg_all = (~pool_flat).nonzero()[:, 0]
            bg_sub = bg_all[::nshot] if len(bg_all) >= nshot else bg_all
            ref_sub = torch.cat([fg_sub, bg_sub], dim=0)
            indices_reverse = lsa(S[ref_sub].t()[indices_forward[1]])
            retain_ind = indices_reverse[1] < len(fg_sub)
        else:
            S_forward = S[pool_flat]
            indices_forward = lsa(S_forward)
            sim_scores_f = S_forward[indices_forward[0], indices_forward[1]]
            indices_reverse = lsa(S.t()[indices_forward[1]])
            retain_ind = torch.isin(indices_reverse[1], pool_flat.nonzero()[:, 0])
        if retain_ind.any():
            indices_forward = [indices_forward[0][retain_ind], indices_forward[1][retain_ind]]
            sim_scores_f = sim_scores_f[retain_ind]

        reduced_points_num = len(sim_scores_f) // 2 if len(sim_scores_f) > 40 else len(sim_scores_f)
        # Multi-shot only (1-shot path is untouched): cap matched points to avoid background spill.
        if nshot > 1 and getattr(self, 'max_matched_points', 0) > 0:
            reduced_points_num = min(reduced_points_num, int(self.max_matched_points))
        _, sim_idx_sorted = torch.sort(sim_scores_f, descending=True)
        points_matched_inds = indices_forward[1][sim_idx_sorted[:reduced_points_num]]

        points_matched_inds_set = torch.tensor(list(set(points_matched_inds.detach().cpu().tolist())))
        points_matched_inds_set_w = points_matched_inds_set % self.encoder_feat_size
        points_matched_inds_set_h = points_matched_inds_set // self.encoder_feat_size
        idxs_mask_set_x = (points_matched_inds_set_w * self.encoder.patch_size + self.encoder.patch_size // 2).tolist()
        idxs_mask_set_y = (points_matched_inds_set_h * self.encoder.patch_size + self.encoder.patch_size // 2).tolist()

        points = np.array([
            [int(x), int(y)] for x, y in zip(idxs_mask_set_x, idxs_mask_set_y)
            if int(x) < self.input_size[1] and int(y) < self.input_size[0]
        ])

        if self.use_box and len(points) > 0:
            box = np.array([
                max(points[:, 0].min(), 0), max(points[:, 1].min(), 0),
                min(points[:, 0].max(), self.input_size[1] - 1), min(points[:, 1].max(), self.input_size[0] - 1),
            ])
        else:
            box = None
        return points, box, S, C, reduced_points_num

    def clustering(self, points):
        if len(points) == 0:
            return np.zeros((1, 2), dtype=np.int64)
        num_centers = min(self.num_centers, len(points))
        flag, tries = True, 0
        while flag and tries < 25:
            tries += 1
            centers, cluster_assignment = kmeans_pp(points, num_centers)
            ids, _ = torch.unique(torch.as_tensor(cluster_assignment), return_counts=True)
            if ids.shape[0] == num_centers:
                flag = False
        return np.array(centers).astype(np.int64)

    def _merge_logits(self, logits):
        """Averages sub-mask logits into a 256x256 low-res map (numpy) and a full-res map (tensor)."""
        low = logits.mean(dim=0).squeeze()
        low_np = low.detach().cpu().float().numpy()
        if low_np.shape != (256, 256):
            low_np = cv2.resize(low_np.astype(np.float32), (256, 256), interpolation=cv2.INTER_LINEAR)
        full = F.interpolate(
            low.unsqueeze(0).unsqueeze(0), size=self.input_size, mode='bilinear', align_corners=False
        ).squeeze().detach()
        return low_np, full

    def _compute_grad_from_logits(self, active_logits: torch.Tensor, retain_graph: bool = False):
        if active_logits is None or not getattr(active_logits, 'requires_grad', False):
            return None
        try:
            if hasattr(self.generator, 'predictor') and self.generator.predictor.features is not None:
                grad_out = torch.autograd.grad(
                    outputs=active_logits.sum(),
                    inputs=self.generator.predictor.features,
                    create_graph=False, retain_graph=retain_graph, allow_unused=True
                )
                if len(grad_out) > 0 and grad_out[0] is not None:
                    return grad_out[0].detach().clone()
        except Exception:
            pass
        return None

    def mask_generation_raw(
        self,
        tar_img_np,
        points,
        box,
        all_points,
        ref_masks_pool,
        C,
        neg_points=None,
        mask_input=None,
        cached_pos_samples=None,
        suspect_mask=None,
        compute_grad=True,
        force_use_box=False
    ):
        """Executes SAM candidate generation while preserving predictor.features for Langevin autograd."""
        samples_list, label_list, pos_cache = self.rps.sample_points(
            points, neg_points=neg_points, cached_pos_samples=cached_pos_samples
        )

        if hasattr(self.generator, 'predictor') and getattr(self.generator.predictor, 'features', None) is not None:
            self.generator.predictor.features = self.generator.predictor.features.detach().requires_grad_(bool(compute_grad))

        use_box_now = (box is not None) and (self.use_box or force_use_box)
        with _preserve_sam_predictor_features(self.generator):
            with torch.no_grad():
                tar_masks_ori = self.generator.generate(
                    tar_img_np, select_point_coords=samples_list, select_point_labels=label_list,
                    select_box=[box] if use_box_now else None, select_mask_input=mask_input,
                )

        cand_pred_masks, cand_logits, cand_sam_scores = [], [], []
        for qmask in tar_masks_ori:
            seg = qmask['segmentation']
            cand_pred_masks.append(torch.from_numpy(seg).float()[None, None, ...].to(self.device))
            if 'logits' in qmask and isinstance(qmask['logits'], torch.Tensor):
                lg = qmask['logits'].float().to(self.device)
            elif 'logits' in qmask:
                lg = torch.from_numpy(qmask['logits']).float().to(self.device)
            else:
                lg = torch.from_numpy(seg.astype(np.float32)).to(self.device)
            cand_logits.append(lg[None, None, ...] if lg.dim() == 2 else lg)
            cand_sam_scores.append(float(qmask.get('predicted_iou', qmask.get('stability_score', 0.0))))

        overall_sam_score = float(np.mean(cand_sam_scores)) if len(cand_sam_scores) > 0 else 0.0
        pred_masks = torch.cat(cand_pred_masks, dim=0).detach().cpu().numpy() > 0
        pred_logits = torch.cat(cand_logits, dim=0)
        pred_masks_np = pred_masks.squeeze(1)
        if pred_masks_np.ndim < 3:
            pred_masks_np = pred_masks_np[None, ...]

        if neg_points is not None and len(neg_points) > 0:
            h_m, w_m = pred_masks_np.shape[-2], pred_masks_np.shape[-1]
            neg_pts_int = np.clip(neg_points.astype(np.int64)[:, ::-1], 0, [h_m - 1, w_m - 1])
            valid_cand = []
            for i in range(len(pred_masks_np)):
                hits = pred_masks_np[i][neg_pts_int[:, 0], neg_pts_int[:, 1]].sum()
                if suspect_mask is not None:
                    sus_bleed = float(np.sum((pred_masks_np[i] > 0) & (suspect_mask > 0))) / (float(np.sum(pred_masks_np[i] > 0)) + 1e-6)
                    valid_cand.append(bool((hits == 0) and (sus_bleed < 0.25)))
                else:
                    valid_cand.append(bool(hits == 0))
            valid_cand_t = torch.tensor(valid_cand, dtype=torch.bool)
            if valid_cand_t.any():
                idx_clean = torch.where(valid_cand_t)[0]
                idx_np = idx_clean.cpu().numpy()
                pred_masks = pred_masks[idx_np]
                pred_masks_np = pred_masks_np[idx_np]
                if pred_masks_np.ndim < 3:
                    pred_masks_np = pred_masks_np[None, ...]
                cand_sam_scores = [cand_sam_scores[j] for j in idx_np.tolist()]
                pred_logits = pred_logits[idx_clean]

        purity = torch.zeros(pred_masks.shape[0])
        coverage = torch.zeros(pred_masks.shape[0])
        emd = torch.zeros(pred_masks.shape[0])

        for i in range(len(pred_masks)):
            purity[i], coverage[i], emd[i] = self.rps.get_mask_scores(
                masks=pred_masks[i], all_points=all_points, emd_cost=C, ref_masks_pool=ref_masks_pool
            )

        metric_preds = {"purity": purity, "coverage": coverage, "emd": emd}
        scores = self.alpha * emd + self.beta * purity * (coverage ** self.exp)

        def check_pred_mask(x):
            x = np.asarray(x)
            return x[None, ...] if x.ndim < 3 else x

        def check_pred_logits(x):
            return x.unsqueeze(0) if x.dim() < 3 else x

        pred_masks_np = check_pred_mask(pred_masks_np)

        for metric in ["coverage", "emd", "purity"]:
            th = float(self.score_filter_cfg.get(metric, 0.0))
            if th > 0:
                th = min(th, float(metric_preds[metric].max()))
                idx = torch.where(metric_preds[metric] >= th)[0]
                if idx.numel() == 0:
                    continue
                scores = scores[idx]
                pred_masks_np = check_pred_mask(pred_masks_np[idx])
                cand_sam_scores = list(np.array(cand_sam_scores)[idx.cpu().numpy()])
                for k in metric_preds:
                    metric_preds[k] = metric_preds[k][idx]
                pred_logits = pred_logits[idx]

        chosen_indices = None
        if self.score_filter_cfg.get("score_filter", False):
            distances, rank = torch.sort(1 - scores, descending=False)
            distances_norm = (distances - distances.min()) / (distances.max() + 1e-6)
            filer_dis = (distances < float(self.score_filter_cfg.get("score", 0.33)))
            if filer_dis.numel() > 0:
                filer_dis[..., 0] = True
            filer_dis = filer_dis & (distances_norm < float(self.score_filter_cfg.get("score_norm", 0.1)))

            chosen_indices = rank[filer_dis][: self.num_merging_mask]
            sub_masks = check_pred_mask(pred_masks_np[chosen_indices])
            logits = check_pred_logits(pred_logits[chosen_indices])
            masks = (sub_masks.sum(0) > 0)[None, ...]
            mean_matcher_score = float(scores[chosen_indices].mean().item()) if chosen_indices.numel() > 0 else 0.0
        else:
            topk = int(min(self.num_merging_mask, scores.numel()))
            topk_idx = scores.topk(topk).indices
            topk_masks = check_pred_mask(pred_masks_np[topk_idx])

            if float(self.score_filter_cfg.get("topk_scores_threshold", 0.0)) > 0:
                topk_scores = scores[topk_idx].cpu().numpy()
                topk_scores = topk_scores / (topk_scores.max() + 1e-6)
                keep = (topk_scores > float(self.score_filter_cfg["topk_scores_threshold"]))
                topk_idx = topk_idx[keep]
                topk_masks = check_pred_mask(topk_masks[keep])

            chosen_indices = topk_idx
            if topk_masks.size == 0:
                topk_masks = check_pred_mask(pred_masks_np[topk_idx])
            sub_masks = topk_masks
            masks = (sub_masks.sum(0) > 0)[None, ...]
            logits = check_pred_logits(pred_logits[topk_idx])
            mean_matcher_score = float(scores[topk_idx].mean().item()) if topk_idx.numel() > 0 else 0.0

        if chosen_indices is not None and len(cand_sam_scores) > 0:
            chosen_idx_list = chosen_indices.detach().cpu().numpy().tolist() if torch.is_tensor(chosen_indices) else list(chosen_indices)
            chosen_sam_scores = [cand_sam_scores[int(i)] for i in chosen_idx_list if 0 <= int(i) < len(cand_sam_scores)]
        else:
            chosen_sam_scores = cand_sam_scores

        sam_score = float(np.mean(chosen_sam_scores)) if len(chosen_sam_scores) > 0 else overall_sam_score
        logits_low_np, merged_logits_full = self._merge_logits(logits)

        if not compute_grad:
            pred_logits = pred_logits.detach()
            logits = logits.detach()

        sub_pool = dict(sub_masks=sub_masks, sub_logits=logits, sub_sam_scores=chosen_sam_scores)
        return (
            masks.squeeze(0).astype(np.uint8), logits, logits_low_np, merged_logits_full,
            sam_score, None, pos_cache, mean_matcher_score, sub_pool
        )

    def _evaluate_candidate_il_score(
        self,
        tar_img_np: np.ndarray,
        mask_np: np.ndarray,
        natural_logits_full: torch.Tensor,
        sam_score: float,
        sim_map_np: np.ndarray = None,
        margin_map_np: np.ndarray = None,
        emd_score: float = None,
        matcher_score_clean: float = None,
    ):
        """
        Computes unified, area-unbiased IL selection score across iterations t=0..T.
        Returns both composite `base` and `raw_base` (direct support-query masked cosine similarity).
        """
        m_bool = (mask_np > 0)
        m_u8 = m_bool.astype(np.uint8)
        q_vec, q_dist = self._encode_masked_image_vector_dino(tar_img_np, m_u8)
        raw_base = self._compute_il_base_score(q_vec, q_dist)
        margin = _mask_margin_from_logit(natural_logits_full, m_u8)

        token_purity, fg_recall_bonus = 0.0, 0.0
        if sim_map_np is not None and np.any(m_bool) and np.any(~m_bool):
            contrast_sim = float(np.mean(sim_map_np[m_bool]) - np.mean(sim_map_np[~m_bool]))
            if margin_map_np is not None:
                fg_m = float(np.mean(margin_map_np[m_bool]))
                bg_m = float(np.mean(margin_map_np[~m_bool]))
                token_purity = 0.50 * contrast_sim + 0.50 * (fg_m - bg_m)

                s_min0, s_max0 = float(sim_map_np.min()), float(sim_map_np.max())
                s_norm0 = np.clip((sim_map_np - s_min0) / (s_max0 - s_min0 + 1e-8), 0.0, 1.0)
                otsu0, _ = cv2.threshold((s_norm0 * 255.0).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                fg_th0 = min(max(float(otsu0) / 255.0, 0.30), 0.50)
                fg_prior = (s_norm0 >= fg_th0 * 0.85) & (margin_map_np > self.tau_margin)
                if np.any(fg_prior):
                    fg_rec = float(np.sum(m_bool & fg_prior)) / (float(np.sum(fg_prior)) + 1e-8)
                    neg_leak = float(np.sum(m_bool & (margin_map_np < self.tau_margin - 0.02))) / (float(np.sum(m_bool)) + 1e-8)
                    fg_recall_bonus = 0.10 * fg_rec - 0.15 * neg_leak
            else:
                token_purity = contrast_sim

        emd_term = float(matcher_score_clean) if matcher_score_clean is not None else (float(emd_score) if emd_score is not None else 0.0)
        if self.pure_base:
            # Area-balanced IL score: Global DINO cosine + EMD + SAM stability + Margin (no shrinking-biased token_purity)
            base = raw_base + 0.15 * emd_term + 0.20 * float(sam_score) + 0.08 * margin
        else:
            base = raw_base + 0.20 * token_purity + 0.15 * emd_term + fg_recall_bonus
        sel_score = base + self.il_alpha * sam_score + self.il_beta * margin
        return base, sam_score, margin, sel_score, token_purity, raw_base

    def audit_and_repair(
        self,
        tar_img_np,
        pos_points,
        all_points,
        ref_masks_pool,
        C,
        sim_map_np,
        margin_map_np,
        matched_box=None,
        gt_mask=None,
        explore_step: int = 0,
    ):
        """Trajectory-Stabilized VAR Closed-Loop Verification & Rectification."""
        # Step 1: Pilot Pass (Consumes exact native RNG sequence for sample_points)
        (
            pilot_mask, pilot_logits, pilot_logits_low, pilot_merged_full,
            pilot_sam_score, _, _, _, pilot_sub_pool
        ) = self.mask_generation_raw(
            tar_img_np, pos_points, matched_box, all_points, ref_masks_pool, C,
            neg_points=None, mask_input=None, compute_grad=True, force_use_box=False
        )
        self._last_before_repair_mask = (pilot_mask > 0).astype(np.uint8)

        # Everything after Pilot Pass is strictly RNG-isolated so native trajectory never drifts
        with _preserve_rng_state():
            h_m, w_m = pilot_mask.shape
            baseline_box = _mask_to_box(pilot_mask)

            def _early_exit(box_out, tag_out):
                grad = self._compute_grad_from_logits(pilot_logits, retain_graph=False)
                return (
                    pilot_mask, box_out, pilot_logits_low, pilot_merged_full,
                    None, pilot_logits.detach(), pilot_sam_score, grad, tag_out, None, None
                )

            if self.repair_mode == 'none' or baseline_box is None:
                return _early_exit(baseline_box, 'baseline_none')

            if self.repair_mode == 'oracle_box' and gt_mask is not None:
                oracle_box = _mask_to_box(gt_mask > 0)
                tag = 'oracle_box' if oracle_box is not None else 'oracle_empty_fallback'
                return _early_exit(oracle_box if oracle_box is not None else baseline_box, tag)

            # Step 2: Otsu & Positive Protection around matched DINOv2 points
            s_min, s_max = float(sim_map_np.min()), float(sim_map_np.max())
            sim_norm = np.clip((sim_map_np - s_min) / (s_max - s_min + 1e-8), 0.0, 1.0)
            otsu_val, _ = cv2.threshold((sim_norm * 255.0).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            fg_thresh = min(max(float(otsu_val) / 255.0, 0.30), 0.50)

            p = np.clip(sim_norm, 1e-7, 1.0 - 1e-7)
            uncertainty_map = -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))

            r_protect = max(12, int(round(min(h_m, w_m) * 0.028)))
            pos_protect_u8 = np.zeros((h_m, w_m), dtype=np.uint8)
            for pt in pos_points:
                px, py = _ci(pt[0], w_m - 1), _ci(pt[1], h_m - 1)
                if margin_map_np is None or margin_map_np[py, px] >= self.tau_margin - 0.02:
                    cv2.circle(pos_protect_u8, (px, py), r_protect, 1, thickness=-1)
            if all_points is not None and len(all_points) > 0:
                for apt in all_points:
                    ax, ay = _ci(apt[0], w_m - 1), _ci(apt[1], h_m - 1)
                    if margin_map_np is None or margin_map_np[ay, ax] > self.tau_margin:
                        cv2.circle(pos_protect_u8, (ax, ay), max(6, r_protect // 2), 1, thickness=-1)
            pos_protect = pos_protect_u8 > 0

            # Step 3A: Connected-Component Island Audit on Raw Pilot Mask
            eight_conn = np.ones((3, 3), dtype=int)
            labeled, num_features = ndi.label(pilot_mask > 0, structure=eight_conn)

            core_labels = set()
            cert_pts = [
                pt for pt in pos_points
                if margin_map_np is None or margin_map_np[_ci(pt[1], h_m - 1), _ci(pt[0], w_m - 1)] >= self.tau_margin - 0.02
            ] or list(pos_points)
            if all_points is not None and len(all_points) > 0:
                for apt in all_points:
                    ax, ay = _ci(apt[0], w_m - 1), _ci(apt[1], h_m - 1)
                    if margin_map_np is None or margin_map_np[ay, ax] >= self.tau_margin:
                        cert_pts.append(apt)

            for pt in cert_pts:
                px, py = _ci(pt[0], w_m - 1), _ci(pt[1], h_m - 1)
                lbl = int(labeled[py, px])
                if lbl > 0:
                    core_labels.add(lbl)
                else:
                    core_labels.update(int(nl) for nl in np.unique(labeled[max(0, py - 3):min(h_m, py + 4), max(0, px - 3):min(w_m, px + 4)]) if nl > 0)

            # Temporal Core Memory Rescue
            if self.temporal_core_mask is not None and num_features > 1:
                for i in range(1, num_features + 1):
                    comp_i = (labeled == i)
                    if float(np.sum(comp_i & (self.temporal_core_mask > 0))) / (float(np.sum(comp_i)) + 1e-6) >= 0.50:
                        core_labels.add(i)

            if not core_labels and num_features > 0:
                sizes = [np.sum(labeled == i) for i in range(1, num_features + 1)]
                core_labels.add(int(np.argmax(sizes) + 1))

            # Secondary Core Label Pruning
            if len(core_labels) > 1 and margin_map_np is not None:
                best_lbl = max(core_labels, key=lambda l: float(np.mean(sim_norm[labeled == l])) * (np.sum(labeled == l) ** 0.25))
                best_area = float(np.sum(labeled == best_lbl))
                core_labels -= {
                    l for l in core_labels if l != best_lbl
                    and float(np.sum(labeled == l)) < 0.35 * best_area
                    and float(np.median(margin_map_np[labeled == l])) < self.tau_margin - 0.02
                    and float(np.percentile(sim_norm[labeled == l], 75)) < 0.75 * fg_thresh
                }

            pilot_full_np = pilot_merged_full.detach().cpu().numpy()
            if num_features > 1:
                core_pixels_init = np.isin(labeled, list(core_labels))
                core_sim_median = float(np.median(sim_norm[core_pixels_init])) if np.any(core_pixels_init) else fg_thresh
                core_logit_med = float(np.median(pilot_full_np[core_pixels_init])) if np.any(core_pixels_init) else 1.0

                for i in range(1, num_features + 1):
                    if i not in core_labels:
                        comp_pixels = (labeled == i)
                        if np.sum(comp_pixels) < self.min_island_area:
                            continue
                        sim_ok = float(np.percentile(sim_norm[comp_pixels], 75)) >= min(fg_thresh * 0.82, core_sim_median * 0.70)
                        logit_ok = float(np.percentile(pilot_full_np[comp_pixels], 75)) >= max(core_logit_med * 0.75, 1.8)
                        margin_ok = (float(np.median(margin_map_np[comp_pixels])) > self.tau_margin) if margin_map_np is not None else True
                        if (sim_ok or logit_ok) and margin_ok:
                            core_labels.add(i)

            core_islands_mask = np.isin(labeled, list(core_labels))
            suspect_labels = [
                i for i in range(1, num_features + 1)
                if i not in core_labels and np.sum(labeled == i) >= self.min_island_area
            ]
            suspect_island_mask = np.isin(labeled, suspect_labels)

            # Step 3B: Sub-Mask Vote Consensus & Contrastive Bleed Detection
            sub_masks = pilot_sub_pool['sub_masks']
            sub_logits = pilot_sub_pool['sub_logits']
            sub_sam_scores = pilot_sub_pool.get('sub_sam_scores', [])
            vote_map = np.mean(sub_masks > 0, axis=0) if len(sub_masks) > 1 else np.ones((h_m, w_m), dtype=np.float32)

            pilot_area = int(np.sum(pilot_mask > 0))
            area_ratio = float(pilot_area) / float(max(h_m * w_m, 1))
            distractor_bleed = np.zeros((h_m, w_m), dtype=bool)

            if area_ratio >= 0.015:
                weak_vote_or_logit = (vote_map <= 0.65) | (pilot_full_np < 1.35)
                margin_bleed_cond = (margin_map_np < self.tau_margin + 0.02) if margin_map_np is not None else (sim_norm < 0.65 * fg_thresh)
                raw_bleed = (pilot_mask > 0) & (~pos_protect) & weak_vote_or_logit & (sim_norm < 0.85 * fg_thresh) & margin_bleed_cond
                cand_bleed = ndi.binary_opening(raw_bleed, structure=np.ones((3, 3)))
                if np.sum(cand_bleed) >= max(self.min_island_area, int(0.02 * pilot_area)):
                    if np.sum(core_islands_mask & (~cand_bleed)) >= 0.30 * np.sum(core_islands_mask):
                        distractor_bleed = cand_bleed

            core_mask = (core_islands_mask & (~distractor_bleed)).astype(np.uint8)
            if np.sum(core_mask) == 0:
                self._last_committed_pos_pts = pos_points
                return _early_exit(baseline_box, 'exact_abstain_clean')

            core_bool = (core_mask > 0)
            if np.any(core_bool) and np.any(~core_bool):
                cur_core_purity = float(np.mean(sim_map_np[core_bool]) - np.mean(sim_map_np[~core_bool]))
                if margin_map_np is not None:
                    cur_core_purity += 0.5 * float(np.mean(margin_map_np[core_bool]))
                if cur_core_purity > self.temporal_core_score:
                    self.temporal_core_score = cur_core_purity
                    self.temporal_core_mask = core_mask.copy()

            suspect_mask = ((suspect_island_mask | distractor_bleed) & (~core_bool)).astype(np.uint8)

            if np.sum(suspect_mask) < self.min_island_area:
                margin_exp_cond = (margin_map_np < self.tau_margin + 0.01) if margin_map_np is not None else (sim_norm < 0.70 * fg_thresh)
                raw_exp_bleed = (pilot_mask > 0) & (~pos_protect) & ((vote_map <= 0.60) | (uncertainty_map >= 0.65)) & (sim_norm < 0.85 * fg_thresh) & margin_exp_cond
                if np.sum(raw_exp_bleed) >= max(self.min_island_area // 2, 8) and np.sum(core_islands_mask & (~raw_exp_bleed)) >= 0.80 * np.sum(core_islands_mask):
                    distractor_bleed = raw_exp_bleed
                    core_mask = (core_islands_mask & (~distractor_bleed)).astype(np.uint8)
                    core_bool = (core_mask > 0)
                    suspect_mask = ((suspect_island_mask | distractor_bleed) & (~core_bool)).astype(np.uint8)

            # Step 4: Exact Abstention on Clean Targets
            min_req_area = max(self.min_island_area // 2, 8)
            if np.sum(suspect_mask) < min_req_area:
                tag = 'exact_abstain_single_component' if len(core_labels) <= 1 else 'exact_abstain_clean'
                self._last_committed_pos_pts = pos_points
                return _early_exit(baseline_box, tag)

            # Step 4B: Prune False-Positive Prompts located in suspect leak zone or background margin
            leak_zone = (suspect_mask > 0)
            keep_pos_indices = []
            for idx_p, pt in enumerate(pos_points):
                px, py = _ci(pt[0], w_m - 1), _ci(pt[1], h_m - 1)
                if leak_zone[py, px]:
                    continue
                if margin_map_np is not None and margin_map_np[py, px] < self.tau_margin - 0.05 and not core_bool[py, px]:
                    continue
                keep_pos_indices.append(idx_p)

            if not keep_pos_indices:
                if np.any(core_bool):
                    best_idx = max(
                        range(len(pos_points)),
                        key=lambda idx_p: (
                            (10.0 if core_bool[_ci(pos_points[idx_p][1], h_m - 1), _ci(pos_points[idx_p][0], w_m - 1)] else 0.0)
                            + (margin_map_np[_ci(pos_points[idx_p][1], h_m - 1), _ci(pos_points[idx_p][0], w_m - 1)] if margin_map_np is not None else 0.0)
                        ),
                    )
                    keep_pos_indices = [best_idx]
                else:
                    keep_pos_indices = list(range(len(pos_points)))

            pruned_pos_points = pos_points[keep_pos_indices]
            self._last_atr_pos_pts = pruned_pos_points

            core_box_raw = _mask_to_box(core_mask)
            robust_core_box = _pad_box_xyxy(core_box_raw, h_m, w_m, pad_ratio=self.pad_box_ratio) if core_box_raw is not None else baseline_box

            _, _, emd_pilot_merged = self.rps.get_mask_scores(pilot_mask[None, ...], all_points, C, ref_masks_pool)
            base_pilot, _, _, sel_pilot, purity_pilot, raw_base_pilot = self._evaluate_candidate_il_score(
                tar_img_np, pilot_mask, pilot_merged_full, pilot_sam_score,
                sim_map_np=sim_map_np, margin_map_np=margin_map_np, emd_score=emd_pilot_merged
            )

            keep_sub = []
            if len(sub_masks) > 1:
                for idx_s in range(len(sub_masks)):
                    sm = sub_masks[idx_s] > 0
                    sm_area = float(np.sum(sm)) + 1e-6
                    if (float(np.sum(sm & (suspect_mask > 0))) / sm_area) < 0.25 and (float(np.sum(sm & core_bool)) / sm_area) > 0.25:
                        keep_sub.append(idx_s)

            steered_grad = self._compute_grad_from_logits(sub_logits[keep_sub], retain_graph=False) if 0 < len(keep_sub) < len(sub_masks) else None
            if steered_grad is None:
                steered_grad = self._compute_grad_from_logits(pilot_logits, retain_graph=False)

            sub_logits = sub_logits.detach()
            pilot_logits = pilot_logits.detach()
            del pilot_sub_pool

            best_cand = dict(
                mask=pilot_mask, box=baseline_box, logits_low=pilot_logits_low, merged_full=pilot_merged_full,
                neg_pts=None, pos_pts=pos_points, logits=pilot_logits, sam_score=pilot_sam_score, grad=steered_grad,
                tag='revert_to_baseline', base=base_pilot, sel_score=sel_pilot, purity=purity_pilot,
                emd=emd_pilot_merged, raw_base=raw_base_pilot,
            )

            def _try_commit_candidate(c_mask, c_box, c_logits_low, c_merged_full, c_neg_pts, c_logits, c_sam_score, c_grad, c_tag, c_pos_pts=None):
                nonlocal best_cand
                core_ref = (core_mask > 0)
                core_kept = float(np.sum((c_mask > 0) & core_ref)) / max(float(np.sum(core_ref)), 1.0)
                suspect_reduction = 1.0 - (float(np.sum((c_mask > 0) & (suspect_mask > 0))) / max(float(np.sum(suspect_mask > 0)), 1.0))

                if core_kept < self.retention_thresh or suspect_reduction < self.reduction_thresh:
                    return False

                for pt in cert_pts[:len(pos_points)]:
                    px, py = _ci(pt[0], w_m - 1), _ci(pt[1], h_m - 1)
                    if core_ref[py, px] and np.sum(c_mask[max(0, py - 2):min(h_m, py + 3), max(0, px - 2):min(w_m, px + 3)]) == 0:
                        return False

                _, _, emd_cand_merged = self.rps.get_mask_scores(c_mask[None, ...], all_points, C, ref_masks_pool)
                emd_tol = 0.025
                if emd_cand_merged < best_cand['emd'] - emd_tol:
                    return False

                c_base, _, _, c_sel, c_purity, c_raw_base = self._evaluate_candidate_il_score(
                    tar_img_np, c_mask, c_merged_full, c_sam_score,
                    sim_map_np=sim_map_np, margin_map_np=margin_map_np, emd_score=emd_cand_merged
                )
                c_comp = c_raw_base + 0.20 * c_purity + 0.15 * float(emd_cand_merged)
                best_comp = best_cand['raw_base'] + 0.20 * best_cand['purity'] + 0.15 * float(best_cand['emd'])

                if (
                    c_raw_base >= best_cand['raw_base'] - 1e-4
                    and emd_cand_merged >= best_cand['emd'] - 1e-3
                    and c_comp > best_comp + 1e-4
                    and c_purity >= best_cand['purity']
                ):
                    best_cand = dict(
                        mask=c_mask, box=c_box, logits_low=c_logits_low, merged_full=c_merged_full,
                        neg_pts=c_neg_pts, pos_pts=c_pos_pts if c_pos_pts is not None else pruned_pos_points,
                        logits=c_logits, sam_score=c_sam_score,
                        grad=c_grad if c_grad is not None else steered_grad, tag=c_tag,
                        base=c_base, sel_score=c_sel, purity=c_purity, emd=emd_cand_merged, raw_base=c_raw_base,
                    )
                    return True
                return False

            # Candidate 1: Topological Core Mask (`robust_box_lcc`)
            _try_commit_candidate(
                core_mask, robust_core_box, pilot_logits_low, pilot_merged_full,
                None, pilot_logits, pilot_sam_score, steered_grad, 'robust_box_lcc',
                c_pos_pts=pruned_pos_points
            )

            if self.repair_mode == 'robust_box_lcc':
                return (
                    best_cand['mask'], best_cand['box'], best_cand['logits_low'], best_cand['merged_full'],
                    best_cand['neg_pts'], best_cand['logits'], best_cand['sam_score'], best_cand['grad'], best_cand['tag'],
                    best_cand['base'], best_cand['sel_score']
                )

            def _commit_submask_subset(indices):
                sub_m = (sub_masks[indices].sum(0) > 0).astype(np.uint8)
                sub_lg = sub_logits[indices]
                low_np, full = self._merge_logits(sub_lg)
                sc = float(np.mean([sub_sam_scores[i] for i in indices])) if len(sub_sam_scores) == len(sub_masks) else pilot_sam_score
                _try_commit_candidate(
                    sub_m, robust_core_box, low_np, full,
                    None, sub_lg.detach(), sc, steered_grad, 'verified_submask_prune'
                )

            # Stage A1: Natural Sub-Mask Pruning
            if 0 < len(keep_sub) < len(sub_masks):
                _commit_submask_subset(keep_sub)

            # Stage A2: Median-IoU Sub-Mask Exploration
            if len(sub_sam_scores) == len(sub_masks) and len(sub_masks) > 1:
                cand_pool = keep_sub if keep_sub else list(range(len(sub_masks)))
                if len(cand_pool) > 1:
                    med_iou = float(np.median([sub_sam_scores[i] for i in cand_pool]))
                    top_iou_sub = [i for i in cand_pool if sub_sam_scores[i] >= med_iou]
                    if 0 < len(top_iou_sub) < len(sub_masks):
                        _commit_submask_subset(top_iou_sub)

            # Stage B: Adaptive Negative Clicks + Boxed & Box-Free SAM Verification
            edt_suspect = ndi.distance_transform_edt(suspect_mask > 0)
            inv_margin_norm = None
            if margin_map_np is not None:
                m_min, m_max = float(margin_map_np.min()), float(margin_map_np.max())
                inv_margin_norm = np.clip((m_max - margin_map_np) / (m_max - m_min + 1e-8), 0.0, 1.0)

            k_size = max(5, int(min(h_m, w_m) * 0.02) | 1)
            kernel_ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
            core_dilated = cv2.dilate(core_mask, kernel_ellipse, iterations=1) > 0
            fg_dilated = cv2.dilate((sim_norm >= fg_thresh).astype(np.uint8), kernel_ellipse, iterations=1) > 0
            exclusion_zone = core_dilated | fg_dilated | pos_protect

            neg_points_list = []
            islands = sorted(
                [lbl for lbl in suspect_labels if np.sum(labeled == lbl) >= self.min_island_area],
                key=lambda lbl: np.sum(labeled == lbl), reverse=True
            )
            for isl_lbl in islands:
                if len(neg_points_list) >= self.num_neg_prompts:
                    break
                isl_comp = (labeled == isl_lbl) & (~exclusion_zone)
                if np.sum(isl_comp) == 0:
                    isl_comp = (labeled == isl_lbl) & (~pos_protect)
                if np.sum(isl_comp) == 0:
                    continue
                anchor = _select_interior_anchor(isl_comp, edt_suspect, uncertainty_map, sim_norm, inv_margin_norm)
                if anchor is not None:
                    neg_points_list.append(anchor)

            if len(neg_points_list) < self.num_neg_prompts and np.any(distractor_bleed & (~exclusion_zone)):
                bleed_valid = distractor_bleed & (~exclusion_zone)
                if np.sum(bleed_valid) == 0:
                    bleed_valid = distractor_bleed & (~pos_protect)
                bleed_labeled, num_bleeds = ndi.label(bleed_valid, structure=eight_conn)
                bleed_regions = sorted(
                    [b_lbl for b_lbl in range(1, num_bleeds + 1) if np.sum(bleed_labeled == b_lbl) >= self.min_island_area],
                    key=lambda b_lbl: np.sum(bleed_labeled == b_lbl), reverse=True
                )
                for b_lbl in bleed_regions:
                    if len(neg_points_list) >= self.num_neg_prompts:
                        break
                    anchor = _select_interior_anchor(bleed_labeled == b_lbl, edt_suspect, uncertainty_map, sim_norm, inv_margin_norm)
                    if anchor is not None and not any(np.hypot(anchor[0] - p[0], anchor[1] - p[1]) < 16.0 for p in neg_points_list):
                        neg_points_list.append(anchor)

            if not neg_points_list and np.sum(suspect_mask) >= min_req_area:
                anchor = _select_interior_anchor(suspect_mask > 0, edt_suspect, uncertainty_map, sim_norm, inv_margin_norm)
                if anchor is not None:
                    neg_points_list.append(anchor)

            if neg_points_list:
                neg_points_arr = np.array(neg_points_list, dtype=np.float32)
                self._last_atr_neg_pts = neg_points_arr
                _, _, pruned_pos_cache = self.rps.sample_points(pruned_pos_points, neg_points=None)

                # Candidate B1 (Box-Constrained) & Candidate B2 (Box-Free)
                for force_box, cand_box, tag_b in (
                    (True, robust_core_box, 'verified_commit'),
                    (False, matched_box, 'verified_commit_nobox'),
                ):
                    san_np = _sanitize_lowres_logit(
                        pilot_logits_low, suspect_mask, self.input_size,
                        box_xyxy=robust_core_box if force_box else None,
                    )
                    san_in = torch.from_numpy(san_np)[None, None, ...].to(self.device)
                    v_mask, v_logits, v_logits_low, v_merged_full, v_sam_score, _, _, _, _ = self.mask_generation_raw(
                        tar_img_np, pruned_pos_points, cand_box, all_points, ref_masks_pool, C,
                        neg_points=neg_points_arr, mask_input=san_in, cached_pos_samples=pruned_pos_cache,
                        suspect_mask=suspect_mask, compute_grad=False, force_use_box=force_box
                    )
                    raw_b = _mask_to_box(v_mask > 0)
                    comm_b = _pad_box_xyxy(raw_b, h_m, w_m, pad_ratio=self.pad_box_ratio) if raw_b is not None else robust_core_box
                    _try_commit_candidate(
                        v_mask, comm_b, v_logits_low, v_merged_full,
                        neg_points_arr, v_logits, v_sam_score, steered_grad, tag_b,
                        c_pos_pts=pruned_pos_points
                    )

            final_neg_pts = best_cand['neg_pts'] if best_cand.get('neg_pts') is not None else getattr(self, '_last_atr_neg_pts', None)
            final_pos_pts = best_cand.get('pos_pts', getattr(self, '_last_atr_pos_pts', pos_points))
            self._last_committed_pos_pts = final_pos_pts
            return (
                best_cand['mask'], best_cand['box'], best_cand['logits_low'], best_cand['merged_full'],
                final_neg_pts, best_cand['logits'].detach() if torch.is_tensor(best_cand['logits']) else best_cand['logits'],
                best_cand['sam_score'], best_cand['grad'], best_cand['tag'], best_cand['base'], best_cand['sel_score'],
            )

    def predict(self, nested, idx, benchmark=None, fold=None, args=None, obj_name=None, gt_mask=None):
        """Runs one step of Matcher inference with the Verify-And-Rectify (VAR) framework."""
        if getattr(args, 'per_episode_seed', False) and nested == 0:
            ep_seed = args.seed * 100003 + idx
            random.seed(ep_seed)
            np.random.seed(ep_seed % (2**32 - 1))
            torch.manual_seed(ep_seed)
            torch.cuda.manual_seed_all(ep_seed)

        with torch.no_grad():
            if self.clean_query_features is not None:
                self.generator.predictor.features = self.clean_query_features.detach().clone()

        if nested == 0:
            self.ref_feats, self.tar_feat = self.extract_img_feats()
            self.grad_map = None
            tar_tokens_used = self.tar_feat
        else:
            delta = self._map_sam_grad_to_dino(self.grad_map)
            tar_tokens_used = (self.tar_feat + delta) if delta is not None else self.tar_feat

        all_points, matched_box, _, C, _ = self.patch_level_matching(ref_feats=self.ref_feats, tar_feat=tar_tokens_used)
        points = self.clustering(all_points) if not self.use_points_or_centers else all_points

        with _preserve_rng_state():
            sim_map_np = compute_query_similarity_map(
                ref_feats=self.ref_feats, tar_tokens=tar_tokens_used, ref_masks_pool=self.ref_masks_pool,
                feat_size=self.encoder_feat_size, input_size=self.input_size
            ).detach().cpu().numpy()

            tokens_norm = F.normalize(tar_tokens_used, dim=-1, p=2)
            s_pos_feat_dino = (self.target_fg_prototype @ tokens_norm.t()).view(1, 1, self.encoder_feat_size, self.encoder_feat_size)
            tar_feat_bchw = tokens_norm.permute(1, 0).contiguous().view(1, self.encoder.embed_dim, self.encoder_feat_size, self.encoder_feat_size)
            q_bg_modes = extract_query_background_modes(
                cur_feat_bchw=tar_feat_bchw, s_pos_feat=s_pos_feat_dino,
                num_bg=getattr(args, 'num_bg_modes', 3), bg_quantile=getattr(args, 'bg_quantile', 0.20),
                input_size=self.input_size
            )
            active_bg_modes = q_bg_modes + self.support_bg_modes

            _, m_sc_2d = compute_contrastive_margin_dino(
                self.target_fg_prototype, active_bg_modes, tar_tokens_used,
                self.encoder_feat_size, self.input_size,
                ref_feats=self.ref_feats, ref_masks_pool=self.ref_masks_pool
            )
            margin_map_np = m_sc_2d.detach().cpu().numpy()

        self.set_rps()
        (
            repair_mask, _, _, natural_merged_full, neg_points_arr,
            logits_active, sam_score_active, grad_active, repair_tag, cached_base, cached_sel_score
        ) = self.audit_and_repair(
            self.tar_img_np, points, all_points, self.ref_masks_pool, C, sim_map_np, margin_map_np,
            matched_box=matched_box, gt_mask=gt_mask, explore_step=nested
        )

        eta, gamma = self.eta, self.gamma
        noise_std = np.sqrt(max(0.0, gamma))
        if grad_active is not None:
            g_std = grad_active.std().clamp_min(1e-6)
            v = torch.clamp((grad_active / g_std) * 0.05, min=-0.1, max=0.1).detach()
            step = eta * v + 0.25 * np.sqrt(2 * eta) * noise_std * torch.randn_like(grad_active)
        else:
            feat_ref = self.clean_query_features
            step = 0.25 * np.sqrt(2 * eta) * noise_std * torch.randn_like(feat_ref) if feat_ref is not None else None

        if step is not None:
            self.grad_map = step.detach() if self.grad_map is None else (0.7 * self.grad_map + step).detach()

        merged_np = (repair_mask > 0).astype(np.uint8)
        with _preserve_rng_state():
            if cached_base is not None and cached_sel_score is not None:
                base, sel_score = cached_base, cached_sel_score
                margin = _mask_margin_from_logit(natural_merged_full, merged_np)
            else:
                _, _, emd_final = self.rps.get_mask_scores(merged_np[None, ...], all_points, C, self.ref_masks_pool)
                base, sam_score_active, margin, sel_score, _, _ = self._evaluate_candidate_il_score(
                    self.tar_img_np, merged_np, natural_merged_full, sam_score_active,
                    sim_map_np=sim_map_np, margin_map_np=margin_map_np, emd_score=emd_final
                )

        meta = dict(
            base=base, margin=margin, sam_score=sam_score_active, sel_score=sel_score,
            iter=nested, pred_mask_np=merged_np, repair_tag=repair_tag,
            points_pos=getattr(self, '_last_committed_pos_pts', points),
            points_pos_before=points,
            points_neg=neg_points_arr,
            before_mask=getattr(self, '_last_before_repair_mask', merged_np)
        )

        if hasattr(self.generator, 'predictor') and getattr(self.generator.predictor, 'features', None) is not None:
            self.generator.predictor.features = self.generator.predictor.features.detach()
        del logits_active, grad_active

        return torch.tensor(merged_np[None, ...], device=self.device, dtype=torch.float32).detach(), meta

    def clear(self):
        if hasattr(self.generator, 'predictor'):
            if hasattr(self.generator.predictor, 'reset_image'):
                try:
                    self.generator.predictor.reset_image()
                except Exception:
                    pass
            if hasattr(self.generator.predictor, 'features'):
                self.generator.predictor.features = None
        self._reset_state()
        torch.cuda.empty_cache()


def build_matcher_var(args):
    """Builds Matcher with Verify-And-Rectify (VAR) framework."""
    dinov2_kwargs = dict(
        img_size=518, patch_size=14, init_values=1e-5, ffn_layer='mlp',
        block_chunks=0, qkv_bias=True, proj_bias=True, ffn_bias=True,
    )
    dinov2 = vits.__dict__[args.dinov2_size](**dinov2_kwargs)
    dinov2_utils.load_pretrained_weights(dinov2, args.dinov2_weights, "teacher")
    dinov2.eval().to(device=args.device)
    for param in dinov2.parameters():
        param.requires_grad_(False)

    sam = sam_model_registry[args.sam_size](checkpoint=args.sam_weights).to(device=args.device)
    sam.eval()
    for param in sam.parameters():
        param.requires_grad_(False)

    generator = SamAutomaticMaskGenerator(
        sam,
        points_per_side=args.points_per_side,
        points_per_batch=getattr(args, 'points_per_batch', 32),
        pred_iou_thresh=args.pred_iou_thresh,
        stability_score_thresh=args.stability_score_thresh,
        stability_score_offset=1.0,
        sel_stability_score_thresh=args.sel_stability_score_thresh,
        sel_pred_iou_thresh=args.iou_filter,
        box_nms_thresh=args.box_nms_thresh,
        sel_output_layer=args.output_layer,
        output_layer=args.dense_multimask_output,
        dense_pred=args.use_dense_mask,
        multimask_output=args.dense_multimask_output > 0,
        sel_multimask_output=args.multimask_output > 0,
    )

    score_filter_cfg = {
        "emd": args.emd_filter,
        "purity": args.purity_filter,
        "coverage": args.coverage_filter,
        "score_filter": args.use_score_filter,
        "score": args.deep_score_filter,
        "score_norm": args.deep_score_norm_filter,
        "topk_scores_threshold": args.topk_scores_threshold,
    }

    matcher = Matcher_VAR(
        encoder=dinov2,
        generator=generator,
        num_centers=args.num_centers,
        use_box=args.use_box,
        use_points_or_centers=args.use_points_or_centers,
        sample_range=args.sample_range,
        max_sample_iterations=args.max_sample_iterations,
        alpha=args.alpha,
        beta=args.beta,
        exp=args.exp,
        score_filter_cfg=score_filter_cfg,
        num_merging_mask=args.num_merging_mask,
        device=args.device,
        eta=args.eta,
        gamma=args.gamma,
        il_metric=getattr(args, 'il_metric', getattr(args, 'il-metric', 'cos')),
        il_alpha=getattr(args, 'score_alpha', 0.0),
        il_beta=getattr(args, 'score_beta', 0.0),
        repair_mode=args.repair_mode,
        num_bg_modes=args.num_bg_modes,
        tau_fg=args.tau_fg,
        tau_margin=args.tau_margin,
        tau_abstain=args.tau_abstain,
        num_neg_prompts=args.num_neg_prompts,
        min_island_area=args.min_island_area,
        retention_thresh=args.retention_thresh,
        reduction_thresh=args.reduction_thresh,
        bg_quantile=args.bg_quantile,
        pad_box_ratio=args.pad_box_ratio,
        pure_base=getattr(args, 'pure_base', 1) > 0,
    )
    matcher.max_matched_points = int(getattr(args, 'max_matched_points', 0))
    matcher.native_sampling = int(getattr(args, 'native_sampling', 0)) > 0
    return matcher


COCO_CAT_NAMES = (
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic_light',
    'fire_hydrant', 'stop_sign', 'parking_meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
    'skis', 'snowboard', 'sports_ball', 'kite', 'baseball_bat', 'baseball_glove', 'skateboard', 'surfboard',
    'tennis_racket', 'bottle', 'wine_glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot_dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
    'potted_plant', 'bed', 'dining_table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell_phone',
    'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy_bear',
    'hair_drier', 'toothbrush',
)


# =========================================================================
# Testing & Evaluation Loop
# =========================================================================
def test(matcher, dataloader, logger, args=None):
    utils.fix_randseed(args.seed)
    average_meter_list = [AverageMeter(dataloader.dataset) for _ in range(args.nested)]

    total_mious, per_sample_best_iters, all_tags = {}, {}, {}
    baseline0_mious, mean_after0_list, oracle_after0_list = [], [], []

    alpha_list = _parse_float_list(args.alpha_list, args.score_alpha)
    beta_list = _parse_float_list(args.beta_list, args.score_beta)
    grid = [(a, b) for a in alpha_list for b in beta_list] or [(args.score_alpha, args.score_beta)]
    K = len(grid)

    matcher.il_alpha = float(grid[0][0])
    matcher.il_beta = float(grid[0][1])

    il_mious_grid = [[] for _ in range(K)]
    il_iters_grid = [[] for _ in range(K)]

    logger.info(f"\n[Execution Mode: VAR (Mode: {args.repair_mode}, Max Neg Prompts: {args.num_neg_prompts}, RetThresh: {args.retention_thresh}, Pure Base: {getattr(args, 'pure_base', 1) > 0})]")
    for i, (a, b) in enumerate(grid, start=1):
        logger.info(f"  Selection VAR-{i}: alpha={a}, beta={b}")

    target_class_ids = _parse_int_set(getattr(args, 'class_ids', ''))
    if getattr(args, 'class_ids', ''):
        logger.info(f"Filtering {len(target_class_ids)} target class IDs: {sorted(target_class_ids)}")

    target_episode_ids = _parse_int_set(getattr(args, 'episode_ids', ''))
    if getattr(args, 'episode_ids', ''):
        logger.info(f"Filtering {len(target_episode_ids)} target episode IDs: {sorted(target_episode_ids)}")

    class_episode_count = {}

    if target_episode_ids:
        from torch.utils.data._utils.collate import default_collate
        episode_iter = [
            (ep_id, default_collate([dataloader.dataset[ep_id]]))
            for ep_id in sorted(target_episode_ids)
            if 0 <= ep_id < len(dataloader.dataset)
        ]
    else:
        episode_iter = enumerate(tqdm(dataloader, total=len(dataloader)))

    for idx, batch in episode_iter:
        if hasattr(args, 'num_shards') and args.num_shards > 1 and (idx % args.num_shards != args.shard_id):
            continue

        class_id = batch['class_id'].item() if isinstance(batch['class_id'], torch.Tensor) else int(batch['class_id'])
        if target_class_ids and class_id not in target_class_ids:
            continue
        if getattr(args, 'max_episodes_per_class', -1) > 0:
            count = class_episode_count.get(class_id, 0)
            if count >= args.max_episodes_per_class:
                continue
            class_episode_count[class_id] = count + 1

        batch = utils.to_cuda(batch, args.device)
        query_img, query_mask, support_imgs, support_masks = (
            batch['query_img'], batch['query_mask'], batch['support_imgs'], batch['support_masks']
        )
        class_name = ""
        if args.benchmark == 'coco':
            if 0 <= class_id < len(COCO_CAT_NAMES):
                class_name = COCO_CAT_NAMES[class_id]
        elif args.benchmark == 'pascal_part' and hasattr(dataloader.dataset, 'cat_part_name'):
            if 0 <= class_id < len(dataloader.dataset.cat_part_name):
                class_name = dataloader.dataset.cat_part_name[class_id].replace('+', '_')
        elif args.benchmark == 'paco_part':
            class_name = f"class_{class_id}"
        elif 'class_name' in batch:
            class_name = batch['class_name'][0] if isinstance(batch['class_name'], (list, tuple)) else str(batch['class_name'])
        elif 'query_name' in batch:
            q_name = batch['query_name'][0] if isinstance(batch['query_name'], (list, tuple)) else str(batch['query_name'])
            try:
                class_name = q_name.split('/')[-2]
            except Exception:
                class_name = ""
        elif hasattr(dataloader.dataset, 'categories') and 0 <= class_id < len(dataloader.dataset.categories):
            class_name = dataloader.dataset.categories[class_id]

        obj_name = f"{class_id}_{class_name}_ep{idx}" if class_name else f"{idx}_class-{class_id}"

        matcher.set_reference(support_imgs, support_masks)
        matcher.set_target(query_img)

        miou_per_iter, metas_per_iter, tag_list = [], [], []
        gt_qmask = (query_mask.squeeze().detach().cpu().numpy() > 0).astype(np.uint8)

        gt_qmask = (query_mask.squeeze().detach().cpu().numpy() > 0).astype(np.uint8)

        for t in range(args.nested):
            pred = matcher.predict(t, idx, args.benchmark, args.fold, args, obj_name=obj_name, gt_mask=gt_qmask)
            pred_mask, meta = pred if isinstance(pred, tuple) else (pred, {})

            assert pred_mask.size() == batch['query_mask'].size(), f'pred {pred_mask.size()} ori {batch["query_mask"].size()}'
            area_inter, area_union = Evaluator.classify_prediction(pred_mask.clone(), batch)
            average_meter_list[t].update(area_inter, area_union, batch['class_id'], loss=None)

            miou_per_iter.append((area_inter.float() / (area_union.float().clamp_min(1e-10))).mean().item())
            metas_per_iter.append((float(meta.get('base', 0.0)), float(meta.get('sam_score', 0.0)), float(meta.get('margin', 0.0))))
            tag_list.append(meta.get('repair_tag', 'unknown'))
            average_meter_list[t].write_process(idx, len(dataloader), epoch=-1, write_batch_idx=100, nested=t + 1)

        all_tags[obj_name] = tag_list
        total_mious[obj_name] = miou_per_iter

        if len(miou_per_iter) >= 1:
            baseline0_mious.append(miou_per_iter[0])
        if len(miou_per_iter) > 1:
            mean_after0_list.append(sum(miou_per_iter[1:]) / (len(miou_per_iter) - 1))
            oracle_after0_list.append(max(miou_per_iter))

        best_iters_this_sample = []
        for k, (alpha, beta) in enumerate(grid):
            best_score, best_iter = -1e9, 0
            for t, (base, sam_score, margin) in enumerate(metas_per_iter):
                sel_score = base + alpha * sam_score + beta * margin
                if sel_score > best_score:
                    best_score, best_iter = sel_score, t
            best_iters_this_sample.append(best_iter)
            il_mious_grid[k].append(miou_per_iter[best_iter])
            il_iters_grid[k].append(best_iter)

        per_sample_best_iters[obj_name] = best_iters_this_sample

        matcher.clear()

        if getattr(args, 'max_episodes_per_class', -1) > 0:
            classes_to_check = target_class_ids if target_class_ids else set(getattr(dataloader.dataset, 'class_ids', []))
            if classes_to_check and all(class_episode_count.get(c, 0) >= args.max_episodes_per_class for c in classes_to_check):
                logger.info(f"All {len(classes_to_check)} classes reached max_episodes_per_class={args.max_episodes_per_class}. Done.")
                break

        if idx % 100 == 0:
            logger.info(f"\n[{idx}/{len(dataloader)}]")
            logger.info(f"  (1) Baseline@0    : {_safe_mean(baseline0_mious):.4f}")
            logger.info(f"  (2) Mean(1..T)    : {_safe_mean(mean_after0_list):.4f}")
            logger.info(f"  (3) Oracle(0..T)  : {_safe_mean(oracle_after0_list):.4f}")
            for i in range(K):
                logger.info(f"  (4) VAR-{i+1}         : {_safe_mean(il_mious_grid[i]):.4f} | Avg iter {_safe_mean(il_iters_grid[i]):.2f}")

    for t in range(args.nested):
        average_meter_list[t].write_result('Test', 0)

    result_list = [average_meter_list[i].compute_iou() for i in range(args.nested)]
    csv_payload = dict(
        total_mious=total_mious,
        per_sample_best_iters=per_sample_best_iters,
        grid=grid,
        il_mious_grid=il_mious_grid,
        il_iters_grid=il_iters_grid,
        VAR_mious_grid=il_mious_grid,
        VAR_iters_grid=il_iters_grid,
        baseline0_mious=baseline0_mious,
        mean_after0_list=mean_after0_list,
        oracle_after0_list=oracle_after0_list,
        all_tags=all_tags,
    )
    return result_list, csv_payload


# =========================================================================
# Unit Tests Suite
# =========================================================================
def run_var_unit_tests():
    print("\n" + "=" * 65)
    print("RUNNING VAR VERIFICATION UNIT TESTS (MATCHER)")
    print("=" * 65)

    torch.manual_seed(42)
    np.random.seed(42)
    C, h, w = 64, 37, 37

    q_bg = extract_query_background_modes(torch.randn(1, C, h, w), torch.randn(1, 1, h, w), num_bg=3, bg_quantile=0.20, input_size=(518, 518))
    assert len(q_bg) == 3 and all(qb.shape == (1, C) and torch.isclose(qb.norm(), torch.tensor(1.0), atol=1e-5) for qb in q_bg)
    print("  [PASS] Test 1: Query background modes extraction verified (3 unit modes).")

    raw_box = np.array([20, 30, 100, 150])
    padded = _pad_box_xyxy(raw_box, 518, 518, pad_ratio=0.10)
    assert padded[0] <= raw_box[0] and padded[1] <= raw_box[1] and padded[2] >= raw_box[2] and padded[3] >= raw_box[3]
    assert _pad_box_xyxy(None, 518, 518) is None and np.all(_pad_box_xyxy(raw_box, 518, 518, pad_ratio=0.0) == raw_box)
    print("  [PASS] Test 2 & 3: Soft box padding and boundary safety verified.")

    dummy_low = np.ones((256, 256), dtype=np.float32) * 3.0
    suspect_full = np.zeros((518, 518), dtype=np.uint8)
    suspect_full[400:500, 400:500] = 1
    sanitized = _sanitize_lowres_logit(dummy_low, suspect_full, (518, 518), box_xyxy=np.array([10, 10, 200, 200]))
    assert sanitized[220, 220] <= -6.0 and sanitized[20, 20] > 0.0
    print("  [PASS] Test 4: Low-res 256x256 logit sanitization verified.")

    sampler = RobustPromptSampler_ATR(encoder_feat_size=37, sample_range=(4, 6), max_iterations=10)
    pts = np.random.randint(0, 500, size=(12, 2))
    s1, _, cache = sampler.sample_points(pts, neg_points=None)
    s2, _, _ = sampler.sample_points(pts, neg_points=np.array([[450, 450]]), cached_pos_samples=cache)
    assert all(np.array_equal(b1, b2[:, :-1, :]) for b1, b2 in zip(s1, s2))
    print("  [PASS] Test 5: Deterministic positive subset caching verified (zero RNG drift).")

    class MockPredictor:
        def __init__(self):
            self.features = torch.randn(1, 256, 64, 64, requires_grad=True)
    class MockGenerator:
        def __init__(self):
            self.predictor = MockPredictor()
    class MockMatcher:
        def __init__(self):
            self.generator = MockGenerator()
        _compute_grad_from_logits = Matcher_VAR._compute_grad_from_logits

    mm = MockMatcher()
    g = mm._compute_grad_from_logits((mm.generator.predictor.features * 2.0).sum(dim=1, keepdim=True), retain_graph=False)
    assert g is not None and g.shape == mm.generator.predictor.features.shape
    print("  [PASS] Test 6: Zero-retention autograd graph freeing & exact feature gradient extraction verified.")

    mask_518 = np.zeros((1, 518, 518), dtype=bool)
    mask_518[0, 140:280, 140:280] = True
    matched_pts = np.array([[150, 150], [180, 180], [210, 210], [250, 250]], dtype=np.int64)
    dummy_ref_pool = torch.zeros(37 * 37, dtype=torch.float32)
    dummy_ref_pool[:20] = 1.0
    pur_t, cov_t, _ = sampler.get_mask_scores(
        masks=mask_518, all_points=matched_pts,
        emd_cost=torch.ones((37 * 37, 37 * 37), dtype=torch.float32) * 0.2, ref_masks_pool=dummy_ref_pool
    )
    assert float(pur_t.item()) > 0.02 and np.isclose(float(cov_t.item()), 1.0, atol=1e-4)
    print(f"  [PASS] Test 7: 37x37 patch-grid purity verified (purity={pur_t.item():.4f}, coverage={cov_t.item():.4f}).")

    target_proto = F.normalize(torch.randn(1, C), dim=-1, p=2)
    tar_tokens = F.normalize(torch.randn(h * w, C), dim=-1, p=2)
    s_pos_2d, m_sc_2d = compute_contrastive_margin_dino(
        target_feat=target_proto, bg_modes=q_bg, tar_tokens=tar_tokens,
        feat_size=h, input_size=(518, 518), ref_feats=tar_tokens, ref_masks_pool=dummy_ref_pool
    )
    assert s_pos_2d.shape == (518, 518) and m_sc_2d.shape == (518, 518)
    print("  [PASS] Test 8: Contrastive Margin in DINOv2 verified.")

    print("\n" + "=" * 65)
    print("ALL VAR VERIFICATION UNIT TESTS PASSED SUCCESSFULLY!")
    print("=" * 65 + "\n")


# =========================================================================
# Main Entry Point
# =========================================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='VAR: Verify-And-Rectify Test-Time Prompt Refinement for Matcher')

    parser.add_argument('--datapath', type=str, default='../data')
    parser.add_argument('--benchmark', type=str, default='coco',
                        choices=['fss', 'coco', 'pascal', 'lvis', 'paco_part', 'pascal_part', 'dis'])
    parser.add_argument('--bsz', type=int, default=1)
    parser.add_argument('--nworker', type=int, default=0)
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--nshot', type=int, default=1)
    parser.add_argument('--img-size', type=int, default=518)
    parser.add_argument('--use_original_imgsize', action='store_true')
    parser.add_argument('--num_shards', type=int, default=1, help='sample-wise sharding: total number of shards')
    parser.add_argument('--shard_id', type=int, default=0, help='sample-wise sharding: this process shard index [0, num_shards)')
    parser.add_argument('--log-root', type=str, default='', help='Output directory (overrides auto-generated path if set)')
    parser.add_argument('--eta', type=float, default=1e-3)
    parser.add_argument('--gamma', type=float, default=1e-1)
    parser.add_argument('--seed', type=int, default=42)

    parser.add_argument('--dinov2-size', type=str, default="vit_large")
    parser.add_argument('--sam-size', type=str, default="vit_h")
    parser.add_argument('--dinov2-weights', type=str, default="../weights/dinov2_vitl14_pretrain.pth")
    parser.add_argument('--sam-weights', type=str, default="../weights/sam_vit_h_4b8939.pth")
    parser.add_argument('--device', type=str, default='0')
    parser.add_argument('--targets', metavar='N', type=int, nargs='+', help='a list of integers')
    parser.add_argument('--points_per_side', type=int, default=64)
    parser.add_argument('--points_per_batch', type=int, default=32)
    parser.add_argument('--pred_iou_thresh', type=float, default=0.88)
    parser.add_argument('--sel_stability_score_thresh', type=float, default=0.0)
    parser.add_argument('--stability_score_thresh', type=float, default=0.95)
    parser.add_argument('--iou_filter', type=float, default=0.0)
    parser.add_argument('--box_nms_thresh', type=float, default=1.0)
    parser.add_argument('--output_layer', type=int, default=3)
    parser.add_argument('--dense_multimask_output', type=int, default=0)
    parser.add_argument('--use_dense_mask', type=int, default=0)
    parser.add_argument('--multimask_output', type=int, default=0)

    parser.add_argument('--num_centers', type=int, default=8, help='K centers for kmeans')
    parser.add_argument('--use_box', action='store_true', help='use box as an extra prompt for sam')
    parser.add_argument('--use_points_or_centers', action='store_true', help='points:T, center: F')
    parser.add_argument('--sample-range', type=str, default="(4,6)", help='sample points number range')
    parser.add_argument('--points_num', type=int, default=None, help='Number of prompt points (maps to sample-range)')
    parser.add_argument('--max_sample_iterations', type=int, default=30)
    parser.add_argument('--alpha', type=float, default=1.)
    parser.add_argument('--beta', type=float, default=0.)
    parser.add_argument('--exp', type=float, default=0.)
    parser.add_argument('--emd_filter', type=float, default=0.0)
    parser.add_argument('--purity_filter', type=float, default=0.0)
    parser.add_argument('--coverage_filter', type=float, default=0.0)
    parser.add_argument('--use_score_filter', action='store_true')
    parser.add_argument('--deep_score_norm_filter', type=float, default=0.1)
    parser.add_argument('--deep_score_filter', type=float, default=0.33)
    parser.add_argument('--topk_scores_threshold', type=float, default=0.7)
    parser.add_argument('--num_merging_mask', type=int, default=10)
    parser.add_argument('--nested', type=int, default=10)

    parser.add_argument('--score_alpha', type=float, default=0.0)
    parser.add_argument('--score_beta',  type=float, default=0.0)
    parser.add_argument('--alpha_list',  type=str, default="0.0")
    parser.add_argument('--beta_list',   type=str, default="0.0")
    parser.add_argument('--il-metric',   type=str, default='cos', choices=['cos', 'kl'])
    parser.add_argument('--il-report',   action='store_true')

    parser.add_argument('--repair_mode', type=str, default='audit_full',
                        choices=['none', 'robust_box_lcc', 'audit_click', 'audit_full', 'oracle_box'])
    parser.add_argument('--num_bg_modes', type=int, default=3)
    parser.add_argument('--tau_fg', type=float, default=0.25)
    parser.add_argument('--tau_margin', type=float, default=0.0)
    parser.add_argument('--tau_abstain', type=float, default=0.15)
    parser.add_argument('--lambda_risk', type=float, default=0.20)
    parser.add_argument('--min_point_dist', type=float, default=16.0)
    parser.add_argument('--num_neg_prompts', type=int, default=2)
    parser.add_argument('--min_island_area', type=int, default=32)
    parser.add_argument('--retention_thresh', type=float, default=0.85)
    parser.add_argument('--reduction_thresh', type=float, default=0.20)
    parser.add_argument('--bg_quantile', type=float, default=0.20)
    parser.add_argument('--pad_box_ratio', type=float, default=0.08)
    parser.add_argument('--pure_base', type=int, default=1, choices=[0, 1],
                        help='1: Pure DINO global cosine similarity for mask selection, 0: composite base (token purity + emd)')
    parser.add_argument('--native_sampling', type=int, default=0, choices=[0, 1],
                        help='1: exact original Matcher prompt sampling (max_sample_iterations per k) + full EMD. Slower but restores native Baseline quality.')
    parser.add_argument('--per_episode_seed', action='store_true', default=False)
    parser.add_argument('--max_matched_points', type=int, default=0,
                        help='Multi-shot only: cap Hungarian-matched points (0 = off, author behaviour)')
    parser.add_argument('--run_unit_tests', action='store_true', default=False)
    parser.add_argument('--outdir', type=str, default='')

    parser.add_argument('--class_ids', type=str, default='',
                        help='Comma-separated list of class IDs to process (e.g. 838,786,980...)')
    parser.add_argument('--episode_ids', type=str, default='',
                        help='Comma-separated list of episode indices (batch_idx) to process (e.g. 115)')
    parser.add_argument('--max_episodes_per_class', type=int, default=-1,
                        help='Maximum episodes to process per target class (-1 for all)')

    args = parser.parse_args()

    if args.run_unit_tests:
        run_var_unit_tests()
        sys.exit(0)

    if FSSDataset is None or sam_model_registry is None:
        raise ImportError(f"Full repository dependencies required for benchmark execution. Details: {import_error_msg}")

    args.sample_range = (max(1, args.points_num - 1), args.points_num + 1) if args.points_num is not None else ast.literal_eval(args.sample_range)

    if args.log_root:
        args.outdir = args.log_root
    elif not args.outdir:
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        args.outdir = os.path.join('./save', args.benchmark, f"fold:{args.fold}-{ts}-eta{args.eta}-gamma{args.gamma}")
    os.makedirs(args.outdir, exist_ok=True)

    Logger.initialize(args, root=args.outdir)

    dev = str(args.device).strip().lower()
    device = dev if (dev == 'cpu' or dev.startswith('cuda')) else f"cuda:{dev}"
    args.device = device if (torch.cuda.is_available() and device != 'cpu') else 'cpu'
    Logger.info(f'# using {args.device} available GPUs: {torch.cuda.device_count()}')

    matcher = build_matcher_var(args)
    Evaluator.initialize()
    FSSDataset.initialize(img_size=args.img_size, datapath=args.datapath, use_original_imgsize=args.use_original_imgsize)
    dataloader_test = FSSDataset.build_dataloader(args.benchmark, args.bsz, args.nworker, args.fold, 'test', args.nshot)

    result_list, csv_payload = test(matcher, dataloader_test, Logger, args=args)

    csv_dir = os.path.join(args.outdir, f'{args.fold}/csvs')
    root_csv_dir = os.path.join(args.outdir, 'csvs')
    os.makedirs(csv_dir, exist_ok=True)
    os.makedirs(root_csv_dir, exist_ok=True)

    def _save_csv_both(df, filename):
        path = os.path.join(csv_dir, filename)
        df.to_csv(path, index=False)
        df.to_csv(os.path.join(root_csv_dir, filename), index=False)
        Logger.info(f"Saved: {path}")

    df_miou = pd.DataFrame.from_dict(csv_payload['total_mious'], orient='index')
    df_miou.index.name = 'obj_name'
    df_miou.columns = [f'iter_{i}' for i in range(df_miou.shape[1])]
    _save_csv_both(df_miou.reset_index(), 'miou_per_iter.csv')

    per_sample_best_iters = csv_payload['per_sample_best_iters']
    grid = csv_payload['grid']
    K = len(grid)
    if per_sample_best_iters:
        col_names = [f'VAR_{i+1}_best_iter' for i in range(K)]
        rows = [
            {'obj_name': obj, **{col_names[i]: (bests[i] if i < len(bests) else -1) for i in range(K)}}
            for obj, bests in per_sample_best_iters.items()
        ]
        _save_csv_both(pd.DataFrame(rows, columns=['obj_name'] + col_names), 'best_iters_grid.csv')

    all_tags = csv_payload.get('all_tags', {})
    if all_tags:
        df_tag = pd.DataFrame.from_dict(all_tags, orient='index')
        df_tag.columns = [f'iter_{i}' for i in range(df_tag.shape[1])]
        df_tag.index.name = 'obj_name'
        _save_csv_both(df_tag.reset_index(), 'var_tags.csv')
        counts = pd.Series(df_tag.values.ravel()).value_counts()
        Logger.info("\n--- VAR decisions over all iterations ---")
        for k, v in counts.items():
            Logger.info(f"  {k:<32}: {v:6d} ({v / counts.sum() * 100:5.1f}%)")

    il_mious_grid = csv_payload.get('VAR_mious_grid', csv_payload.get('il_mious_grid', []))
    il_iters_grid = csv_payload.get('VAR_iters_grid', csv_payload.get('il_iters_grid', []))

    Logger.info(f"\n--- Final Results (seed:{args.seed})---")
    Logger.info(f"1) Baseline (no refinement, iter 0): Avg mIoU = {_safe_mean(csv_payload['baseline0_mious']):.4f}")
    Logger.info(f"2) Avg of per-sample mean mIoU over iters 1..T: {_safe_mean(csv_payload['mean_after0_list']):.4f}")
    Logger.info(f"3) Oracle (best over iters 0..T): Avg mIoU = {_safe_mean(csv_payload['oracle_after0_list']):.4f}")
    for i, (a, b) in enumerate(grid):
        miou_avg, iter_avg = _safe_mean(il_mious_grid[i]), _safe_mean(il_iters_grid[i])
        Logger.info(f"4-{i+1}) VAR (alpha={a}, beta={b}): Avg mIoU = {miou_avg:.4f} | Avg stop iter = {iter_avg:.2f} (0-based), {iter_avg+1:.2f} (1-based)")