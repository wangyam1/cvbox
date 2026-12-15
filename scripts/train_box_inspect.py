"""Train BoxInspectNet (MobileNetV3-Small + Physics Prior Gated Fusion + CORAL + Heatmap),
run controlled same-backbone ablations, calibrate fusion on val, and export release ONNX.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from sklearn.metrics import cohen_kappa_score, f1_score, precision_recall_fscore_support, roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from backend.box_inspect_net import BoxInspectNet, BoxInspectOnnxWrapper, DEFECT_NAMES
from backend.vision_priors import (
    INSPECT_SIZE,
    compute_prior_maps,
    crop_parcel_square,
    normalize_rgb,
    project_mask_to_square,
)
from scripts.synth_defects import synthesize_box_collapse, synthesize_shadow_decoy, synthesize_wet_stain

ROOT = Path(__file__).resolve().parents[1]
ANN_DIR = ROOT / "data" / "annotations-v2"


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))


def _boxes_to_mask(boxes: list[dict], h: int, w: int, filter_type: str | None = None) -> np.ndarray:
    mask = np.zeros((h, w), dtype=bool)
    for b in boxes or []:
        if not isinstance(b, dict):
            continue
        if filter_type and b.get("type") != filter_type:
            continue
        bb = b.get("bbox")
        if not isinstance(bb, (list, tuple)) or len(bb) != 4 or not all(isinstance(v, (int, float)) for v in bb):
            continue
        x1, y1, x2, y2 = bb
        px1, py1 = int(round(x1 * w / 1000.0)), int(round(y1 * h / 1000.0))
        px2, py2 = int(round(x2 * w / 1000.0)), int(round(y2 * h / 1000.0))
        px1, py1 = max(0, px1), max(0, py1)
        px2, py2 = min(w, px2), min(h, py2)
        if px2 > px1 and py2 > py1:
            # Elliptical soft fill inside box so corners don't over-activate background
            cx, cy = (px1 + px2) // 2, (py1 + py2) // 2
            rx, ry = max(2, int((px2 - px1) * 0.48)), max(2, int((py2 - py1) * 0.48))
            tmp = np.zeros((h, w), dtype=np.uint8)
            cv2.ellipse(tmp, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
            mask |= tmp > 0
    return mask


def _poly_file_to_masks(label_path: Path, h: int, w: int, *, swap_dp: bool = False) -> tuple[np.ndarray | None, np.ndarray | None]:
    parcel = np.zeros((h, w), dtype=bool)
    damage = np.zeros((h, w), dtype=bool)
    has_p = has_d = False
    if not label_path.is_file():
        return None, None
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 7:
            continue
        cid = int(parts[0])
        vals = [float(x) for x in parts[1:]]
        xs = np.array(vals[0::2]) * w
        ys = np.array(vals[1::2]) * h
        pts = np.round(np.stack([xs, ys], axis=1)).astype(np.int32)
        if len(pts) < 3:
            continue
        tmp = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(tmp, [pts], 255)
        m = tmp > 0
        if swap_dp:
            # damaged-pkg-v1: class 0 = damage, class 1 = undamaged parcel
            if cid == 0:
                damage |= m
                has_d = True
            elif cid == 1:
                parcel |= m
                has_p = True
        else:
            if cid == 0:
                parcel |= m
                has_p = True
            elif cid == 1:
                damage |= m
                has_d = True
    return (parcel if has_p else None), (damage if has_d else None)


class ParcelInspectDataset(Dataset):
    """Multi-task dataset providing (rgb, prior, grade, defects, defect_mask, heatmaps, hm_mask)."""

    def __init__(
        self,
        records: list[dict],
        *,
        is_train: bool = False,
        synth_wet_prob: float = 0.03,
        synth_collapse_prob: float = 0.10,
        seed: int = 42,
    ):
        self.records = records
        self.is_train = is_train
        self.synth_wet_prob = synth_wet_prob
        self.synth_collapse_prob = synth_collapse_prob
        self.base_seed = seed
        self._cache_rgb: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.records)

    def _get_rgb(self, rel_path: str) -> np.ndarray:
        if rel_path not in self._cache_rgb:
            rgb = _load_rgb(ROOT / rel_path)
            # Cap cached resolution at 512px max side to keep RAM & epoch time super fast
            h, w = rgb.shape[:2]
            scale = min(1.0, 512.0 / max(h, w))
            if scale < 1.0:
                rgb = cv2.resize(rgb, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA)
            self._cache_rgb[rel_path] = rgb
        return self._cache_rgb[rel_path]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rec = self.records[idx]
        rgb = self._get_rgb(rec["path"]).copy()
        h, w = rgb.shape[:2]

        # Resolve parcel & damage pixel masks when available
        parcel_mask = None
        dmg_mask = None
        if rec.get("seg_label_path"):
            parcel_mask, dmg_mask = _poly_file_to_masks(
                ROOT / rec["seg_label_path"], h, w, swap_dp=bool(rec.get("swap_dp_classes"))
            )
        if parcel_mask is None and rec.get("parcel_boxes"):
            pboxes = rec["parcel_boxes"]
            pb = pboxes if (len(pboxes) == 4 and isinstance(pboxes[0], (int, float))) else pboxes[0]
            if isinstance(pb, (list, tuple)) and len(pb) == 4 and all(isinstance(v, (int, float)) for v in pb):
                px1, py1 = int(round(pb[0] * w / 1000.0)), int(round(pb[1] * h / 1000.0))
                px2, py2 = int(round(pb[2] * w / 1000.0)), int(round(pb[3] * h / 1000.0))
                if px2 > px1 + 8 and py2 > py1 + 8:
                    parcel_mask = np.zeros((h, w), dtype=bool)
                    parcel_mask[max(0, py1):min(h, py2), max(0, px1):min(w, px2)] = True

        boxes = rec.get("boxes") or []
        if dmg_mask is None and boxes:
            dmg_mask = _boxes_to_mask(boxes, h, w)
        wet_mask = _boxes_to_mask(boxes, h, w, filter_type="wet")
        col_mask = _boxes_to_mask(boxes, h, w, filter_type="collapse")

        grade = int(rec.get("grade_level", -1))
        defects_dict = dict(rec.get("defects") or {})

        # Physically-grounded online synthetic dampness / collapse / shadow decoy augmentation (TRAIN ONLY!)
        # Apply 5-mode wet synthesis across ALL grades (0..3) so wet stays strictly decorrelated from intact vs damaged,
        # and apply cast-shadow decoys on dry boxes so wet head never confuses shadows with water absorption.
        rng = np.random.default_rng()
        if self.is_train:
            if defects_dict.get("wet") != "present" and grade >= 0 and rng.random() < self.synth_wet_prob:
                rgb, synth_wm = synthesize_wet_stain(rgb, parcel_mask, rng)
                if int(synth_wm.sum()) >= 64:
                    wet_mask = wet_mask | synth_wm
                    dmg_mask = (dmg_mask | synth_wm) if dmg_mask is not None else synth_wm
                    defects_dict["wet"] = "present"
                    dom = max(1, int(parcel_mask.sum())) if parcel_mask is not None and np.any(parcel_mask) else h * w
                    grade = max(grade, 2 if (synth_wm.sum() / dom) >= 0.08 else 1)
            elif defects_dict.get("collapse") != "present" and grade in (0, 1, 2) and rng.random() < self.synth_collapse_prob:
                rgb, synth_cm = synthesize_box_collapse(rgb, parcel_mask, rng)
                if int(synth_cm.sum()) >= 64:
                    col_mask = col_mask | synth_cm
                    dmg_mask = (dmg_mask | synth_cm) if dmg_mask is not None else synth_cm
                    defects_dict["collapse"] = "present"
                    grade = max(grade, 2)
            elif defects_dict.get("wet") == "absent" and rng.random() < 0.20:
                # Hard-negative dry cast shadow decoy (pure luminance drop without warm kraft saturation)
                rgb = synthesize_shadow_decoy(rgb, rng)

            # Close-up / partial-box smartphone crop simulation (20% prob)
            if rng.random() < 0.20 and min(h, w) >= 120:
                frac = float(rng.uniform(0.65, 0.90))
                ch, cw = max(64, int(round(h * frac))), max(64, int(round(w * frac)))
                focus = dmg_mask if (dmg_mask is not None and np.any(dmg_mask)) else parcel_mask
                if focus is not None and np.any(focus):
                    fys, fxs = np.nonzero(focus)
                    cx, cy = int(fxs.mean()), int(fys.mean())
                    x0 = int(np.clip(cx - cw // 2 + rng.integers(-cw // 8, cw // 8 + 1), 0, max(0, w - cw)))
                    y0 = int(np.clip(cy - ch // 2 + rng.integers(-ch // 8, ch // 8 + 1), 0, max(0, h - ch)))
                else:
                    x0 = int(rng.integers(0, max(1, w - cw + 1)))
                    y0 = int(rng.integers(0, max(1, h - ch + 1)))
                rgb = rgb[y0 : y0 + ch, x0 : x0 + cw]
                if parcel_mask is not None:
                    parcel_mask = parcel_mask[y0 : y0 + ch, x0 : x0 + cw]
                if dmg_mask is not None:
                    dmg_mask = dmg_mask[y0 : y0 + ch, x0 : x0 + cw]
                wet_mask = wet_mask[y0 : y0 + ch, x0 : x0 + cw]
                col_mask = col_mask[y0 : y0 + ch, x0 : x0 + cw]
                h, w = rgb.shape[:2]

        # Crop parcel square + align masks identically to serve preprocessing
        sq_rgb, meta = crop_parcel_square(rgb, parcel_mask, size=INSPECT_SIZE)
        sq_dmg = project_mask_to_square(dmg_mask, meta) if dmg_mask is not None and np.any(dmg_mask) else np.zeros((INSPECT_SIZE, INSPECT_SIZE), dtype=np.float32)
        sq_wet = project_mask_to_square(wet_mask, meta) if np.any(wet_mask) else np.zeros((INSPECT_SIZE, INSPECT_SIZE), dtype=np.float32)
        sq_col = project_mask_to_square(col_mask, meta) if np.any(col_mask) else np.zeros((INSPECT_SIZE, INSPECT_SIZE), dtype=np.float32)

        # Geometric + mild photometric augmentations (TRAIN ONLY; applied BEFORE prior extraction so priors stay physics-consistent!)
        if self.is_train:
            if rng.random() < 0.5:
                sq_rgb = np.ascontiguousarray(sq_rgb[:, ::-1])
                sq_dmg = np.ascontiguousarray(sq_dmg[:, ::-1])
                sq_wet = np.ascontiguousarray(sq_wet[:, ::-1])
                sq_col = np.ascontiguousarray(sq_col[:, ::-1])
            if rng.random() < 0.25:
                sq_rgb = np.ascontiguousarray(sq_rgb[::-1, :])
                sq_dmg = np.ascontiguousarray(sq_dmg[::-1, :])
                sq_wet = np.ascontiguousarray(sq_wet[::-1, :])
                sq_col = np.ascontiguousarray(sq_col[::-1, :])
            if defects_dict.get("wet") == "present" and rng.random() < 0.35:
                # Extra 90/270-deg rotation diversity for real wet boxes (water wicks from any edge/orientation)
                k_rot = int(rng.choice([1, 3]))
                sq_rgb = np.ascontiguousarray(np.rot90(sq_rgb, k_rot))
                sq_dmg = np.ascontiguousarray(np.rot90(sq_dmg, k_rot))
                sq_wet = np.ascontiguousarray(np.rot90(sq_wet, k_rot))
                sq_col = np.ascontiguousarray(np.rot90(sq_col, k_rot))
            if rng.random() < 0.65:
                angle = float(rng.uniform(-12.0, 12.0))
                scale = float(rng.uniform(0.90, 1.10))
                tx = float(rng.uniform(-0.05, 0.05) * INSPECT_SIZE)
                ty = float(rng.uniform(-0.05, 0.05) * INSPECT_SIZE)
                M = cv2.getRotationMatrix2D((INSPECT_SIZE / 2.0, INSPECT_SIZE / 2.0), angle, scale)
                M[0, 2] += tx
                M[1, 2] += ty
                sq_rgb = cv2.warpAffine(sq_rgb, M, (INSPECT_SIZE, INSPECT_SIZE), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114))
                sq_dmg = cv2.warpAffine(sq_dmg, M, (INSPECT_SIZE, INSPECT_SIZE), flags=cv2.INTER_NEAREST, borderValue=0)
                sq_wet = cv2.warpAffine(sq_wet, M, (INSPECT_SIZE, INSPECT_SIZE), flags=cv2.INTER_NEAREST, borderValue=0)
                sq_col = cv2.warpAffine(sq_col, M, (INSPECT_SIZE, INSPECT_SIZE), flags=cv2.INTER_NEAREST, borderValue=0)
            if rng.random() < 0.5:
                # Mild illumination scaling (preserves relative local LAB drop & creases)
                alpha_c = float(rng.uniform(0.88, 1.12))
                beta_b = float(rng.uniform(-12.0, 12.0))
                sq_rgb = np.clip(sq_rgb.astype(np.float32) * alpha_c + beta_b, 0, 255).astype(np.uint8)

        # Compute exact physics priors + normalized RGB
        prior_t = compute_prior_maps(sq_rgb)
        rgb_t = normalize_rgb(sq_rgb)

        # Targets
        defect_y = np.zeros(len(DEFECT_NAMES), dtype=np.float32)
        defect_known = np.zeros(len(DEFECT_NAMES), dtype=np.float32)
        for i, name in enumerate(DEFECT_NAMES):
            st = defects_dict.get(name, "unknown")
            if st == "present":
                defect_y[i] = 1.0
                defect_known[i] = 1.0
            elif st == "absent":
                defect_y[i] = 0.0
                defect_known[i] = 1.0

        # Downsample masks to 28x28 heatmap supervision grid
        hm_targets = np.stack(
            [
                cv2.resize(sq_dmg, (28, 28), interpolation=cv2.INTER_AREA),
                cv2.resize(sq_wet, (28, 28), interpolation=cv2.INTER_AREA),
                cv2.resize(sq_col, (28, 28), interpolation=cv2.INTER_AREA),
            ],
            axis=0,
        )
        hm_targets = (hm_targets > 0.2).astype(np.float32)

        # Pixel-supervision flags per channel: supervise directly if intact (all zero) OR explicit mask exists
        hm_has_pixel = np.array(
            [
                1.0 if (grade == 0 or hm_targets[0].sum() > 0) else 0.0,
                1.0 if (defects_dict.get("wet") == "absent" or hm_targets[1].sum() > 0) else 0.0,
                1.0 if (defects_dict.get("collapse") == "absent" or hm_targets[2].sum() > 0) else 0.0,
            ],
            dtype=np.float32,
        )
        # Weak image-level MIL flags for the 3 heatmap channels [damaged, wet, collapse]
        img_hm_y = np.array(
            [
                1.0 if grade >= 1 else 0.0,
                defect_y[0],  # wet
                defect_y[1],  # collapse
            ],
            dtype=np.float32,
        )
        img_hm_known = np.array(
            [
                1.0 if grade >= 0 else 0.0,
                defect_known[0],
                defect_known[1],
            ],
            dtype=np.float32,
        )

        return {
            "rgb": torch.from_numpy(rgb_t),
            "prior": torch.from_numpy(prior_t),
            "grade": torch.tensor(grade, dtype=torch.long),
            "defect_y": torch.from_numpy(defect_y),
            "defect_known": torch.from_numpy(defect_known),
            "hm_targets": torch.from_numpy(hm_targets),
            "hm_has_pixel": torch.from_numpy(hm_has_pixel),
            "img_hm_y": torch.from_numpy(img_hm_y),
            "img_hm_known": torch.from_numpy(img_hm_known),
        }


def compute_multitask_loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    *,
    use_coral: bool,
    grade_weights: torch.Tensor,
    defect_pos_weight: torch.Tensor,
) -> torch.Tensor:
    grade = batch["grade"]
    valid_g = grade >= 0

    # 1. Severity grading loss (CORAL ordinal vs standard 4-class CE)
    if valid_g.any():
        g_valid = grade[valid_g]
        if use_coral:
            # Cumulative ordinal targets: [y>=1, y>=2, y>=3]
            cum_t = torch.stack([(g_valid >= 1).float(), (g_valid >= 2).float(), (g_valid >= 3).float()], dim=1)
            sample_w = grade_weights[g_valid].unsqueeze(1)
            coral_bce = F.binary_cross_entropy_with_logits(out["cum_logits"][valid_g], cum_t, reduction="none")
            loss_grade = (coral_bce * sample_w).mean()
            # Auxiliary expected-grade SmoothL1 aligns quadratic ordinal distance (QWK)
            exp_grade = out["cum_probs"][valid_g].sum(dim=1)
            # Class-balanced NLL on exact CORAL grade_probs prevents rare Grade-1 gap collapse (Macro-F1)
            coral_nll = F.nll_loss(
                torch.log(out["grade_probs"][valid_g].clamp(min=1e-6)), g_valid, weight=grade_weights
            )
            loss_grade = loss_grade + 0.30 * F.smooth_l1_loss(exp_grade, g_valid.float()) + 0.55 * coral_nll
        else:
            loss_grade = F.cross_entropy(out["grade_logits"][valid_g], g_valid, weight=grade_weights)
    else:
        loss_grade = out["grade_logits"].sum() * 0.0

    # 2. Masked 7-class multi-label defect loss (extra specialist focus on wet & collapse!)
    dk = batch["defect_known"]
    dy = batch["defect_y"]
    if dk.sum() > 0:
        bce_d = F.binary_cross_entropy_with_logits(
            out["defect_logits"], dy, pos_weight=defect_pos_weight, reduction="none"
        )
        ch_w = torch.tensor([2.2, 1.6, 1.0, 1.15, 1.0, 1.05, 1.25], dtype=bce_d.dtype, device=bce_d.device).unsqueeze(0)
        w_mask = dk * ch_w
        loss_defect = (bce_d * w_mask).sum() / w_mask.sum().clamp(min=1.0)
    else:
        loss_defect = out["defect_logits"].sum() * 0.0

    # 3. Joint Spatial Heatmap loss (pixel Dice+BCE where masks exist + Top-k MIL pooling everywhere known)
    hm_logits = out["heatmap_logits"]  # (B, 3, 28, 28)
    hm_probs = out["heatmaps"]
    hm_t = batch["hm_targets"]
    hm_px = batch["hm_has_pixel"]  # (B, 3)

    # Pixel-level loss on masked channels
    bce_map = F.binary_cross_entropy_with_logits(hm_logits, hm_t, reduction="none").mean(dim=(2, 3))
    inter = (hm_probs * hm_t).sum(dim=(2, 3))
    denom = hm_probs.sum(dim=(2, 3)) + hm_t.sum(dim=(2, 3)) + 1.0
    dice_loss = 1.0 - (2.0 * inter + 1.0) / denom
    # Only apply Dice on positive masks; BCE everywhere pixel-supervised
    has_pos_px = (hm_t.sum(dim=(2, 3)) > 0).float()
    px_term = bce_map + 0.5 * dice_loss * has_pos_px
    if hm_px.sum() > 0:
        loss_hm_px = (px_term * hm_px).sum() / hm_px.sum().clamp(min=1.0)
    else:
        loss_hm_px = hm_logits.sum() * 0.0

    # Weakly-supervised Top-k MIL pooling loss (top 16 spatial cells of 28x28 = ~2% area)
    flat_logits = hm_logits.flatten(2)  # (B, 3, 784)
    topk_logits = flat_logits.topk(k=16, dim=2).values.mean(dim=2)  # (B, 3)
    ik = batch["img_hm_known"]
    iy = batch["img_hm_y"]
    if ik.sum() > 0:
        mil_bce = F.binary_cross_entropy_with_logits(topk_logits, iy, reduction="none")
        # Extra sparsity penalty on negative channels so intact cartons never falsely light up!
        neg_sparsity = (hm_probs.mean(dim=(2, 3)) * (1.0 - iy) * ik).sum() / ((1.0 - iy) * ik).sum().clamp(min=1.0)
        loss_hm_mil = (mil_bce * ik).sum() / ik.sum().clamp(min=1.0) + 0.35 * neg_sparsity
    else:
        loss_hm_mil = hm_logits.sum() * 0.0

    return 1.25 * loss_grade + 0.85 * loss_defect + 0.45 * loss_hm_px + 0.35 * loss_hm_mil


@torch.no_grad()
def evaluate_model(model: BoxInspectNet, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    all_g_true, all_g_prob, all_dmg_prob = [], [], []
    all_d_true, all_d_known, all_d_prob = [], [], []

    for batch in loader:
        rgb = batch["rgb"].to(device)
        prior = batch["prior"].to(device)
        out = model(rgb, prior)
        gp = out["grade_probs"].cpu().numpy()
        cp = out["cum_probs"].cpu().numpy()
        dp = out["defect_probs"].cpu().numpy()

        all_g_true.append(batch["grade"].numpy())
        all_g_prob.append(gp)
        all_dmg_prob.append(cp[:, 0])
        all_d_true.append(batch["defect_y"].numpy())
        all_d_known.append(batch["defect_known"].numpy())
        all_d_prob.append(dp)

    g_true = np.concatenate(all_g_true)
    g_prob = np.concatenate(all_g_prob)
    dmg_prob = np.concatenate(all_dmg_prob)
    d_true = np.concatenate(all_d_true)
    d_known = np.concatenate(all_d_known)
    d_prob = np.concatenate(all_d_prob)

    valid = g_true >= 0
    gv = g_true[valid]
    gp_v = g_prob[valid]
    # Expected ordinal grade rounded vs argmax
    g_pred = gp_v.argmax(axis=1)
    qwk = float(cohen_kappa_score(gv, g_pred, weights="quadratic")) if len(set(gv.tolist())) > 1 else 0.0
    macro_f1 = float(f1_score(gv, g_pred, labels=[0, 1, 2, 3], average="macro", zero_division=0))
    acc = float((gv == g_pred).mean()) if len(gv) else 0.0

    bin_y = (gv >= 1).astype(int)
    bin_auc = float(roc_auc_score(bin_y, dmg_prob[valid])) if len(set(bin_y.tolist())) > 1 else 0.5

    defect_metrics = {}
    for i, name in enumerate(DEFECT_NAMES):
        m = d_known[:, i] > 0.5
        if m.sum() == 0:
            defect_metrics[name] = {"pos": 0, "neg": 0, "f1": None, "auc": None}
            continue
        yt = d_true[m, i].astype(int)
        yp = d_prob[m, i]
        pos = int(yt.sum())
        neg = int(len(yt) - pos)
        auc = float(roc_auc_score(yt, yp)) if (pos > 0 and neg > 0) else None
        p, r, f1, _ = precision_recall_fscore_support(yt, (yp >= 0.5).astype(int), average="binary", zero_division=0)
        defect_metrics[name] = {
            "pos": pos,
            "neg": neg,
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "f1": round(float(f1), 4),
            "auc": round(auc, 4) if auc is not None else None,
        }

    return {
        "n_graded": int(valid.sum()),
        "qwk": round(qwk, 4),
        "macro_f1": round(macro_f1, 4),
        "accuracy": round(acc, 4),
        "binary_auc": round(bin_auc, 4),
        "defects": defect_metrics,
        "raw": {
            "g_true": g_true,
            "g_prob": g_prob,
            "dmg_prob": dmg_prob,
            "d_true": d_true,
            "d_known": d_known,
            "d_prob": d_prob,
        },
    }


def train_variant(
    name: str,
    train_records: list[dict],
    val_records: list[dict],
    *,
    use_prior: bool,
    use_coral: bool,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    out_dir: Path,
    seed: int = 42,
) -> tuple[BoxInspectNet, dict]:
    seed_everything(seed)
    train_ds = ParcelInspectDataset(train_records, is_train=True, seed=seed)
    val_ds = ParcelInspectDataset(val_records, is_train=False, seed=seed)

    # Class-balanced sampling across 4 severity levels + balanced rare-defect oversampling (real wet >= 85%!)
    grade_counts = Counter(r["grade_level"] for r in train_records if r["grade_level"] >= 0)
    n_real_wet = sum(1 for r in train_records if (r.get("defects") or {}).get("wet") == "present")
    wet_boost = min(12.0, max(1.8, 360.0 / max(1, n_real_wet)))
    sample_weights = []
    for r in train_records:
        g = r["grade_level"]
        w = 1.0 / max(1, grade_counts.get(g, 50)) if g >= 0 else 0.01
        d = r.get("defects") or {}
        if d.get("wet") == "present":
            w *= wet_boost
        if d.get("collapse") == "present":
            w *= 1.20
        if d.get("abrasion") == "present":
            w *= 1.25
        if d.get("hole") == "present":
            w *= 1.15
        sample_weights.append(w)
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_records), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=0, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # Inverse sqrt grade weights for loss stability
    total_g = sum(grade_counts.values())
    gw = torch.tensor(
        [math.sqrt(total_g / max(1, 4 * grade_counts.get(c, 1))) for c in range(4)],
        dtype=torch.float32,
        device=device,
    )
    gw = gw / gw.mean()

    # Positive weights for 7 defects (calibrated to effective sampled frequency so probs stay well-calibrated)
    pos_w = []
    for cname in DEFECT_NAMES:
        if cname == "wet":
            pos_w.append(2.4 if n_real_wet >= 60 else 4.0)
            continue
        pos = sum(1 for r in train_records if (r.get("defects") or {}).get(cname) == "present")
        neg = sum(1 for r in train_records if (r.get("defects") or {}).get(cname) == "absent")
        pos_w.append(min(3.5, max(1.0, math.sqrt(max(1, neg) / max(1, pos)))))
    defect_pw = torch.tensor(pos_w, dtype=torch.float32, device=device)

    model = BoxInspectNet(pretrained=True, use_prior=use_prior, use_coral=use_coral, dropout=0.28).to(device)
    backbone_params = list(model.backbone.parameters())
    backbone_ids = {id(p) for p in backbone_params}
    head_params = [p for p in model.parameters() if id(p) not in backbone_ids]
    optimizer = torch.optim.AdamW(
        [{"params": backbone_params, "lr": lr * 0.35}, {"params": head_params, "lr": lr}],
        weight_decay=4e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.02)

    best_score = -1.0
    best_state = None
    best_val = None
    t0 = perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0
        for batch in train_loader:
            batch_dev = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            out = model(batch_dev["rgb"], batch_dev["prior"])
            loss = compute_multitask_loss(
                out, batch_dev, use_coral=use_coral, grade_weights=gw, defect_pos_weight=defect_pw
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.5)
            optimizer.step()
            running_loss += float(loss.item())
            n_batches += 1
        scheduler.step()

        if epoch >= 6 and (epoch % 2 == 0 or epoch == epochs):
            ev = evaluate_model(model, val_loader, device)
            # Composite validation selection metric (use threshold-free wet_auc so real wet separation drives selection!)
            col_f1 = (ev["defects"].get("collapse") or {}).get("f1") or 0.0
            wet_info = ev["defects"].get("wet") or {}
            wet_auc = wet_info.get("auc") or 0.5
            wet_f1 = wet_info.get("f1") or 0.0
            if (wet_info.get("pos") or 0) >= 15:
                score = 0.28 * ev["qwk"] + 0.22 * ev["macro_f1"] + 0.16 * ev["binary_auc"] + 0.12 * col_f1 + 0.12 * wet_f1 + 0.10 * wet_auc
            elif (wet_info.get("pos") or 0) >= 5:
                score = 0.36 * ev["qwk"] + 0.20 * ev["macro_f1"] + 0.18 * ev["binary_auc"] + 0.10 * col_f1 + 0.16 * wet_auc
            else:
                score = 0.45 * ev["qwk"] + 0.25 * ev["macro_f1"] + 0.20 * ev["binary_auc"] + 0.10 * col_f1
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_val = {k: v for k, v in ev.items() if k != "raw"}
                best_val["best_epoch"] = epoch
        if epoch % 10 == 0 or epoch == epochs:
            print(
                f"  [{name}] ep {epoch:02d}/{epochs} loss={running_loss / max(1, n_batches):.4f} "
                f"best_val={best_val}",
                flush=True,
            )

    assert best_state is not None
    model.load_state_dict(best_state)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{name}.pt"
    torch.save({"state_dict": best_state, "use_prior": use_prior, "use_coral": use_coral, "val": best_val}, ckpt_path)
    elapsed = round(perf_counter() - t0, 1)
    return model, {"variant": name, "use_prior": use_prior, "use_coral": use_coral, "elapsed_s": elapsed, "val": best_val}


def export_box_inspect_onnx(model: BoxInspectNet, onnx_path: Path) -> dict:
    model_cpu = model.to("cpu").eval()
    wrapper = BoxInspectOnnxWrapper(model_cpu).eval()
    dummy_rgb = torch.randn(1, 3, INSPECT_SIZE, INSPECT_SIZE, dtype=torch.float32)
    dummy_prior = torch.rand(1, 4, INSPECT_SIZE, INSPECT_SIZE, dtype=torch.float32)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        (dummy_rgb, dummy_prior),
        str(onnx_path),
        input_names=["rgb", "prior"],
        output_names=["grade_probs", "cum_probs", "defect_probs", "heatmaps", "concept_contrib"],
        dynamic_axes={
            "rgb": {0: "batch"},
            "prior": {0: "batch"},
            "grade_probs": {0: "batch"},
            "cum_probs": {0: "batch"},
            "defect_probs": {0: "batch"},
            "heatmaps": {0: "batch"},
            "concept_contrib": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )
    size_bytes = onnx_path.stat().st_size
    if size_bytes >= 50_000_000:
        raise RuntimeError(f"ONNX file exceeds 50 MB limit: {size_bytes}")
    return {
        "path": str(onnx_path.resolve().relative_to(ROOT.resolve())),
        "bytes": size_bytes,
        "sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ANN_DIR / "training-manifest-v2.json")
    parser.add_argument("--epochs", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "box-inspect-v2")
    parser.add_argument("--out-onnx", type=Path, default=ROOT / "models" / "cvbox-inspect-v2-224.onnx")
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Training BoxInspectNet on {device}", flush=True)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    train_records = manifest["train"]
    val_records = manifest.get("val_v4") or manifest["val"]
    val_sel_records = val_records if manifest.get("val_v4") else (list(val_records) + list(manifest.get("val_wet", [])))
    test_records = manifest["test"]
    test_v4_records = manifest.get("test_v4") or []
    test_wet_records = manifest.get("test_real_wet", [])
    print(
        f"Records: train={len(train_records)}, val_sel={len(val_sel_records)}, "
        f"test_strict85={len(test_records)}, test_v4={len(test_v4_records)}",
        flush=True,
    )

    variants = [
        ("rgb_ce_baseline", False, False),
        ("prior_ce_ablation", True, False),
        ("box_inspect_v2_full", True, True),
    ]

    ablation_results = []
    full_model = None
    val_loader = DataLoader(ParcelInspectDataset(val_sel_records, is_train=False), batch_size=32, shuffle=False)
    test_loader = DataLoader(ParcelInspectDataset(test_records, is_train=False), batch_size=32, shuffle=False)
    test_v4_loader = (
        DataLoader(ParcelInspectDataset(test_v4_records, is_train=False), batch_size=32, shuffle=False)
        if test_v4_records
        else None
    )
    test_wet_loader = (
        DataLoader(ParcelInspectDataset(test_wet_records, is_train=False), batch_size=32, shuffle=False)
        if test_wet_records
        else None
    )

    for vname, use_prior, use_coral in variants:
        print(f"\n=== Training variant: {vname} (prior={use_prior}, coral={use_coral}) ===", flush=True)
        model, info = train_variant(
            vname,
            train_records,
            val_sel_records,
            use_prior=use_prior,
            use_coral=use_coral,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device=device,
            out_dir=args.out_dir,
            seed=args.seed,
        )
        # Evaluate frozen checkpoint once on strict-85 AND expanded test_v4 for controlled ablation table
        ev_val = evaluate_model(model, val_loader, device)
        ev_test = evaluate_model(model, test_loader, device)
        info["val_final"] = {k: v for k, v in ev_val.items() if k != "raw"}
        info["test_ablation"] = {k: v for k, v in ev_test.items() if k != "raw"}
        if test_v4_loader is not None:
            ev_v4 = evaluate_model(model, test_v4_loader, device)
            info["test_v4_ablation"] = {k: v for k, v in ev_v4.items() if k != "raw"}
        if test_wet_loader is not None:
            ev_tw = evaluate_model(model, test_wet_loader, device)
            info["test_real_wet_raw"] = (ev_tw.get("defects") or {}).get("wet")
        ablation_results.append(info)
        v4_str = ""
        if test_v4_loader is not None:
            t4 = info["test_v4_ablation"]
            w4 = (t4.get("defects") or {}).get("wet") or {}
            c4 = (t4.get("defects") or {}).get("collapse") or {}
            v4_str = f" | TEST_V4(N={t4['n_graded']}): QWK={t4['qwk']} MF1={t4['macro_f1']} Acc={t4['accuracy']} BinAUC={t4['binary_auc']} WetF1={w4.get('f1')}(AUC={w4.get('auc')}) ColF1={c4.get('f1')}"
        print(
            f"  -> {vname} STRICT85: QWK={info['test_ablation']['qwk']} Macro-F1={info['test_ablation']['macro_f1']} "
            f"Acc={info['test_ablation']['accuracy']} BinAUC={info['test_ablation']['binary_auc']}" + v4_str,
            flush=True,
        )
        if vname == "box_inspect_v2_full":
            full_model = model

    assert full_model is not None
    onnx_meta = export_box_inspect_onnx(full_model, args.out_onnx)
    report = {
        "schema": "cvbox-box-inspect-v2-ablation",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "epochs": args.epochs,
        "seed": args.seed,
        "counts": {
            "train": len(train_records),
            "val": len(val_sel_records),
            "test_strict85": len(test_records),
            "test_v4": len(test_v4_records),
        },
        "variants": ablation_results,
        "onnx": onnx_meta,
    }
    (args.out_dir / "ablation-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\nExported release ONNX:", json.dumps(onnx_meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
