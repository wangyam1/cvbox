"""Shared physics-guided visual prior extraction and parcel-crop geometry.

Used identically during BoxInspectNet training and ONNX Runtime CPU inference so
there is zero train/serve preprocessing skew.
"""

from __future__ import annotations

import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
INSPECT_SIZE = 224


def crop_parcel_square(
    rgb: np.ndarray,
    parcel_mask: np.ndarray | None = None,
    *,
    size: int = INSPECT_SIZE,
    margin_ratio: float = 0.08,
) -> tuple[np.ndarray, dict]:
    """Crop tightly around parcel_mask (or whole image if missing) and letterbox to square.

    Returns (square_rgb_uint8, meta) where meta enables exact inverse projection of
    28x28 spatial heatmaps back to original image coordinates.
    """
    orig_h, orig_w = rgb.shape[:2]
    if parcel_mask is not None and parcel_mask.shape == (orig_h, orig_w) and np.any(parcel_mask):
        ys, xs = np.nonzero(parcel_mask)
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        y1, y2 = int(ys.min()), int(ys.max()) + 1
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        pad_x = int(round(bw * margin_ratio))
        pad_y = int(round(bh * margin_ratio))
        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(orig_w, x2 + pad_x)
        y2 = min(orig_h, y2 + pad_y)
        used_parcel = True
    else:
        x1, y1, x2, y2 = 0, 0, orig_w, orig_h
        used_parcel = False

    crop = rgb[y1:y2, x1:x2]
    crop_h, crop_w = crop.shape[:2]
    scale = min(size / max(1, crop_w), size / max(1, crop_h))
    scaled_w = max(1, min(size, int(round(crop_w * scale))))
    scaled_h = max(1, min(size, int(round(crop_h * scale))))
    resized = cv2.resize(crop, (scaled_w, scaled_h), interpolation=cv2.INTER_LINEAR)

    pad_left = (size - scaled_w) // 2
    pad_top = (size - scaled_h) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[pad_top:pad_top + scaled_h, pad_left:pad_left + scaled_w] = resized

    meta = {
        "orig_w": orig_w,
        "orig_h": orig_h,
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "crop_w": crop_w,
        "crop_h": crop_h,
        "size": size,
        "scaled_w": scaled_w,
        "scaled_h": scaled_h,
        "pad_left": pad_left,
        "pad_top": pad_top,
        "used_parcel": used_parcel,
    }
    return canvas, meta


def project_mask_to_square(mask: np.ndarray, meta: dict) -> np.ndarray:
    """Project an original-resolution binary mask into the letterboxed 224x224 frame."""
    size = meta["size"]
    crop = mask[meta["y1"]:meta["y2"], meta["x1"]:meta["x2"]].astype(np.uint8)
    resized = cv2.resize(crop, (meta["scaled_w"], meta["scaled_h"]), interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros((size, size), dtype=np.float32)
    canvas[meta["pad_top"]:meta["pad_top"] + meta["scaled_h"], meta["pad_left"]:meta["pad_left"] + meta["scaled_w"]] = (
        resized > 0
    ).astype(np.float32)
    return canvas


def project_heatmap_to_original(heatmap_2d: np.ndarray, meta: dict) -> np.ndarray:
    """Project a square heatmap (e.g. 28x28) back to original (orig_h, orig_w) float32 map."""
    size = meta["size"]
    up_sq = cv2.resize(heatmap_2d.astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
    valid = up_sq[
        meta["pad_top"]:meta["pad_top"] + meta["scaled_h"],
        meta["pad_left"]:meta["pad_left"] + meta["scaled_w"],
    ]
    crop_map = cv2.resize(valid, (meta["crop_w"], meta["crop_h"]), interpolation=cv2.INTER_LINEAR)
    full = np.zeros((meta["orig_h"], meta["orig_w"]), dtype=np.float32)
    full[meta["y1"]:meta["y2"], meta["x1"]:meta["x2"]] = crop_map
    return full


def compute_prior_maps(rgb_sq: np.ndarray) -> np.ndarray:
    """Compute 4-channel physics-guided visual priors on a 224x224 uint8 RGB image.

    Channels (all float32 scaled to approximately [0, 1]):
      0: Multi-scale LAB luminance drop (36px + 96px morphological close + global dry-kraft p85 anchor)
         -> captures BOTH localized water drops/stains AND broad whole-wall/bottom-up soaking
      1: Warm-kraft chroma & wet-darkening interaction cue -> distinguishes warm-saturated wet
         corrugated cardboard from achromatic cast shadows and dark holes
      2: Sobel crease & fold gradient energy -> structural deformation, dents & collapse ridges
      3: Spatial-spectral high-pass residual + Laplacian roughness -> isolates jagged tears/fibers
    """
    lab = cv2.cvtColor(rgb_sq, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(rgb_sq, cv2.COLOR_RGB2HSV).astype(np.float32)
    gray = cv2.cvtColor(rgb_sq, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # Channel 0: Multi-scale illumination-normalized luminance drop
    # Small kernel (36px eff.) catches spot/tideline stains; large kernel (96px eff.) + global dry p85
    # catches broad capillary soaking where >40% of the box face is dampened.
    l_ch = lab[:, :, 0]
    h, w = l_ch.shape
    l_small = cv2.resize(l_ch, (max(16, w // 4), max(16, h // 4)), interpolation=cv2.INTER_AREA)
    close_k_s = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    close_k_l = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
    bg_s = cv2.resize(cv2.morphologyEx(l_small, cv2.MORPH_CLOSE, close_k_s), (w, h), interpolation=cv2.INTER_LINEAR)
    bg_l = cv2.resize(cv2.morphologyEx(l_small, cv2.MORPH_CLOSE, close_k_l), (w, h), interpolation=cv2.INTER_LINEAR)
    drop_s = np.clip((bg_s - l_ch) / 55.0, 0.0, 1.0)
    drop_l = np.clip((bg_l - l_ch) / 65.0, 0.0, 1.0)
    # Exclude letterbox gray padding (114,114,114) and blown-out white labels when estimating dry reference L*
    non_pad = ~((np.abs(rgb_sq[:, :, 0].astype(np.int16) - 114) <= 2)
                & (np.abs(rgb_sq[:, :, 1].astype(np.int16) - 114) <= 2)
                & (np.abs(rgb_sq[:, :, 2].astype(np.int16) - 114) <= 2))
    valid_l = l_ch[non_pad] if np.any(non_pad) else l_ch.ravel()
    dry_ref_l = float(np.clip(np.percentile(valid_l, 85), 95.0, 210.0))
    drop_g = np.clip((dry_ref_l - l_ch) / 80.0, 0.0, 1.0)
    lum_drop = np.clip(0.45 * drop_s + 0.35 * drop_l + 0.20 * drop_g, 0.0, 1.0)

    # Channel 1: Warm-kraft chroma & wet-darkening interaction cue
    # Wet kraft cardboard darkens in L* while retaining/increasing warm-brown saturation (high S, positive a*/b*),
    # unlike achromatic shadows or black puncture cavities which lose chroma.
    s_ch = hsv[:, :, 1] / 255.0
    warm_kraft = np.clip((lab[:, :, 2] - 128.0) / 42.0, 0.0, 1.0) * np.clip((lab[:, :, 1] - 122.0) / 28.0, 0.0, 1.0)
    wet_interact = lum_drop * np.clip(0.35 + 0.65 * s_ch, 0.0, 1.0) * np.clip(0.40 + 0.60 * warm_kraft, 0.0, 1.0)
    chroma_cue = np.clip(0.35 * s_ch + 0.25 * warm_kraft + 0.40 * wet_interact, 0.0, 1.0)

    # Channel 2: Crease / fold gradient energy (Sobel magnitude, log-compressed)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)
    crease_energy = np.clip(np.log1p(grad_mag) / np.log1p(260.0), 0.0, 1.0)

    # Channel 3: Spatial-Spectral High-Pass Residual + Laplacian Roughness
    # Inspired by UniSpector (CVPR 2026) spectral-spatial defect cues: isolates irregular
    # torn corrugated fiber / micro-crease energy while suppressing smooth shipping-label surfaces.
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    dog_hp = np.abs(gray - cv2.GaussianBlur(gray, (9, 9), 0))
    spectral_energy = cv2.GaussianBlur(0.55 * lap + 0.45 * dog_hp, (7, 7), 0)
    roughness_norm = np.clip(np.log1p(spectral_energy) / np.log1p(120.0), 0.0, 1.0)

    return np.stack([lum_drop, chroma_cue, crease_energy, roughness_norm], axis=0).astype(np.float32)


def normalize_rgb(rgb_sq: np.ndarray) -> np.ndarray:
    """Convert uint8 (H, W, 3) RGB image to ImageNet-normalized float32 (3, H, W)."""
    arr = rgb_sq.astype(np.float32).transpose(2, 0, 1) / 255.0
    return (arr - IMAGENET_MEAN) / IMAGENET_STD


def prepare_inspect_inputs(
    rgb: np.ndarray,
    parcel_mask: np.ndarray | None = None,
    *,
    size: int = INSPECT_SIZE,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Prepare batched (1, 3, H, W) RGB and (1, 4, H, W) prior float32 arrays + geometry meta."""
    sq_rgb, meta = crop_parcel_square(rgb, parcel_mask, size=size)
    rgb_t = np.ascontiguousarray(normalize_rgb(sq_rgb)[None], dtype=np.float32)
    prior_t = np.ascontiguousarray(compute_prior_maps(sq_rgb)[None], dtype=np.float32)
    return rgb_t, prior_t, meta
