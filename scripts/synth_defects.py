"""Physically-grounded synthetic dampness (wet) and structural crush (collapse) generator.

STRICT RULE: Used ONLY on training split samples (never val/test/strict-85).
Produces both realistic augmented RGB images and exact pixel-level ground-truth masks
for joint segmentation and BoxInspectNet spatial heatmap supervision.
"""

from __future__ import annotations

import cv2
import numpy as np


def _irregular_blob_mask(
    h: int,
    w: int,
    parcel_mask: np.ndarray | None,
    rng: np.random.Generator,
    area_frac_range: tuple[float, float] = (0.04, 0.24),
) -> np.ndarray:
    """Create a realistic organic irregular blob confined to parcel_mask (if available)."""
    if parcel_mask is not None and parcel_mask.shape == (h, w) and np.any(parcel_mask):
        ys, xs = np.nonzero(parcel_mask)
        bx1, bx2 = int(xs.min()), int(xs.max())
        by1, by2 = int(ys.min()), int(ys.max())
        parcel_area = max(1, int(parcel_mask.sum()))
    else:
        bx1, bx2 = int(w * 0.12), int(w * 0.88)
        by1, by2 = int(h * 0.12), int(h * 0.88)
        parcel_area = max(1, (bx2 - bx1) * (by2 - by1))

    bw, bh = max(16, bx2 - bx1), max(16, by2 - by1)
    # Center biased toward interior or bottom/side edge (realistic wicking / stacking)
    cx = int(rng.uniform(bx1 + bw * 0.18, bx2 - bw * 0.18))
    cy = int(rng.uniform(by1 + bh * 0.18, by2 - bh * 0.18))

    target_area = parcel_area * rng.uniform(*area_frac_range)
    base_r = max(10.0, np.sqrt(target_area / np.pi))
    rx = base_r * rng.uniform(0.75, 1.45)
    ry = base_r * rng.uniform(0.70, 1.40)

    # Irregular polygon via harmonic angular perturbation
    n_pts = 24
    angles = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
    harm = (
        1.0
        + rng.uniform(0.08, 0.25) * np.sin(2 * angles + rng.uniform(0, 6.28))
        + rng.uniform(0.05, 0.20) * np.cos(3 * angles + rng.uniform(0, 6.28))
        + rng.uniform(0.03, 0.14) * np.sin(5 * angles + rng.uniform(0, 6.28))
    )
    pts = np.stack([cx + rx * harm * np.cos(angles), cy + ry * harm * np.sin(angles)], axis=1)
    pts = np.round(pts).astype(np.int32)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 255)
    if parcel_mask is not None and parcel_mask.shape == (h, w):
        mask = cv2.bitwise_and(mask, (parcel_mask.astype(np.uint8) * 255))
    return mask > 0


def synthesize_wet_stain(
    rgb: np.ndarray,
    parcel_mask: np.ndarray | None,
    rng: np.random.Generator,
    *,
    num_patches: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize realistic capillary water absorption stains on cardboard.

    Optical physics of wet corrugated kraft cardboard:
      1. Refractive index matching inside wet paper fibers reduces diffuse reflectance -> L* drops 22-44%.
      2. Slight warm-dark chroma shift (higher saturation, slightly warmer a*/b*).
      3. Subtle micro-texture smoothing + capillary tideline ring along absorption boundary.
    """
    h, w = rgb.shape[:2]
    n_patches = num_patches or int(rng.choice([1, 1, 2]))
    combined = np.zeros((h, w), dtype=bool)
    for _ in range(n_patches):
        combined |= _irregular_blob_mask(h, w, parcel_mask, rng, area_frac_range=(0.05, 0.25))

    if int(combined.sum()) < 64:
        return rgb.copy(), combined

    # Soft absorption mask + capillary tideline ring
    k_soft = max(9, (min(h, w) // 28) | 1)
    soft = cv2.GaussianBlur(combined.astype(np.float32), (k_soft, k_soft), 0)
    # Multi-scale mottling inside the stain so it isn't a flat painted shape
    noise_small = rng.uniform(0.78, 1.15, size=(max(8, h // 16), max(8, w // 16))).astype(np.float32)
    mottle = cv2.resize(noise_small, (w, h), interpolation=cv2.INTER_CUBIC)
    mottle = np.clip(mottle, 0.72, 1.18)
    alpha = np.clip(soft * mottle, 0.0, 1.0)

    # Capillary dark edge ring (tideline)
    ring_raw = (soft > 0.15) & (soft < 0.65)
    ring = cv2.GaussianBlur(ring_raw.astype(np.float32), (max(5, k_soft // 2 | 1), max(5, k_soft // 2 | 1)), 0)

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_drop_frac = rng.uniform(0.24, 0.42)
    lab[:, :, 0] = np.clip(lab[:, :, 0] * (1.0 - l_drop_frac * alpha - 0.09 * ring), 12.0, 255.0)
    # Slightly richer warm-brown shift typical of wet kraft cardboard
    lab[:, :, 1] = np.clip(lab[:, :, 1] + rng.uniform(1.5, 5.5) * alpha, 0.0, 255.0)
    lab[:, :, 2] = np.clip(lab[:, :, 2] + rng.uniform(2.0, 8.0) * alpha, 0.0, 255.0)
    out = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)

    # Mildly damp fine grain texture inside stain
    blurred = cv2.GaussianBlur(out, (5, 5), 0)
    blend = (alpha * 0.35)[:, :, None]
    out = np.clip(out.astype(np.float32) * (1.0 - blend) + blurred.astype(np.float32) * blend, 0, 255).astype(np.uint8)
    return out, combined


def synthesize_box_collapse(
    rgb: np.ndarray,
    parcel_mask: np.ndarray | None,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize localized structural crushing / denting / diagonal fold creases on a carton."""
    h, w = rgb.shape[:2]
    if parcel_mask is not None and parcel_mask.shape == (h, w) and np.any(parcel_mask):
        ys, xs = np.nonzero(parcel_mask)
        bx1, bx2 = int(xs.min()), int(xs.max())
        by1, by2 = int(ys.min()), int(ys.max())
    else:
        bx1, bx2 = int(w * 0.12), int(w * 0.88)
        by1, by2 = int(h * 0.12), int(h * 0.88)

    bw, bh = max(24, bx2 - bx1), max(24, by2 - by1)
    cx = rng.uniform(bx1 + bw * 0.20, bx2 - bw * 0.20)
    cy = rng.uniform(by1 + bh * 0.20, by2 - bh * 0.20)
    rad_x = bw * rng.uniform(0.22, 0.42)
    rad_y = bh * rng.uniform(0.20, 0.38)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = (xx - cx) / max(1.0, rad_x)
    dy = (yy - cy) / max(1.0, rad_y)
    dist2 = dx * dx + dy * dy
    env = np.exp(-1.8 * dist2)

    # Inward caving displacement + slight asymmetric shear (simulating crushed panel)
    push_x = rng.uniform(-0.18, 0.18) * rad_x * env * dx
    push_y = rng.uniform(0.12, 0.28) * rad_y * env * (0.6 - dy)
    map_x = np.clip(xx + push_x, 0, w - 1).astype(np.float32)
    map_y = np.clip(yy + push_y, 0, h - 1).astype(np.float32)
    warped = cv2.remap(rgb, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    # Add 2-3 sharp angled fold crease shading lines (bright highlight ridge + dark valley shadow)
    angle = rng.uniform(-1.2, 1.2)
    u = dx * np.cos(angle) + dy * np.sin(angle)
    v = -dx * np.sin(angle) + dy * np.cos(angle)
    crease_valley = np.exp(-((u - rng.uniform(-0.2, 0.2)) ** 2) / 0.018) * np.exp(-0.9 * v * v)
    crease_ridge = np.exp(-((u - rng.uniform(-0.2, 0.2) - 0.16) ** 2) / 0.022) * np.exp(-0.9 * v * v)
    # Broad dent shadow
    dent_shade = env * rng.uniform(0.16, 0.30)

    lab = cv2.cvtColor(warped, cv2.COLOR_RGB2LAB).astype(np.float32)
    mask_region = dist2 <= 0.85
    if parcel_mask is not None and parcel_mask.shape == (h, w):
        mask_region &= parcel_mask
    soft_region = cv2.GaussianBlur(mask_region.astype(np.float32), (15, 15), 0)

    l_delta = (-dent_shade - 0.32 * crease_valley + 0.16 * crease_ridge) * soft_region
    lab[:, :, 0] = np.clip(lab[:, :, 0] * (1.0 + l_delta), 10.0, 255.0)
    out = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
    return out, mask_region
