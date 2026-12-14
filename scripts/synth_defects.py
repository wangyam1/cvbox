"""Physically-grounded synthetic dampness (wet), structural crush (collapse), and
hard-negative shadow decoy generator.

STRICT RULE: Used ONLY on training split samples (never val/test/strict-85).
Produces realistic augmented RGB images across 5 real-world moisture patterns
(edge/bottom wicking, diffuse rain soaking, corner/seam seepage, splash clusters,
and fractal capillary stains) plus exact pixel-level ground-truth masks.
"""

from __future__ import annotations

import cv2
import numpy as np


def _fractal_noise(h: int, w: int, rng: np.random.Generator, octaves: tuple[int, ...] = (6, 14, 32)) -> np.ndarray:
    """Fast multi-octave smooth value noise in [0, 1] for realistic capillary absorption fronts."""
    acc = np.zeros((h, w), dtype=np.float32)
    weight = 1.0
    total_w = 0.0
    for grid in octaves:
        gh = max(3, int(round(grid * h / max(h, w))))
        gw = max(3, int(round(grid * w / max(h, w))))
        coarse = rng.uniform(0.0, 1.0, size=(gh, gw)).astype(np.float32)
        up = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)
        acc += weight * up
        total_w += weight
        weight *= 0.55
    acc /= max(1e-6, total_w)
    mn, mx = float(acc.min()), float(acc.max())
    if mx - mn > 1e-5:
        acc = (acc - mn) / (mx - mn)
    return np.clip(acc, 0.0, 1.0)


def _parcel_bounds(h: int, w: int, parcel_mask: np.ndarray | None) -> tuple[int, int, int, int, np.ndarray]:
    if parcel_mask is not None and parcel_mask.shape == (h, w) and np.any(parcel_mask):
        ys, xs = np.nonzero(parcel_mask)
        return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1, parcel_mask.astype(bool)
    bx1, bx2 = int(w * 0.08), int(w * 0.92)
    by1, by2 = int(h * 0.08), int(h * 0.92)
    dom = np.zeros((h, w), dtype=bool)
    dom[by1:by2, bx1:bx2] = True
    return bx1, by1, bx2, by2, dom


def _wet_mask_edge_wick(h: int, w: int, parcel_mask: np.ndarray | None, rng: np.random.Generator) -> np.ndarray:
    """Bottom-up, side, or top edge capillary water wicking (e.g. box placed on wet floor)."""
    bx1, by1, bx2, by2, dom = _parcel_bounds(h, w, parcel_mask)
    bw, bh = max(16, bx2 - bx1), max(16, by2 - by1)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx - bx1) / bw
    ny = (yy - by1) / bh
    side = str(rng.choice(["bottom", "bottom", "left", "right", "top"]))
    depth = float(rng.uniform(0.22, 0.62))
    tilt = float(rng.uniform(-0.22, 0.22))
    noise = _fractal_noise(h, w, rng, octaves=(5, 13, 28))
    if side == "bottom":
        coord = 1.0 - ny + tilt * (nx - 0.5)
    elif side == "top":
        coord = ny + tilt * (nx - 0.5)
    elif side == "left":
        coord = nx + tilt * (ny - 0.5)
    else:
        coord = 1.0 - nx + tilt * (ny - 0.5)
    # Jagged capillary wicking boundary
    wet = (coord + (noise - 0.5) * 0.38) < depth
    return wet & dom


def _wet_mask_diffuse_soak(h: int, w: int, parcel_mask: np.ndarray | None, rng: np.random.Generator) -> np.ndarray:
    """Broad irregular rain-soaked / soggy region covering 22%-68% of box face."""
    _, _, _, _, dom = _parcel_bounds(h, w, parcel_mask)
    noise = _fractal_noise(h, w, rng, octaves=(4, 10, 24))
    # Bias spatial gradient slightly toward one side/corner so it reads naturally
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ang = float(rng.uniform(0, 2 * np.pi))
    grad = ((xx / max(1, w) - 0.5) * np.cos(ang) + (yy / max(1, h) - 0.5) * np.sin(ang)) * float(rng.uniform(0.25, 0.65))
    field = noise + grad
    vals = field[dom]
    if vals.size < 64:
        return np.zeros((h, w), dtype=bool)
    cov = float(rng.uniform(0.24, 0.66))
    thresh = float(np.percentile(vals, (1.0 - cov) * 100.0))
    return (field >= thresh) & dom


def _wet_mask_corner_seam(h: int, w: int, parcel_mask: np.ndarray | None, rng: np.random.Generator) -> np.ndarray:
    """Water penetrating box corner or tape seam and bleeding outward."""
    bx1, by1, bx2, by2, dom = _parcel_bounds(h, w, parcel_mask)
    bw, bh = max(16, bx2 - bx1), max(16, by2 - by1)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    noise = _fractal_noise(h, w, rng, octaves=(6, 16, 32))
    if rng.random() < 0.6:
        # 1 or 2 corners soaked
        mask = np.zeros((h, w), dtype=bool)
        corners = [(bx1, by1), (bx2, by1), (bx1, by2), (bx2, by2)]
        chosen = rng.choice(len(corners), size=int(rng.choice([1, 2])), replace=False)
        for ci in chosen:
            cx, cy = corners[int(ci)]
            rx = bw * float(rng.uniform(0.28, 0.58))
            ry = bh * float(rng.uniform(0.28, 0.58))
            dist = np.sqrt(((xx - cx) / max(8.0, rx)) ** 2 + ((yy - cy) / max(8.0, ry)) ** 2)
            mask |= (dist + (noise - 0.5) * 0.55) < 1.0
        return mask & dom
    # Center tape seam seepage
    horiz = rng.random() < 0.5
    if horiz:
        cy = by1 + bh * float(rng.uniform(0.35, 0.65))
        half_t = bh * float(rng.uniform(0.08, 0.22))
        dist = np.abs(yy - cy) / max(6.0, half_t)
    else:
        cx = bx1 + bw * float(rng.uniform(0.35, 0.65))
        half_t = bw * float(rng.uniform(0.08, 0.22))
        dist = np.abs(xx - cx) / max(6.0, half_t)
    return ((dist + (noise - 0.5) * 0.85) < 1.0) & dom


def _wet_mask_splash_cluster(h: int, w: int, parcel_mask: np.ndarray | None, rng: np.random.Generator) -> np.ndarray:
    """Cluster of 4-12 irregular raindrop splashes & merged dark puddles."""
    bx1, by1, bx2, by2, dom = _parcel_bounds(h, w, parcel_mask)
    bw, bh = max(16, bx2 - bx1), max(16, by2 - by1)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    noise = _fractal_noise(h, w, rng, octaves=(8, 20, 40))
    n_drops = int(rng.integers(4, 12))
    mask = np.zeros((h, w), dtype=bool)
    for _ in range(n_drops):
        cx = rng.uniform(bx1 + bw * 0.08, bx2 - bw * 0.08)
        cy = rng.uniform(by1 + bh * 0.08, by2 - bh * 0.08)
        rx = bw * float(rng.uniform(0.04, 0.16))
        ry = bh * float(rng.uniform(0.04, 0.16))
        dist = np.sqrt(((xx - cx) / max(4.0, rx)) ** 2 + ((yy - cy) / max(4.0, ry)) ** 2)
        mask |= (dist + (noise - 0.5) * 0.65) < 1.0
    return mask & dom


def _wet_mask_fractal_stain(h: int, w: int, parcel_mask: np.ndarray | None, rng: np.random.Generator) -> np.ndarray:
    """Organic fractal-boundary irregular stain (replaces simplistic smooth oval)."""
    bx1, by1, bx2, by2, dom = _parcel_bounds(h, w, parcel_mask)
    bw, bh = max(16, bx2 - bx1), max(16, by2 - by1)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    noise = _fractal_noise(h, w, rng, octaves=(6, 16, 36))
    cx = rng.uniform(bx1 + bw * 0.15, bx2 - bw * 0.15)
    cy = rng.uniform(by1 + bh * 0.15, by2 - bh * 0.15)
    rx = bw * float(rng.uniform(0.16, 0.36))
    ry = bh * float(rng.uniform(0.16, 0.36))
    dist = np.sqrt(((xx - cx) / max(8.0, rx)) ** 2 + ((yy - cy) / max(8.0, ry)) ** 2)
    return ((dist + (noise - 0.5) * 0.85) < 1.0) & dom


def synthesize_wet_stain(
    rgb: np.ndarray,
    parcel_mask: np.ndarray | None,
    rng: np.random.Generator,
    *,
    num_patches: int | None = None,
    mode: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize physically-diverse wet corrugated cardboard absorption across 5 real modes.

    Optical & mechanical physics of wet kraft cardboard:
      1. Water fills air gaps between cellulose fibers -> refractive index matching drops L* by 20-48%.
      2. Warm-brown chroma deepens (positive LAB a*/b* shift, higher HSV saturation).
      3. Capillary tideline dark rim along drying front + multi-scale internal saturation mottling.
      4. Mild fiber softening + optional subtle damp sheen & micro-buckling wrinkle warp.
    """
    h, w = rgb.shape[:2]
    if mode is None:
        if num_patches is not None:
            mode = "fractal_stain"
        else:
            mode = str(rng.choice(
                ["edge_wick", "diffuse_soak", "corner_seam", "splash_cluster", "fractal_stain"],
                p=[0.30, 0.25, 0.20, 0.15, 0.10],
            ))

    if mode == "edge_wick":
        combined = _wet_mask_edge_wick(h, w, parcel_mask, rng)
    elif mode == "diffuse_soak":
        combined = _wet_mask_diffuse_soak(h, w, parcel_mask, rng)
    elif mode == "corner_seam":
        combined = _wet_mask_corner_seam(h, w, parcel_mask, rng)
    elif mode == "splash_cluster":
        combined = _wet_mask_splash_cluster(h, w, parcel_mask, rng)
    else:
        combined = _wet_mask_fractal_stain(h, w, parcel_mask, rng)

    if int(combined.sum()) < 64:
        return rgb.copy(), np.zeros((h, w), dtype=bool)

    # Soft capillary transition + multi-scale internal wetness mottling
    k_soft = max(5, (min(h, w) // int(rng.integers(24, 52))) | 1)
    soft = cv2.GaussianBlur(combined.astype(np.float32), (k_soft, k_soft), 0)
    mottle = 0.68 + 0.52 * _fractal_noise(h, w, rng, octaves=(8, 22, 48))
    alpha = np.clip(soft * mottle, 0.0, 1.0)

    # Capillary dark tideline ring along outer drying front (variable strength)
    ring_raw = (soft > 0.12) & (soft < 0.58)
    rk = max(3, (k_soft // 2) | 1)
    ring = cv2.GaussianBlur(ring_raw.astype(np.float32), (rk, rk), 0)
    ring_gain = float(rng.uniform(0.03, 0.11))

    # Optional subtle soggy fiber micro-warping on heavily soaked areas (40% prob)
    base_rgb = rgb
    if mode in ("edge_wick", "diffuse_soak", "corner_seam") and rng.random() < 0.45:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        wx = (_fractal_noise(h, w, rng, octaves=(6, 16)) - 0.5) * float(rng.uniform(3.0, 9.0)) * alpha
        wy = (_fractal_noise(h, w, rng, octaves=(6, 16)) - 0.5) * float(rng.uniform(3.0, 9.0)) * alpha
        base_rgb = cv2.remap(
            rgb,
            np.clip(xx + wx, 0, w - 1).astype(np.float32),
            np.clip(yy + wy, 0, h - 1).astype(np.float32),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )

    lab = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_drop_frac = float(rng.uniform(0.20, 0.46))
    lab[:, :, 0] = np.clip(lab[:, :, 0] * (1.0 - l_drop_frac * alpha - ring_gain * ring), 10.0, 255.0)
    # Richer warm-brown shift of damp kraft cardboard (keeps chroma alive, unlike neutral shadow)
    lab[:, :, 1] = np.clip(lab[:, :, 1] + float(rng.uniform(1.5, 6.5)) * alpha, 0.0, 255.0)
    lab[:, :, 2] = np.clip(lab[:, :, 2] + float(rng.uniform(2.5, 10.0)) * alpha, 0.0, 255.0)
    out = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)

    # Damp fiber softening + occasional subtle wet surface sheen
    blurred = cv2.GaussianBlur(out, (5, 5), 0)
    blend = (alpha * float(rng.uniform(0.18, 0.42)))[:, :, None]
    out_f = out.astype(np.float32) * (1.0 - blend) + blurred.astype(np.float32) * blend
    if rng.random() < 0.25:
        sheen = np.clip((_fractal_noise(h, w, rng, octaves=(10, 26)) - 0.65) * 2.5, 0.0, 1.0) * alpha
        out_f = np.clip(out_f + sheen[:, :, None] * float(rng.uniform(12.0, 26.0)), 0.0, 255.0)
    return np.clip(out_f, 0, 255).astype(np.uint8), combined


def synthesize_shadow_decoy(
    rgb: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Hard-negative dry cast shadow augmentation (trains wet head NOT to confuse shadows with water).

    A real cast shadow drops luminance smoothly along a geometric plane with slightly cooler/neutral
    chroma shift (NO warm kraft darkening, NO mottled capillary tideline, NO fiber softening).
    """
    h, w = rgb.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ang = float(rng.uniform(0, 2 * np.pi))
    proj = (xx / max(1, w) - 0.5) * np.cos(ang) + (yy / max(1, h) - 0.5) * np.sin(ang)
    offset = float(rng.uniform(-0.35, 0.35))
    sharpness = float(rng.uniform(5.0, 18.0))
    shadow = 1.0 / (1.0 + np.exp(-sharpness * (proj - offset)))
    drop = float(rng.uniform(0.18, 0.42))
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[:, :, 0] = np.clip(lab[:, :, 0] * (1.0 - drop * shadow), 10.0, 255.0)
    # Cast shadows shift slightly cooler (lower b*) rather than warmer
    lab[:, :, 2] = np.clip(lab[:, :, 2] - float(rng.uniform(1.0, 4.5)) * shadow, 0.0, 255.0)
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)


def synthesize_box_collapse(
    rgb: np.ndarray,
    parcel_mask: np.ndarray | None,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize localized structural crushing / denting / diagonal fold creases on a carton."""
    h, w = rgb.shape[:2]
    bx1, by1, bx2, by2, _ = _parcel_bounds(h, w, parcel_mask)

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
