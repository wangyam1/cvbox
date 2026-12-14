"""Two-tier light-color semi-transparent damage overlay rendering (GPT-6.2-Sol spec).

Evidence tiers:
  - Tier 1 ('seg_mask' / '分割区域'):
      Real instance segmentation damage masks inside the selected parcel.
      Color: light coral #FFB9A8 (255, 185, 168), alpha = 0.28.
  - Tier 2 ('heatmap_fallback' / '疑似区域'):
      Calibrated BoxInspectNet spatial heatmaps clipped to the parcel mask,
      explaining regions not already covered by Tier 1:
        * wet      -> light blue   #A8D8FF (168, 216, 255), alpha = 0.22
        * collapse -> light violet #D9C4FF (217, 196, 255), alpha = 0.22
        * damage   -> light coral  #FFB9A8 (255, 185, 168), alpha = 0.22 (when seg missed)

Pixel priority: Tier 1 segmentation mask > highest calibrated Tier 2 heatmap response.
If damage is predicted without sufficient localization evidence, explicitly flags
localization_status = 'insufficient_evidence' ('已判定破损，定位证据不足').
"""

from __future__ import annotations

from base64 import b64encode
from io import BytesIO

import cv2
import numpy as np
from PIL import Image

TIER_STYLES = {
    "seg_damage": {
        "evidence_tier": "seg_mask",
        "evidence_label": "分割区域",
        "fill_hex": "#FFB9A8",
        "fill_rgb": (255, 185, 168),
        "stroke_hex": "#E05A47",
        "stroke_rgb": (224, 90, 71),
        "alpha": 0.28,
    },
    "heatmap_wet": {
        "evidence_tier": "heatmap_fallback",
        "evidence_label": "疑似区域",
        "fill_hex": "#A8D8FF",
        "fill_rgb": (168, 216, 255),
        "stroke_hex": "#2584D8",
        "stroke_rgb": (37, 132, 216),
        "alpha": 0.22,
    },
    "heatmap_collapse": {
        "evidence_tier": "heatmap_fallback",
        "evidence_label": "疑似区域",
        "fill_hex": "#D9C4FF",
        "fill_rgb": (217, 196, 255),
        "stroke_hex": "#7C4DFF",
        "stroke_rgb": (124, 77, 255),
        "alpha": 0.22,
    },
    "heatmap_damage": {
        "evidence_tier": "heatmap_fallback",
        "evidence_label": "疑似区域",
        "fill_hex": "#FFB9A8",
        "fill_rgb": (255, 185, 168),
        "stroke_hex": "#E05A47",
        "stroke_rgb": (224, 90, 71),
        "alpha": 0.22,
    },
}

DEFECT_META = {
    "wet": {
        "label": "箱子潮湿",
        "short_action": "隔离防串湿 / 更换干箱",
        "handling_plan": "立即移至干燥隔离区防止串湿相邻快件，拆换干燥外箱并排查内件受潮发霉风险。",
        "fill_hex": "#A8D8FF",
        "stroke_hex": "#2584D8",
    },
    "collapse": {
        "label": "箱子扁塌/压塌",
        "short_action": "禁止堆叠 / 开箱验损",
        "handling_plan": "立即解除堆叠受压，开箱查验内件是否变形碎裂；易碎品转异常定损理赔流程。",
        "fill_hex": "#D9C4FF",
        "stroke_hex": "#7C4DFF",
    },
    "tear": {
        "label": "撕裂",
        "short_action": "封箱加固 / 核验内件",
        "handling_plan": "轻度采用宽胶带十字封箱加固，中重度更换外箱并核对内件有无划损或漏件。",
        "fill_hex": "#FFB9A8",
        "stroke_hex": "#E05A47",
    },
    "hole": {
        "label": "穿孔",
        "short_action": "排查刺入 / 换箱重包",
        "handling_plan": "核查孔洞是否造成异物刺入或内件漏出，拍照留证后更换完好纸箱重新封装。",
        "fill_hex": "#F7B7D2",
        "stroke_hex": "#C03974",
    },
    "corner": {
        "label": "边角破损",
        "short_action": "护角加固 / 缠绕胶带",
        "handling_plan": "加装纸护角并缠绕封箱胶带加固，抽查边角处缓冲填充物是否失效。",
        "fill_hex": "#FFE4A3",
        "stroke_hex": "#C98A1C",
    },
    "open_seam": {
        "label": "破损开缝",
        "short_action": "核点数量 / 重贴封条",
        "handling_plan": "按清单核点内件数量确认无短少，重新封口并加贴防拆安全封条。",
        "fill_hex": "#FFCCB0",
        "stroke_hex": "#D96626",
    },
    "abrasion": {
        "label": "表面磨损",
        "short_action": "核对面单 / 正常放行",
        "handling_plan": "检查外箱面单与条码清晰度，必要时补打面单后可正常进入分拣流转。",
        "fill_hex": "#CBD5E1",
        "stroke_hex": "#475569",
    },
    "damage": {
        "label": "破损区域",
        "short_action": "现场核验 / 加固换箱",
        "handling_plan": "结合严重程度等级与破损位置核验内件完好性，必要时更换外箱加固。",
        "fill_hex": "#FFB9A8",
        "stroke_hex": "#E05A47",
    },
}


def mask_centroid(mask: np.ndarray) -> tuple[int, int]:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return 0, 0
    return int(round(float(xs.mean()))), int(round(float(ys.mean())))


def encode_region_mask_png(mask: np.ndarray, region_id: int) -> tuple[int, int, str]:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return 0, 0, ""
    left, right = int(xs.min()), int(xs.max()) + 1
    top, bottom = int(ys.min()), int(ys.max()) + 1
    crop = mask[top:bottom, left:right]
    # Fast OpenCV BGRA PNG encode (compress_level=1): >10x faster than PIL default on large photos
    ch, cw = crop.shape
    bgra = np.zeros((ch, cw, 4), dtype=np.uint8)
    bgra[:, :, 2] = min(255, region_id)  # Red channel encodes region_id (exact compatibility with PIL RGBA)
    bgra[:, :, 3] = crop.astype(np.uint8) * 255
    ok, buf = cv2.imencode(".png", bgra, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        return 0, 0, ""
    return left, top, b64encode(buf.tobytes()).decode("ascii")


def _solid_parcel_domain(parcel_mask: np.ndarray | None, h: int, w: int, *, dilate_frac: float = 0.0) -> np.ndarray:
    """Fill interior holes in parcel_mask (YOLO overlap_mask carves holes out of parcel where damage sits)."""
    if parcel_mask is None or parcel_mask.shape != (h, w) or not np.any(parcel_mask):
        return np.ones((h, w), dtype=bool)
    u8 = parcel_mask.astype(np.uint8) * 255
    contours, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros((h, w), dtype=np.uint8)
    if contours:
        cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    else:
        filled = u8
    if dilate_frac > 0.0:
        ys, xs = np.nonzero(filled)
        if len(xs):
            span = max(xs.max() - xs.min(), ys.max() - ys.min())
            k = max(5, int(round(span * dilate_frac)) | 1)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            filled = cv2.dilate(filled, kernel)
    return filled > 0


def extract_heatmap_regions(
    heatmap_full: np.ndarray,
    parcel_mask: np.ndarray | None,
    exclude_mask: np.ndarray,
    *,
    response_thresh: float = 0.45,
    min_area_ratio: float = 0.012,
    max_area_ratio: float = 0.65,
) -> tuple[np.ndarray, float]:
    """Threshold a full-resolution spatial heatmap strictly clipped to a valid solid parcel_mask."""
    h, w = heatmap_full.shape[:2]
    # Hard constraint: heatmaps MUST be clipped to a valid parcel mask (never full-image background).
    if parcel_mask is None or parcel_mask.shape != (h, w) or not np.any(parcel_mask):
        return np.zeros((h, w), dtype=bool), 0.0
    domain = _solid_parcel_domain(parcel_mask, h, w, dilate_frac=0.02)
    domain_px = max(1, int(domain.sum()))

    cand = (heatmap_full >= response_thresh) & domain & (~exclude_mask)
    if not np.any(cand):
        return np.zeros((h, w), dtype=bool), 0.0

    # Smooth morphological cleanup, then re-enforce strict domain & non-overlap with Tier-1 exclude_mask
    k = max(5, (min(h, w) // 80) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    cleaned = cv2.morphologyEx(cand.astype(np.uint8) * 255, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)
    cleaned = np.where(domain & (~exclude_mask), cleaned, 0).astype(np.uint8)

    num_labels, comp_map, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    kept = np.zeros((h, w), dtype=bool)
    peak_val = 0.0
    for cid in range(1, num_labels):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        ratio = area / domain_px
        if ratio < min_area_ratio:
            continue
        comp = (comp_map == cid) & domain & (~exclude_mask)
        if ratio > max_area_ratio:
            # Restrict overly broad blob to upper-response core
            sub_t = float(np.percentile(heatmap_full[comp], 55))
            comp = comp & (heatmap_full >= max(response_thresh, sub_t))
        if int(comp.sum()) / domain_px >= min_area_ratio * 0.7:
            kept |= comp
            peak_val = max(peak_val, float(heatmap_full[comp].max()))
    return kept, peak_val


def build_two_tier_regions(
    *,
    image_shape: tuple[int, int],
    parcel_mask: np.ndarray | None,
    seg_damage_items: list[tuple[np.ndarray, float, str]],
    heatmaps_full: dict[str, np.ndarray] | None,
    defect_flags: dict[str, tuple[bool, float]],
    is_damaged: bool,
    primary_defect: str | None = None,
    heatmap_thresholds: dict[str, dict[str, float]] | None = None,
) -> tuple[list[dict], list[tuple[np.ndarray, dict]], str, str]:
    """Assemble Tier-1 segmentation masks + Tier-2 heatmap fallback/supplement masks.

    Returns: (regions_json, region_mask_pairs, localization_status, localization_note)
    """
    h, w = image_shape
    if not is_damaged:
        return [], [], "intact", "未检出明显破损、受潮或扁塌区域。"
    # Use hole-filled + slightly dilated parcel domain so edge tears/holes carved out of YOLO parcel mask are preserved
    domain = _solid_parcel_domain(parcel_mask, h, w, dilate_frac=0.04)
    domain_px = max(1, int(domain.sum()))

    regions: list[dict] = []
    pairs: list[tuple[np.ndarray, dict]] = []
    seg_union = np.zeros((h, w), dtype=bool)

    # --- Tier 1: Segmentation masks ('分割区域', #FFB9A8, alpha=0.28) ---
    style_seg = TIER_STYLES["seg_damage"]
    dtype_default = primary_defect if primary_defect in DEFECT_META else "damage"
    meta_default = DEFECT_META[dtype_default]

    for mask, conf, _raw_lbl in seg_damage_items:
        raw_m = np.asarray(mask, dtype=bool)
        raw_px = int(raw_m.sum())
        if raw_px < max(16, int(domain_px * 0.0005)):
            continue
        # Keep the full predicted damage polygon whenever it touches/lies on the parcel domain
        overlap_ratio = int((raw_m & domain).sum()) / max(1, raw_px)
        if parcel_mask is not None and np.any(parcel_mask) and overlap_ratio < 0.15:
            continue
        clipped = raw_m & domain if overlap_ratio >= 0.85 else raw_m
        pixels = int(clipped.sum())
        if pixels < max(16, int(domain_px * 0.0005)):
            continue
        seg_union |= clipped
        left, top, png_b64 = encode_region_mask_png(clipped, len(regions) + 1)
        cx, cy = mask_centroid(clipped)
        entry = {
            "pixels": pixels,
            "percent": round(100.0 * pixels / domain_px, 2),
            "confidence": round(float(conf), 4),
            "left": left,
            "top": top,
            "mask_png": png_b64,
            "source": "seg_mask",
            "evidence_tier": style_seg["evidence_tier"],
            "evidence_label": style_seg["evidence_label"],
            "damage_type": dtype_default,
            "damage_type_label": meta_default["label"],
            "type_confidence": round(float(conf), 4),
            "type_source": "dl_seg_v2",
            "type_reason": f"YOLO11n-seg v2 分割定位区域（占可见箱体 {100.0 * pixels / domain_px:.1f}%）。",
            "color": style_seg["fill_hex"],
            "fill_rgb": list(style_seg["fill_rgb"]),
            "stroke_color": style_seg["stroke_hex"],
            "stroke_rgb": list(style_seg["stroke_rgb"]),
            "alpha": style_seg["alpha"],
            "handling_plan": meta_default["handling_plan"],
            "short_action": meta_default["short_action"],
            "centroid": [cx, cy],
        }
        regions.append(entry)
        pairs.append((clipped, entry))

    # --- Tier 2: Calibrated Spatial Heatmap Fallback / Supplemental ('疑似区域', alpha=0.22) ---
    # Priority when multiple heatmaps overlap on non-seg pixels: highest calibrated response wins.
    hm_cfg = heatmap_thresholds or {}
    if heatmaps_full:
        candidate_maps: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

        # Always check wet and collapse when their DL defect heads fired
        for defect_key, style_key in (("wet", "heatmap_wet"), ("collapse", "heatmap_collapse")):
            fired, prob = defect_flags.get(defect_key, (False, 0.0))
            if fired and defect_key in heatmaps_full:
                cfg = hm_cfg.get(defect_key, {})
                resp_t = float(cfg.get("response_threshold", 0.42))
                area_t = float(cfg.get("min_area_ratio", 0.012))
                hmap = heatmaps_full[defect_key]
                mask_hm, peak = extract_heatmap_regions(
                    hmap, parcel_mask, seg_union, response_thresh=resp_t, min_area_ratio=area_t
                )
                if np.any(mask_hm):
                    candidate_maps[defect_key] = (mask_hm, hmap, prob)

        # If damaged overall AND seg produced no mask AND neither wet/collapse heatmap explained it,
        # use the general damage spatial heatmap channel as Tier-2 fallback
        if is_damaged and not np.any(seg_union) and not candidate_maps and "damage" in heatmaps_full:
            cfg = hm_cfg.get("damage", {})
            resp_t = float(cfg.get("response_threshold", 0.42))
            area_t = float(cfg.get("min_area_ratio", 0.012))
            hmap = heatmaps_full["damage"]
            mask_hm, peak = extract_heatmap_regions(
                hmap, parcel_mask, seg_union, response_thresh=resp_t, min_area_ratio=area_t
            )
            if np.any(mask_hm):
                candidate_maps["damage"] = (mask_hm, hmap, peak)

        # Resolve overlapping Tier-2 pixels by highest calibrated heatmap response
        if len(candidate_maps) > 1:
            keys = list(candidate_maps.keys())
            score_stack = np.stack(
                [np.where(candidate_maps[k][0], candidate_maps[k][1], -1.0) for k in keys],
                axis=0,
            )
            winner = np.argmax(score_stack, axis=0)
            any_win = score_stack.max(axis=0) >= 0.0
            resolved = {}
            for idx, k in enumerate(keys):
                m_k = any_win & (winner == idx)
                if np.any(m_k):
                    resolved[k] = (m_k, candidate_maps[k][1], candidate_maps[k][2])
            candidate_maps = resolved

        style_lookup = {
            "wet": TIER_STYLES["heatmap_wet"],
            "collapse": TIER_STYLES["heatmap_collapse"],
            "damage": TIER_STYLES["heatmap_damage"],
        }
        for key, (mask_hm, hmap, prob) in candidate_maps.items():
            pixels = int(mask_hm.sum())
            if pixels < 16:
                continue
            st = style_lookup[key]
            d_key = key if key in ("wet", "collapse") else dtype_default
            meta = DEFECT_META.get(d_key, DEFECT_META["damage"])
            left, top, png_b64 = encode_region_mask_png(mask_hm, len(regions) + 1)
            cx, cy = mask_centroid(mask_hm)
            entry = {
                "pixels": pixels,
                "percent": round(100.0 * pixels / domain_px, 2),
                "confidence": round(float(prob), 4),
                "left": left,
                "top": top,
                "mask_png": png_b64,
                "source": "heatmap_fallback",
                "evidence_tier": st["evidence_tier"],
                "evidence_label": st["evidence_label"],
                "damage_type": d_key,
                "damage_type_label": meta["label"],
                "type_confidence": round(float(prob), 4),
                "type_source": "dl_heatmap_v2",
                "type_reason": f"BoxInspectNet 空间热图补充定位「{meta['label']}」疑似区域（响应峰值 {float(hmap[mask_hm].max()):.2f}）。",
                "color": st["fill_hex"],
                "fill_rgb": list(st["fill_rgb"]),
                "stroke_color": st["stroke_hex"],
                "stroke_rgb": list(st["stroke_rgb"]),
                "alpha": st["alpha"],
                "handling_plan": meta["handling_plan"],
                "short_action": meta["short_action"],
                "centroid": [cx, cy],
            }
            regions.append(entry)
            pairs.append((mask_hm, entry))

    has_seg = any(r["evidence_tier"] == "seg_mask" for r in regions)
    has_hm = any(r["evidence_tier"] == "heatmap_fallback" for r in regions)
    if has_seg and has_hm:
        loc_status = "seg_and_heatmap"
        loc_note = "已融合分割区域（浅珊瑚）与深度学习热图疑似区域（浅蓝/浅紫），保留底图纹理清晰可见。"
    elif has_seg:
        loc_status = "seg_mask"
        loc_note = "浅珊瑚色分割掩码已覆盖检出的破损区域，可清晰透视底图破损纹理。"
    elif has_hm:
        loc_status = "heatmap_fallback"
        loc_note = "分割未覆盖全部区域，已自动启用深度学习空间热图进行浅色疑似区域标注。"
    elif is_damaged:
        loc_status = "insufficient_evidence"
        loc_note = "已判定破损，定位证据不足"
    else:
        loc_status = "intact"
        loc_note = "未检出明显破损、受潮或扁塌区域。"

    return regions, pairs, loc_status, loc_note


def render_two_tier_overlay_png(
    rgb: np.ndarray,
    parcel_mask: np.ndarray | None,
    region_pairs: list[tuple[np.ndarray, dict]],
    *,
    show_parcel_contour: bool = True,
) -> bytes:
    """Render translucent pastel PNG overlay (Tier 1 alpha=0.28, Tier 2 alpha=0.22)."""
    base = rgb.astype(np.float32).copy()
    h, w = base.shape[:2]

    if show_parcel_contour and parcel_mask is not None and parcel_mask.shape == (h, w) and np.any(parcel_mask):
        parcel_u8 = parcel_mask.astype(np.uint8) * 255
        contours, _ = cv2.findContours(parcel_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(base, contours, -1, (16, 185, 129), max(2, int(min(h, w) / 260)))

    # Draw Tier-2 first, then Tier-1 so Tier-1 always takes visual precedence
    ordered = sorted(region_pairs, key=lambda item: 0 if item[1].get("evidence_tier") == "heatmap_fallback" else 1)
    seg_written = np.zeros((h, w), dtype=bool)
    for mask, meta in ordered:
        if mask is None or mask.shape != (h, w) or not np.any(mask):
            continue
        is_seg = meta.get("evidence_tier") == "seg_mask"
        draw_mask = mask if is_seg else (mask & (~seg_written))
        if not np.any(draw_mask):
            continue
        if is_seg:
            seg_written |= draw_mask
        alpha = float(meta.get("alpha", 0.28 if is_seg else 0.22))
        fill = np.array(meta.get("fill_rgb", (255, 185, 168)), dtype=np.float32)
        stroke = tuple(int(c) for c in meta.get("stroke_rgb", (224, 90, 71)))
        base[draw_mask] = base[draw_mask] * (1.0 - alpha) + fill * alpha
        contours, _ = cv2.findContours(draw_mask.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(base, contours, -1, stroke, max(1, int(min(h, w) / 300)))

    out_rgb = np.clip(base, 0, 255).astype(np.uint8)
    radius = max(10, min(16, int(min(h, w) / 46)))
    font_scale = max(0.45, radius / 22.0)
    for index, (mask, meta) in enumerate(region_pairs, start=1):
        cx, cy = meta.get("centroid") or mask_centroid(mask)
        stroke = tuple(int(c) for c in meta.get("stroke_rgb", (224, 90, 71)))
        cv2.circle(out_rgb, (cx, cy), radius, stroke, -1, lineType=cv2.LINE_AA)
        cv2.circle(out_rgb, (cx, cy), radius, (255, 255, 255), 2, lineType=cv2.LINE_AA)
        tag = str(index)
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        cv2.putText(
            out_rgb, tag, (cx - tw // 2, cy + th // 2),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2, lineType=cv2.LINE_AA,
        )

    out_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", out_bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if ok:
        return buf.tobytes()
    out = BytesIO()
    Image.fromarray(out_rgb, mode="RGB").save(out, format="PNG", compress_level=1)
    return out.getvalue()
