"""Production Dual-Engine Pure-CPU ONNX Runtime Pipeline (cvbox v2).

Engines (all pure CPU ONNX Runtime, zero PyTorch dependency at serve time):
  1. models/cvbox-seg-v2-416.onnx     — Upgraded YOLO11n-seg (416x416, parcel + damage)
  2. models/cvbox-inspect-v2-224.onnx — BoxInspectNet (MobileNetV3-Small + Physics-Spectral
                                         Gated Fusion + Concept-Residual CORAL + Spatial Heatmap)
  3. models/manifest.json             — Validation-frozen temperature scaling, L2 fusion weights,
                                         per-defect thresholds, and heatmap overlay gates.

Compatible with Apple Silicon (M-series) and Intel Core i5-1240P CPU.
"""

from __future__ import annotations

import ast
import json
import os
from base64 import b64encode
from functools import lru_cache
from io import BytesIO
from time import perf_counter

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

from .detector import ROOT, suppress
from .grading import grade_masks, select_parcel_and_damage_masks
from .overlay_renderer import (
    DEFECT_META,
    _solid_parcel_domain,
    build_two_tier_regions,
    render_two_tier_overlay_png,
)
from .vision_priors import INSPECT_SIZE, prepare_inspect_inputs, project_heatmap_to_original

SEG_V2_ONNX = ROOT / "models" / "cvbox-seg-v2-416.onnx"
INSPECT_V2_ONNX = ROOT / "models" / "cvbox-inspect-v2-224.onnx"
MANIFEST_PATH = ROOT / "models" / "manifest.json"
LEGACY_SEG_ONNX = ROOT / "models" / "yolo11n-seg-damage.onnx"

DEFECT_NAMES = ("wet", "collapse", "tear", "hole", "corner", "open_seam", "abrasion")
GRADE_NAMES = ("完好", "轻度", "中度", "重度")
LOW_CONFIDENCE_THRESHOLD = 0.50

DEFAULT_CALIBRATION = {
    "fusion_weights": [0.60, 1.15, 0.08],
    "fusion_bias": -0.52,
    "fusion_temperature": 1.0,
    "binary_threshold": 0.58,
    "seg_confidence": 0.15,
    "coral_cuts": [0.35, 1.10, 2.45],
    "defect_thresholds": {
        "wet": 0.45,
        "collapse": 0.45,
        "tear": 0.45,
        "hole": 0.45,
        "corner": 0.45,
        "open_seam": 0.45,
        "abrasion": 0.45,
    },
    "heatmap_thresholds": {
        "damage": {"response_threshold": 0.48, "min_area_ratio": 0.012},
        "wet": {"response_threshold": 0.48, "min_area_ratio": 0.012},
        "collapse": {"response_threshold": 0.48, "min_area_ratio": 0.012},
    },
}

GRADE_HANDLING = {
    "完好": ("正常放行", "深度学习四级分级判定为完好，外观无明显破损、受潮或结构扁塌，按标准流程放行。"),
    "轻度": ("现场加固放行", "判定为轻度破损（局部浅表或边角磕碰），建议现场胶带/护角加固后放行。"),
    "中度": ("换箱验视", "判定为中度破损（明显裂口、局部扁塌或成片受潮），建议开箱核验内件并更换新外箱。"),
    "重度": ("拦截定损理赔", "判定为重度破损（严重扁塌、大面积破裂或内件外露风险），立即拦截滞留、拍照留证并启动定损理赔。"),
}


def _cpu_threads() -> int:
    env_t = (os.getenv("CVBOX_ORT_THREADS") or os.getenv("CVBOX_CPU_THREADS") or "").strip()
    if env_t.isdigit() and int(env_t) > 0:
        return int(env_t)
    # Cap at 4 threads to stay cleanly on Intel i5-1240P 4 P-cores & Apple Silicon P-cores
    cores = os.cpu_count() or 4
    return min(4, max(1, cores // 2 if cores >= 8 else cores))


def _session_options() -> ort.SessionOptions:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = _cpu_threads()
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return opts


def v2_models_ready() -> bool:
    return SEG_V2_ONNX.is_file() and INSPECT_V2_ONNX.is_file()


@lru_cache(maxsize=1)
def load_manifest() -> dict:
    if MANIFEST_PATH.is_file():
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return {"version": "2.0.0-uncalibrated", "calibration": DEFAULT_CALIBRATION}


def clear_caches() -> None:
    load_manifest.cache_clear()
    load_seg_v2_session.cache_clear()
    load_inspect_v2_session.cache_clear()


@lru_cache(maxsize=1)
def load_seg_v2_session():
    path = SEG_V2_ONNX if SEG_V2_ONNX.is_file() else LEGACY_SEG_ONNX
    if not path.is_file():
        raise RuntimeError(f"Segmentation ONNX model missing: {SEG_V2_ONNX}")
    sess = ort.InferenceSession(str(path), sess_options=_session_options(), providers=["CPUExecutionProvider"])
    raw_names = sess.get_modelmeta().custom_metadata_map.get("names", "{0: 'parcel', 1: 'damage'}")
    meta = ast.literal_eval(raw_names)
    names = {int(k): str(v).strip().lower() for k, v in meta.items()}
    return sess, names, path.name


@lru_cache(maxsize=1)
def load_inspect_v2_session():
    if not INSPECT_V2_ONNX.is_file():
        raise RuntimeError(f"BoxInspectNet ONNX model missing: {INSPECT_V2_ONNX}")
    sess = ort.InferenceSession(str(INSPECT_V2_ONNX), sess_options=_session_options(), providers=["CPUExecutionProvider"])
    return sess


def _letterbox_seg(rgb: np.ndarray, size: int = 416):
    orig_h, orig_w = rgb.shape[:2]
    scale = min(size / orig_w, size / orig_h)
    sw, sh = max(1, int(round(orig_w * scale))), max(1, int(round(orig_h * scale)))
    dw = (size - sw) / 2.0
    dh = (size - sh) / 2.0
    resized = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    canvas = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    if canvas.shape[0] != size or canvas.shape[1] != size:
        canvas = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_LINEAR)
    tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    return tensor, left, top, sw, sh, size, size


def run_seg_v2(rgb: np.ndarray, *, size: int = 416, confidence: float = 0.25):
    sess, names, model_name = load_seg_v2_session()
    # Respect fixed ONNX spatial input shape if static
    in_shape = sess.get_inputs()[0].shape
    fixed_size = int(in_shape[2]) if (len(in_shape) == 4 and isinstance(in_shape[2], int)) else size
    orig_h, orig_w = rgb.shape[:2]
    tensor, pad_l, pad_t, sw, sh, in_w, in_h = _letterbox_seg(rgb, fixed_size)

    t0 = perf_counter()
    raw_det, raw_proto = sess.run(None, {sess.get_inputs()[0].name: tensor})
    seg_ms = (perf_counter() - t0) * 1000.0

    num_classes = len(names)
    preds = raw_det[0].T  # (N, 4 + nc + 32)
    class_scores = preds[:, 4 : 4 + num_classes]
    dmg_cols = [cid for cid, cname in names.items() if cname != "parcel"]
    max_raw_dmg_conf = float(class_scores[:, dmg_cols].max()) if dmg_cols else 0.0

    best_scores = class_scores.max(axis=1)
    best_classes = class_scores.argmax(axis=1)
    # Keep parcel candidates down to 0.30 and damage down to requested confidence
    floor_conf = min(confidence, 0.25)
    keep = best_scores >= floor_conf
    if not np.any(keep):
        return [], [], np.zeros((0, orig_h, orig_w), dtype=bool), [], seg_ms, max_raw_dmg_conf, model_name

    preds = preds[keep]
    scores = best_scores[keep]
    classes = best_classes[keep]
    centers, halves = preds[:, :2], preds[:, 2:4] / 2.0
    boxes_in = np.concatenate((centers - halves, centers + halves), axis=1)
    offsets = classes.astype(np.float32)[:, None] * 7680.0
    kept = suppress(boxes_in + offsets, scores, threshold=0.50)[:30]
    if not kept:
        return [], [], np.zeros((0, orig_h, orig_w), dtype=bool), [], seg_ms, max_raw_dmg_conf, model_name

    boxes_in = boxes_in[kept]
    scores = scores[kept]
    classes = classes[kept]
    mask_coeffs = preds[kept, 4 + num_classes :]

    proto = raw_proto[0]
    nm, mh, mw = proto.shape
    logits = np.clip(mask_coeffs @ proto.reshape(nm, -1), -30.0, 30.0)
    prob_masks = (1.0 / (1.0 + np.exp(-logits))).reshape(-1, mh, mw)

    sx, sy = mw / float(in_w), mh / float(in_h)
    x1_p, y1_p = int(round(pad_l * sx)), int(round(pad_t * sy))
    x2_p = max(x1_p + 1, int(round((pad_l + sw) * sx)))
    y2_p = max(y1_p + 1, int(round((pad_t + sh) * sy)))

    xyxyn_list, label_list, conf_list = [], [], []
    kept_masks = []
    for i in range(len(kept)):
        lbl = names[int(classes[i])]
        sc = float(scores[i])
        if lbl != "parcel" and sc < confidence:
            continue
        bx1 = float(np.clip((boxes_in[i, 0] - pad_l) / sw, 0.0, 1.0))
        by1 = float(np.clip((boxes_in[i, 1] - pad_t) / sh, 0.0, 1.0))
        bx2 = float(np.clip((boxes_in[i, 2] - pad_l) / sw, 0.0, 1.0))
        by2 = float(np.clip((boxes_in[i, 3] - pad_t) / sh, 0.0, 1.0))
        cropped = prob_masks[i, y1_p:y2_p, x1_p:x2_p]
        upsampled = cv2.resize(cropped, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        px1, py1 = int(np.floor(bx1 * orig_w)), int(np.floor(by1 * orig_h))
        px2, py2 = int(np.ceil(bx2 * orig_w)), int(np.ceil(by2 * orig_h))
        binary = np.zeros((orig_h, orig_w), dtype=bool)
        if px2 > px1 and py2 > py1:
            binary[py1:py2, px1:px2] = upsampled[py1:py2, px1:px2] > 0.5
        xyxyn_list.append([bx1, by1, bx2, by2])
        label_list.append(lbl)
        conf_list.append(sc)
        kept_masks.append(binary)

    full_masks = np.stack(kept_masks, axis=0) if kept_masks else np.zeros((0, orig_h, orig_w), dtype=bool)
    return xyxyn_list, label_list, full_masks, conf_list, seg_ms, max_raw_dmg_conf, model_name


def run_inspect_v2(rgb: np.ndarray, parcel_mask: np.ndarray | None):
    sess = load_inspect_v2_session()
    t_pre = perf_counter()
    rgb_t, prior_t, meta = prepare_inspect_inputs(rgb, parcel_mask, size=INSPECT_SIZE)
    pre_ms = (perf_counter() - t_pre) * 1000.0

    t0 = perf_counter()
    outputs = sess.run(None, {"rgb": rgb_t, "prior": prior_t})
    inspect_ms = (perf_counter() - t0) * 1000.0

    grade_probs = outputs[0][0].astype(np.float64)  # (4,)
    cum_probs = outputs[1][0].astype(np.float64)    # (3,)
    defect_probs = outputs[2][0].astype(np.float64) # (7,)
    heatmaps_28 = outputs[3][0].astype(np.float32)  # (3, 28, 28)
    concept_contrib = outputs[4][0].astype(np.float64) if len(outputs) >= 5 else np.zeros(8, dtype=np.float64)

    heatmaps_full = {
        "damage": project_heatmap_to_original(heatmaps_28[0], meta),
        "wet": project_heatmap_to_original(heatmaps_28[1], meta),
        "collapse": project_heatmap_to_original(heatmaps_28[2], meta),
    }
    prior_summary = {
        "moisture_lum_drop": round(float(prior_t[0, 0].mean()), 4),
        "moisture_chroma_cue": round(float(prior_t[0, 1].mean()), 4),
        "crease_gradient_energy": round(float(prior_t[0, 2].mean()), 4),
        "spectral_roughness": round(float(prior_t[0, 3].mean()), 4),
    }
    return {
        "grade_probs": grade_probs,
        "cum_probs": cum_probs,
        "defect_probs": defect_probs,
        "heatmaps_full": heatmaps_full,
        "concept_contrib": concept_contrib,
        "prior_summary": prior_summary,
        "used_parcel_crop": bool(meta["used_parcel"]),
        "pre_ms": pre_ms,
        "inspect_ms": inspect_ms,
    }


def _safe_logit(prob: float) -> float:
    p = float(np.clip(prob, 1e-4, 1.0 - 1e-4))
    return float(np.log(p / (1.0 - p)))


def compute_fused_damage_score(
    *,
    cum_dmg_prob: float,
    seg_dmg_conf: float,
    defect_probs: np.ndarray,
    seg_area_ratio: float,
    calibration: dict,
) -> float:
    """Validation-calibrated L2 logistic regression + temperature scaling binary damage score.

    Uses smooth log-odds / log1p transforms so low-confidence YOLO11n-seg damage responses
    retain full ranking power alongside BoxInspectNet CORAL P(y>=1) and max defect probability.
    """
    coral_logit = _safe_logit(cum_dmg_prob)
    seg_log = float(np.log1p(max(0.0, float(seg_dmg_conf)) * 25.0))
    max_def_logit = _safe_logit(float(defect_probs.max()))
    feats = np.array([coral_logit, seg_log, max_def_logit], dtype=np.float64)
    w = np.asarray(calibration.get("fusion_weights", DEFAULT_CALIBRATION["fusion_weights"]), dtype=np.float64)
    b = float(calibration.get("fusion_bias", DEFAULT_CALIBRATION["fusion_bias"]))
    temp = max(0.2, float(calibration.get("fusion_temperature", 1.0)))
    if len(w) != len(feats):
        return float(np.clip(cum_dmg_prob, 1e-4, 1.0 - 1e-4))
    z = (float(np.dot(w, feats)) + b) / temp
    return float(1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0))))


def predict_coral_grade(cum_probs: np.ndarray, *, is_damaged: bool, calibration: dict) -> int:
    """Map CORAL expected severity E[y] = sum(P(y>=k)) through val-frozen monotonic cutpoints."""
    if not is_damaged:
        return 0
    cuts = calibration.get("coral_cuts") or DEFAULT_CALIBRATION["coral_cuts"]
    exp_y = float(np.asarray(cum_probs, dtype=np.float64).sum())
    if len(cuts) == 3:
        grade_idx = int(np.digitize(exp_y, [float(cuts[0]), float(cuts[1]), float(cuts[2])]))
        return max(1, min(3, grade_idx))
    return 1 + int(np.argmax(np.asarray(cum_probs)))


def _build_handling_plans_v2(grade_name: str, active_types: list[str], parcel_ok: bool) -> list[dict]:
    plans = []
    if not parcel_ok:
        plans.append(
            {
                "category": "no_parcel",
                "label": "未检出完整箱体轮廓（整图回退推理）",
                "action": "建议人工复核",
                "plan": "分割模型未检出完整主箱体掩码，已自动回退至整图深度学习分类，建议人工核验拍摄角度。",
                "color": "#d97706",
            }
        )
    action, summary = GRADE_HANDLING.get(grade_name, GRADE_HANDLING["完好"])
    grade_colors = {"完好": "#0f766e", "轻度": "#ca8a04", "中度": "#ea580c", "重度": "#dc2626"}
    plans.append(
        {
            "category": "grade",
            "label": f"{grade_name}等级处置（CORAL 深度学习分级）",
            "action": action,
            "plan": summary,
            "color": grade_colors.get(grade_name, "#1d2433"),
        }
    )
    for code in active_types:
        meta = DEFECT_META.get(code)
        if not meta:
            continue
        plans.append(
            {
                "category": code,
                "label": meta["label"],
                "action": meta["short_action"],
                "plan": meta["handling_plan"],
                "color": meta["stroke_hex"],
            }
        )
    return plans


def analyze_parcel_v2(
    jpeg: bytes,
    *,
    size: int = 416,
    threshold: float | None = None,
    include_regions: bool = True,
    include_overlay: bool = False,
) -> dict:
    """Full dual-engine v2 inference returning 4-level CORAL grade, wet/collapse DL verdicts,
    faithful concept attributions, and two-tier light-color translucent damage overlays."""
    started = perf_counter()
    manifest = load_manifest()
    cal = {**DEFAULT_CALIBRATION, **(manifest.get("calibration") or {})}
    seg_conf = float(threshold if threshold is not None else cal.get("seg_confidence", 0.25))
    bin_thresh = float(cal.get("binary_threshold", 0.50))
    defect_thresh = {**DEFAULT_CALIBRATION["defect_thresholds"], **(cal.get("defect_thresholds") or {})}
    hm_thresh = {**DEFAULT_CALIBRATION["heatmap_thresholds"], **(cal.get("heatmap_thresholds") or {})}

    with Image.open(jpeg if hasattr(jpeg, "read") else BytesIO(jpeg)) as src:
        rgb = np.asarray(ImageOps.exif_transpose(src).convert("RGB"))
    h, w = rgb.shape[:2]

    # 1. Segmentation engine
    xyxyn_list, raw_labels, full_masks, conf_list, seg_ms, max_raw_dmg_conf, seg_model_name = run_seg_v2(
        rgb, size=size, confidence=seg_conf
    )
    parcel_mask, dmg_indexed, parcel_index = select_parcel_and_damage_masks(raw_labels, full_masks, conf_list)
    solid_parcel = _solid_parcel_domain(parcel_mask, h, w) if parcel_mask is not None else None
    # Edge/top rip-offs (e.g. torn open carton flap) can sit partly outside the intact parcel silhouette;
    # include any damage mask touching the slightly dilated parcel domain so damage_percent isn't clipped away.
    effective_parcel = solid_parcel
    if solid_parcel is not None and dmg_indexed:
        dilated_parcel = _solid_parcel_domain(parcel_mask, h, w, dilate_frac=0.04)
        touching_union = np.zeros((h, w), dtype=bool)
        for _, dm in dmg_indexed:
            if np.any(dm & dilated_parcel):
                touching_union |= dm
        if np.any(touching_union):
            effective_parcel = solid_parcel | touching_union
    area_grade = grade_masks(effective_parcel, (m for _, m in dmg_indexed))
    seg_area_ratio = (area_grade.damage_pixels / area_grade.parcel_pixels) if (area_grade.status == "ok" and area_grade.parcel_pixels) else 0.0

    # 2. BoxInspectNet multi-task engine (parcel crop or whole-image letterbox fallback)
    insp = run_inspect_v2(rgb, parcel_mask)
    grade_probs = insp["grade_probs"]
    cum_probs = insp["cum_probs"]
    defect_probs = insp["defect_probs"]
    concept_contrib = insp["concept_contrib"]

    # 3. Calibrated binary damage fusion
    damage_score = compute_fused_damage_score(
        cum_dmg_prob=float(cum_probs[0]),
        seg_dmg_conf=max_raw_dmg_conf,
        defect_probs=defect_probs,
        seg_area_ratio=seg_area_ratio,
        calibration=cal,
    )
    # 4. 7-class multi-label DL defects
    defect_flags: dict[str, tuple[bool, float]] = {}
    defect_scores: dict[str, float] = {}
    active_defects: list[str] = []
    for idx, name in enumerate(DEFECT_NAMES):
        prob = float(defect_probs[idx])
        th = float(defect_thresh.get(name, 0.45))
        fired = prob >= th
        defect_flags[name] = (fired, prob)
        defect_scores[name] = round(prob, 4)
        if fired:
            active_defects.append(name)

    wet_fired, wet_prob = defect_flags["wet"]
    col_fired, col_prob = defect_flags["collapse"]

    # Unified binary damage gate (exact parity with scripts/calibrate_and_eval_v2.py):
    # a parcel with verified high-confidence moisture damage is damaged even without structural holes.
    is_damaged = (damage_score >= bin_thresh) or bool(wet_fired)

    # 5. 4-level CORAL severity grade decision (exact same frozen gate as offline eval)
    pred_grade_idx = predict_coral_grade(
        cum_probs,
        is_damaged=bool(is_damaged),
        calibration=cal,
    )
    grade_name = GRADE_NAMES[pred_grade_idx]
    expected_severity = round(float(cum_probs.sum()), 3)

    # 6. Status & review triggers
    triggers: list[str] = []
    review_reason = None
    if parcel_mask is None:
        triggers.append("no_parcel")
    if is_damaged:
        status = "damaged"
    elif wet_fired or col_fired or damage_score >= max(0.15, bin_thresh * 0.65):
        status = "review"
        triggers.append("low_confidence")
        review_reason = "融合破损概率处于复核灰区或单项缺陷告警，已自动推送人工复核。"
    else:
        status = "normal"

    if wet_fired or col_fired:
        triggers.append("condition_alert")
    if pred_grade_idx == 3:
        triggers.append("severe_damage")

    # 7. Two-tier light-color translucent overlay regions
    seg_damage_items = [(mask, conf_list[idx], raw_labels[idx]) for idx, mask in dmg_indexed]
    primary_defect = active_defects[0] if active_defects else ("damage" if status == "damaged" else None)
    regions, region_pairs, loc_status, loc_note = build_two_tier_regions(
        image_shape=(h, w),
        parcel_mask=parcel_mask,
        seg_damage_items=seg_damage_items,
        heatmaps_full=insp["heatmaps_full"],
        defect_flags=defect_flags,
        is_damaged=(status == "damaged"),
        primary_defect=primary_defect,
        heatmap_thresholds=hm_thresh,
    )
    if loc_status == "insufficient_evidence":
        triggers.append("insufficient_localization")
        review_reason = review_reason or "已判定破损，定位证据不足，建议人工复核定位。"

    # 8. Faithful Concept-Residual Explainability Decomposition
    pos_contribs = [max(0.0, float(concept_contrib[i])) for i in range(len(DEFECT_NAMES))]
    res_val = float(concept_contrib[len(DEFECT_NAMES)])
    denom_attr = sum(pos_contribs) + abs(res_val) + 1e-6
    concept_attributions = []
    for i, name in enumerate(DEFECT_NAMES):
        meta = DEFECT_META[name]
        concept_attributions.append(
            {
                "key": name,
                "label": meta["label"],
                "probability": round(float(defect_probs[i]), 4),
                "detected": bool(defect_flags[name][0]),
                "contribution": round(float(concept_contrib[i]), 4),
                "share_percent": round(100.0 * pos_contribs[i] / denom_attr, 1),
                "color": meta["stroke_hex"],
            }
        )
    concept_attributions.sort(key=lambda x: x["contribution"], reverse=True)

    max_conf = round(float(max(damage_score, float(grade_probs[pred_grade_idx]), max_raw_dmg_conf)), 4)
    if max_conf < LOW_CONFIDENCE_THRESHOLD and "low_confidence" not in triggers:
        triggers.append("low_confidence")
    needs_review = bool(triggers)
    if any(t in triggers for t in ("no_parcel", "severe_damage", "insufficient_localization", "low_confidence")):
        review_priority = "high"
    elif needs_review:
        review_priority = "normal"
    else:
        review_priority = "none"

    boxes = [
        {
            "xyxy": [round(float(v), 6) for v in xyxy],
            "confidence": round(float(sc), 4),
            "label": "parcel" if lbl == "parcel" else "damaged",
            "raw_label": lbl,
            "selected": idx == parcel_index,
        }
        for idx, (xyxy, sc, lbl) in enumerate(zip(xyxyn_list, conf_list, raw_labels))
    ]

    conditions = {
        "wet": {
            "detected": bool(wet_fired),
            "score": round(wet_prob, 4),
            "threshold": round(float(defect_thresh["wet"]), 3),
            "source": "dl_box_inspect_v2",
            "label": "检出箱子潮湿" if wet_fired else "未见明显潮湿",
            "reason": (
                f"BoxInspectNet 物理先验融合头判定受潮概率 {wet_prob * 100:.1f}%（≥ 阈值 {defect_thresh['wet'] * 100:.0f}%），"
                f"局部亮度衰减先验均值 {insp['prior_summary']['moisture_lum_drop']:.3f}。"
                if wet_fired
                else f"受潮概率 {wet_prob * 100:.1f}% 低于阈值，箱面明暗与水分先验正常。"
            ),
        },
        "collapse": {
            "detected": bool(col_fired),
            "score": round(col_prob, 4),
            "threshold": round(float(defect_thresh["collapse"]), 3),
            "source": "dl_box_inspect_v2",
            "label": "检出箱子扁塌/压塌" if col_fired else "未见明显扁塌",
            "reason": (
                f"BoxInspectNet 折痕先验融合头判定扁塌概率 {col_prob * 100:.1f}%（≥ 阈值 {defect_thresh['collapse'] * 100:.0f}%），"
                f"结构折痕梯度能量均值 {insp['prior_summary']['crease_gradient_energy']:.3f}。"
                if col_fired
                else f"扁塌概率 {col_prob * 100:.1f}% 低于阈值，箱体几何结构保持规整。"
            ),
        },
    }

    grading_payload = {
        "status": "ok",
        "grade": grade_name,
        "grade_level": int(pred_grade_idx),
        "grade_source": "coral_ordinal_dl",
        "expected_severity": expected_severity,
        "grade_probs": {GRADE_NAMES[i]: round(float(grade_probs[i]), 4) for i in range(4)},
        "cumulative_probs": {
            "P(>=轻度)": round(float(cum_probs[0]), 4),
            "P(>=中度)": round(float(cum_probs[1]), 4),
            "P(>=重度)": round(float(cum_probs[2]), 4),
        },
        "parcel_status": area_grade.status,
        "parcel_pixels": area_grade.parcel_pixels,
        "damage_pixels": area_grade.damage_pixels or 0,
        "damage_percent": round(float(area_grade.damage_percent), 2) if area_grade.damage_percent is not None else 0.0,
        "area_engineering_grade": area_grade.grade,
    }

    payload = {
        "engine": "cvbox-v2-dual-onnx-cpu",
        "seg_model": seg_model_name,
        "inspect_model": INSPECT_V2_ONNX.name,
        "status": status,
        "width": w,
        "height": h,
        "size": size,
        "threshold": round(seg_conf, 3),
        "binary_threshold": round(bin_thresh, 3),
        "damage_score": round(damage_score, 4),
        "max_confidence": max_conf,
        "boxes": boxes,
        "parcel_count": sum(1 for b in boxes if b["label"] == "parcel"),
        "grading": grading_payload,
        "damage_types": active_defects,
        "damage_type_labels": [DEFECT_META[t]["label"] for t in active_defects if t in DEFECT_META],
        "defect_scores": defect_scores,
        "conditions": conditions,
        "localization_status": loc_status,
        "localization_note": loc_note,
        "explainability": {
            "method": "Concept-Residual CORAL + Physics-Spectral Prior Gating",
            "concept_attributions": concept_attributions,
            "structural_residual": round(res_val, 4),
            "prior_summary": insp["prior_summary"],
            "used_parcel_crop": insp["used_parcel_crop"],
        },
        "handling_plans": _build_handling_plans_v2(grade_name, active_defects, parcel_mask is not None),
        "needs_review": needs_review,
        "review_priority": review_priority,
        "review_triggers": triggers,
        "review_reason": review_reason,
        "timing_ms": {
            "seg_onnx": round(seg_ms, 2),
            "prior_preprocess": round(insp["pre_ms"], 2),
            "inspect_onnx": round(insp["inspect_ms"], 2),
        },
        "model_ms": round(seg_ms + insp["inspect_ms"], 1),
    }

    if include_regions:
        payload["regions"] = regions
        if parcel_mask is not None:
            bgra = np.zeros((h, w, 4), dtype=np.uint8)
            bgra[:, :, 0] = 129  # B
            bgra[:, :, 1] = 185  # G
            bgra[:, :, 2] = 16   # R -> RGB (16, 185, 129) emerald
            bgra[:, :, 3] = parcel_mask.astype(np.uint8) * 255
            ok, buf = cv2.imencode(".png", bgra, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if ok:
                payload["parcel_mask_png"] = b64encode(buf.tobytes()).decode("ascii")
            payload["parcel_confidence"] = round(float(conf_list[parcel_index]), 4) if parcel_index is not None else None
            payload["parcel_area_ratio"] = round(float(area_grade.parcel_pixels / max(1, w * h)), 4)

    if include_overlay:
        t_ov = perf_counter()
        payload["_overlay_png"] = render_two_tier_overlay_png(rgb, parcel_mask, region_pairs)
        payload["timing_ms"]["overlay_render"] = round((perf_counter() - t_ov) * 1000.0, 2)

    payload["pipeline_ms"] = round((perf_counter() - started) * 1000.0, 1)
    return payload
