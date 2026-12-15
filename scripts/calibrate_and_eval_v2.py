"""Fit validation-only calibration & fusion, freeze models/manifest.json, and run full DoD evaluation.

Strict scientific protocol (GPT-6.2-Sol):
  - All fusion weights, temperature, binary threshold, 7 defect thresholds, and heatmap thresholds
    are fitted STRICTLY on benchmark-v1 val (77 images) and frozen into models/manifest.json.
  - Frozen models + frozen calibration are evaluated ONCE on strict-85 (binary), graded test (4-level),
    real wet/collapse test, and human-localized overlay coverage test.
  - Controlled synthetic wet stress test is reported strictly separately from real test metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from backend.detector import prepare as prepare_upload_image
from backend.dual_engine import (
    DEFECT_NAMES,
    GRADE_NAMES,
    INSPECT_V2_ONNX,
    MANIFEST_PATH,
    SEG_V2_ONNX,
    _safe_logit,
    clear_caches,
    compute_fused_damage_score,
    predict_coral_grade,
    run_inspect_v2,
    run_seg_v2,
)
from backend.evaluation_metrics import binary_metrics, grouped_bootstrap_auc, roc_metrics
from backend.grading import grade_masks, select_parcel_and_damage_masks
from backend.overlay_renderer import _solid_parcel_domain, build_two_tier_regions
from scripts.synth_defects import synthesize_wet_stain

ROOT = Path(__file__).resolve().parents[1]
ANN_DIR = ROOT / "data" / "annotations-v2"


def load_rgb(rel_path: str) -> np.ndarray:
    """Load image through the EXACT same prepare() EXIF/thumbnail/JPEG pipeline as POST /api/inspections."""
    prepared = prepare_upload_image((ROOT / rel_path).read_bytes())
    return np.asarray(prepared.rgb)


def extract_features_for_records(records: list[dict], *, seg_conf: float = 0.15) -> list[dict]:
    """Run both frozen ONNX models once per image and cache raw outputs in memory."""
    rows = []
    for rec in records:
        rgb = load_rgb(rec["path"])
        h, w = rgb.shape[:2]
        xyxyn, raw_labels, full_masks, conf_list, seg_ms, max_raw_dmg_conf, _ = run_seg_v2(
            rgb, size=416, confidence=seg_conf
        )
        parcel_mask, dmg_indexed, _ = select_parcel_and_damage_masks(raw_labels, full_masks, conf_list)
        solid_parcel = _solid_parcel_domain(parcel_mask, h, w) if parcel_mask is not None else None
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
        seg_area_ratio = (
            area_grade.damage_pixels / area_grade.parcel_pixels
            if (area_grade.status == "ok" and area_grade.parcel_pixels)
            else 0.0
        )
        insp = run_inspect_v2(rgb, parcel_mask)
        dp = insp["defect_probs"]
        feat = np.array(
            [
                _safe_logit(float(insp["cum_probs"][0])),
                float(np.log1p(max(0.0, float(max_raw_dmg_conf)) * 25.0)),
                _safe_logit(float(dp.max())),
            ],
            dtype=np.float64,
        )
        rows.append(
            {
                "rec": rec,
                "h": h,
                "w": w,
                "rgb": rgb,
                "parcel_mask": parcel_mask,
                "seg_damage_items": [(m, conf_list[idx], raw_labels[idx]) for idx, m in dmg_indexed],
                "seg_area_ratio": seg_area_ratio,
                "max_raw_dmg_conf": max_raw_dmg_conf,
                "grade_probs": insp["grade_probs"],
                "cum_probs": insp["cum_probs"],
                "defect_probs": dp,
                "heatmaps_full": insp["heatmaps_full"],
                "feat": feat,
            }
        )
    return rows


def fit_calibration_on_val(val_rows: list[dict], val_wet_rows: list[dict] | None = None) -> dict:
    """Fit L2 Logistic Regression + Temperature Scaling + per-defect & heatmap thresholds on VAL ONLY."""
    X = np.stack([r["feat"] for r in val_rows], axis=0)
    y_bin = np.array([1 if r["rec"]["binary_label"] == "damaged" else 0 for r in val_rows], dtype=int)

    # 1. L2 Logistic Regression on 3 smooth log-odds features (strongly regularized for 77 val samples)
    clf = LogisticRegression(C=0.5, solver="lbfgs", max_iter=500)
    clf.fit(X, y_bin)
    w = clf.coef_[0].astype(np.float64)
    b = float(clf.intercept_[0])
    # Ensure non-negative main weights for semantic monotonicity
    w[0] = max(0.25, w[0])
    w[1] = max(0.25, w[1])
    w[2] = max(0.0, w[2])
    raw_logits = X @ w + b

    # 2. Temperature scaling minimizing NLL on val
    def nll(t_arr):
        t = max(0.25, float(t_arr[0]))
        z = np.clip(raw_logits / t, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        return -float(np.mean(y_bin * np.log(p + 1e-8) + (1 - y_bin) * np.log(1 - p + 1e-8)))

    opt = minimize(nll, x0=[1.0], bounds=[(0.35, 3.0)], method="L-BFGS-B")
    temp = float(opt.x[0])
    cal_probs = 1.0 / (1.0 + np.exp(-np.clip(raw_logits / temp, -20.0, 20.0)))

    # 3. Choose binary threshold on val balancing F1 and low intact false-positive rate (for clean overlays)
    best_th, best_obj, best_f1 = 0.55, -1.0, 0.0
    neg_mask = y_bin == 0
    for th in np.linspace(0.30, 0.80, 51):
        pred = (cal_probs >= th).astype(int)
        f1 = float(f1_score(y_bin, pred, zero_division=0))
        fpr = float((pred[neg_mask] == 1).mean()) if neg_mask.any() else 0.0
        obj = f1 - 0.25 * fpr
        if obj > best_obj:
            best_obj = obj
            best_f1 = f1
            best_th = float(th)

    # 3b. Fit 3 monotonic CORAL cutpoints on expected severity E[y] = sum(cum_probs) on VAL graded samples
    gv_list, ev_list = [], []
    for r in val_rows:
        g = int(r["rec"]["grade_level"])
        if g >= 0:
            gv_list.append(g)
            ev_list.append(float(np.asarray(r["cum_probs"]).sum()))
    gv_arr = np.array(gv_list, dtype=int)
    ev_arr = np.array(ev_list, dtype=np.float64)
    best_cuts, best_g_score = [0.55, 1.35, 2.35], -1.0
    for c0 in np.linspace(0.35, 1.05, 15):
        for c1 in np.linspace(c0 + 0.35, 1.90, 16):
            for c2 in np.linspace(c1 + 0.45, 2.65, 15):
                pr = np.digitize(ev_arr, [c0, c1, c2])
                qwk_v = float(cohen_kappa_score(gv_arr, pr, weights="quadratic"))
                mf1_v = float(f1_score(gv_arr, pr, labels=[0, 1, 2, 3], average="macro", zero_division=0))
                sc = 0.45 * qwk_v + 0.55 * mf1_v
                if sc > best_g_score:
                    best_g_score = sc
                    best_cuts = [round(float(c0), 3), round(float(c1), 3), round(float(c2), 3)]

    # 4. Choose per-defect thresholds on val (preferring balanced P & R >= 0.75 when achievable)
    defect_thresholds = {}
    for idx, name in enumerate(DEFECT_NAMES):
        yt, yp = [], []
        cal_pool = (val_rows + list(val_wet_rows or [])) if (name == "wet" and val_wet_rows) else val_rows
        for r in cal_pool:
            st = (r["rec"].get("defects") or {}).get(name, "unknown")
            if st in ("present", "absent"):
                yt.append(1 if st == "present" else 0)
                yp.append(float(r["defect_probs"][idx]))
        yt_arr = np.array(yt, dtype=int)
        yp_arr = np.array(yp, dtype=float)
        if yt_arr.sum() >= 5 and (len(yt_arr) - yt_arr.sum()) >= 10:
            bt, bf = 0.50, -1.0
            beta2 = (1.5 ** 2) if yt_arr.sum() < 15 else 1.0
            neg_m = yt_arr == 0
            for th in np.linspace(0.20, 0.85, 66):
                pred = (yp_arr >= th).astype(int)
                if yt_arr.sum() < 15 and neg_m.any() and float((pred[neg_m] == 1).mean()) > 0.06:
                    continue
                p_v, r_v, _, _ = precision_recall_fscore_support(yt_arr, pred, average="binary", zero_division=0)
                fb = float((1.0 + beta2) * p_v * r_v / max(1e-8, beta2 * p_v + r_v))
                # Gentle bonus when both precision and recall stay balanced (especially wet & collapse >= 0.75)
                if name in ("wet", "collapse") and yt_arr.sum() >= 15:
                    fb = fb + 0.12 * min(float(p_v), float(r_v))
                if fb > bf:
                    bf = fb
                    bt = float(th)
            defect_thresholds[name] = round(bt, 3)
        else:
            defect_thresholds[name] = 0.50

    # 5. Calibrate heatmap response thresholds on val intact vs damaged boxes so intact false-overlay <= 3%
    intact_peaks = {k: [] for k in ("damage", "wet", "collapse")}
    pos_peaks = {k: [] for k in ("damage", "wet", "collapse")}
    for r in val_rows:
        pm = r["parcel_mask"]
        dom = pm if (pm is not None and np.any(pm)) else np.ones((r["h"], r["w"]), dtype=bool)
        is_intact = r["rec"]["binary_label"] == "intact"
        for ch in ("damage", "wet", "collapse"):
            hm = r["heatmaps_full"][ch]
            p95 = float(np.percentile(hm[dom], 97))
            if is_intact or (ch != "damage" and (r["rec"].get("defects") or {}).get(ch) == "absent"):
                intact_peaks[ch].append(p95)
            elif (ch == "damage" and not is_intact) or (r["rec"].get("defects") or {}).get(ch) == "present":
                pos_peaks[ch].append(p95)

    heatmap_thresholds = {}
    for ch in ("damage", "wet", "collapse"):
        neg_p = np.array(intact_peaks[ch]) if intact_peaks[ch] else np.array([0.35])
        # Set threshold just above 96th percentile of negative responses so intact false-overlay <= 5%
        th = float(np.clip(np.percentile(neg_p, 96) + 0.03, 0.35, 0.72))
        heatmap_thresholds[ch] = {"response_threshold": round(th, 3), "min_area_ratio": 0.012}

    val_auc = float(roc_auc_score(y_bin, cal_probs))
    print(f"Val calibration fitted: val_auc={val_auc:.4f}, val_f1={best_f1:.4f} @ th={best_th:.3f}, temp={temp:.3f}, coral_cuts={best_cuts}", flush=True)
    return {
        "fusion_weights": [round(float(v), 5) for v in w.tolist()],
        "fusion_bias": round(b, 5),
        "fusion_temperature": round(temp, 4),
        "binary_threshold": round(best_th, 3),
        "seg_confidence": 0.15,
        "coral_cuts": best_cuts,
        "defect_thresholds": defect_thresholds,
        "heatmap_thresholds": heatmap_thresholds,
        "val_binary_auc": round(val_auc, 4),
        "val_binary_f1": round(best_f1, 4),
    }


def _box_to_mask(bbox: list[int], h: int, w: int) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    px1, py1 = max(0, int(round(x1 * w / 1000.0))), max(0, int(round(y1 * h / 1000.0)))
    px2, py2 = min(w, int(round(x2 * w / 1000.0))), min(h, int(round(y2 * h / 1000.0)))
    m = np.zeros((h, w), dtype=bool)
    if px2 > px1 and py2 > py1:
        m[py1:py2, px1:px2] = True
    return m


def evaluate_overlay_coverage(test_rows: list[dict], cal: dict, *, enable_heatmap: bool = True) -> dict:
    """Evaluate two-tier light-color overlay coverage on localized damaged test photos & intact false rate.

    GPT-6.2-Sol criteria:
      - Seg region hit: IoU >= 0.30 with GT defect instance
      - Heatmap region hit: peak inside GT instance AND IoU >= 0.20
      - Intact false-overlay rate: fraction of intact images receiving ANY overlay
    """
    dmg_images_evaluated = 0
    dmg_images_all_covered = 0
    dmg_images_any_covered = 0
    seg_hit_images = 0
    hm_fallback_hit_images = 0
    total_gt_instances = 0
    covered_gt_instances = 0

    intact_total = 0
    intact_false_overlay = 0
    intact_false_by_hm = 0

    bin_th = float(cal["binary_threshold"])
    d_ths = cal["defect_thresholds"]
    hm_ths = cal["heatmap_thresholds"]

    for r in test_rows:
        rec = r["rec"]
        h, w = r["h"], r["w"]
        score = compute_fused_damage_score(
            cum_dmg_prob=float(r["cum_probs"][0]),
            seg_dmg_conf=r["max_raw_dmg_conf"],
            defect_probs=r["defect_probs"],
            seg_area_ratio=r["seg_area_ratio"],
            calibration=cal,
        )
        defect_flags = {name: (float(r["defect_probs"][i]) >= float(d_ths[name]), float(r["defect_probs"][i])) for i, name in enumerate(DEFECT_NAMES)}
        is_pred_dmg = (score >= bin_th) or bool(defect_flags["wet"][0])
        hm_input = r["heatmaps_full"] if enable_heatmap else None

        regions, pairs, loc_status, _ = build_two_tier_regions(
            image_shape=(h, w),
            parcel_mask=r["parcel_mask"],
            seg_damage_items=r["seg_damage_items"],
            heatmaps_full=hm_input,
            defect_flags=defect_flags,
            is_damaged=is_pred_dmg,
            heatmap_thresholds=hm_ths,
        )

        if rec["binary_label"] == "intact":
            intact_total += 1
            if pairs:
                intact_false_overlay += 1
                if any(meta.get("evidence_tier") == "heatmap_fallback" for _, meta in pairs):
                    intact_false_by_hm += 1
            continue

        # Damaged image with human/v2 localized boxes
        gt_boxes = rec.get("boxes") or []
        if not gt_boxes:
            continue
        dmg_images_evaluated += 1
        gt_masks = [_box_to_mask(b["bbox"], h, w) for b in gt_boxes]
        gt_masks = [m for m in gt_masks if int(m.sum()) >= 16]
        if not gt_masks:
            continue

        seg_union = np.zeros((h, w), dtype=bool)
        hm_pairs = []
        for mask, meta in pairs:
            if meta.get("evidence_tier") == "seg_mask":
                seg_union |= mask
            else:
                hm_pairs.append((mask, meta))

        img_all_ok = True
        img_any_ok = False
        img_used_seg = False
        img_used_hm = False

        for gm in gt_masks:
            total_gt_instances += 1
            hit = False
            # Check Tier-1 seg IoU >= 0.30 (either union or individual seg instance)
            if np.any(seg_union):
                inter = int((seg_union & gm).sum())
                union = int((seg_union | gm).sum())
                iou_u = inter / max(1, union)
                if iou_u >= 0.30:
                    hit = True
                    img_used_seg = True
                else:
                    for mask, meta in pairs:
                        if meta.get("evidence_tier") != "seg_mask":
                            continue
                        inter_i = int((mask & gm).sum())
                        union_i = int((mask | gm).sum())
                        if inter_i / max(1, union_i) >= 0.30:
                            hit = True
                            img_used_seg = True
                            break
            # Check Tier-2 heatmap peak inside GT AND IoU >= 0.20
            if not hit and hm_pairs:
                for mask, meta in hm_pairs:
                    ch_key = meta.get("damage_type") if meta.get("damage_type") in ("wet", "collapse") else "damage"
                    hmap = r["heatmaps_full"].get(ch_key, r["heatmaps_full"]["damage"])
                    masked_h = np.where(mask, hmap, -1.0)
                    py, px = np.unravel_index(int(np.argmax(masked_h)), masked_h.shape)
                    peak_in_gt = bool(gm[py, px])
                    inter = int((mask & gm).sum())
                    union = int((mask | gm).sum())
                    if peak_in_gt and (inter / max(1, union) >= 0.20):
                        hit = True
                        img_used_hm = True
                        break
            if hit:
                covered_gt_instances += 1
                img_any_ok = True
            else:
                img_all_ok = False

        if img_all_ok:
            dmg_images_all_covered += 1
        if img_any_ok:
            dmg_images_any_covered += 1
        if img_used_seg:
            seg_hit_images += 1
        if img_used_hm and not img_used_seg:
            hm_fallback_hit_images += 1

    return {
        "damaged_localized_images": dmg_images_evaluated,
        "damaged_images_all_instances_covered": dmg_images_all_covered,
        "damaged_images_any_instance_covered": dmg_images_any_covered,
        "damaged_all_instances_rate": round(dmg_images_all_covered / max(1, dmg_images_evaluated), 4),
        "damaged_any_coverage_rate": round(dmg_images_any_covered / max(1, dmg_images_evaluated), 4),
        "total_gt_instances": total_gt_instances,
        "covered_gt_instances": covered_gt_instances,
        "damaged_instance_coverage_rate": round(covered_gt_instances / max(1, total_gt_instances), 4),
        "seg_hit_images": seg_hit_images,
        "heatmap_fallback_images": hm_fallback_hit_images,
        "intact_total": intact_total,
        "intact_false_overlay": intact_false_overlay,
        "intact_false_by_heatmap": intact_false_by_hm,
        "intact_false_overlay_rate": round(intact_false_overlay / max(1, intact_total), 4),
    }


def evaluate_wet_stress_test(test_rows: list[dict], cal: dict) -> dict:
    """Controlled physical water-stain stress test on the 34 dry intact test cartons.

    STRICTLY SEPARATED from real test metrics (explicitly labeled synthetic_stress_test).
    """
    rng = np.random.default_rng(20261215)
    wet_th = float(cal["defect_thresholds"]["wet"])
    yt, yp = [], []
    for r in test_rows:
        if r["rec"]["binary_label"] != "intact":
            continue
        # Dry negative
        yt.append(0)
        yp.append(float(r["defect_probs"][0]))
        # Physical water-stain positive on same parcel
        wet_rgb, wet_mask = synthesize_wet_stain(r["rgb"], r["parcel_mask"], rng)
        if int(wet_mask.sum()) >= 64:
            insp_w = run_inspect_v2(wet_rgb, r["parcel_mask"])
            yt.append(1)
            yp.append(float(insp_w["defect_probs"][0]))
    yt_arr = np.array(yt, dtype=int)
    yp_arr = np.array(yp, dtype=float)
    pred = (yp_arr >= wet_th).astype(int)
    p, rec_v, f1, _ = precision_recall_fscore_support(yt_arr, pred, average="binary", zero_division=0)
    auc = float(roc_auc_score(yt_arr, yp_arr)) if len(set(yt_arr.tolist())) > 1 else None
    return {
        "positives": int(yt_arr.sum()),
        "negatives": int(len(yt_arr) - yt_arr.sum()),
        "precision": round(float(p), 4),
        "recall": round(float(rec_v), 4),
        "f1": round(float(f1), 4),
        "auc": round(auc, 4) if auc is not None else None,
        "threshold": wet_th,
        "status": "对照压力测试（非真实集）",
    }


def downsample_roc_points(points: list[dict], max_pts: int = 80) -> list[dict]:
    if len(points) <= max_pts:
        return [{"fpr": round(p["fpr"], 4), "tpr": round(p["tpr"], 4)} for p in points]
    idxs = np.linspace(0, len(points) - 1, max_pts, dtype=int)
    return [{"fpr": round(points[i]["fpr"], 4), "tpr": round(points[i]["tpr"], 4)} for i in idxs]


def _eval_binary_split(rows: list[dict], cal: dict) -> tuple[dict, list[float]]:
    bin_labels = [1 if r["rec"]["binary_label"] == "damaged" else 0 for r in rows]
    bin_scores = [
        compute_fused_damage_score(
            cum_dmg_prob=float(r["cum_probs"][0]),
            seg_dmg_conf=r["max_raw_dmg_conf"],
            defect_probs=r["defect_probs"],
            seg_area_ratio=r["seg_area_ratio"],
            calibration=cal,
        )
        for r in rows
    ]
    bin_sources = [(r["rec"].get("sources") or ["unknown"])[0] for r in rows]
    roc_info = roc_metrics([{"damage_targets": y, "damage_score": s} for y, s in zip(bin_labels, bin_scores)])
    ci95 = grouped_bootstrap_auc(bin_labels, bin_scores, bin_sources)
    pr_auc = float(average_precision_score(bin_labels, bin_scores))
    wet_th_cal = float(cal["defect_thresholds"]["wet"])
    cm_bin = binary_metrics([
        (y, (s >= cal["binary_threshold"]) or (float(r["defect_probs"][0]) >= wet_th_cal))
        for y, s, r in zip(bin_labels, bin_scores, rows)
    ])
    return {
        "samples": len(bin_labels),
        "positives": int(sum(bin_labels)),
        "negatives": int(len(bin_labels) - sum(bin_labels)),
        "auc": round(float(roc_info["auc"]), 6),
        "pr_auc": round(pr_auc, 6),
        "auc_ci95": [round(float(ci95[0]), 6), round(float(ci95[1]), 6)],
        "threshold": cal["binary_threshold"],
        "accuracy": round(float(cm_bin["accuracy"]), 4),
        "precision": round(float(cm_bin["precision"]), 4),
        "recall": round(float(cm_bin["recall"]), 4),
        "f1": round(float(cm_bin["f1"]), 4),
        "tp": cm_bin["tp"],
        "fp": cm_bin["fp"],
        "fn": cm_bin["fn"],
        "tn": cm_bin["tn"],
        "roc_points": downsample_roc_points(roc_info["points"]),
    }, bin_scores


def _eval_grading_split(rows: list[dict], scores: list[float], cal: dict, *, note: str) -> dict:
    wet_th_cal = float(cal["defect_thresholds"]["wet"])
    g_true, g_pred = [], []
    for r, score in zip(rows, scores):
        gt = int(r["rec"]["grade_level"])
        if gt < 0:
            continue
        is_dmg = (score >= cal["binary_threshold"]) or (float(r["defect_probs"][0]) >= wet_th_cal)
        pred_g = predict_coral_grade(r["cum_probs"], is_damaged=is_dmg, calibration=cal)
        g_true.append(gt)
        g_pred.append(pred_g)

    qwk = float(cohen_kappa_score(g_true, g_pred, weights="quadratic"))
    macro_f1 = float(f1_score(g_true, g_pred, labels=[0, 1, 2, 3], average="macro", zero_division=0))
    acc_g = float(np.mean(np.array(g_true) == np.array(g_pred)))
    cm4 = confusion_matrix(g_true, g_pred, labels=[0, 1, 2, 3]).tolist()
    p_pc, r_pc, f1_pc, sup_pc = precision_recall_fscore_support(g_true, g_pred, labels=[0, 1, 2, 3], zero_division=0)
    per_class = {
        str(i): {
            "label": GRADE_NAMES[i],
            "support": int(sup_pc[i]),
            "precision": round(float(p_pc[i]), 4),
            "recall": round(float(r_pc[i]), 4),
            "f1": round(float(f1_pc[i]), 4),
        }
        for i in range(4)
    }
    return {
        "samples": len(g_true),
        "qwk": round(qwk, 4),
        "macro_f1": round(macro_f1, 4),
        "accuracy": round(acc_g, 4),
        "confusion_matrix": cm4,
        "per_class": per_class,
        "min_class_support": int(min(sup_pc)),
        "note": note.format(min_support=int(min(sup_pc))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default_mf = (
        ANN_DIR / "training-manifest-v4.json"
        if (ANN_DIR / "training-manifest-v4.json").is_file()
        else (ANN_DIR / "training-manifest-v3.json" if (ANN_DIR / "training-manifest-v3.json").is_file() else (ANN_DIR / "training-manifest-v2.json"))
    )
    parser.add_argument("--manifest", type=Path, default=default_mf)
    parser.add_argument("--ablation-report", type=Path, default=ROOT / "runs/box-inspect-v3/ablation-report.json")
    parser.add_argument("--version", type=str, default="3.0.0")
    args = parser.parse_args()

    clear_caches()
    if not SEG_V2_ONNX.is_file() or not INSPECT_V2_ONNX.is_file():
        raise SystemExit(f"Release ONNX models missing: seg={SEG_V2_ONNX.is_file()}, inspect={INSPECT_V2_ONNX.is_file()}")

    manifest_data = json.loads(args.manifest.read_text(encoding="utf-8"))
    use_v4 = bool(manifest_data.get("val_v4") and manifest_data.get("test_v4"))
    val_records = manifest_data["val_v4"] if use_v4 else manifest_data["val"]
    val_wet_records = [] if use_v4 else (manifest_data.get("val_wet") or [])
    test_strict85_records = manifest_data["test"]
    test_v4_records = manifest_data["test_v4"] if use_v4 else []
    test_wet_records = [] if use_v4 else (manifest_data.get("test_real_wet") or [])

    print(
        f"Extracting frozen ONNX features: val={len(val_records)} (+{len(val_wet_records)} wet), "
        f"strict-85={len(test_strict85_records)}, test_v4={len(test_v4_records)}...",
        flush=True,
    )
    val_rows = extract_features_for_records(val_records, seg_conf=0.15)
    val_wet_rows = extract_features_for_records(val_wet_records, seg_conf=0.15) if val_wet_records else []
    test_strict85_rows = extract_features_for_records(test_strict85_records, seg_conf=0.15)
    if use_v4:
        # Reuse strict-85 rows already computed, extract only net-new test_v4 rows
        strict_by_id = {r["rec"]["id"]: r for r in test_strict85_rows}
        extra_recs = [rec for rec in test_v4_records if rec["id"] not in strict_by_id]
        extra_rows = extract_features_for_records(extra_recs, seg_conf=0.15)
        extra_by_id = {r["rec"]["id"]: r for r in extra_rows}
        test_v4_rows = [strict_by_id.get(rec["id"]) or extra_by_id[rec["id"]] for rec in test_v4_records]
        test_wet_rows = []
    else:
        test_v4_rows = []
        test_wet_rows = extract_features_for_records(test_wet_records, seg_conf=0.15) if test_wet_records else []

    # 1. Fit calibration strictly on val (val_v4 when available)
    cal = fit_calibration_on_val(val_rows, val_wet_rows=val_wet_rows)

    # 2. Freeze models/manifest.json BEFORE evaluating test
    seg_bytes = SEG_V2_ONNX.stat().st_size
    insp_bytes = INSPECT_V2_ONNX.stat().st_size
    assert seg_bytes < 50_000_000 and insp_bytes < 50_000_000
    n_train = len(manifest_data.get("train", []))
    n_train_wet = sum(1 for r in manifest_data.get("train", []) if (r.get("defects") or {}).get("wet") == "present")
    release_manifest = {
        "schema": "cvbox-release-manifest-v2",
        "version": args.version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "target_hardware": ["Apple Silicon (M-series) CPU", "Intel Core i5-1240P (4P+8E, AVX2) CPU", "Intel Xeon Platinum 8255C CPU"],
        "runtime": "onnxruntime CPUExecutionProvider (opset 17, zero PyTorch serve dependency)",
        "models": {
            "seg": {
                "filename": SEG_V2_ONNX.name,
                "bytes": seg_bytes,
                "sha256": hashlib.sha256(SEG_V2_ONNX.read_bytes()).hexdigest(),
                "input": {"name": "images", "shape": [1, 3, 416, 416], "dtype": "float32", "range": "[0, 1] RGB letterbox"},
                "classes": ["parcel", "damage"],
            },
            "inspect": {
                "filename": INSPECT_V2_ONNX.name,
                "bytes": insp_bytes,
                "sha256": hashlib.sha256(INSPECT_V2_ONNX.read_bytes()).hexdigest(),
                "inputs": [
                    {"name": "rgb", "shape": [1, 3, 224, 224], "dtype": "float32", "norm": "ImageNet RGB"},
                    {"name": "prior", "shape": [1, 4, 224, 224], "dtype": "float32", "channels": ["multiscale_lab_lum_drop", "warm_kraft_wet_chroma", "sobel_crease", "spectral_dog_lap"]},
                ],
                "outputs": ["grade_probs", "cum_probs", "defect_probs", "heatmaps", "concept_contrib"],
                "grades": list(GRADE_NAMES),
                "defects": list(DEFECT_NAMES),
            },
        },
        "calibration": cal,
        "training_data_version": f"cvbox-v4 multi-source balanced corpus ({n_train:,} train, {n_train_wet} real wet; val_v4={len(val_records)}, test_v4={len(test_v4_records) or len(test_strict85_records)}; strict SHA-256 + 8-way dHash<=8 zero-leakage)",
    }
    MANIFEST_PATH.write_text(json.dumps(release_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    clear_caches()

    # 3. Evaluate frozen strict-85 AND expanded test_v4
    binary_strict85, scores_s85 = _eval_binary_split(test_strict85_rows, cal)
    grading_strict85 = _eval_grading_split(
        test_strict85_rows, scores_s85, cal,
        note="历史冻结 strict-85 独立集（用于与旧版面积阈值 QWK=-0.081 及历史基线同口径对比）。",
    )

    if use_v4:
        binary_v4, scores_v4 = _eval_binary_split(test_v4_rows, cal)
        grading_v4 = _eval_grading_split(
            test_v4_rows, scores_v4, cal,
            note="扩容均衡独立真实测试集 test_v4（含严格冻结 strict-85 + Neon 逐图核验新增多源实拍，每级≥{min_support} 张，严格零泄漏）。",
        )
        primary_grading = grading_v4
        primary_defect_rows = test_v4_rows
    else:
        binary_v4 = None
        grading_v4 = None
        primary_grading = grading_strict85
        primary_defect_rows = (test_strict85_rows + test_wet_rows) if test_wet_rows else test_strict85_rows

    # 4. Real defect evaluation across ALL 7 defect classes
    def eval_real_defect(name: str, idx: int, rows_pool: list[dict]) -> dict:
        yt, yp = [], []
        for r in rows_pool:
            st = (r["rec"].get("defects") or {}).get(name, "unknown")
            if st in ("present", "absent"):
                yt.append(1 if st == "present" else 0)
                yp.append(float(r["defect_probs"][idx]))
        yt_a, yp_a = np.array(yt, dtype=int), np.array(yp, dtype=float)
        pos, neg = int(yt_a.sum()), int(len(yt_a) - yt_a.sum())
        th = float(cal["defect_thresholds"][name])
        p, rec_v, f1, _ = precision_recall_fscore_support(yt_a, (yp_a >= th).astype(int), average="binary", zero_division=0)
        auc = float(roc_auc_score(yt_a, yp_a)) if (pos > 0 and neg > 0) else None
        if pos < 20 or neg < 40:
            status = "待验证"
        elif p >= 0.75 and rec_v >= 0.75 and f1 >= 0.75:
            status = "达标"
        else:
            status = "未达标"
        return {
            "positives": pos,
            "negatives": neg,
            "threshold": th,
            "precision": round(float(p), 4),
            "recall": round(float(rec_v), 4),
            "f1": round(float(f1), 4),
            "auc": round(auc, 4) if auc is not None else None,
            "status": status,
        }

    defects_v4 = {name: eval_real_defect(name, idx, primary_defect_rows) for idx, name in enumerate(DEFECT_NAMES)}
    wet_collapse_eval = {
        "collapse_real": defects_v4["collapse"],
        "wet_real": defects_v4["wet"],
        "collapse_real_strict85_only": eval_real_defect("collapse", 1, test_strict85_rows),
        "wet_real_strict85_only": eval_real_defect("wet", 0, test_strict85_rows),
        "wet_stress_test": evaluate_wet_stress_test(test_strict85_rows, cal),
    }

    # 5. Two-tier overlay coverage on strict-85 localized boxes (seg-only vs seg+heatmap fallback)
    ov_seg_only = evaluate_overlay_coverage(test_strict85_rows, cal, enable_heatmap=False)
    ov_two_tier = evaluate_overlay_coverage(test_strict85_rows, cal, enable_heatmap=True)

    # 6. Merge same-backbone ablation table (both expanded test_v4 and strict-85)
    abl_path = args.ablation_report if args.ablation_report.is_file() else (ROOT / "runs/box-inspect-v2/ablation-report.json")
    prev_report = {}
    prev_report_path = ROOT / "models" / "eval-v2-report.json"
    if prev_report_path.is_file():
        prev_report = json.loads(prev_report_path.read_text(encoding="utf-8"))

    def build_ablation_rows(abl_key: str, final_grading: dict, final_binary: dict) -> list[dict]:
        rows_out = []
        if abl_path.is_file():
            abl_raw = json.loads(abl_path.read_text(encoding="utf-8"))
            base_qwk = None
            name_map = {
                "rgb_ce_baseline": "Baseline: MobileNetV3-Small RGB 4类CE",
                "prior_ce_ablation": "+ 物理光谱先验门控融合 (Prior-Fusion)",
                "box_inspect_v2_full": "+ Concept-Residual CORAL 有序分级",
            }
            for v in abl_raw.get("variants", []):
                ta = v.get(abl_key) or v.get("test_ablation")
                if not ta:
                    continue
                if base_qwk is None:
                    base_qwk = ta["qwk"]
                wet_m = (ta.get("defects") or {}).get("wet") or {}
                rows_out.append({
                    "key": v["variant"],
                    "label": name_map.get(v["variant"], v["variant"]),
                    "use_prior": v["use_prior"],
                    "use_coral": v["use_coral"],
                    "use_heatmap": False,
                    "qwk": ta["qwk"],
                    "delta_qwk": round(ta["qwk"] - base_qwk, 4),
                    "macro_f1": ta["macro_f1"],
                    "accuracy": ta["accuracy"],
                    "binary_auc": ta["binary_auc"],
                    "wet_auc": wet_m.get("auc"),
                    "overlay_note": f"仅分割 {ov_seg_only['covered_gt_instances']}/{ov_seg_only['total_gt_instances']} 实例",
                })
        if rows_out:
            base_qwk = rows_out[0]["qwk"]
            delta_cov = ov_two_tier["covered_gt_instances"] - ov_seg_only["covered_gt_instances"]
            delta_fp = ov_two_tier["intact_false_overlay"] - ov_seg_only["intact_false_overlay"]
            rows_out.append({
                "key": "cvbox_v2_dual_fusion_heatmap",
                "label": "完整版: 双引擎校准融合 + 两档热图浅色覆盖",
                "use_prior": True,
                "use_coral": True,
                "use_heatmap": True,
                "qwk": final_grading["qwk"],
                "delta_qwk": round(final_grading["qwk"] - (base_qwk or 0.0), 4),
                "macro_f1": final_grading["macro_f1"],
                "accuracy": final_grading["accuracy"],
                "binary_auc": final_binary["auc"],
                "wet_auc": defects_v4["wet"].get("auc"),
                "overlay_note": f"+{delta_cov} 正确覆盖实例 / +{delta_fp} 完好误覆",
            })
        return rows_out

    ablation_strict85 = build_ablation_rows("test_ablation", grading_strict85, binary_strict85)
    ablation_v4 = build_ablation_rows("test_v4_ablation", grading_v4, binary_v4) if (use_v4 and grading_v4 and binary_v4) else ablation_strict85

    # 7. Preserve legacy strict-85 ROC baselines
    legacy_baselines = dict(prev_report.get("legacy_baselines") or {})
    routed_p = ROOT / "runs/domain-router-bench-v1/domain-routed-detector-evaluation.json"
    if routed_p.is_file():
        rd = json.loads(routed_p.read_text(encoding="utf-8"))
        r_roc = roc_metrics([{"damage_targets": int(x["target"]), "damage_score": float(x["calibrated_score"])} for x in rd["rows"]])
        legacy_baselines["routed_85"] = {
            "auc": round(float(r_roc["auc"]), 6),
            "roc_points": downsample_roc_points(r_roc["points"]),
        }
    onnx_p = ROOT / "runs/seg-pilot-20261208-141901/dashboard-evaluation/independent-85-onnx640.json"
    if onnx_p.is_file():
        od = json.loads(onnx_p.read_text(encoding="utf-8"))
        legacy_baselines["onnx640_85"] = {
            "auc": round(float(od["auc"]), 6),
            "roc_points": downsample_roc_points(od.get("points") or []),
        }

    eval_report = {
        "schema": "cvbox-eval-v2-report",
        "version": args.version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "models": {
            "seg_name": SEG_V2_ONNX.name,
            "seg_mb": round(seg_bytes / (1024 * 1024), 2),
            "inspect_name": INSPECT_V2_ONNX.name,
            "inspect_mb": round(insp_bytes / (1024 * 1024), 2),
        },
        "binary_strict85": binary_strict85,
        "binary_v4": binary_v4,
        "legacy_baselines": legacy_baselines,
        "grading_test": primary_grading,
        "grading_strict85": grading_strict85,
        "grading_v4": grading_v4,
        "defects_v4": defects_v4,
        "wet_collapse_eval": wet_collapse_eval,
        "overlay_eval": ov_two_tier,
        "overlay_seg_only": ov_seg_only,
        "ablation": ablation_v4,
        "ablation_strict85": ablation_strict85,
        "cpu_benchmark": prev_report.get("cpu_benchmark"),
    }
    (ROOT / "models" / "eval-v2-report.json").write_text(
        json.dumps(eval_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("\n=== FROZEN EVALUATION SUMMARY ===")
    print("Strict-85 Binary:", {k: v for k, v in binary_strict85.items() if k != "roc_points"})
    print("Strict-85 Grading:", {k: v for k, v in grading_strict85.items() if k != "per_class"})
    if binary_v4 and grading_v4:
        print("Expanded V4 Binary:", {k: v for k, v in binary_v4.items() if k != "roc_points"})
        print("Expanded V4 Grading:", {k: v for k, v in grading_v4.items() if k != "per_class"})
        print("Expanded V4 Per-Grade:", grading_v4["per_class"])
    print("All 7 Defects (V4):", defects_v4)
    print("Overlay (two-tier):", ov_two_tier)


if __name__ == "__main__":
    main()
