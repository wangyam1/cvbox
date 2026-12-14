"""Production inference entrypoint: Dual-Engine v2 (YOLO11n-seg v2 + BoxInspectNet ONNX CPU),
with clean backward-compatible fallback when v2 checkpoints are absent."""

from __future__ import annotations

from io import BytesIO
from time import perf_counter

from PIL import Image

from .detector import detect
from .dual_engine import (
    LOW_CONFIDENCE_THRESHOLD,
    analyze_parcel_v2,
    v2_models_ready,
)
from .segmentation import CONFIDENCE, SIZE, segment_photo


def _max_confidence(detector: dict, segmentation: dict, status: str) -> float | None:
    if status == "damaged":
        cls_scores = [box["confidence"] for box in detector["boxes"] if box["label"] == "damaged"]
        seg_scores = [box["confidence"] for box in segmentation["boxes"] if box["label"] == "damaged"]
        scores = cls_scores or seg_scores
    else:
        scores = [box["confidence"] for box in detector["boxes"]] or [box["confidence"] for box in segmentation["boxes"]]
    return round(float(max(scores)), 4) if scores else None


def analyze_photo(jpeg, *, size=SIZE, threshold=CONFIDENCE, include_overlay=False):
    if v2_models_ready():
        raw_bytes = jpeg.read() if hasattr(jpeg, "read") else jpeg
        return analyze_parcel_v2(
            raw_bytes,
            size=size,
            threshold=threshold,
            include_regions=True,
            include_overlay=include_overlay,
        )

    started = perf_counter()
    with Image.open(jpeg if hasattr(jpeg, "read") else BytesIO(jpeg)) as source:
        image = source.convert("RGB")
    detector = detect(image, 640, threshold)
    segmentation = segment_photo(
        jpeg,
        size=size,
        confidence=threshold,
        include_regions=True,
        include_overlay=include_overlay,
    )
    status = detector["status"]
    review_reason = segmentation.get("review_reason")
    triggers = []

    if segmentation["grading"]["status"] == "no_parcel":
        triggers.append("no_parcel")

    if status == "damaged":
        if not segmentation["grading"]["damage_pixels"]:
            review_reason = "分类模型检出破损，分割未定位破损区域，请人工复核面积。"
            triggers.append("model_conflict")
    elif status == "normal" and segmentation["status"] == "damaged":
        status = "review"
        review_reason = "分割提示破损，分类模型未确认，请人工复核。"
        triggers.append("model_conflict")
    elif status == "review":
        triggers.append("low_confidence")
        if not review_reason:
            review_reason = "整箱分类置信度不足，已自动推送人工复核。"

    conditions = segmentation.get("conditions") or {}
    wet_hit = bool((conditions.get("wet") or {}).get("detected"))
    collapse_hit = bool((conditions.get("collapse") or {}).get("detected"))
    if (wet_hit or collapse_hit) and status == "normal":
        status = "review"
        triggers.append("condition_alert")
        if not review_reason:
            parts = []
            if wet_hit:
                parts.append("疑似箱子潮湿")
            if collapse_hit:
                parts.append("疑似箱子坍塌")
            review_reason = f"检测到{'与'.join(parts)}，请人工复核确认。"

    if segmentation["grading"]["status"] == "no_parcel" and status == "normal":
        status = "review"
        if not review_reason:
            review_reason = "未找到有效箱体掩码，已自动转入人工复核。"

    score = max((box["confidence"] for box in detector["boxes"] if box["label"] == "damaged"), default=0.0)
    max_conf = _max_confidence(detector, segmentation, status)
    if max_conf is None or max_conf < LOW_CONFIDENCE_THRESHOLD:
        if "low_confidence" not in triggers:
            triggers.append("low_confidence")
        if not review_reason and status != "damaged":
            review_reason = f"AI 识别置信度低于 {int(LOW_CONFIDENCE_THRESHOLD * 100)}%，已自动推送人工复检。"

    if segmentation["grading"].get("grade") == "重度":
        triggers.append("severe_damage")

    needs_review = bool(triggers)
    if any(t in triggers for t in ("no_parcel", "low_confidence", "severe_damage")):
        review_priority = "high"
    elif needs_review:
        review_priority = "normal"
    else:
        review_priority = "none"

    segmentation.update(
        status=status,
        review_reason=review_reason,
        damage_score=score,
        max_confidence=max_conf,
        needs_review=needs_review,
        review_priority=review_priority,
        review_triggers=triggers,
        classification={
            "engine": "package-damage.onnx",
            "status": detector["status"],
            "score": score,
            "size": 640,
            "boxes": detector["boxes"],
        },
        model_ms=round(segmentation["model_ms"] + detector["model_ms"], 1),
        pipeline_ms=round((perf_counter() - started) * 1000, 1),
    )
    return segmentation
