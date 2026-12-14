"""Run YOLO11n-seg on CPU (ONNX Runtime primary, PyTorch fallback) and grade damage masks."""

import ast
import logging
import os
from base64 import b64encode
from dataclasses import asdict
from functools import lru_cache
from io import BytesIO
from threading import Lock
from time import perf_counter

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

from .damage_classifier import (
    DAMAGE_CATALOG,
    build_handling_plans,
    classify_damage_region,
    detect_box_collapse,
    detect_box_wetness,
    mask_centroid,
    render_overlay_png,
)
from .detector import ROOT, suppress
from .grading import DAMAGE_CLASS_NAMES, grade_masks, parcel_and_damage_masks, select_parcel_and_damage_masks


CHECKPOINT = ROOT / 'runs' / 'seg-pilot-20261208-141901' / 'weights' / 'best.pt'
ONNX_CHECKPOINT = ROOT / 'models' / 'yolo11n-seg-damage.onnx'
ENGINE = 'yolo11n-seg-onnx-cpu'
SIZE = 416
CONFIDENCE = 0.25
SCORE_FLOOR = 0.001
logger = logging.getLogger(__name__)
_prediction_lock = Lock()


def active_engine() -> str:
    prefer = os.getenv('SEG_BACKEND', 'onnx').strip().lower()
    if prefer != 'pytorch' and ONNX_CHECKPOINT.is_file():
        return 'yolo11n-seg-onnx-cpu'
    return 'yolo11n-seg-cpu'


def model_ready() -> bool:
    return ONNX_CHECKPOINT.is_file() or CHECKPOINT.is_file()


@lru_cache(maxsize=1)
def load_onnx_segmenter():
    if not ONNX_CHECKPOINT.is_file():
        raise RuntimeError('YOLO11n-seg ONNX 模型缺失，请运行 python -m tools.export_seg_onnx 生成。')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(ONNX_CHECKPOINT), sess_options=options, providers=['CPUExecutionProvider'])
    raw_names = session.get_modelmeta().custom_metadata_map.get('names', "{0: 'parcel', 1: 'damage'}")
    metadata = ast.literal_eval(raw_names)
    names = {int(key): str(value).strip().lower() for key, value in metadata.items()}
    if 'parcel' not in names.values():
        raise RuntimeError('分割 ONNX 模型缺少 parcel 类别。')
    return session, names


@lru_cache(maxsize=1)
def load_segmenter():
    from torch import set_num_threads
    from ultralytics import YOLO

    set_num_threads(4)
    return YOLO(str(CHECKPOINT), task='segment')


def _letterbox(rgb: np.ndarray, size: int, stride: int = 32):
    orig_h, orig_w = rgb.shape[:2]
    scale = min(size / orig_w, size / orig_h)
    scaled_w, scaled_h = max(1, int(round(orig_w * scale))), max(1, int(round(orig_h * scale)))
    dw = ((size - scaled_w) % stride) / 2.0
    dh = ((size - scaled_h) % stride) / 2.0
    resized = cv2.resize(rgb, (scaled_w, scaled_h), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    canvas = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    in_h, in_w = canvas.shape[:2]
    tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    return tensor, left, top, scaled_w, scaled_h, in_w, in_h


def _decode_onnx_seg(raw_det, raw_proto, names, orig_w, orig_h, pad_left, pad_top, scaled_w, scaled_h, in_w, in_h, confidence, max_det=30):
    num_classes = len(names)
    preds = raw_det[0].T  # (N, 4 + num_classes + num_masks)
    class_scores = preds[:, 4:4 + num_classes]
    best_scores = class_scores.max(axis=1)
    best_classes = class_scores.argmax(axis=1)
    keep = best_scores >= confidence
    if not np.any(keep):
        return [], [], np.zeros((0, orig_h, orig_w), dtype=bool), []

    preds = preds[keep]
    scores = best_scores[keep]
    classes = best_classes[keep]

    centers, halves = preds[:, :2], preds[:, 2:4] / 2.0
    boxes_in = np.concatenate((centers - halves, centers + halves), axis=1)
    # Class-aware NMS via coordinate offset, matching Ultralytics agnostic=False.
    offsets = classes.astype(np.float32)[:, None] * 7680.0
    kept_indices = suppress(boxes_in + offsets, scores, threshold=0.50)[:max_det]
    if not kept_indices:
        return [], [], np.zeros((0, orig_h, orig_w), dtype=bool), []

    boxes_in = boxes_in[kept_indices]
    scores = scores[kept_indices]
    classes = classes[kept_indices]
    mask_coeffs = preds[kept_indices, 4 + num_classes:]

    # Decode prototype masks: (K, 32) @ (32, mh*mw) -> (K, mh, mw)
    proto = raw_proto[0]  # (32, mh, mw)
    nm, mh, mw = proto.shape
    logits = mask_coeffs @ proto.reshape(nm, -1)
    logits = np.clip(logits, -30.0, 30.0)
    prob_masks = 1.0 / (1.0 + np.exp(-logits))
    prob_masks = prob_masks.reshape(-1, mh, mw)

    scale_x = mw / float(in_w)
    scale_y = mh / float(in_h)
    x1_p = int(round(pad_left * scale_x))
    y1_p = int(round(pad_top * scale_y))
    x2_p = max(x1_p + 1, int(round((pad_left + scaled_w) * scale_x)))
    y2_p = max(y1_p + 1, int(round((pad_top + scaled_h) * scale_y)))

    xyxyn_list = []
    label_list = []
    conf_list = []
    full_masks = np.zeros((len(kept_indices), orig_h, orig_w), dtype=bool)
    for i in range(len(kept_indices)):
        bx1 = float(np.clip((boxes_in[i, 0] - pad_left) / scaled_w, 0.0, 1.0))
        by1 = float(np.clip((boxes_in[i, 1] - pad_top) / scaled_h, 0.0, 1.0))
        bx2 = float(np.clip((boxes_in[i, 2] - pad_left) / scaled_w, 0.0, 1.0))
        by2 = float(np.clip((boxes_in[i, 3] - pad_top) / scaled_h, 0.0, 1.0))
        xyxyn_list.append([bx1, by1, bx2, by2])
        label_list.append(names[int(classes[i])])
        conf_list.append(float(scores[i]))

        cropped = prob_masks[i, y1_p:y2_p, x1_p:x2_p]
        upsampled = cv2.resize(cropped, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        px1, py1 = int(np.floor(bx1 * orig_w)), int(np.floor(by1 * orig_h))
        px2, py2 = int(np.ceil(bx2 * orig_w)), int(np.ceil(by2 * orig_h))
        binary = np.zeros((orig_h, orig_w), dtype=bool)
        if px2 > px1 and py2 > py1:
            binary[py1:py2, px1:px2] = upsampled[py1:py2, px1:px2] > 0.5
        full_masks[i] = binary
    return xyxyn_list, label_list, full_masks, conf_list


def _run_onnx_inference(rgb: np.ndarray, size: int, confidence: float, score_damage: bool):
    session, names = load_onnx_segmenter()
    orig_h, orig_w = rgb.shape[:2]
    tensor, pad_left, pad_top, scaled_w, scaled_h, in_w, in_h = _letterbox(rgb, size)
    t0 = perf_counter()
    raw_det, raw_proto = session.run(None, {session.get_inputs()[0].name: tensor})
    model_ms = (perf_counter() - t0) * 1000.0
    xyxyn, labels, masks, confs = _decode_onnx_seg(
        raw_det, raw_proto, names, orig_w, orig_h, pad_left, pad_top, scaled_w, scaled_h, in_w, in_h, confidence
    )
    damage_score = 0.0
    if score_damage:
        num_classes = len(names)
        class_scores = raw_det[0].T[:, 4:4 + num_classes]
        damage_cols = [cid for cid, cname in names.items() if cname != 'parcel' and cname in DAMAGE_CLASS_NAMES]
        if damage_cols:
            damage_score = float(class_scores[:, damage_cols].max())
    return xyxyn, labels, masks, confs, model_ms, damage_score


def _encode_region_mask(clipped: np.ndarray, region_id: int) -> tuple[int, int, str]:
    alpha = Image.fromarray(clipped).convert('L')
    left, top, right, bottom = alpha.getbbox()
    alpha = alpha.crop((left, top, right, bottom))
    layer = Image.new('RGBA', alpha.size, (region_id, 0, 0, 255))
    layer.putalpha(alpha)
    with BytesIO() as output:
        layer.save(output, format='PNG')
        return left, top, b64encode(output.getvalue()).decode('ascii')


def damage_regions(rgb, parcel, damage, boxes, parcel_pixels, raw_labels=None):
    regions = []
    region_masks = []
    for index, mask in damage:
        clipped = mask & parcel
        pixels = int(clipped.sum())
        if not pixels:
            continue
        left, top, mask_png = _encode_region_mask(clipped, len(regions) + 1)
        model_label = raw_labels[index] if raw_labels and index < len(raw_labels) else None
        category = classify_damage_region(rgb, parcel, clipped, model_label=model_label)
        entry = {
            'pixels': pixels,
            'percent': 100.0 * pixels / parcel_pixels,
            'confidence': boxes[index]['confidence'],
            'left': left,
            'top': top,
            'mask_png': mask_png,
            'source': 'seg_mask',
            **category,
        }
        regions.append(entry)
        region_masks.append((clipped, entry))
    return regions, region_masks


def segment_photo(
    jpeg,
    *,
    score_damage=False,
    size=SIZE,
    confidence=CONFIDENCE,
    include_regions=False,
    include_overlay=False,
):
    start = perf_counter()
    engine = active_engine()
    with Image.open(BytesIO(jpeg)) as photo, photo.convert('RGB') as image:
        rgb = np.asarray(image)
        height, width = rgb.shape[:2]
        if engine == 'yolo11n-seg-onnx-cpu':
            xyxyn_list, raw_labels, full_masks, conf_list, model_ms, damage_score = _run_onnx_inference(
                rgb, size=size, confidence=confidence, score_damage=score_damage
            )
            parcel, damage, parcel_index = select_parcel_and_damage_masks(raw_labels, full_masks, conf_list)
        else:
            with _prediction_lock:
                model = load_segmenter()
                options = dict(device='cpu', imgsz=size, max_det=30, verbose=False)
                result = model.predict(image, conf=confidence, retina_masks=True, **options)[0]
                damage_score = 0.0
                if score_damage:
                    scoring = model.predict(image, conf=SCORE_FLOOR, **options)[0]
                    scores = [
                        float(score)
                        for label, score in zip(scoring.boxes.cls.tolist(), scoring.boxes.conf.tolist())
                        if str(scoring.names[int(label)]).strip().lower() != 'parcel'
                    ]
                    damage_score = max(scores, default=0.0)
            parcel, damage, parcel_index = parcel_and_damage_masks(result)
            xyxyn_list = result.boxes.xyxyn.tolist()
            conf_list = result.boxes.conf.tolist()
            raw_labels = [str(result.names[int(cid)]).strip().lower() for cid in result.boxes.cls.tolist()]
            model_ms = float(result.speed['inference'])

    grade = grade_masks(parcel, (mask for _, mask in damage))
    boxes = [
        {
            'xyxy': [round(value, 6) for value in xyxy],
            'confidence': round(score, 4),
            'label': 'parcel' if label == 'parcel' else 'damaged',
            'raw_label': label,
            'selected': index == parcel_index,
        }
        for index, (xyxy, score, label) in enumerate(zip(xyxyn_list, conf_list, raw_labels, strict=True))
    ]
    status = 'review'
    review_reason = None
    parcel_count = sum(box['label'] == 'parcel' for box in boxes)
    if grade.status == 'ok':
        if grade.damage_pixels:
            status = 'damaged'
        elif any(box['label'] == 'damaged' for box in boxes):
            review_reason = '破损框位于所选箱体掩码外，当前无法可靠归属，请人工复核。'
        else:
            status = 'normal'
    else:
        review_reason = '未检出有效箱体掩码，已自动转入人工复核。'

    payload = {
        'engine': engine,
        'boxes': boxes,
        'status': status,
        'width': width,
        'height': height,
        'threshold': confidence,
        'size': size,
        'model_ms': round(model_ms, 1),
        'grading': asdict(grade),
        'parcel_count': parcel_count,
        'selection_note': '已选掩码面积最大的箱体，其他箱体不参与分级。',
        **({'review_reason': review_reason} if review_reason else {}),
    }

    regions = []
    region_masks = []
    if grade.parcel_pixels:
        regions, region_masks = damage_regions(rgb, parcel, damage, boxes, grade.parcel_pixels, raw_labels=raw_labels)

    existing_union = np.zeros((height, width), dtype=bool)
    for mask, _ in region_masks:
        existing_union |= mask
    wet_info = detect_box_wetness(rgb, parcel, existing_union)
    collapse_info = detect_box_collapse(rgb, parcel, regions)

    # Append detected water-stain regions as light-blue supplemental overlays for visual marking.
    if wet_info['detected'] and grade.parcel_pixels:
        meta_wet = DAMAGE_CATALOG['wet']
        for wet_mask, wet_conf in wet_info['masks']:
            pixels = int(wet_mask.sum())
            if not pixels:
                continue
            left, top, mask_png = _encode_region_mask(wet_mask, len(regions) + 1)
            cx, cy = mask_centroid(wet_mask)
            entry = {
                'pixels': pixels,
                'percent': 100.0 * pixels / grade.parcel_pixels,
                'confidence': wet_conf,
                'left': left,
                'top': top,
                'mask_png': mask_png,
                'source': 'condition_cv',
                'damage_type': 'wet',
                'damage_type_label': meta_wet['label'],
                'type_confidence': wet_conf,
                'type_source': 'condition_cv',
                'type_reason': wet_info['reason'],
                'color': meta_wet['fill_hex'],
                'stroke_color': meta_wet['stroke_hex'],
                'handling_plan': meta_wet['handling_plan'],
                'short_action': meta_wet['short_action'],
                'centroid': [cx, cy],
            }
            regions.append(entry)
            region_masks.append((wet_mask, entry))

    conditions = {
        'wet': {k: v for k, v in wet_info.items() if k != 'masks'},
        'collapse': collapse_info,
    }
    detected_types = list(dict.fromkeys(
        [r['damage_type'] for r in regions if r.get('damage_type')]
        + (['wet'] if conditions['wet']['detected'] else [])
        + (['crush'] if conditions['collapse']['detected'] else [])
    ))
    payload['damage_types'] = detected_types
    payload['damage_type_labels'] = [DAMAGE_CATALOG[t]['label'] for t in detected_types if t in DAMAGE_CATALOG]
    payload['conditions'] = conditions
    payload['handling_plans'] = build_handling_plans(payload['grading'], regions, conditions)

    if include_regions:
        payload['regions'] = regions
        if parcel is not None:
            alpha = Image.fromarray(parcel).convert('L')
            layer = Image.new('RGBA', alpha.size, (20, 170, 90, 255))
            layer.putalpha(alpha)
            with BytesIO() as output:
                layer.save(output, format='PNG')
                payload['parcel_mask_png'] = b64encode(output.getvalue()).decode('ascii')
            payload['parcel_confidence'] = boxes[parcel_index]['confidence']
            payload['parcel_area_ratio'] = grade.parcel_pixels / (width * height)
    if include_overlay:
        payload['_overlay_png'] = render_overlay_png(rgb, parcel, region_masks)

    payload['pipeline_ms'] = round((perf_counter() - start) * 1000, 1)
    if score_damage:
        payload['damage_score'] = damage_score
    return payload


def segment_batch(images):
    from .dual_engine import analyze_parcel_v2, v2_models_ready

    use_v2 = v2_models_ready()
    entries = []
    for image in images:
        entry = {'parcel_id': image['id'], 'name': image['name']}
        try:
            result = (
                analyze_parcel_v2(image['jpeg'], size=416, include_regions=True, include_overlay=False)
                if use_v2
                else segment_photo(image['jpeg'])
            )
        except Exception:
            logger.exception('Local segmentation failed for parcel %s', image['id'])
            entry.update(status='error', error='本地分割失败，请检查图片或分割模型。', result=None)
        else:
            entry.update(status='verified', result=result, error=None)
        entries.append(entry)
    return entries