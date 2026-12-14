"""Automatic dataset reflow when humans review or correct AI predictions."""

import base64
import hashlib
import json
import logging
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from io import BytesIO
from threading import Lock
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Response
from PIL import Image

from . import parcel_store
from .access import current_user
from .damage_classifier import DAMAGE_CATALOG
from .detector import ROOT


logger = logging.getLogger(__name__)
router = APIRouter(prefix='/api/feedback-dataset', tags=['标注回流扩充'], dependencies=[Depends(current_user)])
REFLOW_DIR = ROOT / 'data' / 'feedback-dataset'
MANIFEST_PATH = REFLOW_DIR / 'manifest.json'
DAMAGE_CLASS_LIST = ('wet', 'collapse', 'tear', 'hole', 'corner', 'open_seam', 'abrasion', 'crush', 'other')
DAMAGE_CLASS_IDS = {name: idx for idx, name in enumerate(DAMAGE_CLASS_LIST)}
_lock = Lock()


@lru_cache(maxsize=1)
def _frozen_eval_hashes() -> frozenset[str]:
    manifest_file = ROOT / 'data' / 'benchmark-v1' / 'manifest.json'
    if not manifest_file.is_file():
        return frozenset()
    data = json.loads(manifest_file.read_text(encoding='utf-8'))
    return frozenset(
        row['sha256']
        for row in data.get('records', [])
        if row.get('split') in ('val', 'test') and row.get('sha256')
    )


def _read_manifest() -> dict:
    if not MANIFEST_PATH.is_file():
        return {'schema': 'proj4-feedback-reflow-v1', 'items': {}}
    return json.loads(MANIFEST_PATH.read_text(encoding='utf-8'))


def _write_manifest(data: dict) -> None:
    REFLOW_DIR.mkdir(parents=True, exist_ok=True)
    tmp = MANIFEST_PATH.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(MANIFEST_PATH)


def _ensure_data_yaml() -> None:
    REFLOW_DIR.mkdir(parents=True, exist_ok=True)
    names_lines = '\n'.join(f'  {idx}: {name}' for idx, name in enumerate(DAMAGE_CLASS_LIST))
    yaml_text = (
        f"path: {REFLOW_DIR.as_posix()}\n"
        "train: images\n"
        "val: images\n"
        "names:\n"
        f"{names_lines}\n"
    )
    (REFLOW_DIR / 'data.yaml').write_text(yaml_text, encoding='utf-8')


def _mask_to_polygons(mask_png_b64: str, left: int, top: int, width: int, height: int) -> list[list[float]]:
    raw = base64.b64decode(mask_png_b64)
    with Image.open(BytesIO(raw)) as img:
        alpha = np.asarray(img.getchannel('A')) > 0
    full = np.zeros((height, width), dtype=np.uint8)
    h, w = alpha.shape
    full[top:min(height, top + h), left:min(width, left + w)] = alpha[:max(0, min(h, height - top)), :max(0, min(w, width - left))].astype(np.uint8) * 255
    contours, _ = cv2.findContours(full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for contour in contours:
        if cv2.contourArea(contour) < 16:
            continue
        epsilon = 0.004 * cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
        if len(approx) < 3:
            continue
        coords = []
        for x, y in approx:
            coords.append(round(float(np.clip(x / max(1, width), 0.0, 1.0)), 6))
            coords.append(round(float(np.clip(y / max(1, height), 0.0, 1.0)), 6))
        polygons.append(coords)
    return polygons


def reflow_inspection_review(
    *,
    record_id: int,
    jpeg: bytes,
    result: dict,
    decision: str,
    review_details: dict,
    reviewer: str,
    reviewed_at: str,
) -> dict:
    """Persist a human-confirmed/corrected inspection into data/feedback-dataset and MySQL."""
    if decision not in ('damaged', 'normal'):
        return {'reflowed': False, 'reason': 'pending_or_review'}

    digest = hashlib.sha256(jpeg).hexdigest()
    if digest in _frozen_eval_hashes():
        return {'reflowed': False, 'reason': 'skipped_frozen_benchmark', 'sha256': digest}

    with Image.open(BytesIO(jpeg)) as opened:
        width, height = opened.size

    sample_key = f'insp-{record_id}'
    stem = f'insp-{record_id}-{digest[:10]}'
    img_dir = REFLOW_DIR / 'images'
    seg_dir = REFLOW_DIR / 'labels_seg'
    det_dir = REFLOW_DIR / 'labels_det'
    img_dir.mkdir(parents=True, exist_ok=True)
    seg_dir.mkdir(parents=True, exist_ok=True)
    det_dir.mkdir(parents=True, exist_ok=True)

    img_path = img_dir / f'{stem}.jpg'
    if not img_path.is_file():
        img_path.write_bytes(jpeg)

    seg_lines = []
    det_lines = []
    confirmed_types = []
    if decision == 'damaged':
        region_types = review_details.get('region_types') or {}
        fallback_types = list(review_details.get('types') or result.get('damage_types') or ['other'])
        default_type = fallback_types[0] if fallback_types else 'other'
        regions = result.get('regions') or []
        for index, region in enumerate(regions):
            dtype = region_types.get(str(index)) or region_types.get(index) or region.get('damage_type') or default_type
            if dtype not in DAMAGE_CLASS_IDS:
                dtype = 'other'
            confirmed_types.append(dtype)
            cid = DAMAGE_CLASS_IDS[dtype]
            if region.get('mask_png'):
                for poly in _mask_to_polygons(region['mask_png'], int(region.get('left', 0)), int(region.get('top', 0)), width, height):
                    seg_lines.append(f"{cid} " + ' '.join(f'{v:.6f}' for v in poly))
                    xs, ys = poly[0::2], poly[1::2]
                    x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
                    det_lines.append(f"{cid} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}")
        if not det_lines:
            for box in result.get('boxes') or []:
                if box.get('label') != 'damaged':
                    continue
                x1, y1, x2, y2 = box['xyxy']
                cid = DAMAGE_CLASS_IDS.get(default_type, DAMAGE_CLASS_IDS['other'])
                det_lines.append(f"{cid} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}")
                confirmed_types.append(default_type)
        confirmed_types = list(dict.fromkeys([*confirmed_types, *(review_details.get('types') or [])]))

    (seg_dir / f'{stem}.txt').write_text('\n'.join(seg_lines) + ('\n' if seg_lines else ''), encoding='utf-8')
    (det_dir / f'{stem}.txt').write_text('\n'.join(det_lines) + ('\n' if det_lines else ''), encoding='utf-8')

    ai_status = result.get('status')
    ai_types = list(result.get('damage_types') or [])
    is_correction = (ai_status != decision) or (decision == 'damaged' and set(ai_types) != set(confirmed_types))

    entry = {
        'sample_key': sample_key,
        'origin': 'inspection',
        'record_id': record_id,
        'image': f'images/{stem}.jpg',
        'label_seg': f'labels_seg/{stem}.txt',
        'label_det': f'labels_det/{stem}.txt',
        'sha256': digest,
        'width': width,
        'height': height,
        'ai_status': ai_status,
        'ai_types': ai_types,
        'human_label': decision,
        'human_types': confirmed_types,
        'is_correction': bool(is_correction),
        'polygons': len(seg_lines),
        'boxes': len(det_lines),
        'reviewer': reviewer,
        'reviewed_at': reviewed_at,
    }
    with _lock:
        data = _read_manifest()
        data.setdefault('items', {})[sample_key] = entry
        data['updated_at'] = datetime.now(timezone.utc).isoformat()
        _write_manifest(data)
        _ensure_data_yaml()

    # Best-effort sync to MySQL parcel library under training usage for closed-loop visibility.
    try:
        parcel_store.import_parcels([{
            'name': f'reflow-insp-{record_id}.jpg',
            'jpeg': jpeg,
            'width': width,
            'height': height,
            'dataset': '人工复核回流',
            'source_key': sample_key,
            'split': 'train',
            'url': f'/api/inspections/{record_id}',
            'sha256': digest,
            'usage_code': 'train',
        }])
    except Exception:
        logger.debug('Skipping MySQL sync for reflowed record %s', record_id, exc_info=True)

    return {'reflowed': True, 'is_correction': bool(is_correction), 'sample_key': sample_key}


def reflow_library_review(
    *,
    parcel_id: int,
    jpeg: bytes,
    decision_data: dict,
    reviewer: str,
    reviewed_at: str,
) -> dict:
    """Persist a library human review into data/feedback-dataset when eligible."""
    label = decision_data.get('label')
    if label not in ('damaged', 'intact'):
        return {'reflowed': False, 'reason': 'not_eligible_label'}
    digest = hashlib.sha256(jpeg).hexdigest()
    if digest in _frozen_eval_hashes():
        return {'reflowed': False, 'reason': 'skipped_frozen_benchmark', 'sha256': digest}

    with Image.open(BytesIO(jpeg)) as opened:
        width, height = opened.size
    sample_key = f'lib-{parcel_id}'
    stem = f'lib-{parcel_id}-{digest[:10]}'
    img_dir = REFLOW_DIR / 'images'
    det_dir = REFLOW_DIR / 'labels_det'
    seg_dir = REFLOW_DIR / 'labels_seg'
    img_dir.mkdir(parents=True, exist_ok=True)
    det_dir.mkdir(parents=True, exist_ok=True)
    seg_dir.mkdir(parents=True, exist_ok=True)
    img_path = img_dir / f'{stem}.jpg'
    if not img_path.is_file():
        img_path.write_bytes(jpeg)

    det_lines = []
    confirmed_types = list(decision_data.get('types') or [])
    if label == 'damaged':
        for box in decision_data.get('boxes') or []:
            x1, y1, x2, y2 = [v / 1000.0 for v in box['bbox']]
            dtype = box.get('type') or 'other'
            confirmed_types.append(dtype)
            cid = DAMAGE_CLASS_IDS.get(dtype, DAMAGE_CLASS_IDS['other'])
            det_lines.append(f"{cid} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}")
    confirmed_types = list(dict.fromkeys(confirmed_types))
    (det_dir / f'{stem}.txt').write_text('\n'.join(det_lines) + ('\n' if det_lines else ''), encoding='utf-8')
    (seg_dir / f'{stem}.txt').write_text('', encoding='utf-8')

    entry = {
        'sample_key': sample_key,
        'origin': 'library',
        'parcel_id': parcel_id,
        'image': f'images/{stem}.jpg',
        'label_seg': f'labels_seg/{stem}.txt',
        'label_det': f'labels_det/{stem}.txt',
        'sha256': digest,
        'width': width,
        'height': height,
        'human_label': 'damaged' if label == 'damaged' else 'normal',
        'human_types': confirmed_types,
        'is_correction': True,
        'polygons': 0,
        'boxes': len(det_lines),
        'reviewer': reviewer,
        'reviewed_at': reviewed_at,
    }
    with _lock:
        data = _read_manifest()
        data.setdefault('items', {})[sample_key] = entry
        data['updated_at'] = datetime.now(timezone.utc).isoformat()
        _write_manifest(data)
        _ensure_data_yaml()
    return {'reflowed': True, 'sample_key': sample_key}


def feedback_summary() -> dict:
    with _lock:
        data = _read_manifest()
    items = list((data.get('items') or {}).values())
    items.sort(key=lambda item: item.get('reviewed_at') or '', reverse=True)
    damaged = sum(1 for i in items if i.get('human_label') == 'damaged')
    normal = sum(1 for i in items if i.get('human_label') == 'normal')
    corrections = sum(1 for i in items if i.get('is_correction'))
    type_counts = Counter()
    for item in items:
        for dtype in item.get('human_types') or []:
            type_counts[dtype] += 1
    return {
        'total': len(items),
        'damaged': damaged,
        'normal': normal,
        'corrections': corrections,
        'type_counts': {DAMAGE_CATALOG[k]['label']: v for k, v in type_counts.items() if k in DAMAGE_CATALOG},
        'updated_at': data.get('updated_at'),
        'dataset_path': 'data/feedback-dataset',
        'recent': items[:20],
    }


@router.get('')
def get_feedback_dataset():
    return feedback_summary()


@router.get('/export.zip')
def export_feedback_dataset():
    with _lock:
        data = _read_manifest()
    items = list((data.get('items') or {}).values())
    if not items:
        raise HTTPException(409, '当前还没有人工复核回流样本，请先在单图检测或图片库完成人工复核。')
    output = BytesIO()
    with ZipFile(output, mode='w', compression=ZIP_DEFLATED) as archive:
        archive.writestr('classes.txt', '\n'.join(DAMAGE_CLASS_LIST) + '\n')
        archive.writestr('manifest.json', json.dumps(data, ensure_ascii=False, indent=2) + '\n')
        yaml_file = REFLOW_DIR / 'data.yaml'
        if yaml_file.is_file():
            archive.writestr('data.yaml', yaml_file.read_text(encoding='utf-8'))
        for item in items:
            for key in ('image', 'label_seg', 'label_det'):
                rel = item.get(key)
                if not rel:
                    continue
                path = REFLOW_DIR / rel
                if path.is_file():
                    archive.write(path, arcname=rel)
    return Response(
        output.getvalue(),
        media_type='application/zip',
        headers={'Content-Disposition': 'attachment; filename="feedback-reflow-dataset.zip"'},
    )