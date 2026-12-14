import base64
import json
import os
import sqlite3
from contextlib import closing
from datetime import date, datetime
from io import BytesIO
from threading import Lock
from typing import Literal

import numpy as np
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import cloud
from .access import access_transaction, current_user, require_inspect, router as access_router
from .damage_classifier import DAMAGE_CATALOG, render_overlay_png
from .data_generation import router as generation_router
from .dataset_curation import router as curation_router
from .detector import LIMIT, MODEL, ROOT, prepare
from .dual_engine import (
    INSPECT_V2_ONNX,
    SEG_V2_ONNX,
    _cpu_threads,
    v2_models_ready,
)
from .evaluation import benchmark_view, router as evaluation_router
from .feedback_reflow import reflow_inspection_review, router as feedback_router
from .inference import LOW_CONFIDENCE_THRESHOLD, analyze_photo
from .inspection_statistics import date_range, prediction_confidence, render_csv_report, summarize, utc_bounds
from .parcel_api import router as parcel_router, store_operation
from .parcel_store import storage_backend
from .photo_review import router as photo_review_router
from .segmentation import CHECKPOINT, ONNX_CHECKPOINT, SIZE, active_engine, model_ready as seg_model_ready


load_dotenv(ROOT / '.env')
app = FastAPI(title='cvbox 智能纸箱质检台', version='2.0.0')
app.include_router(parcel_router)
app.include_router(access_router)
app.include_router(photo_review_router)
app.include_router(generation_router)
app.include_router(evaluation_router)
app.include_router(feedback_router)
app.include_router(curation_router)
_raw_hosts = os.environ.get('CVBOX_ALLOWED_HOSTS', 'localhost,127.0.0.1,testserver')
ALLOWED_HOSTS = [h.strip() for h in _raw_hosts.split(',') if h.strip()] or ['localhost', '127.0.0.1', 'testserver']
app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)
FRONTEND = ROOT / 'frontend'
SAMPLES = ROOT / 'samples'
DATABASE = ROOT / 'instance' / 'inspections.sqlite3'
_schema_lock = Lock()
_schema_ready = False
DamageKind = Literal['tear', 'crush', 'collapse', 'hole', 'corner', 'open_seam', 'wet', 'abrasion', 'other']

ALLOWED_SIZES = (320, 416, 640)
THRESHOLD_MIN = 0.01
THRESHOLD_MAX = 0.99


def detection_settings(size: int, threshold: float) -> tuple[int, float]:
    """Validate browser form values before loading an image or running inference."""
    threshold = round(float(threshold), 2)
    if size not in ALLOWED_SIZES or not THRESHOLD_MIN <= threshold <= THRESHOLD_MAX:
        raise HTTPException(400, '请选择 320、416 或 640 像素，置信度阈值需在 0.01–0.99。')
    return size, threshold


app.mount('/assets', StaticFiles(directory=FRONTEND), name='assets')


@app.middleware('http')
async def restrict_browser_mutations(request: Request, next_handler):
    if request.method not in ('GET', 'HEAD', 'OPTIONS'):
        origin = request.headers.get('origin')
        if origin and origin != str(request.base_url).rstrip('/'):
            return JSONResponse({'detail': '请从本地质检台提交。'}, status_code=403)
    response = await next_handler(request)
    if request.url.path.startswith('/api/'):
        response.headers['Cache-Control'] = 'no-store'
    return response


def _derive_record_fields(result: dict, decision: str | None, review_details: dict | None) -> dict:
    grading = result.get('grading') or {}
    grade = grading.get('grade') or ('未分级' if grading.get('status') == 'no_parcel' else None)
    damage_percent = grading.get('damage_percent')
    max_conf = prediction_confidence(result)

    details = review_details or {}
    human_types = list(dict.fromkeys([*(details.get('types') or []), *(details.get('region_types') or {}).values()]))
    ai_types = list(result.get('damage_types') or [])
    damage_types = human_types if (decision == 'damaged' and human_types) else ai_types

    explicit_needs = result.get('needs_review')
    if decision in ('damaged', 'normal'):
        needs_review = 0
    elif explicit_needs is not None:
        needs_review = int(bool(explicit_needs))
    else:
        needs_review = int(
            result.get('status') == 'review'
            or grading.get('status') == 'no_parcel'
            or (max_conf is not None and max_conf < LOW_CONFIDENCE_THRESHOLD)
            or grade == '重度'
        )
    priority = result.get('review_priority')
    if not priority:
        if not needs_review:
            priority = 'none'
        elif grading.get('status') == 'no_parcel' or grade == '重度' or (max_conf is not None and max_conf < LOW_CONFIDENCE_THRESHOLD):
            priority = 'high'
        else:
            priority = 'normal'
    return {
        'grade': grade,
        'damage_percent': damage_percent,
        'damage_types': json.dumps(damage_types, ensure_ascii=False),
        'needs_review': needs_review,
        'review_priority': priority,
        'max_confidence': max_conf,
    }


def _ensure_schema(connection: sqlite3.Connection) -> None:
    global _schema_ready
    with _schema_lock:
        connection.execute('''CREATE TABLE IF NOT EXISTS inspections (
            id INTEGER PRIMARY KEY, created TEXT, source TEXT, jpeg BLOB,
            result TEXT, cloud TEXT, decision TEXT, review_details TEXT,
            reviewer TEXT, reviewed_at TEXT, grade TEXT, damage_percent REAL,
            damage_types TEXT, needs_review INTEGER DEFAULT 0,
            review_priority TEXT DEFAULT 'none', max_confidence REAL,
            mask_png BLOB, reflowed INTEGER DEFAULT 0
        )''')
        existing = {column['name'] for column in connection.execute('PRAGMA table_info(inspections)')}
        additions = [
            ('review_details', 'TEXT'),
            ('reviewer', 'TEXT'),
            ('reviewed_at', 'TEXT'),
            ('grade', 'TEXT'),
            ('damage_percent', 'REAL'),
            ('damage_types', 'TEXT'),
            ('needs_review', 'INTEGER DEFAULT 0'),
            ('review_priority', "TEXT DEFAULT 'none'"),
            ('max_confidence', 'REAL'),
            ('mask_png', 'BLOB'),
            ('reflowed', 'INTEGER DEFAULT 0'),
        ]
        migrated = False
        for name, col_type in additions:
            if name not in existing:
                connection.execute(f'ALTER TABLE inspections ADD COLUMN {name} {col_type}')
                migrated = True
        if migrated or not _schema_ready:
            rows = connection.execute(
                'SELECT id, result, decision, review_details FROM inspections WHERE damage_types IS NULL OR grade IS NULL'
            ).fetchall()
            for row in rows:
                result = json.loads(row['result'])
                details = json.loads(row['review_details'] or '{}')
                derived = _derive_record_fields(result, row['decision'], details)
                connection.execute(
                    '''UPDATE inspections SET grade=?, damage_percent=?, damage_types=?,
                       needs_review=?, review_priority=?, max_confidence=? WHERE id=?''',
                    (derived['grade'], derived['damage_percent'], derived['damage_types'],
                     derived['needs_review'], derived['review_priority'], derived['max_confidence'], row['id']),
                )
            connection.commit()
            _schema_ready = True


def connect():
    DATABASE.parent.mkdir(exist_ok=True)
    connection = sqlite3.connect(DATABASE, timeout=8)
    connection.row_factory = sqlite3.Row
    _ensure_schema(connection)
    return connection


def public(row, *, include_regions=True):
    result = json.loads(row['result'])
    if not include_regions:
        result.pop('regions', None)
    details = json.loads(row['review_details'] or '{}')
    keys = row.keys()
    stored_types = json.loads(row['damage_types'] or '[]') if 'damage_types' in keys else []
    merged_types = stored_types or list(result.get('damage_types') or [])
    has_mask = bool(row['has_mask']) if 'has_mask' in keys else bool(
        ('mask_png' in keys and row['mask_png']) or result.get('parcel_mask_png') or result.get('regions')
    )
    return {
        'id': row['id'],
        'created': row['created'],
        'source': row['source'],
        **result,
        'cloud': json.loads(row['cloud']) if row['cloud'] else None,
        'decision': row['decision'],
        'review_details': details,
        'reviewer': row['reviewer'] if 'reviewer' in keys else None,
        'reviewed_at': row['reviewed_at'] if 'reviewed_at' in keys else None,
        'grade': row['grade'] if 'grade' in keys else (result.get('grading') or {}).get('grade'),
        'damage_percent': row['damage_percent'] if 'damage_percent' in keys else (result.get('grading') or {}).get('damage_percent'),
        'damage_types': merged_types,
        'damage_type_labels': [DAMAGE_CATALOG[t]['label'] for t in merged_types if t in DAMAGE_CATALOG],
        'needs_review': bool(row['needs_review']) if 'needs_review' in keys else bool(result.get('needs_review')),
        'review_priority': row['review_priority'] if 'review_priority' in keys else result.get('review_priority', 'none'),
        'max_confidence': row['max_confidence'] if 'max_confidence' in keys else prediction_confidence(result),
        'reflowed': bool(row['reflowed']) if 'reflowed' in keys else False,
        'has_mask': has_mask,
        'mask_url': f"/api/inspections/{row['id']}/mask" if has_mask else None,
    }


def get_record(record_id, connection):
    row = connection.execute('SELECT * FROM inspections WHERE id=?', (record_id,)).fetchone()
    if row is None:
        raise HTTPException(404, '未找到检测记录。')
    return row


def _render_procedural_sample(kind: str) -> bytes:
    """Generate a clean procedural corrugated box JPEG when local sample JPEGs are absent (e.g. fresh Git clone)."""
    import cv2

    h, w = 480, 640
    img = np.full((h, w, 3), (230, 232, 236), dtype=np.uint8)
    # Corrugated carton body
    cv2.rectangle(img, (120, 90), (520, 410), (196, 160, 114), -1)
    cv2.rectangle(img, (120, 90), (520, 410), (138, 108, 72), 3)
    # Shipping tape
    cv2.rectangle(img, (295, 90), (345, 410), (225, 214, 195), -1)
    if kind == 'demo_damaged':
        pts = np.array([[160, 140], [270, 120], [310, 225], [210, 250], [150, 200]], dtype=np.int32)
        cv2.fillPoly(img, [pts], (65, 50, 38))
        cv2.line(img, (150, 200), (340, 280), (42, 32, 24), 5)
    elif kind == 'demo_wet':
        overlay = img.copy().astype(np.float32)
        yy, xx = np.ogrid[:h, :w]
        stain = ((xx - 390) ** 2 / 78.0 ** 2 + (yy - 270) ** 2 / 64.0 ** 2) <= 1.0
        soft = cv2.GaussianBlur(stain.astype(np.float32), (25, 25), 0)
        overlay[:, :, 0] *= (1.0 - 0.34 * soft)
        overlay[:, :, 1] *= (1.0 - 0.38 * soft)
        overlay[:, :, 2] *= (1.0 - 0.44 * soft)
        img = np.clip(overlay, 0, 255).astype(np.uint8)
    buf = BytesIO()
    Image.fromarray(img, mode='RGB').save(buf, format='JPEG', quality=90)
    return buf.getvalue()


_PROCEDURAL_SAMPLES = {
    'demo_damaged': '内置示例 · 压塌撕裂箱',
    'demo_wet': '内置示例 · 受潮水渍箱',
    'demo_intact': '内置示例 · 完好纸箱',
}


def sample_set():
    path = SAMPLES / 'index.json'
    if path.is_file():
        raw = json.loads(path.read_text(encoding='utf-8'))
        existing = {k: v for k, v in raw.items() if (SAMPLES / v['file']).is_file()}
        if existing:
            return existing
    return {k: {'label': label, 'procedural': True} for k, label in _PROCEDURAL_SAMPLES.items()}


def sample_bytes(sample_id: str) -> bytes:
    entry = sample_set().get(sample_id)
    if entry is None:
        raise HTTPException(404, '未找到此样例。')
    if entry.get('procedural'):
        return _render_procedural_sample(sample_id)
    path = SAMPLES / entry['file']
    if not path.is_file():
        raise HTTPException(404, '样例文件缺失。')
    return path.read_bytes()


def sample_path(sample_id):
    entry = sample_set().get(sample_id)
    if entry is None or entry.get('procedural'):
        raise HTTPException(404, '未找到此样例。')
    path = SAMPLES / entry['file']
    if not path.is_file():
        raise HTTPException(404, '样例文件缺失。')
    return path


def _render_mask_fallback(row) -> bytes:
    with Image.open(BytesIO(row['jpeg'])) as img:
        rgb = np.asarray(img.convert('RGB'))
    h, w = rgb.shape[:2]
    result = json.loads(row['result'])
    parcel_mask = None
    if result.get('parcel_mask_png'):
        with Image.open(BytesIO(base64.b64decode(result['parcel_mask_png']))) as pm:
            parcel_mask = np.asarray(pm.getchannel('A')) > 0
            if parcel_mask.shape != (h, w):
                parcel_mask = None
    region_masks = []
    for region in result.get('regions') or []:
        if not region.get('mask_png'):
            continue
        with Image.open(BytesIO(base64.b64decode(region['mask_png']))) as rm:
            alpha = np.asarray(rm.getchannel('A')) > 0
        full = np.zeros((h, w), dtype=bool)
        left, top = int(region.get('left', 0)), int(region.get('top', 0))
        rh, rw = alpha.shape
        full[top:min(h, top + rh), left:min(w, left + rw)] = alpha[:max(0, min(rh, h - top)), :max(0, min(rw, w - left))]
        region_masks.append((full, region))
    return render_overlay_png(rgb, parcel_mask, region_masks)


@app.get('/', include_in_schema=False)
def index():
    return FileResponse(FRONTEND / 'index.html')


@app.get('/login', include_in_schema=False)
def login_page():
    return FileResponse(FRONTEND / 'login.html')


@app.get('/api/status')
def status():
    return {
        'model_ready': v2_models_ready() or (seg_model_ready() and MODEL.is_file()),
        'v2_ready': v2_models_ready(),
        'seg_v2_ready': SEG_V2_ONNX.is_file(),
        'inspect_v2_ready': INSPECT_V2_ONNX.is_file(),
        'seg_engine': 'cvbox-v2-dual-onnx-cpu' if v2_models_ready() else active_engine(),
        'seg_onnx_ready': SEG_V2_ONNX.is_file() or ONNX_CHECKPOINT.is_file(),
        'seg_pt_ready': CHECKPOINT.is_file(),
        'storage_backend': storage_backend(),
        'ort_threads': _cpu_threads(),
        'cloud_configured': cloud.configured(),
    }


@app.get('/api/dashboard', dependencies=[Depends(current_user)])
def dashboard():
    with access_transaction() as cursor:
        cursor.execute('SELECT COUNT(*) AS photos FROM parcel_photos')
        counts = cursor.fetchone()
        cursor.execute('SELECT COUNT(*) AS batches, CAST(COALESCE(SUM(verified), 0) AS UNSIGNED) AS verified, '
                       'CAST(COALESCE(SUM(failed), 0) AS UNSIGNED) AS failed FROM parcel_batches')
        counts.update(cursor.fetchone())
        cursor.execute('SELECT id, total, verified, failed, created_at FROM parcel_batches ORDER BY id DESC LIMIT 5')
        recent = cursor.fetchall()
    return {'counts': counts, 'recent': recent, 'evaluation': benchmark_view()}


@app.get('/api/samples')
def samples():
    return [{'id': key, 'label': value['label']} for key, value in sample_set().items()]


@app.get('/api/samples/{sample_id}/image')
def sample_image(sample_id: str):
    return Response(sample_bytes(sample_id), media_type='image/jpeg')


@app.post('/api/inspections', status_code=201, dependencies=[Depends(require_inspect)])
def inspect(photo: UploadFile | None = File(default=None), sample_id: str | None = Form(default=None),
            size: int = Form(default=SIZE), threshold: float = Form(default=0.15)):
    size, threshold = detection_settings(size, threshold)
    if bool(photo) == bool(sample_id):
        raise HTTPException(400, '请选择一张照片或一个样例。')
    if photo:
        data, source = photo.file.read(LIMIT + 1), '上传照片'
    else:
        data, source = sample_bytes(sample_id), '内置检测样例'
    try:
        image = prepare(data)
        result = analyze_photo(image.jpeg, size=size, threshold=threshold, include_overlay=True)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    except (RuntimeError, OSError) as error:
        raise HTTPException(503, '本地检测模型无法加载，请检查模型文件与 CPU 环境。') from error
    overlay_png = result.pop('_overlay_png', None)
    derived = _derive_record_fields(result, None, {})
    created = datetime.now().astimezone().isoformat(timespec='seconds')
    with closing(connect()) as connection, connection:
        cursor = connection.execute(
            '''INSERT INTO inspections (
                created, source, jpeg, result, grade, damage_percent, damage_types,
                needs_review, review_priority, max_confidence, mask_png, reflowed
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)''',
            (
                created, source, image.jpeg, json.dumps(result, ensure_ascii=False),
                derived['grade'], derived['damage_percent'], derived['damage_types'],
                derived['needs_review'], derived['review_priority'], derived['max_confidence'],
                overlay_png,
            ),
        )
        return public(get_record(cursor.lastrowid, connection))


@app.get('/api/inspections/review-queue', dependencies=[Depends(current_user)])
def review_queue(limit: int = Query(default=20, ge=1, le=100)):
    with closing(connect()) as connection:
        rows = connection.execute(
            '''SELECT id, created, source, result, cloud, decision, review_details,
                      reviewer, reviewed_at, grade, damage_percent, damage_types,
                      needs_review, review_priority, max_confidence, reflowed,
                      (mask_png IS NOT NULL) AS has_mask
               FROM inspections
               WHERE (decision IS NULL OR decision = 'review') AND needs_review = 1
               ORDER BY CASE review_priority WHEN 'high' THEN 0 WHEN 'normal' THEN 1 ELSE 2 END, id DESC
               LIMIT ?''',
            (limit,),
        ).fetchall()
        total = connection.execute(
            "SELECT COUNT(*) FROM inspections WHERE (decision IS NULL OR decision = 'review') AND needs_review = 1"
        ).fetchone()[0]
    return {
        'total': int(total),
        'low_confidence_threshold': LOW_CONFIDENCE_THRESHOLD,
        'items': [public(row, include_regions=False) for row in rows],
    }


@app.get('/api/inspections', dependencies=[Depends(current_user)])
def history(
    start: date | None = None,
    end: date | None = None,
    q: str | None = None,
    grade: str | None = None,
    damage_type: str | None = None,
    status: str | None = None,
    review_state: str | None = None,
    reviewer: str | None = None,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
):
    clauses = []
    params = []
    if start is not None or end is not None:
        clauses.append('datetime(created) >= ? AND datetime(created) < ?')
        params.extend(value.isoformat(' ') for value in utc_bounds(*date_range(start, end)))
    if grade:
        if grade == '未分级':
            clauses.append("(grade IS NULL OR grade = '未分级')")
        else:
            clauses.append('grade = ?')
            params.append(grade)
    if reviewer and reviewer.strip():
        clauses.append('reviewer LIKE ?')
        params.append(f'%{reviewer.strip()}%')
    if review_state == 'pending':
        clauses.append("(decision IS NULL OR decision NOT IN ('normal', 'damaged'))")
    elif review_state == 'reviewed':
        clauses.append("decision IN ('normal', 'damaged')")
    elif review_state == 'needs_review':
        clauses.append("(decision IS NULL OR decision = 'review') AND needs_review = 1")
    elif review_state == 'low_confidence':
        clauses.append('max_confidence IS NOT NULL AND max_confidence < ?')
        params.append(LOW_CONFIDENCE_THRESHOLD)

    where = ('WHERE ' + ' AND '.join(clauses)) if clauses else ''
    with closing(connect()) as connection:
        rows = connection.execute(
            f'''SELECT id, created, source, result, cloud, decision, review_details,
                       reviewer, reviewed_at, grade, damage_percent, damage_types,
                       needs_review, review_priority, max_confidence, reflowed,
                       (mask_png IS NOT NULL) AS has_mask
                FROM inspections {where} ORDER BY id DESC''',
            tuple(params),
        ).fetchall()

    keyword = (q or '').strip().lower()
    filtered = []
    for row in rows:
        item = public(row, include_regions=False)
        if status and item.get('status') != status:
            continue
        if damage_type and damage_type not in (item.get('damage_types') or []):
            continue
        if keyword:
            haystack = ' '.join(str(x) for x in (
                f"#{item['id']}",
                item['id'],
                item.get('source', ''),
                item.get('grade', ''),
                item.get('reviewer') or '',
                item.get('status', ''),
                ' '.join(item.get('damage_type_labels') or []),
                ' '.join(item.get('damage_types') or []),
                item.get('created', ''),
            )).lower()
            if keyword not in haystack:
                continue
        filtered.append(item)
    return filtered[offset:offset + limit]


@app.get('/api/inspection-stats', dependencies=[Depends(current_user)])
def inspection_stats(start: date | None = None, end: date | None = None):
    start, end = date_range(start, end)
    since, until = utc_bounds(start, end)
    with closing(connect()) as connection:
        rows = connection.execute(
            '''SELECT created, result, decision, review_details FROM inspections
               WHERE datetime(created) >= ? AND datetime(created) < ?''',
            (since.isoformat(' '), until.isoformat(' ')),
        ).fetchall()
    with store_operation():
        return summarize(rows, start, end, since, until)


@app.get('/api/inspection-stats/export.csv', dependencies=[Depends(current_user)])
def inspection_stats_csv(start: date | None = None, end: date | None = None):
    summary = inspection_stats(start=start, end=end)
    payload = render_csv_report(summary)
    filename = f"parcel-qc-report-{summary['start']}-to-{summary['end']}.csv"
    return Response(
        payload,
        media_type='text/csv; charset=utf-8',
        headers={'Content-Disposition': f'attachment; filename="{filename}"'},
    )


@app.get('/api/inspections/{record_id}', dependencies=[Depends(current_user)])
def inspection(record_id: int):
    with closing(connect()) as connection:
        return public(get_record(record_id, connection))


@app.get('/api/inspections/{record_id}/image', dependencies=[Depends(current_user)])
def image(record_id: int):
    with closing(connect()) as connection:
        return Response(get_record(record_id, connection)['jpeg'], media_type='image/jpeg',
                        headers={'Cache-Control': 'private, max-age=3600'})


@app.get('/api/inspections/{record_id}/mask', dependencies=[Depends(current_user)])
def inspection_mask(record_id: int):
    with closing(connect()) as connection:
        row = get_record(record_id, connection)
        mask_png = row['mask_png']
        if not mask_png:
            mask_png = _render_mask_fallback(row)
            connection.execute('UPDATE inspections SET mask_png=? WHERE id=?', (mask_png, record_id))
            connection.commit()
    return Response(mask_png, media_type='image/png', headers={'Cache-Control': 'private, max-age=3600'})


@app.post('/api/inspections/{record_id}/cloud', dependencies=[Depends(require_inspect)])
def cloud_review(record_id: int):
    with closing(connect()) as connection:
        row = get_record(record_id, connection)
    if row['cloud']:
        return public(row)
    try:
        result = cloud.review(row['jpeg'])
    except cloud.CloudError as error:
        raise HTTPException(502, str(error)) from error
    with closing(connect()) as connection, connection:
        connection.execute('UPDATE inspections SET cloud=? WHERE id=? AND cloud IS NULL',
                           (json.dumps(result, ensure_ascii=False), record_id))
        return public(get_record(record_id, connection))


class Review(BaseModel):
    decision: str
    types: list[DamageKind] = Field(default_factory=list, max_length=8)
    region_types: dict[int, DamageKind] = Field(default_factory=dict, max_length=30)


@app.put('/api/inspections/{record_id}/review')
def manual_review(record_id: int, review: Review, user=Depends(require_inspect)):
    if review.decision not in ('damaged', 'normal', 'review'):
        raise HTTPException(400, '请选择有效的人工结论。')
    reviewed_at = datetime.now().astimezone().isoformat(timespec='seconds')
    reviewer = user['username']
    with closing(connect()) as connection, connection:
        row = get_record(record_id, connection)
        result = json.loads(row['result'])
        if review.decision == 'damaged':
            details = json.loads(row['review_details'] or '{}')
            details.update(review.model_dump(exclude_unset=True, exclude={'decision'}))
            region_count = len(result.get('regions', []))
            if any(not 0 <= int(index) < region_count for index in details.get('region_types', {})):
                raise HTTPException(422, '发现无效的破损区域编号。')
        else:
            details = {}

        derived = _derive_record_fields(result, review.decision, details)
        reflow = reflow_inspection_review(
            record_id=record_id,
            jpeg=row['jpeg'],
            result=result,
            decision=review.decision,
            review_details=details,
            reviewer=reviewer,
            reviewed_at=reviewed_at,
        )
        connection.execute(
            '''UPDATE inspections
               SET decision=?, review_details=?, reviewer=?, reviewed_at=?,
                   damage_types=?, needs_review=?, review_priority=?, reflowed=?
               WHERE id=?''',
            (
                review.decision,
                json.dumps(details, ensure_ascii=False),
                reviewer,
                reviewed_at,
                derived['damage_types'],
                derived['needs_review'],
                derived['review_priority'],
                1 if reflow.get('reflowed') else int(row['reflowed'] or 0),
                record_id,
            ),
        )
        payload = public(get_record(record_id, connection))
        payload['reflow'] = reflow
        return payload