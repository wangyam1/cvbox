"""MySQL-backed parcel library and local bulk verification routes."""

import json
import logging
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
from ntpath import basename
from threading import Lock
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, File, HTTPException, Path, Query, Response, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.responses import StreamingResponse
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from . import parcel_store
from .detector import LIMIT, detect, prepare
from .access import current_user, require_inspect
from .parcel_annotations import HUMAN_LABELS, resolved_annotations
from .feedback_reflow import reflow_library_review
from .photo_review import Decision, read_json


router = APIRouter(prefix='/api', tags=['快递库与批量核验'], dependencies=[Depends(current_user)])
logger = logging.getLogger(__name__)
_annotation_lock = Lock()
UPLOAD_COUNT = 20
UPLOAD_BYTES = 60 * 1024 * 1024
BATCH_COUNT = 50
DETECTION_SIZE = 640
DETECTION_THRESHOLD = 0.30
ParcelID = Annotated[int, Field(strict=True, gt=0, le=2**53 - 1)]
RouteID = Annotated[int, Path(gt=0, le=2**53 - 1)]
UsageCode = Literal['train', 'validation', 'pilot_test', 'external', 'personal_test', 'other']


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')

    parcel_ids: list[ParcelID] | None = Field(default=None, min_length=1, max_length=BATCH_COUNT)
    all: bool = False
    dataset: str | None = Field(default=None, max_length=80)
    usage: UsageCode | None = None


@contextmanager
def store_operation():
    try:
        yield
    except parcel_store.StoreUnavailable as error:
        logger.warning('Parcel library database operation failed', exc_info=True)
        raise HTTPException(503, '快递库暂时无法连接 MySQL，请检查数据库服务和配置。') from error


def public_parcel(parcel):
    return {**parcel, 'created_at': parcel['created_at'].replace(tzinfo=timezone.utc),
            'image_url': f"/api/parcels/{parcel['id']}/image"}


def public_batch(batch):
    result = dict(batch)
    result['succeeded'] = result.pop('verified')
    result['created_at'] = result['created_at'].replace(tzinfo=timezone.utc)
    return result


@router.get('/parcels')
def parcels(limit: Annotated[int, Query(ge=1, le=100)] = 50,
            offset: Annotated[int, Query(ge=0, le=2**31 - 1)] = 0,
            dataset: Annotated[str | None, Query(max_length=80)] = None,
            usage: UsageCode | None = None):
    with store_operation():
        items, total = parcel_store.list_parcels(limit=limit, offset=offset, dataset=dataset, usage=usage)
        latest = parcel_store.latest_predictions([item['id'] for item in items])
    return {'items': [
        {**public_parcel(item), **overlay, 'prediction': latest.get(item['id'])}
        for item, overlay in zip(items, resolved_annotations(items), strict=True)
    ], 'total': total}


@router.get('/parcels/groups')
def groups():
    with store_operation():
        return parcel_store.parcel_groups()


def validated_uploads(images):
    accepted = []
    total_size = 0
    for position, upload in enumerate(images, start=1):
        name = basename(upload.filename or '')
        name = ''.join(char for char in name if char.isprintable()).strip()[:255] or f'快递照片{position}'
        raw = upload.file.read(LIMIT + 1)
        total_size += len(raw)
        if total_size > UPLOAD_BYTES:
            raise HTTPException(413, '单次上传照片总大小不能超过 60 MB。')
        try:
            prepared = prepare(raw)
        except ValueError as error:
            raise HTTPException(400, f'{name}：{error}') from error
        with prepared.rgb as image:
            accepted.append({'name': name, 'jpeg': prepared.jpeg, 'width': image.width, 'height': image.height,
                             'sha256': sha256(raw).hexdigest()})
    return accepted


@router.post('/parcels', status_code=201, dependencies=[Depends(require_inspect)])
def upload_parcels(images: Annotated[list[UploadFile], File(min_length=1, max_length=UPLOAD_COUNT)]):
    accepted = validated_uploads(images)
    with store_operation():
        items = parcel_store.add_parcels(accepted)
    return {'items': [public_parcel(item) for item in items]}


@router.get('/parcels/{parcel_id}/image')
def parcel_image(parcel_id: RouteID):
    with store_operation():
        image = parcel_store.get_parcel_image(parcel_id)
    if image is None:
        raise HTTPException(404, '未找到该快递照片。')
    return Response(image, media_type='image/jpeg', headers={'Cache-Control': 'no-store'})


def library_photo_overlay(parcel_id):
    with store_operation():
        item = parcel_store.get_parcel_metadata(parcel_id)
        if not item:
            raise HTTPException(404, '未找到该快递照片。')
        latest = parcel_store.latest_predictions([parcel_id])
    overlay = next(resolved_annotations([item]))
    return {**public_parcel(item), **overlay, 'prediction': latest.get(parcel_id)}


@router.get('/parcels/{parcel_id}/overlays')
def parcel_overlays(parcel_id: RouteID):
    return library_photo_overlay(parcel_id)


@router.get('/library-photo-review/{parcel_id}')
def review_library_photo(parcel_id: RouteID, user=Depends(current_user)):
    item = library_photo_overlay(parcel_id)
    if item['project_usage'] == 'personal_test':
        raise HTTPException(400, '请从自建测试集的专用入口复核。')
    region = item['ai_annotation']
    human = read_json(HUMAN_LABELS, {}).get(str(parcel_id))
    if human is None:
        gt = item['ground_truth'] or {}
        source_damage = [b for b in gt.get('boxes', []) if b['kind'] == 'damage']
        if source_damage:
            human = {'label': gt['label'], 'types': [], 'note': '', 'reviewer': gt['source'],
                     'boxes': [
                         {'bbox': [round(v * 1000) for v in box['xyxy']], 'type': 'other'}
                         for box in source_damage
                     ]}
    return {'can_edit': 'inspect' in user['permissions'], 'images': [{
        'sha256': str(parcel_id), 'filename': item['name'], 'image_url': item['image_url'],
        'ground_truth': item['ground_truth'], 'human': human,
        'detail': {**region, 'status': 'labeled', 'evidence': region['note']} if region else None,
        'box_suggestion': [
            {'bbox': [round(v * 1000) for v in box['xyxy']], 'type': box['type']}
            for box in (region or {}).get('boxes', []) if box['kind'] == 'damage'
        ],
    }]}


@router.put('/library-photo-review/{parcel_id}/labels')
def save_library_review(parcel_id: RouteID, decision: Decision, user=Depends(require_inspect)):
    with store_operation():
        item = parcel_store.get_parcel_metadata(parcel_id)
    if not item:
        raise HTTPException(404, '未找到该快递照片。')
    if item['project_usage'] == 'personal_test':
        raise HTTPException(400, '请从自建测试集的专用入口复核。')
    data = decision.model_dump(mode='json')
    if decision.label != 'damaged':
        data['boxes'] = []
        data['types'] = []
    elif decision.visual_level == 'none':
        raise HTTPException(422, '破损包裹不能选择完好级别。')
    data.update(reviewer=user['username'], reviewed_at=datetime.now(timezone.utc).isoformat())
    with _annotation_lock:
        state = read_json(HUMAN_LABELS, {})
        state[str(parcel_id)] = data
        temporary = HUMAN_LABELS.with_suffix('.tmp')
        temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        temporary.replace(HUMAN_LABELS)
    with store_operation():
        jpeg = parcel_store.get_parcel_image(parcel_id)
    if jpeg:
        data['reflow'] = reflow_library_review(
            parcel_id=parcel_id, jpeg=jpeg, decision_data=data,
            reviewer=user['username'], reviewed_at=data['reviewed_at'],
        )
    return data


@router.get('/parcel-batches')
def parcel_batches(limit: Annotated[int, Query(ge=1, le=100)] = 50,
                   offset: Annotated[int, Query(ge=0, le=2**31 - 1)] = 0):
    with store_operation():
        items, total = parcel_store.list_batches(limit=limit, offset=offset)
    return {'items': [public_batch(item) for item in items], 'total': total}


@router.get('/parcel-batches/{batch_id}')
def parcel_batch(batch_id: RouteID):
    with store_operation():
        batch = parcel_store.get_batch(batch_id)
    if batch is None:
        raise HTTPException(404, '未找到该批核验记录。')
    return public_batch(batch)


def verify_photos(images):
    for image in images:
        entry = {'parcel_id': image['id'], 'name': image['name']}
        try:
            with Image.open(BytesIO(image['jpeg'])) as photo, photo.convert('RGB') as rgb:
                result = detect(rgb, DETECTION_SIZE, DETECTION_THRESHOLD)
                result.update(width=rgb.width, height=rgb.height, threshold=DETECTION_THRESHOLD)
        except Exception:
            logger.exception('Local verification failed for parcel %s', image['id'])
            entry.update(status='error', error='此照片核验失败，请检查图片或本地检测模型。', result=None)
        else:
            entry.update(status='verified', result=result, error=None)
        yield entry


def verification_events(ids):
    entries = []
    yield {'state': 'running', 'processed': 0, 'total': len(ids)}
    for start in range(0, len(ids), BATCH_COUNT):
        chunk = ids[start:start + BATCH_COUNT]
        with store_operation():
            images = parcel_store.select_parcels(ids=chunk)
        if len(images) != len(chunk):
            missing = sorted(set(chunk) - {image['id'] for image in images})
            raise HTTPException(404, f"找不到快递照片 ID {', '.join(map(str, missing))}。")
        for entry in verify_photos(images):
            entries.append(entry)
            yield {'state': 'running', 'processed': len(entries), 'total': len(ids)}

    with store_operation():
        batch_id = parcel_store.save_batch(entries)
    yield {'state': 'done', 'batch': parcel_batch(batch_id)}


def verification_stream(ids):
    try:
        for event in verification_events(ids):
            yield json.dumps(jsonable_encoder(event)) + '\n'
    except HTTPException as error:
        yield json.dumps({'state': 'error', 'message': error.detail}) + '\n'


@router.post('/parcel-batches', status_code=201, dependencies=[Depends(require_inspect)])
def verify_batch(request: BatchRequest, progress: bool = False):
    if request.all == (request.parcel_ids is not None):
        raise HTTPException(400, '请选择指定照片或核验整个快递库。')
    if not request.all and (request.dataset or request.usage):
        raise HTTPException(400, '筛选条件用于整组核验。')
    with store_operation():
        ids = (parcel_store.parcel_ids(dataset=request.dataset, usage=request.usage) if request.all
               else list(dict.fromkeys(request.parcel_ids)))
    if not ids:
        raise HTTPException(400, '快递库中还没有可核验的照片。')
    if progress:
        return StreamingResponse(verification_stream(ids), status_code=201, media_type='application/x-ndjson',
                                 headers={'X-Accel-Buffering': 'no'})
    for event in verification_events(ids):
        if event['state'] == 'done':
            return event['batch']
