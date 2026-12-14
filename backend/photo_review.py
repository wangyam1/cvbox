"""Human verification of the independent test photo batches."""

import io
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Annotated, Literal
from zipfile import ZIP_DEFLATED, ZipFile

from fastapi import APIRouter, Depends, HTTPException, Path as PathParam
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from pydantic import BaseModel, Field, model_validator

from . import parcel_store
from .access import current_user, require_inspect
from .detector import ROOT
from .segmentation import CHECKPOINT


def _resolve_design_dir(name: str) -> Path:
    inside = ROOT / 'design-photos' / name
    if inside.exists():
        return inside
    return ROOT.parent / name


PHOTO_ROOT = _resolve_design_dir('test-photos')
REVIEW_ROOT = _resolve_design_dir('test-photos-review')
BASE_SOURCE = PHOTO_ROOT.name
BATCH_SOURCE = re.compile(r'test-photos\d{2,}')
ACTIVE_MODEL = 'glm-5.3-flash'
REVIEW_FILE = REVIEW_ROOT / 'human-labels.json'
ASSISTANT_REVIEW = REVIEW_ROOT / 'assistant-review.json'
PERSONAL_REPORT = ROOT / 'instance' / 'personal-test-inference.json'
router = APIRouter(tags=['测试图片复核'], dependencies=[Depends(current_user)])
_lock = Lock()
PhotoKey = Annotated[str, PathParam(pattern='^[0-9a-f]{64}$')]
Label = Literal['intact', 'damaged', 'uncertain', 'out_of_scope']
DamageType = Literal['tear', 'hole', 'crush', 'collapse', 'corner', 'open_seam', 'wet', 'abrasion', 'other']
VisualLevel = Literal['none', 'minor', 'moderate', 'severe', 'uncertain']
Visibility = Literal['clear', 'partial', 'poor']
Exposed = Literal['yes', 'no', 'uncertain']
Coordinate = Annotated[int, Field(ge=0, le=1000, strict=True)]


def read_json(path, default):
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding='utf-8'))


def manifest():
    base = read_json(REVIEW_ROOT / 'manifest.json', {})
    images = [dict(entry, source_folder=BASE_SOURCE, dataset=source_name(BASE_SOURCE))
              for entry in base.get('images', [])]
    excluded = dict(base.get('excluded', {}))
    seen = {entry['sha256'] for entry in images}
    for file in sorted(REVIEW_ROOT.glob('batch-test-photos*.json')):
        source = file.stem.removeprefix('batch-')
        if not BATCH_SOURCE.fullmatch(source):
            continue
        batch = read_json(file, {})
        excluded.update({f'{source}/{name}': reason for name, reason in batch.get('excluded', {}).items()})
        for entry in batch.get('images', []):
            if entry['sha256'] not in seen:
                images.append(dict(entry, source_folder=source, dataset=source_name(source)))
                seen.add(entry['sha256'])
    return {'images': images, 'excluded': excluded}


def source_name(source):
    return '自建测试集' if source == BASE_SOURCE else f'自建测试集（第{int(source.removeprefix(BASE_SOURCE))}批）'


def photo_path(entry):
    source = entry.get('source_folder', BASE_SOURCE)
    if source != BASE_SOURCE and not BATCH_SOURCE.fullmatch(source):
        raise ValueError('Unknown test photo folder.')
    root = _resolve_design_dir(source).resolve()
    path = (root / entry['filename']).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError('Invalid test photo path.')
    return path


def personal_inference():
    report = read_json(PERSONAL_REPORT, {})
    return report if report.get('model_run') == CHECKPOINT.parents[1].name else {}


def photo_record(key):
    for entry in manifest()['images']:
        if entry['sha256'] == key:
            return entry
    raise HTTPException(404, '找不到这张测试图。')


class DamageBox(BaseModel):
    bbox: tuple[Coordinate, Coordinate, Coordinate, Coordinate]
    type: DamageType

    @model_validator(mode='after')
    def has_area(self):
        left, top, right, bottom = self.bbox
        if left >= right or top >= bottom:
            raise ValueError('破损框必须有面积，且坐标按左、上、右、下排列。')
        return self


class Decision(BaseModel):
    label: Label
    types: list[DamageType] = Field(default_factory=list, max_length=7)
    note: str = Field(default='', max_length=300)
    boxes: list[DamageBox] | None = Field(default=None, max_length=24)
    visual_level: VisualLevel | None = None
    visibility: Visibility | None = None
    contents_exposed: Exposed | None = None


@router.get('/test-photo-review', include_in_schema=False)
def page():
    return RedirectResponse(url='/#/datagen', status_code=302)


@router.get('/api/test-photo-review')
def dataset(user=Depends(current_user)):
    photos = manifest()
    prelabels = read_json(REVIEW_ROOT / 'prelabels.json', {})
    suggestions = read_json(REVIEW_ROOT / 'prelabel-boxes.json', {})
    details = read_json(REVIEW_ROOT / 'prelabel-details.json', {})
    assisted = read_json(ASSISTANT_REVIEW, {}).get('suggestions', {})
    predictions = personal_inference().get('predictions', {})
    with _lock:
        decided = read_json(REVIEW_FILE, {})
    rows = []
    for photo in photos['images']:
        key = photo['sha256']
        prelabel = prelabels.get(key)
        if prelabel and prelabel['model'] != ACTIVE_MODEL:
            prelabel = None
        boxes = suggestions.get(key, {})
        detail = details.get(key, {})
        usable_detail = detail if detail.get('status') == 'labeled' else None
        current_boxes = usable_detail or boxes
        prediction = predictions.get(key)
        proposal = usable_detail or prelabel or {}
        label = proposal.get('label') if proposal.get('status') == 'labeled' else None
        disagrees = (
            prediction is not None and 'damaged' in prediction and label in ('intact', 'damaged')
            and prediction['damaged'] != (label == 'damaged')
        )
        rows.append({**photo, 'prelabel': prelabel, 'human': decided.get(key),
                     'detail': usable_detail, 'prediction': prediction, 'model_disagreement': disagrees,
                     'assistant_suggestion': assisted.get(key),
                     'box_suggestion': current_boxes.get('boxes') if current_boxes.get('status') == 'labeled' else None})
    return {'images': rows, 'excluded': photos['excluded'], 'can_edit': 'inspect' in user['permissions']}


@router.get('/api/test-photo-review/images/{key}')
def photo(key: PhotoKey):
    try:
        path = photo_path(photo_record(key))
    except ValueError as error:
        raise HTTPException(404, '测试图片路径无效。') from error
    if path.is_file():
        return FileResponse(path)
    try:
        preview = parcel_store.get_personal_photo_preview(key)
    except parcel_store.StoreUnavailable as error:
        raise HTTPException(503, '原文件不存在，暂时无法读取已入库的照片。') from error
    if preview:
        return Response(preview, media_type='image/jpeg', headers={'X-Photo-Source': 'library'})
    raise HTTPException(404, '测试图文件已移动或不存在。')


@router.put('/api/test-photo-review/labels/{key}')
def record_label(key: PhotoKey, decision: Decision, reviewer=Depends(require_inspect)):
    photo_record(key)
    accepted = {
        'label': decision.label,
        'types': list(dict.fromkeys(decision.types)) if decision.label == 'damaged' else [],
        'note': decision.note.strip(),
        'reviewer': reviewer['username'],
        'reviewed_at': datetime.now(timezone.utc).isoformat(),
    }
    with _lock:
        previous = read_json(REVIEW_FILE, {})
        old = previous.get(key, {})
        for field in ('visibility', 'contents_exposed'):
            accepted[field] = getattr(decision, field) if field in decision.model_fields_set else old.get(field)
        if decision.label == 'damaged':
            if decision.visual_level == 'none':
                raise HTTPException(422, '破损纸箱请选择轻度、中度、重度或无法分级。')
            accepted['visual_level'] = (decision.visual_level if 'visual_level' in decision.model_fields_set
                                        else old.get('visual_level') if old.get('label') == 'damaged' else None)
            accepted['boxes'] = ([box.model_dump(mode='json') for box in decision.boxes]
                                 if decision.boxes is not None else old.get('boxes', []))
        else:
            accepted['visual_level'] = 'none' if decision.label == 'intact' else 'uncertain'
            accepted['boxes'] = []
        previous[key] = accepted
        temporary = REVIEW_FILE.with_suffix('.tmp')
        temporary.write_text(json.dumps(previous, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        temporary.replace(REVIEW_FILE)
    return accepted


def reviewed_photos():
    index = manifest()['images']
    with _lock:
        decisions = read_json(REVIEW_FILE, {})
    return len(index), [
        {**entry, **decisions[entry['sha256']]} for entry in index if entry['sha256'] in decisions
    ]


@router.get('/api/test-photo-review/ground-truth')
def export_labels():
    total, reviewed = reviewed_photos()
    eligible = [entry for entry in reviewed if entry['label'] in ('intact', 'damaged')]
    return JSONResponse(
        {'total': total, 'reviewed': len(reviewed), 'eligible': len(eligible),
         'images': eligible, 'excluded_after_review': [r for r in reviewed if r not in eligible]},
        headers={'Content-Disposition': 'attachment; filename="ground-truth.json"'},
    )


@router.get('/api/test-photo-review/yolo-box-labels')
def export_yolo_boxes():
    _, reviewed = reviewed_photos()
    output = io.BytesIO()
    mapping = []
    stems = set()
    with ZipFile(output, 'w', compression=ZIP_DEFLATED) as archive:
        for entry in reviewed:
            boxes = entry.get('boxes', [])
            if entry['label'] != 'intact' and not (entry['label'] == 'damaged' and boxes):
                continue
            stem = Path(entry['filename']).stem
            if stem.lower() in stems:
                stem += '-' + entry['sha256'][:12]
            stems.add(stem.lower())
            label_path = f'labels/{stem}.txt'
            lines = []
            for box in boxes:
                left, top, right, bottom = box['bbox']
                coords = ((left + right) / 2000, (top + bottom) / 2000,
                          (right - left) / 1000, (bottom - top) / 1000)
                lines.append('0 ' + ' '.join(f'{value:.6f}' for value in coords) + '\n')
            archive.writestr(label_path, ''.join(lines))
            mapping.append({'image': entry['filename'], 'sha256': entry['sha256'], 'label': label_path,
                            'boxes': len(boxes)})
        archive.writestr('classes.txt', 'damage\n')
        archive.writestr('manifest.json', json.dumps(mapping, ensure_ascii=False, indent=2))
    return Response(output.getvalue(), media_type='application/zip',
                    headers={'Content-Disposition': 'attachment; filename="reviewed-yolo-boxes.zip"'})
