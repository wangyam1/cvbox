"""Resolve the library's source annotations and reviewed damage overlays."""

from functools import lru_cache
from pathlib import Path

from .detector import ROOT
from .photo_review import REVIEW_FILE, REVIEW_ROOT, read_json


API_LABELS = ROOT / 'instance' / 'library-api-labels.json'
GENERATED_LABELS = ROOT / 'instance' / 'library-generated-labels.json'
HUMAN_LABELS = ROOT / 'instance' / 'library-human-labels.json'


def source_box(coordinates, kind):
    coords = [min(1.0, max(0.0, float(x))) for x in coordinates]
    if coords[0] < coords[2] and coords[1] < coords[3]:
        return {'xyxy': coords, 'kind': kind}
    return None


def yolo_boxes(path, kinds):
    if not path.is_file():
        return []
    boxes = []
    for row in path.read_text(encoding='utf-8').splitlines():
        values = row.split()
        if len(values) < 5:
            continue
        kind = kinds[int(values[0])]
        coords = list(map(float, values[1:]))
        if len(coords) == 4:
            x, y, width, height = coords
            rect = x - width / 2, y - height / 2, x + width / 2, y + height / 2
        else:
            xs, ys = coords[::2], coords[1::2]
            rect = min(xs), min(ys), max(xs), max(ys)
        box = source_box(rect, kind)
        if box:
            boxes.append(box)
    return boxes


@lru_cache(maxsize=1)
def original_references():
    data = ROOT / 'data'
    source = data / 'packages2-v1'
    references, keys = {}, {}
    for row in read_json(source / '分箱清单.json', []):
        key = ('packages2 v1', Path(row['original_image']).name)
        keys[row['photo_id']] = key
        references[key] = {
            'source': 'packages2 原标注', 'label': 'damaged',
            'boxes': yolo_boxes(source / row['original_label'], ['parcel']),
            'damage_annotated': False,
        }
    pilot = data / 'segmentation-v3'
    for row in read_json(pilot / 'source-index.json', []):
        if row.get('parent_image'):
            continue
        image = Path(row['image'])
        key = keys[image.stem] if row['source'] == 'packages2-v1' else ('TAMPAR', row['original'])
        boxes = yolo_boxes(pilot / 'labels' / row['split'] / image.with_suffix('.txt').name,
                           ['parcel', 'damage'])
        references[key] = {
            'source': 'v3 分割标注的外接框', 'label': 'damaged' if row['cohort'] == 'damage' else 'intact',
            'boxes': boxes, 'damage_annotated': True,
        }
    damaged_pkg = data / 'damaged-pkg-v1'
    for row in read_json(damaged_pkg / 'source-index.json', []):
        label_rel = row.get('label')
        boxes = yolo_boxes(damaged_pkg / label_rel, ['damage', 'parcel']) if label_rel else []
        references[(row['dataset'], row['source_key'])] = {
            'source': 'damaged_pkg 分割标注',
            'label': 'damaged' if row.get('is_damaged') else 'intact',
            'boxes': boxes,
            'damage_annotated': True,
        }
    for dataset in ('parcel2d-real-samples', 'parcel3d-samples'):
        for row in read_json(data / dataset / 'source-index.json', []):
            x, y, width, height = row['bbox']
            box = source_box((x / row['width'], y / row['height'],
                              (x + width) / row['width'], (y + height) / row['height']), 'parcel')
            references[(row['dataset'], row['original'])] = {
                'source': 'COCO 箱体真值', 'label': 'damaged' if row['is_damaged'] else 'intact',
                'boxes': [box] if box else [], 'damage_annotated': not row['is_damaged'],
            }
    for name, label in [('crushed.jpg', 'damaged'), ('intact.jpg', 'intact')]:
        references[('PackageDamage 示例', name)] = {
            'source': '模型作者示例类别', 'label': label, 'boxes': [], 'damage_annotated': False,
        }
    return references


def proposal_boxes(data):
    return [
        {'xyxy': [v / 1000 for v in rectangle], 'kind': 'parcel'}
        for rectangle in ((data or {}).get('parcel_boxes') or [])
    ] + [
        {'xyxy': [v / 1000 for v in box['bbox']], 'kind': 'damage', 'type': box['type']}
        for box in ((data or {}).get('boxes') or [])
    ]


def confirmed(data, original):
    if not data:
        return original
    damage = proposal_boxes(data)
    parcel = [b for b in (original or {}).get('boxes', []) if b['kind'] == 'parcel']
    return {
        'source': '人工复核', 'label': data['label'], 'boxes': parcel + damage,
        'damage_annotated': data['label'] == 'intact' or bool(damage),
    }


def resolved_annotations(photos):
    refs = original_references()
    personal_ai = read_json(REVIEW_ROOT / 'prelabel-details.json', {})
    personal_human = read_json(REVIEW_FILE, {})
    library_ai = {**read_json(API_LABELS, {}), **read_json(GENERATED_LABELS, {})}
    library_human = read_json(HUMAN_LABELS, {})
    for photo in photos:
        key = (photo['dataset'], photo['source_key'])
        source = refs.get(key)
        if photo['project_usage'] == 'personal_test':
            human = personal_human.get(photo['original_sha256'])
            candidate = personal_ai.get(photo['original_sha256'])
        else:
            human = library_human.get(str(photo['id']))
            candidate = library_ai.get(str(photo['id']))
        gt = confirmed(human, source)
        pending = not gt or not gt['damage_annotated'] or (
            source is not None and not gt['boxes'] and source['source'] == '模型作者示例类别'
        )
        ai = None
        if candidate and candidate.get('status') == 'labeled':
            ai = {'label': candidate['label'], 'boxes': proposal_boxes(candidate),
                  'note': candidate.get('evidence'), 'visual_level': candidate.get('visual_level'),
                  'visibility': candidate.get('visibility'), 'contents_exposed': candidate.get('contents_exposed'),
                  'types': candidate.get('types', [])}
        yield {
            'ground_truth': gt, 'ai_annotation': ai, 'annotation_pending': pending,
        }