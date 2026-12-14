"""Public dataset curation, filtering, and class-imbalance balancing summary."""

import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, Depends

from .access import current_user
from .damage_classifier import DAMAGE_CATALOG
from .detector import ROOT
from .feedback_reflow import feedback_summary
from .parcel_annotations import API_LABELS, GENERATED_LABELS, HUMAN_LABELS
from .photo_review import read_json


router = APIRouter(prefix='/api/dataset-curation', tags=['数据集筛选与均衡'], dependencies=[Depends(current_user)])
CURATED_OUTPUT = ROOT / 'data' / 'curated-balanced-manifest.json'


@lru_cache(maxsize=4096)
def _file_sha256(path_str: str) -> str | None:
    path = Path(path_str)
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def _frozen_eval_hashes() -> set[str]:
    manifest = read_json(ROOT / 'data' / 'benchmark-v1' / 'manifest.json', {})
    return {
        row['sha256']
        for row in manifest.get('records', [])
        if row.get('split') in ('val', 'test') and row.get('sha256')
    }


def build_curation_summary(*, persist: bool = False) -> dict:
    frozen = _frozen_eval_hashes()
    data_dir = ROOT / 'data'
    sources = []
    seen_hashes = set()
    eligible_damaged = 0
    eligible_intact = 0
    excluded_frozen = 0
    excluded_duplicate = 0

    def register_dataset(name: str, rows: list[dict], annotation_type: str, note: str):
        nonlocal eligible_damaged, eligible_intact, excluded_frozen, excluded_duplicate
        total = damaged = intact = kept = 0
        for row in rows:
            total += 1
            is_damaged = bool(row['is_damaged'])
            if is_damaged:
                damaged += 1
            else:
                intact += 1
            digest = row.get('sha256') or (_file_sha256(str(row['path'])) if row.get('path') else None)
            if digest and digest in frozen:
                excluded_frozen += 1
                continue
            if digest and digest in seen_hashes:
                excluded_duplicate += 1
                continue
            if digest:
                seen_hashes.add(digest)
            kept += 1
            if is_damaged:
                eligible_damaged += 1
            else:
                eligible_intact += 1
        sources.append({
            'dataset': name,
            'total': total,
            'damaged': damaged,
            'intact': intact,
            'train_eligible': kept,
            'annotation_type': annotation_type,
            'note': note,
        })

    dp_rows = read_json(data_dir / 'damaged-pkg-v1' / 'source-index.json', [])
    register_dataset(
        'damaged_pkg v1',
        [{'is_damaged': r.get('is_damaged'), 'sha256': r.get('sha256')} for r in dp_rows],
        '实例分割多边形',
        '新引入公开快递破损分割集，含精确破损区域多边形与完好纸箱掩码。',
    )

    v3_dir = data_dir / 'segmentation-v3'
    v3_rows = [r for r in read_json(v3_dir / 'source-index.json', []) if not r.get('parent_image')]
    register_dataset(
        'segmentation-v3 (packages2 + TAMPAR)',
        [{'is_damaged': r.get('cohort') == 'damage', 'sha256': r.get('sha256'), 'path': v3_dir / r['image']} for r in v3_rows],
        '箱体+破损双类掩码',
        '开源混合掩码集，用于箱体与破损面积分割基础训练。',
    )

    p2_dir = data_dir / 'packages2-v1'
    p2_rows = read_json(p2_dir / '分箱清单.json', [])
    register_dataset(
        'packages2 v1',
        [{'is_damaged': True, 'sha256': r.get('sha256'), 'path': p2_dir / r['original_image']} for r in p2_rows],
        '箱体检测框+补标',
        '全部为破损纸箱公开样本，需配合负样本缓解类别偏斜。',
    )

    for folder, label, note in (
        ('parcel2d-real-samples', 'Parcel2D Real', '真实快递场景 COCO 箱体样本，补充完好负样本。'),
        ('parcel3d-samples', 'Parcel3D', '外部合成对照数据，用于跨域鲁棒性补充与测试。'),
    ):
        fdir = data_dir / folder
        rows = read_json(fdir / 'source-index.json', [])
        register_dataset(
            label,
            [{'is_damaged': bool(r.get('is_damaged')), 'sha256': r.get('sha256'), 'path': fdir / r['image']} for r in rows],
            'COCO 箱体标注',
            note,
        )

    reflow = feedback_summary()
    reflow_rows = [
        {'is_damaged': item.get('human_label') == 'damaged', 'sha256': item.get('sha256')}
        for item in read_json(ROOT / 'data' / 'feedback-dataset' / 'manifest.json', {}).get('items', {}).values()
    ]
    register_dataset(
        '人工复核自动回流',
        reflow_rows,
        '多类别破损回流标注',
        '低置信度推送与人工修正后自动沉淀的高价值难例。',
    )

    type_counter = Counter()
    for path in (API_LABELS, GENERATED_LABELS, HUMAN_LABELS):
        for value in read_json(path, {}).values():
            if not isinstance(value, dict):
                continue
            for code in value.get('types') or []:
                if code in DAMAGE_CATALOG:
                    type_counter[code] += 1
    for item in read_json(ROOT / 'data' / 'feedback-dataset' / 'manifest.json', {}).get('items', {}).values():
        for code in item.get('human_types') or []:
            if code in DAMAGE_CATALOG:
                type_counter[code] += 1

    total_eligible = eligible_damaged + eligible_intact
    pos_ratio = round(eligible_damaged / total_eligible, 4) if total_eligible else 0.0
    neg_ratio = round(eligible_intact / total_eligible, 4) if total_eligible else 0.0
    minority = 'intact' if eligible_intact < eligible_damaged else 'damaged'
    imbalance_ratio = round(max(eligible_damaged, eligible_intact) / max(1, min(eligible_damaged, eligible_intact)), 2)
    oversample_factor = round(max(1.0, min(4.0, imbalance_ratio)), 2)

    scarce_types = [
        {'code': code, 'label': DAMAGE_CATALOG[code]['label'], 'count': int(type_counter.get(code, 0))}
        for code in ('wet', 'hole', 'corner', 'tear', 'crush')
    ]
    scarce_types.sort(key=lambda item: item['count'])

    report = {
        'schema': 'proj4-dataset-curation-v1',
        'updated_at': datetime.now(timezone.utc).isoformat(),
        'sources': sources,
        'balance': {
            'train_eligible_total': total_eligible,
            'damaged': eligible_damaged,
            'intact': eligible_intact,
            'damaged_ratio': pos_ratio,
            'intact_ratio': neg_ratio,
            'imbalance_ratio': imbalance_ratio,
            'minority_class': '完好负样本' if minority == 'intact' else '破损正样本',
            'recommended_oversample_factor': oversample_factor,
            'excluded_frozen_benchmark': excluded_frozen,
            'excluded_duplicates': excluded_duplicate,
        },
        'strategy': [
            '采用多源公开数据集聚合（damaged_pkg v1 + segmentation-v3 + packages2 + Parcel2D/3D），突破线下实拍样本稀缺限制。',
            f'通过 SHA-256 去重并严格隔离冻结 benchmark-v1 验证/测试集（已隔离 {excluded_frozen} 张、去重 {excluded_duplicate} 张），杜绝评估泄漏。',
            f'当前可训练候选集正负比约 {eligible_damaged}:{eligible_intact}（比例 {imbalance_ratio}:1），训练时对少数类施加 {oversample_factor}x 过采样/损失加权，并结合 Mosaic 与随机翻转均衡正负样本。',
            '结合低置信度自动推送人工复检与修正标注自动回流，优先补标稀缺破损类别（如受潮、穿孔、边角破损）。',
        ],
        'scarce_types': scarce_types,
        'reflow': reflow,
    }
    if persist:
        CURATED_OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return report


@router.get('')
def dataset_curation():
    return build_curation_summary(persist=True)