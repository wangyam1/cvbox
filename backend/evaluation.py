"""Publish current benchmark reports and independent human-checked test results."""

import json
import logging
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from threading import Lock
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse

from .access import current_user, require_inspect
from .detector import ROOT, prepare
from .evaluation_metrics import binary_metrics, confidence_sweep, roc_metrics
from .photo_review import REVIEW_FILE, PERSONAL_REPORT, manifest, personal_inference, photo_path, read_json
from .parcel_store import get_personal_photo_preview
from .inference import analyze_photo
from .segmentation import CHECKPOINT, CONFIDENCE, SIZE


def save_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


router = APIRouter(prefix='/api/evaluation', tags=['模型评估'], dependencies=[Depends(current_user)])
logger = logging.getLogger(__name__)
RUN_DIR = CHECKPOINT.parents[1]
BENCHMARK = RUN_DIR / 'dashboard-evaluation'
DATASET = ROOT / 'data' / 'benchmark-v1' / 'segmentation'
Cohort = Literal['benchmark', 'personal']
_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='evaluation')
_lock = Lock()
_tasks = {}


def timestamp():
    return datetime.now(timezone.utc).isoformat()


ROC_COHORT_KEYS = ('real', 'combined', 'external')
ROC_COHORT_LABELS = {
    'real': '真实测试集（real）',
    'combined': '合并测试集（combined）',
    'external': 'Parcel3D 外部合成对照（external）',
}
MULTICLASS_KEYS = ('minor', 'moderate', 'severe', 'uncertain')
MULTICLASS_LABELS = {
    'minor': '轻度（minor）',
    'moderate': '中度（moderate）',
    'severe': '重度（severe）',
    'uncertain': '未分级（uncertain）',
}
MULTICLASS_FROM_CHINESE = {
    '轻度': 'minor', '中度': 'moderate', '重度': 'severe',
    '未检出': 'uncertain', '面积0': 'uncertain', '无箱体/失败': 'uncertain',
}


def _safe_ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _binary_detail(metrics):
    if not metrics:
        return None
    tp = int(metrics.get('tp') or 0)
    fp = int(metrics.get('fp') or 0)
    fn = int(metrics.get('fn') or 0)
    tn = int(metrics.get('tn') or 0)
    return {
        'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn, 'samples': int(metrics.get('samples') or tp + fp + fn + tn),
        'accuracy': metrics.get('accuracy'),
        'precision': _safe_ratio(tp, tp + fp),
        'recall': metrics.get('recall', _safe_ratio(tp, tp + fn)),
        'f1': metrics.get('f1'),
    }


def _roc_cohort(report, key):
    raw = (report or {}).get(key)
    if not raw:
        return {
            'key': key, 'label': ROC_COHORT_LABELS[key], 'available': False, 'auc': None,
            'auc_ci95': None, 'positives': None, 'negatives': None, 'points': [],
            'image_url': f'/api/evaluation/{key}-roc.png', 'source': None,
        }
    return {
        'key': key,
        'label': raw.get('label') or ROC_COHORT_LABELS[key],
        'model': raw.get('model') or 'seg416',
        'available': bool(raw.get('points')) and raw.get('auc') is not None,
        'auc': raw.get('auc'), 'pr_auc': raw.get('pr_auc'), 'auc_ci95': raw.get('auc_ci95'),
        'positives': raw.get('positives'), 'negatives': raw.get('negatives'),
        'points': raw.get('points') or [],
        'image_url': raw.get('image_url') or f'/api/evaluation/{key}-roc.png',
        'source': f'all-test-roc.json#{key}',
    }


def _binary_performance(all_tests, benchmark_report):
    raw = ((all_tests or {}).get('real') or {}).get('metrics_at_confidence')
    if raw:
        detail = _binary_detail(raw)
        source = 'all-test-roc.json#real.metrics_at_confidence'
    else:
        raw = ((benchmark_report or {}).get('image_level') or {}).get('metrics_at_confidence')
        detail = _binary_detail(raw)
        source = 'benchmark-report.json#image_level.metrics_at_confidence' if detail else None
    if not detail:
        return None
    primary = (all_tests or {}).get('real', {})
    detail.update({
        'title': '二分类：有没有破损',
        'question': '完好（intact） vs 破损（damaged）',
        'positive_label': '破损（damaged）',
        'negative_label': '完好（intact）',
        'cohort': 'real',
        'cohort_label': primary.get('label') or '真实测试集（real）',
        'model': primary.get('model') or 'onnx640',
        'model_label': 'ONNX640 生产分类器',
        'auc': primary.get('auc'), 'pr_auc': primary.get('pr_auc'), 'auc_ci95': primary.get('auc_ci95'),
        'threshold': (all_tests or {}).get('confidence'),
        'source': source,
        'note': '主结果使用生产推理中的 ONNX640 damage_score；TP/FP/FN/TN 以破损为正类。',
    })
    return detail


def _multiclass_performance(severity):
    if not severity or not severity.get('matrix'):
        return None
    raw_matrix = severity['matrix']
    matrix = {key: {predicted: 0 for predicted in MULTICLASS_KEYS} for key in MULTICLASS_KEYS}
    for truth_name, predictions in raw_matrix.items():
        truth = MULTICLASS_FROM_CHINESE.get(str(truth_name), truth_name)
        if truth not in matrix:
            continue
        for predicted_name, count in predictions.items():
            predicted = MULTICLASS_FROM_CHINESE.get(str(predicted_name), predicted_name)
            if predicted in matrix[truth]:
                matrix[truth][predicted] += int(count)

    per_class = {}
    total = sum(int(value) for row in matrix.values() for value in row.values())
    correct = 0
    for key in MULTICLASS_KEYS:
        row = matrix[key]
        support = sum(row.values())
        tp = row[key]
        correct += tp
        fp = sum(matrix[other][key] for other in MULTICLASS_KEYS if other != key)
        fn = support - tp
        # A class with no human truth has no recall/F1 target; report nulls instead of zero as performance.
        per_class[key] = {
            'label': MULTICLASS_LABELS[key],
            'support': support,
            'tp': tp,
            'fp': fp,
            'fn': fn,
            'precision': _safe_ratio(tp, tp + fp) if support else None,
            'recall': _safe_ratio(tp, tp + fn) if support else None,
            'f1': _safe_ratio(2 * tp, 2 * tp + fp + fn) if support else None,
        }
    scored_f1 = [item['f1'] for key, item in per_class.items() if item['support'] and item['f1'] is not None]
    return {
        'title': '多分类：破损严重程度',
        'question': '轻度（minor） / 中度（moderate） / 重度（severe） / 未分级（uncertain）',
        'labels': MULTICLASS_LABELS,
        'classes': list(MULTICLASS_KEYS),
        'matrix': matrix,
        'per_class': per_class,
        'samples': total,
        'accuracy': _safe_ratio(correct, total),
        'macro_f1_with_uncertain_predictions_as_errors': sum(scored_f1) / len(scored_f1) if scored_f1 else None,
        'macro_f1_grade_predictions_only': severity.get('macro_f1'),
        'uncertain_prediction_definition': ['未检出', '面积0', '无箱体/失败'],
        'truth_note': '该报告只包含人工确认破损且标出轻/中/重级的样本，因此“未分级”真值行支持数为 0。',
        'prediction_note': '预测列将“未检出”“面积0”“无箱体/失败”统一归入未分级（uncertain）。',
        'source': 'severity-report.json#matrix',
        'note': severity.get('note'),
    }


def _supplement_rocs(report):
    supplements = []
    for key, model in (('real_seg', 'seg416'), ('combined_seg', 'seg416'), ('external_seg', 'seg320')):
        raw = (report or {}).get(key)
        if not raw:
            continue
        supplements.append({
            'key': key,
            'label': raw.get('label') or f'{key} 补充',
            'model': raw.get('model') or model,
            'available': bool(raw.get('points')) and raw.get('auc') is not None,
            'auc': raw.get('auc'), 'pr_auc': raw.get('pr_auc'), 'auc_ci95': raw.get('auc_ci95'),
            'positives': raw.get('positives'), 'negatives': raw.get('negatives'),
            'points': raw.get('points') or [],
            'image_url': raw.get('image_url'),
            'source': f'all-test-roc.json#{key}',
        })
    return supplements


def _performance_payload():
    benchmark_report = read_json(BENCHMARK / 'benchmark-report.json', None)
    all_tests = read_json(BENCHMARK / 'all-test-roc.json', None)
    severity = read_json(BENCHMARK / 'severity-report.json', None)
    if severity is None:
        severity = (benchmark_report or {}).get('severity')
    cohorts = [_roc_cohort(all_tests, key) for key in ROC_COHORT_KEYS]
    return {
        'model_run': (all_tests or benchmark_report or {}).get('model_run'),
        'updated_at': (all_tests or benchmark_report or {}).get('updated_at'),
        'confidence': (all_tests or benchmark_report or {}).get('confidence'),
        'input_size': (all_tests or benchmark_report or {}).get('input_size'),
        'primary_model': (all_tests or {}).get('primary_model') or 'onnx640',
        'score_policy': (all_tests or {}).get('score_policy') or 'Dashboard primary ROC uses production ONNX640 scores.',
        'binary': _binary_performance(all_tests, benchmark_report),
        'multiclass': _multiclass_performance(severity),
        'roc_cohorts': cohorts,
        'supplement_rocs': _supplement_rocs(all_tests),
        'official_77': (all_tests or {}).get('official_77_onnx640'),
        'independent_85': (all_tests or {}).get('independent_85_onnx640'),
        'source_files': {
            'primary_roc': 'dashboard-evaluation/all-test-roc.json',
            'official_77': 'dashboard-evaluation/official-77-onnx640.json',
            'independent_85': 'dashboard-evaluation/independent-85-onnx640.json',
            'real_338': 'dashboard-evaluation/onnx640-real-338.json',
            'multiclass': 'dashboard-evaluation/severity-report.json',
        },
    }


def benchmark_view():
    benchmark_report = read_json(BENCHMARK / 'benchmark-report.json', None)
    if benchmark_report:
        image = benchmark_report['image_level']
        mask = benchmark_report['mask']
        roc_report = read_json(BENCHMARK / 'all-test-roc.json', None)
        all_test_roc = {
            key: {item: roc_report[key][item] for item in (
                'label', 'positives', 'negatives', 'auc', 'auc_ci95', 'metrics_at_confidence',
                'points', 'confidence_sweep', 'image_url', 'source_metrics') if item in roc_report[key]}
            for key in ROC_COHORT_KEYS if key in roc_report
        }
        if not all_test_roc.get('real'):
            all_test_roc['real'] = {key: image[key] for key in (
                'label', 'positives', 'negatives', 'auc', 'auc_ci95', 'metrics_at_confidence',
                'points', 'confidence_sweep', 'image_url', 'source_metrics')}
        return {
            **image['metrics_at_confidence'], 'samples': benchmark_report['samples'],
            'damage_pixel_iou': mask['detection_metrics']['damage_pixel_iou'],
            'grading_accuracy': mask['grading']['accuracy_all_images'],
            'matrix': mask['grading']['confusion_truth_by_prediction'],
            'input_size': benchmark_report['input_size'], 'confidence': benchmark_report['confidence'],
            'roc': {key: image[key] for key in ('auc', 'positives', 'negatives', 'points')},
            'confidence_sweep': image['confidence_sweep'], 'model_run': benchmark_report['model_run'],
            'dataset_label': 'benchmark-v1 test', 'updated_at': benchmark_report['updated_at'],
            'all_test_roc': all_test_roc,
            'severity': benchmark_report.get('severity'), 'hybrid_ablation': {'configurations': benchmark_report.get('comparison', {})},
            'benchmark': 'benchmark-v1',
        }
def personal_view():
    report = personal_inference()
    decisions = read_json(REVIEW_FILE, {})
    predictions = report.get('predictions', {})
    results, scored = [], []
    for photo in manifest()['images']:
        key = photo['sha256']
        prediction = predictions.get(key)
        decision = decisions.get(key, {})
        truth = decision.get('label')
        detected = prediction.get('damaged') if prediction else None
        match = None
        if detected is not None and truth in ('intact', 'damaged'):
            actual = truth == 'damaged'
            match = detected == actual
            scored.append((actual, detected, prediction['damage_score']))
        results.append({'key': key, 'name': photo['filename'], 'source': photo['dataset'], 'truth': truth,
                        'truth_level': decision.get('visual_level'), 'prediction': prediction,
                        'match': match})
    roc_rows = [{'damage_targets': actual, 'damage_score': score} for actual, _, score in scored]
    active = [item['prediction'] for item in results if item['prediction'] is not None]
    return {
        'model_run': RUN_DIR.name, 'updated_at': report.get('updated_at') if predictions else None,
        'confidence': CONFIDENCE, 'input_size': SIZE, 'items': results,
        'reviewed': sum(item['truth'] is not None for item in results),
        'predicted': sum('damaged' in result for result in active),
        'failed': sum('error' in result for result in active),
        'metrics': binary_metrics([(actual, detected) for actual, detected, _ in scored]),
        'roc': roc_metrics(roc_rows), 'confidence_sweep': confidence_sweep(roc_rows),
    }


def evaluate_benchmark():
    script = ROOT / 'scripts' / 'calibrate_and_eval_v2.py'
    manifest_v2 = ROOT / 'data' / 'annotations-v2' / 'training-manifest-v2.json'
    if not script.is_file() or not manifest_v2.is_file():
        raise RuntimeError('本地基准数据集未就绪，已发布评测结果请直接读取 models/eval-v2-report.json。')
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=ROOT,
        capture_output=True,
        encoding='utf-8',
        errors='replace',
        env={**os.environ, 'PYTHONPATH': str(ROOT), 'PYTHONIOENCODING': 'utf-8'},
        timeout=300,
    )
    if result.returncode:
        raise RuntimeError(result.stderr[-4000:])


def evaluate_personal():
    predictions = {}
    photos = manifest()['images']
    for index, photo in enumerate(photos, 1):
        try:
            path = photo_path(photo)
            key = photo['sha256']
            if path.is_file():
                raw = path.read_bytes()
                if sha256(raw).hexdigest() != key:
                    raise ValueError('Photo no longer matches the tested manifest.')
            else:
                raw = get_personal_photo_preview(key)
                if not raw:
                    raise OSError('The original photo and library preview are both unavailable.')
            prepared = prepare(raw)
            with prepared.rgb:
                result = analyze_photo(prepared.jpeg, size=SIZE, threshold=CONFIDENCE)
            predictions[key] = {
                'damaged': result['status'] == 'damaged',
                'damage_score': result['damage_score'], 'grade': result['grading']['grade'],
                'damage_percent': result['grading']['damage_percent'], 'model_ms': result['model_ms'],
                'boxes': result['boxes'],
            }
        except (OSError, ValueError, RuntimeError):
            logger.exception('Personal test inference failed for %s', photo['filename'])
            predictions[photo['sha256']] = {'error': '图片无法读取、已变更或推理失败。'}
        with _lock:
            if 'personal' in _tasks:
                _tasks['personal']['processed'] = index
    PERSONAL_REPORT.parent.mkdir(parents=True, exist_ok=True)
    save_json(PERSONAL_REPORT, {'model_run': RUN_DIR.name, 'updated_at': timestamp(), 'predictions': predictions})


def execute(cohort):
    try:
        (evaluate_benchmark if cohort == 'benchmark' else evaluate_personal)()
    except Exception:
        logger.exception('Evaluation failed for %s', cohort)
        state = {'state': 'error', 'error': '运行失败，上一份报告已保留。'}
    else:
        state = {'state': 'done'}
    with _lock:
        _tasks[cohort].update(state, finished_at=timestamp())


@router.get('/tasks')
def tasks():
    with _lock:
        return {cohort: dict(task) for cohort, task in _tasks.items()}


@router.post('/tasks/{cohort}', status_code=202, dependencies=[Depends(require_inspect)])
def schedule(cohort: Cohort):
    if not CHECKPOINT.is_file():
        raise HTTPException(503, '分割权重文件不存在。')
    total = len(manifest()['images']) if cohort == 'personal' else None
    if cohort == 'personal' and not total:
        raise HTTPException(409, '自建测试集暂时没有图片。')
    with _lock:
        if any(task['state'] == 'running' for task in _tasks.values()):
            raise HTTPException(409, '已有模型评估正在运行。')
        _tasks[cohort] = {'state': 'running', 'started_at': timestamp(), 'processed': 0, 'total': total}
    _worker.submit(execute, cohort)
    return {'cohort': cohort, 'state': 'running'}


@router.get('/performance')
def model_performance():
    return _performance_payload()


@router.get('/personal')
def personal_results():
    return personal_view()


@router.get('/test-audit')
def test_audit():
    benchmark = read_json(BENCHMARK / 'benchmark-report.json', None)
    if benchmark:
        return benchmark['audit']
    report = read_json(BENCHMARK / 'all-test-roc.json', None)
    if not report:
        raise HTTPException(404, '测试集来源核验尚未生成。')
    return {key: report[key] for key in ('model_run', 'updated_at', 'training_images', 'model_selection_images', 'threshold_step', 'audit')}


@router.get('/{cohort}-roc.png')
def cohort_roc(cohort: Literal['real', 'combined', 'external']):
    return roc_image(f'{cohort}-roc.png')


@router.get('/roc.png')
def evaluation_roc():
    return roc_image(f'{RUN_DIR.name}-roc.png')


@router.get('/parcel3d-roc.png')
def external_evaluation_roc():
    return roc_image('parcel3d-roc.png')


@router.get('/onnx640-real-338-roc.png')
def onnx_real_roc():
    return roc_image('onnx640-real-338-roc.png')


@router.get('/onnx640-official-77-roc.png')
def onnx_official_roc():
    return roc_image('onnx640-official-77-roc.png')


@router.get('/onnx640-independent-85-roc.png')
def onnx_independent_roc():
    return roc_image('onnx640-independent-85-roc.png')


@router.get('/onnx640-real-338-seg-supplement-roc.png')
def onnx_real_seg_supplement_roc():
    return roc_image('onnx640-real-338-seg-supplement-roc.png')


@router.get('/onnx640-combined-seg-supplement-roc.png')
def onnx_combined_seg_supplement_roc():
    return roc_image('onnx640-combined-seg-supplement-roc.png')


@router.get('/onnx640-external-seg-supplement-roc.png')
def onnx_external_seg_supplement_roc():
    return roc_image('onnx640-external-seg-supplement-roc.png')


def roc_image(filename):
    path = BENCHMARK / filename
    if not path.is_file():
        raise HTTPException(404, 'ROC 曲线尚未生成。')
    return FileResponse(path, media_type='image/png')


@router.get('/v2-report')
def evaluation_v2_report():
    """Return frozen dual-engine v2 evaluation, ablation, overlay, and CPU benchmark summary."""
    for candidate in (ROOT / 'models' / 'eval-v2-report.json', ROOT / 'docs' / 'eval-v2-report.json'):
        data = read_json(candidate, None)
        if data:
            return {'available': True, **data}
    return {'available': False}


@router.get('/annotation-audit')
def evaluation_annotation_audit():
    """Return GLM-5.3-Flash v2 x Gemini 4 Neon Medium blind review audit summary."""
    for candidate in (
        ROOT / 'docs' / 'annotation-audit-v2.json',
        ROOT / 'data' / 'annotations-v2' / 'annotation-audit-v2.json',
    ):
        data = read_json(candidate, None)
        if data:
            return {'available': True, **data}
    return {'available': False}


@router.get('/model-manifest')
def evaluation_model_manifest():
    """Return release model manifest (SHA-256, input/output specs, frozen calibration)."""
    data = read_json(ROOT / 'models' / 'manifest.json', None)
    return data or {'available': False, 'models': {}}
