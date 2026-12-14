"""Summaries of recorded inference, damage type shares, review backlog, and CSV reports."""

import csv
import io
import json
from collections import Counter
from datetime import date, datetime, time, timedelta, timezone

from fastapi import HTTPException

from .feedback_reflow import feedback_summary
from .grading import GRADES
from .parcel_annotations import HUMAN_LABELS
from .parcel_store import statistics_predictions
from .photo_review import REVIEW_FILE, read_json


LOCAL_TIME = timezone(timedelta(hours=8))
TYPE_NAMES = {
    'tear': '撕裂',
    'crush': '压塌/坍塌',
    'hole': '穿孔',
    'wet': '箱子潮湿',
    'corner': '边角破损',
    'open_seam': '破损开缝',
    'abrasion': '磨损',
    'other': '其他',
}
LOW_CONFIDENCE = 0.50


def date_range(start: date | None, end: date | None):
    end = end or datetime.now(LOCAL_TIME).date()
    if end <= date.min + timedelta(days=6) or end == date.max:
        raise HTTPException(422, '日期超出支持范围。')
    start = start or end - timedelta(days=6)
    if start > end or (end - start).days >= 366 or start == date.min:
        raise HTTPException(422, '日期无效，请选择不超过 366 天的起止范围。')
    return start, end


def utc_bounds(start, end):
    return tuple(datetime.combine(day, time.min, LOCAL_TIME).astimezone(timezone.utc).replace(tzinfo=None)
                 for day in (start, end + timedelta(days=1)))


def prediction_confidence(result):
    if isinstance(result.get('max_confidence'), (int, float)):
        value = float(result['max_confidence'])
        if 0 <= value <= 1:
            return value
    boxes = result.get('boxes') or []
    if result.get('status') == 'damaged':
        boxes = [box for box in boxes if box['label'] == 'damaged']
    scores = (box.get('confidence') for box in boxes)
    return max((score for score in scores if isinstance(score, (int, float)) and 0 <= score <= 1), default=None)


def summarize(single, start, end, since, until):
    days = {(start + timedelta(days=i)).isoformat(): {'total': 0, 'damaged': 0}
            for i in range((end - start).days + 1)}
    grades = Counter(dict.fromkeys(GRADES, 0))
    confirmed_types_counter = Counter(dict.fromkeys(TYPE_NAMES, 0))
    combined_types_counter = Counter(dict.fromkeys(TYPE_NAMES, 0))
    comparison = Counter(dict.fromkeys(('correct', 'false_positive', 'false_negative', 'undecided'), 0))
    histogram = [0] * 10
    reviewed = pending = ungraded = missing_confidence = low_confidence = auto_review_queue = 0
    wet_count = collapse_count = 0
    single_count = batch_count = 0
    personal = read_json(REVIEW_FILE, {})
    library = read_json(HUMAN_LABELS, {})

    def collect(created, result, decision, confirmed_types):
        nonlocal reviewed, pending, ungraded, missing_confidence, low_confidence, auto_review_queue
        nonlocal wet_count, collapse_count
        day_key = created.astimezone(LOCAL_TIME).date().isoformat()
        if day_key not in days:
            return
        day = days[day_key]
        status = result.get('status')
        day['total'] += 1
        day['damaged'] += status == 'damaged'
        grade = (result.get('grading') or {}).get('grade')
        if grade in grades:
            grades[grade] += 1
        else:
            ungraded += 1
        conditions = result.get('conditions') or {}
        if (conditions.get('wet') or {}).get('detected'):
            wet_count += 1
        if (conditions.get('collapse') or {}).get('detected'):
            collapse_count += 1

        score = prediction_confidence(result)
        is_low_conf = False
        if score is None:
            missing_confidence += 1
        else:
            histogram[min(9, int(score * 10))] += 1
            if score < LOW_CONFIDENCE:
                low_confidence += 1
                is_low_conf = True

        ai_types = {t for t in (result.get('damage_types') or []) if t in TYPE_NAMES}
        if decision not in ('normal', 'damaged'):
            pending += 1
            if result.get('needs_review') or is_low_conf or status == 'review' or (result.get('grading') or {}).get('status') == 'no_parcel':
                auto_review_queue += 1
            if ai_types:
                combined_types_counter.update(ai_types)
            return

        reviewed += 1
        if decision == 'damaged':
            valid_human = set(confirmed_types) & TYPE_NAMES.keys()
            confirmed_types_counter.update(valid_human)
            combined_types_counter.update(valid_human or ai_types)
        if status not in ('damaged', 'normal'):
            comparison['undecided'] += 1
        elif status == decision:
            comparison['correct'] += 1
        elif status == 'damaged':
            comparison['false_positive'] += 1
        else:
            comparison['false_negative'] += 1

    for row in single:
        single_count += 1
        details = json.loads(row['review_details'] or '{}')
        collect(datetime.fromisoformat(row['created']), json.loads(row['result']), row['decision'],
                [*details.get('types', []), *details.get('region_types', {}).values()])
    for row in statistics_predictions(since, until):
        batch_count += 1
        human = (personal.get(row['original_sha256'], {}) if row['usage_code'] == 'personal_test'
                 else library.get(str(row['parcel_id']), {}))
        decision = {'intact': 'normal', 'damaged': 'damaged'}.get(human.get('label'))
        annotated_types = [*human.get('types', []), *(box['type'] for box in human.get('boxes') or [])]
        collect(row['created_at'].replace(tzinfo=timezone.utc), json.loads(row['result']), decision, annotated_types)

    active_types = combined_types_counter if sum(combined_types_counter.values()) else confirmed_types_counter
    total_type_hits = sum(active_types.values())
    type_shares = [
        {
            'code': code,
            'name': TYPE_NAMES[code],
            'count': int(active_types[code]),
            'confirmed_count': int(confirmed_types_counter[code]),
            'percent': round(100.0 * active_types[code] / total_type_hits, 1) if total_type_hits else 0.0,
        }
        for code in TYPE_NAMES
    ]
    reflow = feedback_summary()
    return {
        'start': start,
        'end': end,
        'days': [{'date': day, **counts} for day, counts in days.items()],
        'grades': grades,
        'ungraded': ungraded,
        'reviewed': reviewed,
        'pending': pending,
        'auto_review_queue': auto_review_queue,
        'types': {TYPE_NAMES[code]: int(active_types[code]) for code in TYPE_NAMES},
        'confirmed_types': {TYPE_NAMES[code]: int(confirmed_types_counter[code]) for code in TYPE_NAMES},
        'type_shares': type_shares,
        'wet_count': wet_count,
        'collapse_count': collapse_count,
        'comparison': comparison,
        'histogram': histogram,
        'missing_confidence': missing_confidence,
        'low_confidence': low_confidence,
        'single': single_count,
        'batch': batch_count,
        'reflow_total': reflow['total'],
        'reflow_corrections': reflow['corrections'],
    }


def render_csv_report(summary: dict) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(['包裹质检管理统计报表'])
    writer.writerow(['统计起止日期', f"{summary['start']} 至 {summary['end']}"])
    writer.writerow(['单张检测总数', summary['single'], '批量核验总数', summary['batch']])
    writer.writerow(['已复核数', summary['reviewed'], '待复核数', summary['pending'], '低置信度/异常待检队列', summary['auto_review_queue']])
    writer.writerow(['人工复核自动回流数据集样本', summary['reflow_total'], '其中修正难例', summary['reflow_corrections']])
    writer.writerow([])
    writer.writerow(['一、破损等级分布'])
    writer.writerow(['等级', '数量'])
    for grade, count in summary['grades'].items():
        writer.writerow([grade, count])
    writer.writerow(['未分级', summary['ungraded']])
    writer.writerow([])
    writer.writerow(['二、破损类型占比（综合人工确认与AI识别）'])
    writer.writerow(['破损类别', '总频次', '占比(%)', '人工确认频次'])
    for item in summary['type_shares']:
        writer.writerow([item['name'], item['count'], item['percent'], item['confirmed_count']])
    writer.writerow([])
    writer.writerow(['三、每日检测与破损趋势'])
    writer.writerow(['日期', '检测总数', '破损数', '破损率(%)'])
    for day in summary['days']:
        rate = round(100.0 * day['damaged'] / day['total'], 2) if day['total'] else 0.0
        writer.writerow([day['date'], day['total'], day['damaged'], rate])
    return ('\ufeff' + buf.getvalue()).encode('utf-8')