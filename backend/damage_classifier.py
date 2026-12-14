"""Pure-CPU damage category classification, wet/collapse detection, handling plans, and mask rendering."""

from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageDraw


DAMAGE_CATALOG = {
    'tear': {
        'label': '撕裂',
        'fill_hex': '#ff8a80',
        'fill_rgb': (255, 138, 128),
        'stroke_hex': '#d9382e',
        'stroke_rgb': (217, 56, 46),
        'short_action': '封箱加固 / 核验内件',
        'handling_plan': '轻度采用宽胶带十字封箱加固，中重度更换外箱并核对内件有无划损或漏件。',
    },
    'crush': {
        'label': '压塌/坍塌',
        'fill_hex': '#D9C4FF',
        'fill_rgb': (217, 196, 255),
        'stroke_hex': '#7C4DFF',
        'stroke_rgb': (124, 77, 255),
        'short_action': '禁止堆叠 / 开箱验损',
        'handling_plan': '立即解除堆叠受压，开箱查验内件是否变形碎裂；易碎品转异常定损理赔流程。',
    },
    'collapse': {
        'label': '箱子扁塌/压塌',
        'fill_hex': '#D9C4FF',
        'fill_rgb': (217, 196, 255),
        'stroke_hex': '#7C4DFF',
        'stroke_rgb': (124, 77, 255),
        'short_action': '禁止堆叠 / 开箱验损',
        'handling_plan': '立即解除堆叠受压，开箱查验内件是否变形碎裂；易碎品转异常定损理赔流程。',
    },
    'hole': {
        'label': '穿孔',
        'fill_hex': '#c792ea',
        'fill_rgb': (199, 146, 234),
        'stroke_hex': '#7c3aed',
        'stroke_rgb': (124, 58, 237),
        'short_action': '排查刺入 / 换箱重包',
        'handling_plan': '核查孔洞是否造成异物刺入或内件漏出，拍照留证后更换完好纸箱重新封装。',
    },
    'wet': {
        'label': '箱子潮湿',
        'fill_hex': '#6ec6ff',
        'fill_rgb': (110, 198, 255),
        'stroke_hex': '#0284c7',
        'stroke_rgb': (2, 132, 199),
        'short_action': '隔离防串湿 / 更换干箱',
        'handling_plan': '立即移至干燥隔离区防止串湿相邻快件，拆换干燥外箱并排查内件受潮发霉风险。',
    },
    'corner': {
        'label': '边角破损',
        'fill_hex': '#ffe082',
        'fill_rgb': (255, 224, 130),
        'stroke_hex': '#ca8a04',
        'stroke_rgb': (202, 138, 4),
        'short_action': '护角加固 / 缠绕胶带',
        'handling_plan': '加装纸护角并缠绕封箱胶带加固，抽查边角处缓冲填充物是否失效。',
    },
    'open_seam': {
        'label': '破损开缝',
        'fill_hex': '#ffab91',
        'fill_rgb': (255, 171, 145),
        'stroke_hex': '#ea580c',
        'stroke_rgb': (234, 88, 12),
        'short_action': '核点数量 / 重贴封条',
        'handling_plan': '按清单核点内件数量确认无短少，重新封口并加贴防拆安全封条。',
    },
    'abrasion': {
        'label': '磨损',
        'fill_hex': '#b0bec5',
        'fill_rgb': (176, 190, 197),
        'stroke_hex': '#475569',
        'stroke_rgb': (71, 85, 105),
        'short_action': '核对面单 / 正常放行',
        'handling_plan': '检查外箱面单与条码清晰度，必要时补打面单后可正常进入分拣流转。',
    },
    'other': {
        'label': '其他破损',
        'fill_hex': '#f48fb1',
        'fill_rgb': (244, 143, 177),
        'stroke_hex': '#be185d',
        'stroke_rgb': (190, 24, 93),
        'short_action': '人工复核 / 异常留证',
        'handling_plan': '转现场质检员开箱复核并按站点异常件规范登记处理。',
    },
}

NATIVE_MODEL_ALIASES = {
    'tear': 'tear',
    'ripped': 'tear',
    'crush': 'crush',
    'crushed': 'crush',
    'collapse': 'crush',
    'dent': 'crush',
    'hole': 'hole',
    'puncture': 'hole',
    'wet': 'wet',
    'water': 'wet',
    'moisture': 'wet',
    'corner': 'corner',
    'open_seam': 'open_seam',
    'abrasion': 'abrasion',
}

GRADE_HANDLING = {
    '完好': {
        'level': '正常放行',
        'summary': '破损面积占比 0%，外观完好，按标准链路正常分拣发运。',
    },
    '轻度': {
        'level': '现场加固放行',
        'summary': '破损面积占比大于 0% 且小于 5%，建议现场胶带/护角加固后放行。',
    },
    '中度': {
        'level': '换箱验视',
        'summary': '破损面积占比 5% 至小于 15%，建议开箱核验内件完好性并更换新外箱。',
    },
    '重度': {
        'level': '拦截定损理赔',
        'summary': '破损面积占比 15% 及以上，立即拦截滞留、拍照留证并启动异常定损与理赔沟通。',
    },
    'no_parcel': {
        'level': '自动转入人工复核',
        'summary': '未检出有效箱体轮廓，已自动推送人工复检队列，建议调整拍摄角度重新采集。',
    },
}


def mask_centroid(mask: np.ndarray) -> tuple[int, int]:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return 0, 0
    return int(round(float(xs.mean()))), int(round(float(ys.mean())))


def _parcel_bounds(parcel_mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(parcel_mask)
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def _corner_proximity(cx: float, cy: float, bounds: tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = bounds
    w = max(1.0, float(x2 - x1))
    h = max(1.0, float(y2 - y1))
    nx = (cx - x1) / w
    ny = (cy - y1) / h
    corners = ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0))
    dist = min(((nx - cx0) ** 2 + (ny - cy0) ** 2) ** 0.5 for cx0, cy0 in corners)
    return float(max(0.0, 1.0 - dist / 0.35))


def _edge_proximity(cx: float, cy: float, bounds: tuple[int, int, int, int]) -> float:
    x1, y1, x2, y2 = bounds
    w = max(1.0, float(x2 - x1))
    h = max(1.0, float(y2 - y1))
    nx = (cx - x1) / w
    ny = (cy - y1) / h
    dist = min(nx, 1.0 - nx, ny, 1.0 - ny)
    return float(max(0.0, 1.0 - dist / 0.22))


def classify_damage_region(
    rgb: np.ndarray,
    parcel_mask: np.ndarray,
    region_mask: np.ndarray,
    *,
    model_label: str | None = None,
) -> dict:
    """Classify a segmented damage region into tear/crush/hole/wet/corner using CPU vision features."""
    clipped = np.asarray(region_mask, dtype=bool) & np.asarray(parcel_mask, dtype=bool)
    pixels = int(clipped.sum())
    parcel_pixels = max(1, int(np.count_nonzero(parcel_mask)))
    area_ratio = pixels / parcel_pixels
    cx, cy = mask_centroid(clipped)

    canonical = NATIVE_MODEL_ALIASES.get((model_label or '').strip().lower())
    if canonical in DAMAGE_CATALOG:
        info = DAMAGE_CATALOG[canonical]
        return {
            'damage_type': canonical,
            'damage_type_label': info['label'],
            'type_confidence': 0.90,
            'type_source': 'model_class',
            'type_reason': f"分割模型直接输出「{info['label']}」类别。",
            'color': info['fill_hex'],
            'stroke_color': info['stroke_hex'],
            'handling_plan': info['handling_plan'],
            'short_action': info['short_action'],
            'centroid': [cx, cy],
        }

    mask_u8 = clipped.astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        info = DAMAGE_CATALOG['other']
        return {
            'damage_type': 'other', 'damage_type_label': info['label'], 'type_confidence': 0.40,
            'type_source': 'feature_analysis', 'type_reason': '区域像素过少，归类为其他破损。',
            'color': info['fill_hex'], 'stroke_color': info['stroke_hex'],
            'handling_plan': info['handling_plan'], 'short_action': info['short_action'],
            'centroid': [cx, cy],
        }

    main_contour = max(contours, key=cv2.contourArea)
    contour_area = max(1.0, float(cv2.contourArea(main_contour)))
    perimeter = max(1.0, float(cv2.arcLength(main_contour, True)))
    compactness = float(min(1.0, 4.0 * np.pi * contour_area / (perimeter * perimeter)))
    hull_area = max(1.0, float(cv2.contourArea(cv2.convexHull(main_contour))))
    solidity = float(min(1.0, contour_area / hull_area))
    (_, _), (rw, rh), _ = cv2.minAreaRect(main_contour)
    short_side = max(1.0, min(rw, rh))
    long_side = max(rw, rh)
    aspect_ratio = float(long_side / short_side)

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(grad_x, grad_y)

    parcel_l = lab[:, :, 0][parcel_mask]
    dry_l = float(np.percentile(parcel_l, 70)) if parcel_l.size else 150.0
    parcel_grad = float(np.median(grad_mag[parcel_mask])) if parcel_l.size else 18.0

    reg_l = lab[:, :, 0][clipped]
    reg_s = hsv[:, :, 1][clipped]
    reg_v = hsv[:, :, 2][clipped]
    reg_grad = grad_mag[clipped]

    l_drop = max(0.0, dry_l - float(np.median(reg_l)))
    dark_cavity_ratio = float(np.mean(reg_v < max(55.0, dry_l * 0.42)))
    edge_ratio = float(np.mean(reg_grad)) / max(10.0, parcel_grad)
    smoothness = float(max(0.0, 1.35 - edge_ratio))
    sat_med = float(np.median(reg_s))

    bounds = _parcel_bounds(parcel_mask)
    corner_score = _corner_proximity(cx, cy, bounds)
    edge_score = _edge_proximity(cx, cy, bounds)

    # Interpretable multi-cue scoring across core damage types.
    scores = {
        'hole': (
            1.45 * min(1.0, dark_cavity_ratio * 2.4)
            + 0.85 * compactness
            + 0.45 * solidity
            + 0.35 * (1.0 - min(1.0, area_ratio * 6.0))
            + 0.30 * (1.0 - edge_score)
        ),
        'tear': (
            0.95 * min(1.0, max(0.0, aspect_ratio - 1.3) / 3.2)
            + 0.80 * (1.0 - compactness)
            + 0.70 * min(1.0, max(0.0, edge_ratio - 0.8) / 1.8)
            + 0.45 * (1.0 - solidity)
            + 0.25 * edge_score
        ),
        'crush': (
            1.15 * min(1.0, area_ratio / 0.10)
            + 0.65 * (1.0 - dark_cavity_ratio)
            + 0.45 * min(1.0, l_drop / 35.0)
            + 0.40 * min(1.0, edge_ratio / 1.6)
            + 0.30 * (1.0 - min(1.0, max(0.0, aspect_ratio - 2.2) / 3.0))
        ),
        'wet': (
            1.30 * min(1.0, max(0.0, l_drop - 14.0) / 30.0)
            + 1.05 * min(1.0, max(0.0, smoothness) / 0.85)
            + 0.55 * (1.0 if 18.0 <= sat_med <= 135.0 else 0.15)
            + 0.45 * (1.0 - min(1.0, dark_cavity_ratio * 3.0))
            + 0.30 * min(1.0, area_ratio / 0.08)
            - (0.95 if l_drop < 12.0 or edge_ratio > 1.35 else 0.0)
        ),
        'corner': (
            1.65 * corner_score
            + 0.55 * (1.0 - min(1.0, area_ratio * 5.0))
            + 0.35 * (1.0 - dark_cavity_ratio)
            - (0.85 if corner_score < 0.48 else 0.0)
        ),
    }

    best_type = max(scores, key=scores.get)
    sorted_vals = sorted(scores.values(), reverse=True)
    margin = max(0.0, sorted_vals[0] - sorted_vals[1])
    type_conf = round(float(min(0.92, max(0.45, 0.52 + margin * 0.42))), 3)

    reasons = {
        'hole': f'区域内部暗腔像素占比 {dark_cavity_ratio * 100:.0f}%、轮廓较紧凑，符合穿孔特征。',
        'tear': f'区域长宽比 {aspect_ratio:.1f} 且边缘梯度偏高，符合撕裂/裂口特征。',
        'crush': f'区域占箱体 {area_ratio * 100:.1f}% 且存在折痕明暗过渡，符合压塌/坍塌变形特征。',
        'wet': f'区域亮度较干燥箱面下降 {l_drop:.0f} 且表面纹理偏平滑，符合受潮水渍特征。',
        'corner': '破损集中于纸箱边角区域，符合边角挤压磨损特征。',
    }
    info = DAMAGE_CATALOG[best_type]
    return {
        'damage_type': best_type,
        'damage_type_label': info['label'],
        'type_confidence': type_conf,
        'type_source': 'feature_analysis',
        'type_reason': reasons[best_type],
        'color': info['fill_hex'],
        'stroke_color': info['stroke_hex'],
        'handling_plan': info['handling_plan'],
        'short_action': info['short_action'],
        'centroid': [cx, cy],
    }


def detect_box_collapse(rgb: np.ndarray, parcel_mask: np.ndarray | None, regions: list[dict]) -> dict:
    """Detect structural carton collapse / severe crushing from parcel contour and crease geometry."""
    if parcel_mask is None or not np.any(parcel_mask):
        return {'detected': False, 'score': 0.0, 'label': '未检测（缺箱体掩码）', 'reason': '缺少有效箱体掩码。'}

    mask_u8 = parcel_mask.astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {'detected': False, 'score': 0.0, 'label': '未见明显坍塌', 'reason': '未提取到箱体轮廓。'}

    contour = max(contours, key=cv2.contourArea)
    area = max(1.0, float(cv2.contourArea(contour)))
    hull_area = max(1.0, float(cv2.contourArea(cv2.convexHull(contour))))
    solidity = float(min(1.0, area / hull_area))
    (_, _), (rw, rh), _ = cv2.minAreaRect(contour)
    rect_area = max(1.0, float(rw * rh))
    rectangularity = float(min(1.0, area / rect_area))

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    eroded = cv2.erode(mask_u8, np.ones((7, 7), np.uint8), iterations=1) > 0
    interior = eroded if np.any(eroded) else parcel_mask
    crease_ratio = float(np.mean(grad[interior] > 42.0))

    crush_percent = sum(r.get('percent', 0.0) for r in regions if r.get('damage_type') == 'crush')
    total_damage_percent = sum(r.get('percent', 0.0) for r in regions)

    concavity_score = max(0.0, (0.91 - solidity) / 0.16)
    shape_distortion = max(0.0, (0.76 - rectangularity) / 0.22)
    crease_score = min(1.0, max(0.0, (crease_ratio - 0.14) / 0.22))
    region_score = min(1.0, max(crush_percent / 8.0, total_damage_percent / 16.0))

    score = round(float(min(0.98, 0.35 * concavity_score + 0.25 * shape_distortion + 0.20 * crease_score + 0.45 * region_score)), 3)
    detected = bool(
        crush_percent >= 5.0
        or (solidity < 0.86 and crease_ratio > 0.16)
        or score >= 0.58
    )
    if detected:
        reason = (
            f'箱体轮廓实心度 {solidity:.2f}、矩形贴合度 {rectangularity:.2f}，'
            f'压塌相关面积占比 {crush_percent:.1f}%，存在箱体坍塌或结构受压变形。'
        )
    else:
        reason = f'箱体轮廓实心度 {solidity:.2f}、矩形贴合度 {rectangularity:.2f}，未见大面积结构坍塌。'
    return {
        'detected': detected,
        'score': score,
        'solidity': round(solidity, 3),
        'rectangularity': round(rectangularity, 3),
        'label': '疑似箱子坍塌/压塌' if detected else '未见明显坍塌',
        'reason': reason,
    }


def detect_box_wetness(rgb: np.ndarray, parcel_mask: np.ndarray | None, existing_damage_mask: np.ndarray | None = None) -> dict:
    """Detect localized damp/water-stained cardboard patches inside the selected parcel mask."""
    if parcel_mask is None or not np.any(parcel_mask):
        return {'detected': False, 'score': 0.0, 'percent': 0.0, 'label': '未检测（缺箱体掩码）',
                'reason': '缺少有效箱体掩码。', 'masks': []}

    parcel_u8 = parcel_mask.astype(np.uint8) * 255
    parcel_pixels = int(np.count_nonzero(parcel_mask))
    ys, xs = np.nonzero(parcel_mask)
    short_dim = max(12, min(int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)))
    erode_k = max(9, min(27, int(short_dim * 0.06) | 1))
    interior = cv2.erode(parcel_u8, np.ones((erode_k, erode_k), np.uint8), iterations=1) > 0
    if int(np.count_nonzero(interior)) < 200:
        return {'detected': False, 'score': 0.0, 'percent': 0.0, 'label': '未见明显受潮',
                'reason': '箱体有效内部面积较小，未见明显受潮水渍。', 'masks': []}

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    grad = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    smooth_grad = cv2.GaussianBlur(grad, (9, 9), 0)

    # Local illumination-normalized background suppresses whole shaded 3D faces while preserving localized stains.
    bg_k = max(25, min(111, int(short_dim * 0.32) | 1))
    l_channel = lab[:, :, 0]
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bg_k, bg_k))
    local_bg_l = cv2.morphologyEx(l_channel, cv2.MORPH_CLOSE, close_kernel)
    local_drop = local_bg_l - l_channel

    dry_s = float(np.median(hsv[:, :, 1][interior]))
    dry_grad = float(np.percentile(smooth_grad[interior], 60))

    candidate = (
        interior
        & (local_drop >= 18.0)
        & (local_drop <= 65.0)
        & (l_channel >= 34.0)
        & (hsv[:, :, 1] >= max(28.0, dry_s * 0.85))
        & (hsv[:, :, 1] <= 175.0)
        & (lab[:, :, 1] >= 122.0)
        & (lab[:, :, 1] <= 158.0)
        & (lab[:, :, 2] >= 126.0)
        & (lab[:, :, 2] <= 172.0)
        & (smooth_grad <= max(24.0, dry_grad * 0.95))
    )
    if existing_damage_mask is not None and existing_damage_mask.shape == parcel_mask.shape:
        candidate = candidate & (~existing_damage_mask)

    cleaned = cv2.morphologyEx(candidate.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))

    num_labels, comp_map, stats, _ = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    wet_masks = []
    wet_pixels_total = 0
    ring_kernel = np.ones((21, 21), np.uint8)
    for comp_id in range(1, num_labels):
        comp_area = int(stats[comp_id, cv2.CC_STAT_AREA])
        ratio = comp_area / max(1, parcel_pixels)
        if not (0.018 <= ratio <= 0.45):
            continue
        comp_mask = comp_map == comp_id
        dilated = cv2.dilate(comp_mask.astype(np.uint8) * 255, ring_kernel) > 0
        ring = dilated & (~comp_mask) & interior
        if int(np.count_nonzero(ring)) < 80:
            continue
        ring_l_diff = float(np.median(l_channel[ring]) - np.median(l_channel[comp_mask]))
        ring_s_gain = float(np.median(hsv[:, :, 1][comp_mask]) - np.median(hsv[:, :, 1][ring]))
        comp_grad = float(np.mean(smooth_grad[comp_mask]))
        if ring_l_diff < 20.0 or ring_s_gain < -8.0 or comp_grad > max(26.0, dry_grad * 1.02):
            continue
        conf = round(min(0.90, max(0.54, 0.46 + (ring_l_diff - 18.0) / 50.0 + max(0.0, ring_s_gain) / 80.0)), 3)
        wet_masks.append((comp_mask, conf))
        wet_pixels_total += comp_area

    wet_percent = round(100.0 * wet_pixels_total / max(1, parcel_pixels), 2)
    detected = bool(wet_masks and wet_percent >= 1.8)
    score = round(max((conf for _, conf in wet_masks), default=0.0), 3)
    reason = (
        f'在箱体内部检出 {len(wet_masks)} 处局部暗沉平滑水渍区（占箱体 {wet_percent:.1f}%），疑似箱子潮湿受潮。'
        if detected else '箱面明暗与纹理分布正常，未见明显局部受潮水渍。'
    )
    return {
        'detected': detected,
        'score': score,
        'percent': wet_percent,
        'label': '疑似箱子潮湿' if detected else '未见明显受潮',
        'reason': reason,
        'masks': wet_masks,
    }

def build_handling_plans(grading: dict, regions: list[dict], conditions: dict) -> list[dict]:
    """Produce deduplicated per-category handling recommendations plus grade-level escalation."""
    plans = []
    if grading.get('status') == 'no_parcel':
        info = GRADE_HANDLING['no_parcel']
        plans.append({'category': 'no_parcel', 'label': '未检出箱体', 'action': info['level'],
                      'plan': info['summary'], 'color': '#d97706'})
        return plans

    grade = grading.get('grade') or '完好'
    grade_info = GRADE_HANDLING.get(grade, GRADE_HANDLING['完好'])
    plans.append({
        'category': 'grade',
        'label': f'{grade}级别处置',
        'action': grade_info['level'],
        'plan': grade_info['summary'],
        'color': {'完好': '#16a35f', '轻度': '#ca8a04', '中度': '#ea580c', '重度': '#dc2626'}.get(grade, '#3b82f6'),
    })

    seen = set()
    for region in regions:
        code = region.get('damage_type')
        if not code or code in seen or code not in DAMAGE_CATALOG:
            continue
        seen.add(code)
        meta = DAMAGE_CATALOG[code]
        plans.append({
            'category': code,
            'label': meta['label'],
            'action': meta['short_action'],
            'plan': meta['handling_plan'],
            'color': meta['stroke_hex'],
        })

    if conditions.get('wet', {}).get('detected') and 'wet' not in seen:
        meta = DAMAGE_CATALOG['wet']
        plans.append({'category': 'wet', 'label': meta['label'], 'action': meta['short_action'],
                      'plan': meta['handling_plan'], 'color': meta['stroke_hex']})
    if conditions.get('collapse', {}).get('detected') and 'crush' not in seen:
        meta = DAMAGE_CATALOG['crush']
        plans.append({'category': 'crush', 'label': meta['label'], 'action': meta['short_action'],
                      'plan': meta['handling_plan'], 'color': meta['stroke_hex']})
    return plans


def render_overlay_png(
    rgb: np.ndarray,
    parcel_mask: np.ndarray | None,
    region_masks: list[tuple[np.ndarray, dict]],
    *,
    alpha: float = 0.36,
) -> bytes:
    """Render a persistent PNG overlay with green parcel contour, light category tint, and region markers."""
    base = rgb.astype(np.float32).copy()
    h, w = base.shape[:2]

    if parcel_mask is not None and parcel_mask.shape == (h, w) and np.any(parcel_mask):
        parcel_u8 = parcel_mask.astype(np.uint8) * 255
        # Soft light-green wash for selected parcel boundary clarity.
        base[parcel_mask] = base[parcel_mask] * 0.90 + np.array([34, 197, 94], dtype=np.float32) * 0.10
        contours, _ = cv2.findContours(parcel_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(base, contours, -1, (22, 163, 74), max(2, int(min(h, w) / 220)))

    for mask, meta in region_masks:
        if mask is None or mask.shape != (h, w) or not np.any(mask):
            continue
        info = DAMAGE_CATALOG.get(meta.get('damage_type', 'other'), DAMAGE_CATALOG['other'])
        fill = np.array(info['fill_rgb'], dtype=np.float32)
        base[mask] = base[mask] * (1.0 - alpha) + fill * alpha
        contours, _ = cv2.findContours(mask.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(base, contours, -1, info['stroke_rgb'], max(2, int(min(h, w) / 240)))

    image = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), mode='RGB')
    draw = ImageDraw.Draw(image)
    radius = max(10, min(18, int(min(h, w) / 42)))
    for index, (mask, meta) in enumerate(region_masks, start=1):
        cx, cy = meta.get('centroid') or mask_centroid(mask)
        info = DAMAGE_CATALOG.get(meta.get('damage_type', 'other'), DAMAGE_CATALOG['other'])
        draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius),
                     fill=info['stroke_rgb'], outline=(255, 255, 255), width=2)
        tag = str(index)
        draw.text((cx - 4 * len(tag), cy - 6), tag, fill=(255, 255, 255))

    output = BytesIO()
    image.save(output, format='PNG', optimize=True)
    return output.getvalue()