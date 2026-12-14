"""Grade the visible damage in a single-parcel segmentation result."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

import numpy as np


GRADES = ('完好', '轻度', '中度', '重度')
DAMAGE_CLASS_NAMES = frozenset({'damage', 'damaged', 'tear', 'crush', 'collapse', 'hole', 'wet', 'corner', 'open_seam', 'abrasion'})


@dataclass(frozen=True)
class DamageGrade:
    status: Literal['ok', 'no_parcel']
    parcel_pixels: int
    damage_pixels: int | None
    damage_percent: float | None
    grade: str | None


def grade_label(damage_pixels: int, parcel_pixels: int) -> str:
    if damage_pixels == 0:
        return GRADES[0]
    if damage_pixels * 100 < parcel_pixels * 5:
        return GRADES[1]
    if damage_pixels * 100 < parcel_pixels * 15:
        return GRADES[2]
    return GRADES[3]


def grade_masks(parcel_mask: np.ndarray | None, damage_masks: Iterable[np.ndarray]) -> DamageGrade:
    """Accept aligned 2-D binary masks. A missing or empty parcel cannot be graded."""
    if parcel_mask is None:
        return DamageGrade('no_parcel', 0, None, None, None)
    parcel = np.asarray(parcel_mask, dtype=bool)
    if parcel.ndim != 2:
        raise ValueError('The parcel mask must be two-dimensional.')
    parcel_pixels = int(np.count_nonzero(parcel))
    if parcel_pixels == 0:
        return DamageGrade('no_parcel', 0, None, None, None)

    union = np.zeros_like(parcel)
    for mask in damage_masks:
        damage = np.asarray(mask, dtype=bool)
        if damage.shape != parcel.shape:
            raise ValueError('Damage masks must match the parcel mask dimensions.')
        union |= damage

    damage_pixels = int(np.count_nonzero(union & parcel))
    return DamageGrade(
        status='ok',
        parcel_pixels=parcel_pixels,
        damage_pixels=damage_pixels,
        damage_percent=100 * damage_pixels / parcel_pixels,
        grade=grade_label(damage_pixels, parcel_pixels),
    )


def select_parcel_and_damage_masks(labels: list[str], masks: np.ndarray, confidence: list[float]):
    """Select the largest reliable parcel mask and collect aligned damage masks."""
    if len(labels) != len(masks) or len(labels) != len(confidence):
        raise ValueError('Mask, label, and confidence counts must match.')
    candidates = []
    for index, label in enumerate(labels):
        if label != 'parcel':
            continue
        mask = np.asarray(masks[index], dtype=bool)
        area = int(mask.sum())
        if not area:
            continue
        ys, xs = np.nonzero(mask)
        box_area = max(1, int((xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)))
        aspect = (xs.max() - xs.min() + 1) / max(1, ys.max() - ys.min() + 1)
        if area / mask.size > .95 or box_area / mask.size > .98 or not .1 <= aspect <= 10 or area / box_area < .30:
            continue
        if confidence[index] < .35:
            continue
        candidates.append((area, index))
    parcel_index = max(candidates, default=(None, None))[1]
    damage_items = [
        (i, np.asarray(masks[i], dtype=bool))
        for i, label in enumerate(labels)
        if label != 'parcel' and (label in DAMAGE_CLASS_NAMES or label == 'damage')
    ]
    if parcel_index is None:
        return None, damage_items, None
    return np.asarray(masks[parcel_index], dtype=bool), damage_items, parcel_index


def parcel_and_damage_masks(result):
    """Select the largest valid parcel mask and align the damage masks to its image."""
    names = {str(v).strip().lower() for v in result.names.values()}
    if 'parcel' not in names or not (names & DAMAGE_CLASS_NAMES):
        raise ValueError('The segmentation model must have parcel and damage classes.')
    if result.masks is None or result.boxes is None:
        return None, [], None

    labels = [str(result.names[int(class_id)]).strip().lower() for class_id in result.boxes.cls.tolist()]
    masks = result.masks.data.detach().cpu().numpy()
    confidence = result.boxes.conf.tolist()
    return select_parcel_and_damage_masks(labels, masks, confidence)


def grade_seg_prediction(result) -> DamageGrade:
    parcel, damage, _ = parcel_and_damage_masks(result)
    return grade_masks(parcel, (mask for _, mask in damage))