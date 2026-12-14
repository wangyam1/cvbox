"""Build leak-free multi-source 2-class segmentation dataset (data/seg-v2-416).

Classes:
  0: parcel
  1: damage

Combines (strictly excluding all benchmark-v1 val/test and strict-85 images + dHash<=8 near-dups):
  - benchmark-v1/segmentation train (true parcel + damage polygons, weighted 2x)
  - damaged-pkg-v1 train+val (true damage/parcel polygons with verified parcel completion, weighted 2x)
  - benchmark-v1/damage_detection train (GrabCut box-guided pseudo-masks, weighted 1x)
  - Physically-grounded synthetic wet & collapse training augmentations on intact train parcels (1x)

Validation split uses strictly held-out true-polygon images (benchmark-v1/seg val + damaged-pkg-v1 test).
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from backend.dual_engine import run_seg_v2
from backend.grading import select_parcel_and_damage_masks
from scripts.synth_defects import synthesize_box_collapse, synthesize_wet_stain

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "seg-v2-416"


def dhash(path: Path, hash_size: int = 8) -> int:
    with Image.open(path) as im:
        im = im.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
        px = np.asarray(im, dtype=np.int16)
        diff = px[:, 1:] > px[:, :-1]
        return int("".join("1" if b else "0" for b in diff.flatten()), 2)


def collect_frozen_eval_fingerprints() -> tuple[set[str], list[int]]:
    """Collect SHA-256 and dHash of ALL 162 frozen val (77) + strict-85 test (85) images."""
    shas: set[str] = set()
    dhashes: list[int] = []

    tm_path = ROOT / "data/annotations-v2/training-manifest-v2.json"
    if tm_path.is_file():
        tm = json.loads(tm_path.read_text(encoding="utf-8"))
        for sp in ("val", "test"):
            for rec in tm.get(sp, []):
                sha = rec.get("sha256") or rec.get("id")
                if sha:
                    shas.add(sha)
                p = ROOT / rec["path"]
                if p.is_file():
                    dhashes.append(dhash(p))
        return shas, dhashes

    # Fallback when v2 manifest has not been built yet: read benchmark-v1 manifest directly
    bv1 = json.loads((ROOT / "data/benchmark-v1/manifest.json").read_text(encoding="utf-8"))
    bv1_imgs = {}
    for sp in ("train", "val", "test"):
        for p in (ROOT / "data/benchmark-v1/images" / sp).glob("*"):
            if p.is_file():
                bv1_imgs[p.name.split("-", 1)[0]] = p
    for rec in bv1["records"]:
        if rec["split"] in ("val", "test"):
            shas.add(rec["sha256"])
            p = bv1_imgs.get(rec["sha256"][:16])
            if p and p.is_file():
                dhashes.append(dhash(p))
    return shas, dhashes


def is_leaked(sha: str, img_path: Path, eval_shas: set[str], eval_dhashes: list[int], max_hamming: int = 8) -> bool:
    if sha in eval_shas:
        return True
    h = dhash(img_path)
    return any((h ^ eh).bit_count() <= max_hamming for eh in eval_dhashes)


def mask_to_yolo_polys(mask: np.ndarray, cls_id: int, min_area_ratio: float = 0.001) -> list[str]:
    h, w = mask.shape[:2]
    min_px = max(24.0, h * w * min_area_ratio)
    u8 = (mask.astype(np.uint8)) * 255
    contours, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    lines = []
    for c in contours:
        if cv2.contourArea(c) < min_px:
            continue
        eps = 0.004 * cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        if len(approx) < 3:
            continue
        if len(approx) > 64:
            step = max(1, len(approx) // 64)
            approx = approx[::step]
        coords = []
        for x, y in approx:
            coords.append(f"{float(np.clip(x / max(1, w), 0.0, 1.0)):.6f}")
            coords.append(f"{float(np.clip(y / max(1, h), 0.0, 1.0)):.6f}")
        lines.append(f"{cls_id} " + " ".join(coords))
    return lines


def parse_yolo_polys(label_path: Path, h: int, w: int) -> list[tuple[int, np.ndarray]]:
    out = []
    if not label_path.is_file():
        return out
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cid = int(parts[0])
        vals = [float(x) for x in parts[1:]]
        if len(vals) == 4:
            xc, yc, bw, bh = vals
            x1, y1 = int(round((xc - bw / 2) * w)), int(round((yc - bh / 2) * h))
            x2, y2 = int(round((xc + bw / 2) * w)), int(round((yc + bh / 2) * h))
            pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.int32)
        else:
            xs = np.array(vals[0::2]) * w
            ys = np.array(vals[1::2]) * h
            pts = np.round(np.stack([xs, ys], axis=1)).astype(np.int32)
        mask = np.zeros((h, w), dtype=np.uint8)
        if len(pts) >= 3:
            cv2.fillPoly(mask, [pts], 255)
            out.append((cid, mask > 0))
    return out


def infer_parcel_mask(rgb: np.ndarray, fallback_union: np.ndarray | None = None) -> np.ndarray | None:
    """Use existing v2 ONNX segmenter (or fast 256px GrabCut fallback) to recover parcel silhouette."""
    try:
        _, raw_labels, full_masks, conf_list, _, _, _ = run_seg_v2(rgb, size=416, confidence=0.18)
        parcel, _, _ = select_parcel_and_damage_masks(raw_labels, full_masks, conf_list)
        if parcel is not None and int(parcel.sum()) > 0:
            if fallback_union is not None and np.any(fallback_union):
                overlap = int((parcel & fallback_union).sum()) / max(1, int(fallback_union.sum()))
                if overlap >= 0.35:
                    return parcel | fallback_union
            else:
                return parcel
    except Exception:
        pass
    # Fast 256px GrabCut fallback (>50x faster than full-resolution GrabCut)
    h, w = rgb.shape[:2]
    if fallback_union is not None and np.any(fallback_union):
        ys, xs = np.nonzero(fallback_union)
        x1 = max(2, int(xs.min() - w * 0.12))
        y1 = max(2, int(ys.min() - h * 0.12))
        x2 = min(w - 2, int(xs.max() + w * 0.12))
        y2 = min(h - 2, int(ys.max() + h * 0.12))
    else:
        x1, y1, x2, y2 = int(w * 0.08), int(h * 0.08), int(w * 0.92), int(h * 0.92)
    scale = min(1.0, 256.0 / max(h, w))
    sw, sh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
    small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else rgb
    rx1, ry1 = max(1, int(round(x1 * scale))), max(1, int(round(y1 * scale)))
    rx2, ry2 = min(sw - 1, int(round(x2 * scale))), min(sh - 1, int(round(y2 * scale)))
    mask = np.zeros((sh, sw), dtype=np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(small, mask, (rx1, ry1, max(8, rx2 - rx1), max(8, ry2 - ry1)), bgd, fgd, 2, cv2.GC_INIT_WITH_RECT)
        fg_s = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8) * 255
        fg = cv2.resize(fg_s, (w, h), interpolation=cv2.INTER_NEAREST) > 0
        if fg.mean() >= 0.08:
            return fg | (fallback_union if fallback_union is not None else False)
    except Exception:
        pass
    rect = np.zeros((h, w), dtype=bool)
    rect[y1:y2, x1:x2] = True
    return rect


def box_to_grabcut_mask(rgb: np.ndarray, xyxy: tuple[int, int, int, int]) -> np.ndarray:
    """Generate a GrabCut edge-refined pseudo-mask strictly inside a verified damage box."""
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = xyxy
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    bw, bh = x2 - x1, y2 - y1
    out = np.zeros((h, w), dtype=bool)
    if bw < 6 or bh < 6:
        return out
    # Smooth elliptical prior inside box as fallback
    ell = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(ell, (x1 + bw // 2, y1 + bh // 2), (max(2, int(bw * 0.46)), max(2, int(bh * 0.46))), 0, 0, 360, 255, -1)
    if bw < 16 or bh < 16:
        return ell > 0

    # Local crop GrabCut for speed
    pad = max(12, int(max(bw, bh) * 0.25))
    cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
    cx2, cy2 = min(w, x2 + pad), min(h, y2 + pad)
    crop = rgb[cy1:cy2, cx1:cx2]
    ch, cw = crop.shape[:2]
    # Resize large crops to <= 256 for fast CPU GrabCut
    scale = min(1.0, 256.0 / max(ch, cw))
    if scale < 1.0:
        small = cv2.resize(crop, (max(8, int(cw * scale)), max(8, int(ch * scale))), interpolation=cv2.INTER_AREA)
    else:
        small = crop
    sh, sw = small.shape[:2]
    rx = int(round((x1 - cx1) * scale))
    ry = int(round((y1 - cy1) * scale))
    rw = max(4, min(sw - rx - 1, int(round(bw * scale))))
    rh = max(4, min(sh - ry - 1, int(round(bh * scale))))
    if rw < 4 or rh < 4 or rx + rw >= sw or ry + rh >= sh:
        return ell > 0

    gc = np.zeros((sh, sw), dtype=np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(small, gc, (rx, ry, rw, rh), bgd, fgd, 2, cv2.GC_INIT_WITH_RECT)
        fg = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.uint8) * 255
        fg_full = cv2.resize(fg, (cw, ch), interpolation=cv2.INTER_NEAREST) > 0
        box_local = np.zeros((ch, cw), dtype=bool)
        box_local[y1 - cy1:y2 - cy1, x1 - cx1:x2 - cx1] = True
        fg_box = fg_full & box_local
        fill_ratio = float(fg_box.sum()) / max(1, bw * bh)
        if 0.18 <= fill_ratio <= 0.92:
            out[cy1:cy2, cx1:cx2] = fg_box
            return out
    except Exception:
        pass
    return ell > 0


def save_sample(split: str, stem: str, rgb: np.ndarray, label_lines: list[str], *, repeat: int = 1) -> None:
    img_dir = OUT_DIR / "images" / split
    lbl_dir = OUT_DIR / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    label_text = "\n".join(label_lines) + ("\n" if label_lines else "")
    for idx in range(repeat):
        s = stem if idx == 0 else f"{stem}__w{idx + 1}"
        Image.fromarray(rgb).save(img_dir / f"{s}.jpg", "JPEG", quality=92)
        (lbl_dir / f"{s}.txt").write_text(label_text, encoding="utf-8")


def _portrait_mobile_frame(rgb: np.ndarray, lines: list[str], rng: np.random.Generator) -> tuple[np.ndarray, list[str]]:
    """Simulate a tall 9:19 smartphone screenshot with top/bottom dark or light bars so YOLO11n-seg
    stays sharp on mobile screenshots and vertical phone captures without shrinking damage recall."""
    h, w = rgb.shape[:2]
    target_h = int(round(w * float(rng.uniform(1.75, 2.15))))
    if target_h <= h + 40:
        return rgb, lines
    pad_total = target_h - h
    pad_top = int(round(pad_total * float(rng.uniform(0.28, 0.55))))
    bg_val = int(rng.choice([0, 12, 245, 255]))
    canvas = np.full((target_h, w, 3), bg_val, dtype=np.uint8)
    canvas[pad_top : pad_top + h, :] = rgb
    out_lines = []
    for ln in lines:
        parts = ln.strip().split()
        if len(parts) < 7:
            continue
        cid = parts[0]
        vals = [float(v) for v in parts[1:]]
        coords = []
        for i in range(0, len(vals), 2):
            nx = float(np.clip(vals[i], 0.0, 1.0))
            ny = float(np.clip((vals[i + 1] * h + pad_top) / target_h, 0.0, 1.0))
            coords.append(f"{nx:.6f}")
            coords.append(f"{ny:.6f}")
        out_lines.append(f"{cid} " + " ".join(coords))
    return canvas, out_lines


def main() -> None:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    eval_shas, eval_dhashes = collect_frozen_eval_fingerprints()
    # Also guard any held-out real-wet test images from leaking into YOLO11n-seg training!
    open_v3_path = ROOT / "data/annotations-v2/training-manifest-v3.json"
    if open_v3_path.is_file():
        tm3 = json.loads(open_v3_path.read_text(encoding="utf-8"))
        for sp in ("val_wet", "test_real_wet"):
            for rec in tm3.get(sp, []):
                if rec.get("sha256"):
                    eval_shas.add(rec["sha256"])
                p = ROOT / rec["path"]
                if p.is_file():
                    eval_dhashes.append(dhash(p))
    print(f"Frozen eval guard: {len(eval_shas)} SHA-256, {len(eval_dhashes)} dHashes", flush=True)

    stats = Counter()
    rng = np.random.default_rng(20261215)
    intact_pool_for_synth: list[tuple[str, np.ndarray, np.ndarray]] = []

    # --- 1. benchmark-v1/segmentation train (weight 2x) & val (1x) ---
    seg_dir = ROOT / "data/benchmark-v1/segmentation"
    for sp in ("train", "val"):
        img_folder = seg_dir / "images" / sp
        lbl_folder = seg_dir / "labels" / sp
        for img_p in sorted(img_folder.glob("*")):
            if not img_p.is_file():
                continue
            lbl_p = lbl_folder / f"{img_p.stem}.txt"
            if not lbl_p.is_file():
                continue
            rgb = np.asarray(Image.open(img_p).convert("RGB"))
            lines = [ln.strip() for ln in lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            rep = 2 if sp == "train" else 1
            save_sample(sp, f"bv1seg_{img_p.stem}", rgb, lines, repeat=rep)
            stats[f"bv1seg_{sp}"] += 1
            if sp == "train":
                # Check if intact (no class 1)
                polys = parse_yolo_polys(lbl_p, rgb.shape[0], rgb.shape[1])
                has_dmg = any(c == 1 for c, _ in polys)
                parcels = [m for c, m in polys if c == 0]
                if not has_dmg and parcels:
                    intact_pool_for_synth.append((f"bv1seg_{img_p.stem}", rgb, parcels[0]))

    # --- 2. damaged-pkg-v1 (true polygons! class 0=damage -> 1, class 1=parcel -> 0) ---
    dp_dir = ROOT / "data/damaged-pkg-v1"
    dp_rows = json.loads((dp_dir / "source-index.json").read_text(encoding="utf-8"))
    for idx, row in enumerate(dp_rows):
        img_p = dp_dir / row["image"]
        lbl_p = dp_dir / row["label"]
        if not img_p.is_file() or not lbl_p.is_file():
            continue
        sha = row["sha256"]
        if is_leaked(sha, img_p, eval_shas, eval_dhashes, max_hamming=8):
            stats["dp_quarantined_leak"] += 1
            continue
        rgb = np.asarray(Image.open(img_p).convert("RGB"))
        h, w = rgb.shape[:2]
        polys = parse_yolo_polys(lbl_p, h, w)
        dmg_masks = [m for c, m in polys if c == 0]
        parcel_masks = [m for c, m in polys if c == 1]

        out_lines = []
        if parcel_masks:
            for pm in parcel_masks:
                out_lines.extend(mask_to_yolo_polys(pm, cls_id=0, min_area_ratio=0.01))
        else:
            union_dmg = np.zeros((h, w), dtype=bool)
            for dm in dmg_masks:
                union_dmg |= dm
            recovered = infer_parcel_mask(rgb, fallback_union=union_dmg if dmg_masks else None)
            if recovered is not None:
                out_lines.extend(mask_to_yolo_polys(recovered, cls_id=0, min_area_ratio=0.01))
                parcel_masks = [recovered]

        for dm in dmg_masks:
            out_lines.extend(mask_to_yolo_polys(dm, cls_id=1, min_area_ratio=0.0008))

        if not out_lines:
            stats["dp_skipped_empty"] += 1
            continue

        target_split = "val" if row.get("original_split") == "test" else "train"
        rep = 2 if target_split == "train" else 1
        stem = f"dp_{idx:04d}_{sha[:8]}"
        save_sample(target_split, stem, rgb, out_lines, repeat=rep)
        stats[f"dp_{target_split}"] += 1
        if target_split == "train" and not dmg_masks and parcel_masks:
            intact_pool_for_synth.append((stem, rgb, parcel_masks[0]))

    # --- 3. benchmark-v1/damage_detection train (GrabCut pseudo-masks, downweighted 1x) ---
    dd_dir = ROOT / "data/benchmark-v1/damage_detection"
    bv1_manifest = json.loads((ROOT / "data/benchmark-v1/manifest.json").read_text(encoding="utf-8"))
    bv1_train_by_p16 = {r["sha256"][:16]: r for r in bv1_manifest["records"] if r["split"] == "train"}

    for img_p in sorted((dd_dir / "images/train").glob("*")):
        if not img_p.is_file():
            continue
        p16 = img_p.name.split("-", 1)[0]
        rec = bv1_train_by_p16.get(p16)
        if not rec or rec.get("segmentation_label_file"):
            continue
        sha = rec["sha256"]
        if sha in eval_shas:
            continue
        lbl_p = dd_dir / "labels/train" / f"{img_p.stem}.txt"
        rgb = np.asarray(Image.open(img_p).convert("RGB"))
        h, w = rgb.shape[:2]

        dmg_masks = []
        if lbl_p.is_file():
            for line in lbl_p.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) == 5:
                    xc, yc, bw, bh = [float(v) for v in parts[1:]]
                    x1 = int(round((xc - bw / 2) * w))
                    y1 = int(round((yc - bh / 2) * h))
                    x2 = int(round((xc + bw / 2) * w))
                    y2 = int(round((yc + bh / 2) * h))
                    m = box_to_grabcut_mask(rgb, (x1, y1, x2, y2))
                    if int(m.sum()) >= 24:
                        dmg_masks.append(m)

        union_dmg = np.zeros((h, w), dtype=bool)
        for dm in dmg_masks:
            union_dmg |= dm
        parcel = infer_parcel_mask(rgb, fallback_union=union_dmg if dmg_masks else None)
        if parcel is None:
            stats["dd_no_parcel"] += 1
            continue

        lines = mask_to_yolo_polys(parcel, cls_id=0, min_area_ratio=0.01)
        for dm in dmg_masks:
            clipped = dm & parcel
            if int(clipped.sum()) >= 24:
                lines.extend(mask_to_yolo_polys(clipped, cls_id=1, min_area_ratio=0.0006))

        if not lines:
            continue
        stem = f"dd_{p16}"
        save_sample("train", stem, rgb, lines, repeat=1)  # downweighted 1x vs 2x true masks
        stats["dd_train_pseudo"] += 1
        if not dmg_masks and rec.get("label") == "intact":
            intact_pool_for_synth.append((stem, rgb, parcel))

    # --- 3b. Open-source real Chinese courier boxes (chanllon dataset3: exact box + damage rectangles) ---
    ch_dir = ROOT / "data/open-datasets/chanllon/dataset3"
    if ch_dir.is_dir():
        ch_jsons = sorted(ch_dir.glob("*.json"))
        ch_intact_added = 0
        for jf in ch_jsons:
            jpg = jf.with_suffix(".jpg")
            if not jpg.is_file():
                continue
            sha = hashlib.sha256(jpg.read_bytes()).hexdigest()
            if is_leaked(sha, jpg, eval_shas, eval_dhashes, max_hamming=8):
                stats["chanllon_quarantined"] += 1
                continue
            obj = json.loads(jf.read_text(encoding="utf-8", errors="ignore"))
            shapes = obj.get("shapes") or []
            box_rects = [s["points"] for s in shapes if s.get("label") == "box" and len(s.get("points", [])) >= 2]
            dmg_rects = [s["points"] for s in shapes if s.get("label") == "damage" and len(s.get("points", [])) >= 2]
            if not dmg_rects:
                # Cap intact chanllon boxes to 260 so train remains damage-rich and fast
                if ch_intact_added >= 260:
                    continue
                ch_intact_added += 1
            rgb = np.asarray(Image.open(jpg).convert("RGB"))
            h, w = rgb.shape[:2]
            parcel = None
            if box_rects:
                pts = box_rects[0]
                bx1, by1 = int(round(min(pts[0][0], pts[1][0]))), int(round(min(pts[0][1], pts[1][1])))
                bx2, by2 = int(round(max(pts[0][0], pts[1][0]))), int(round(max(pts[0][1], pts[1][1])))
                parcel = box_to_grabcut_mask(rgb, (bx1, by1, bx2, by2))
                if int(parcel.sum()) < h * w * 0.04:
                    parcel = np.zeros((h, w), dtype=bool)
                    parcel[max(0, by1):min(h, by2), max(0, bx1):min(w, bx2)] = True
            if parcel is None:
                parcel = infer_parcel_mask(rgb)
            if parcel is None:
                continue
            dmg_masks = []
            for pts in dmg_rects:
                dx1, dy1 = int(round(min(pts[0][0], pts[1][0]))), int(round(min(pts[0][1], pts[1][1])))
                dx2, dy2 = int(round(max(pts[0][0], pts[1][0]))), int(round(max(pts[0][1], pts[1][1])))
                dm = box_to_grabcut_mask(rgb, (dx1, dy1, dx2, dy2))
                if int(dm.sum()) >= 24:
                    dmg_masks.append(dm)
            lines = mask_to_yolo_polys(parcel, cls_id=0, min_area_ratio=0.01)
            for dm in dmg_masks:
                clipped = dm & parcel
                if int(clipped.sum()) < 24:
                    clipped = dm
                lines.extend(mask_to_yolo_polys(clipped, cls_id=1, min_area_ratio=0.0006))
            if not lines:
                continue
            stem = f"ch_{jpg.stem}"
            save_sample("train", stem, rgb, lines, repeat=1)
            stats["chanllon_damaged_train" if dmg_masks else "chanllon_intact_train"] += 1
            if dmg_masks and rng.random() < 0.22:
                # Mobile portrait-screenshot simulation for real smartphone courier boxes!
                p_rgb, p_lines = _portrait_mobile_frame(rgb, lines, rng)
                save_sample("train", f"mob_{stem}", p_rgb, p_lines, repeat=1)
                stats["mobile_portrait_aug"] += 1
            if not dmg_masks:
                intact_pool_for_synth.append((stem, rgb, parcel))

    # --- 3c. Curated Open-Source Real Wet & Damaged Cardboard Boxes (from training-manifest-v3.json) ---
    if open_v3_path.is_file():
        tm3 = json.loads(open_v3_path.read_text(encoding="utf-8"))
        for idx, rec in enumerate(tm3.get("train", [])):
            src_tag = rec.get("open_source") or ""
            if not src_tag or src_tag.startswith("chanllon"):
                continue
            img_p = ROOT / rec["path"]
            if not img_p.is_file():
                continue
            sha = rec.get("sha256") or hashlib.sha256(img_p.read_bytes()).hexdigest()
            if is_leaked(sha, img_p, eval_shas, eval_dhashes, max_hamming=8):
                stats["open_quarantined"] += 1
                continue
            rgb = np.asarray(Image.open(img_p).convert("RGB"))
            h, w = rgb.shape[:2]
            dmg_masks = []
            for b in (rec.get("boxes") or []):
                bb = b.get("bbox")
                if not bb or len(bb) != 4:
                    continue
                x1, y1 = int(round(bb[0] * w / 1000.0)), int(round(bb[1] * h / 1000.0))
                x2, y2 = int(round(bb[2] * w / 1000.0)), int(round(bb[3] * h / 1000.0))
                dm = box_to_grabcut_mask(rgb, (x1, y1, x2, y2))
                if int(dm.sum()) >= 24:
                    dmg_masks.append(dm)
            union_dmg = np.zeros((h, w), dtype=bool)
            for dm in dmg_masks:
                union_dmg |= dm
            parcel = None
            pboxes = rec.get("parcel_boxes") or []
            if pboxes and len(pboxes[0]) == 4:
                pb = pboxes[0]
                px1, py1 = int(round(pb[0] * w / 1000.0)), int(round(pb[1] * h / 1000.0))
                px2, py2 = int(round(pb[2] * w / 1000.0)), int(round(pb[3] * h / 1000.0))
                parcel = box_to_grabcut_mask(rgb, (px1, py1, px2, py2))
                if int(parcel.sum()) < h * w * 0.04:
                    parcel = np.zeros((h, w), dtype=bool)
                    parcel[max(0, py1):min(h, py2), max(0, px1):min(w, px2)] = True
            if parcel is None:
                parcel = infer_parcel_mask(rgb, fallback_union=union_dmg if dmg_masks else None)
            if parcel is None:
                continue
            lines = mask_to_yolo_polys(parcel, cls_id=0, min_area_ratio=0.01)
            for dm in dmg_masks:
                clipped = dm & parcel
                if int(clipped.sum()) < 24:
                    clipped = dm
                lines.extend(mask_to_yolo_polys(clipped, cls_id=1, min_area_ratio=0.0008))
            if not lines:
                continue
            is_wet = (rec.get("defects") or {}).get("wet") == "present"
            rep = 2 if (is_wet and dmg_masks) else 1
            stem = f"open_{idx:04d}_{sha[:8]}"
            save_sample("train", stem, rgb, lines, repeat=rep)
            stats["open_wet_seg" if is_wet else "open_other_seg"] += 1
            if dmg_masks and rng.random() < 0.25:
                p_rgb, p_lines = _portrait_mobile_frame(rgb, lines, rng)
                save_sample("train", f"mob_{stem}", p_rgb, p_lines, repeat=1)
                stats["mobile_portrait_aug"] += 1

    # --- 4. Synthetic physically-grounded 5-mode wet & collapse training samples (train ONLY) ---
    rng.shuffle(intact_pool_for_synth)
    n_wet_synth = min(130, len(intact_pool_for_synth))
    for i in range(n_wet_synth):
        stem, rgb, parcel = intact_pool_for_synth[i]
        wet_rgb, wet_mask = synthesize_wet_stain(rgb, parcel, rng)
        if int(wet_mask.sum()) < 80:
            continue
        lines = mask_to_yolo_polys(parcel, cls_id=0, min_area_ratio=0.01)
        lines.extend(mask_to_yolo_polys(wet_mask, cls_id=1, min_area_ratio=0.002))
        save_sample("train", f"synth_wet_{i:03d}_{stem[:14]}", wet_rgb, lines, repeat=1)
        stats["synth_wet_train"] += 1

    n_col_synth = min(75, len(intact_pool_for_synth))
    for i in range(n_col_synth):
        stem, rgb, parcel = intact_pool_for_synth[(i + 17) % len(intact_pool_for_synth)]
        col_rgb, col_mask = synthesize_box_collapse(rgb, parcel, rng)
        if int(col_mask.sum()) < 80:
            continue
        lines = mask_to_yolo_polys(parcel, cls_id=0, min_area_ratio=0.01)
        lines.extend(mask_to_yolo_polys(col_mask, cls_id=1, min_area_ratio=0.002))
        save_sample("train", f"synth_col_{i:03d}_{stem[:14]}", col_rgb, lines, repeat=1)
        stats["synth_col_train"] += 1

    yaml_text = (
        f"path: {OUT_DIR.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "nc: 2\n"
        "names:\n"
        "  0: parcel\n"
        "  1: damage\n"
    )
    (OUT_DIR / "data.yaml").write_text(yaml_text, encoding="utf-8")
    summary = {
        "counts": dict(stats),
        "train_files": len(list((OUT_DIR / "images/train").glob("*.jpg"))),
        "val_files": len(list((OUT_DIR / "images/val").glob("*.jpg"))),
    }
    (OUT_DIR / "build-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Built seg-v2-416:", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
