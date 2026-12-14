"""Audit GLM-5.3-Flash v2 labels, build blind review sheets for Gemini 4 Neon Medium, and merge v2 manifests.

Strict blind review protocol (GPT-6.2-Sol hard constraint):
  - Contact sheets / sample cards contain ONLY sample IDs and raw images (NO GLM labels, NO old labels)
    so Gemini 4 Neon Medium performs genuinely unanchored visual review.
  - Covers:
      1) ALL suspected wet positives / wet low-confidence items
      2) Prior label/grade disagreements (old human/prelabel vs GLM-5.3-Flash v2)
      3) Low-confidence grade boundary items
      4) Stratified 15% random audit sample across sources, splits, and grades (fixed seed=20261215)
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
ANN_DIR = ROOT / "data" / "annotations-v2"
GLM_FILE = ANN_DIR / "glm53-v2-labels.json"
SHEETS_DIR = ANN_DIR / "neon-blind-sheets"

LEVEL_TO_INT = {"none": 0, "minor": 1, "moderate": 2, "severe": 3, "uncertain": -1, "unknown": -1, None: -1}


def render_contact_sheet(batch_items: list[dict], out_path: Path, cols: int = 4, cell_w: int = 360, cell_h: int = 300) -> None:
    """Render a clean blind-review contact sheet showing ONLY index IDs + raw images."""
    rows = (len(batch_items) + cols - 1) // cols
    header_h = 34
    canvas = Image.new("RGB", (cols * cell_w, rows * (cell_h + header_h)), (242, 244, 248))
    draw = ImageDraw.Draw(canvas)

    for idx, item in enumerate(batch_items):
        r, c = divmod(idx, cols)
        ox = c * cell_w
        oy = r * (cell_h + header_h)
        # Header bar with ONLY blind ID (zero label leakage!)
        draw.rectangle([ox + 2, oy + 2, ox + cell_w - 3, oy + header_h - 2], fill=(29, 36, 51))
        draw.text((ox + 10, oy + 10), f"{item['review_id']}  |  {item['short_id']}", fill=(255, 255, 255))
        try:
            with Image.open(ROOT / item["path"]) as src:
                im = ImageOps.exif_transpose(src).convert("RGB")
            im.thumbnail((cell_w - 8, cell_h - 8), Image.Resampling.LANCZOS)
            px = ox + (cell_w - im.width) // 2
            py = oy + header_h + (cell_h - im.height) // 2
            canvas.paste(im, (px, py))
        except Exception:
            draw.text((ox + 20, oy + header_h + 40), "IMAGE READ ERROR", fill=(220, 38, 38))
        draw.rectangle([ox + 1, oy + 1, ox + cell_w - 2, oy + cell_h + header_h - 2], outline=(180, 190, 204), width=1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, "JPEG", quality=88)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sheet-size", type=int, default=16)
    parser.add_argument("--max-review", type=int, default=160)
    args = parser.parse_args()

    glm = json.loads(GLM_FILE.read_text(encoding="utf-8"))
    bv1 = json.loads((ROOT / "data/benchmark-v1/manifest.json").read_text(encoding="utf-8"))
    hl_path = ROOT / "design-photos/test-photos-review/human-labels.json"
    hl = json.loads(hl_path.read_text(encoding="utf-8")) if hl_path.is_file() else {}
    bv1_by_sha = {r["sha256"]: r for r in bv1["records"]}

    labeled = {sha: rec for sha, rec in glm.items() if rec.get("status") == "labeled"}
    print(f"GLM-5.3-Flash v2 labeled: {len(labeled)} / {len(glm)}", flush=True)

    # Compute audit statistics
    grade_counts = Counter(r["grade_level"] for r in labeled.values())
    defect_present = Counter()
    defect_unknown = Counter()
    for r in labeled.values():
        for k, v in (r.get("defects") or {}).items():
            if v == "present":
                defect_present[k] += 1
            elif v == "unknown":
                defect_unknown[k] += 1
    print("Grade distribution:", dict(grade_counts))
    print("Defect present:", dict(defect_present))
    print("Defect unknown:", dict(defect_unknown))

    # Identify priority blind-review items
    reasons_by_sha: dict[str, list[str]] = {}

    def flag(sha: str, reason: str):
        reasons_by_sha.setdefault(sha, [])
        if reason not in reasons_by_sha[sha]:
            reasons_by_sha[sha].append(reason)

    for sha, rec in labeled.items():
        defects = rec.get("defects") or {}
        old_bv1 = bv1_by_sha.get(sha)
        old_hl = hl.get(sha)

        # 1. ALL wet positives or low-confidence wet
        if defects.get("wet") == "present" or rec.get("wet_confidence") == "low":
            flag(sha, "wet_candidate")
        if old_hl and "wet" in (old_hl.get("types") or []):
            flag(sha, "old_wet_positive")

        # 2. Label or grade disagreement vs old human labels / benchmark-v1
        if old_hl and old_hl.get("label") in ("intact", "damaged"):
            if old_hl["label"] != rec["label"]:
                flag(sha, "label_disagreement_human")
            old_g = LEVEL_TO_INT.get(old_hl.get("visual_level"), -1)
            if old_g >= 0 and rec["grade_level"] >= 0 and abs(old_g - rec["grade_level"]) >= 1:
                flag(sha, "grade_disagreement_human")
        elif old_bv1 and old_bv1.get("label") in ("intact", "damaged"):
            if old_bv1["label"] != rec["label"]:
                flag(sha, "label_disagreement_bv1")

        # 3. Low-confidence grade boundary or collapse boundary
        if rec.get("grade_confidence") == "low":
            flag(sha, "low_grade_confidence")
        if defects.get("collapse") == "present" and rec.get("collapse_confidence") == "low":
            flag(sha, "low_collapse_confidence")
        # 4. Eval split collapse positives (audit priority)
        if rec.get("split") in ("val", "test", "personal_extra") and defects.get("collapse") == "present":
            flag(sha, "eval_collapse_positive")

    # 5. Stratified 15% random audit sample from remaining labeled items (fixed seed)
    rng = random.Random(20261215)
    remaining = [sha for sha in sorted(labeled.keys()) if sha not in reasons_by_sha]
    strata: dict[tuple, list[str]] = {}
    for sha in remaining:
        rec = labeled[sha]
        key = (rec.get("split") or "other", rec.get("grade_level"))
        strata.setdefault(key, []).append(sha)
    stratified_picks = []
    for key in sorted(strata.keys()):
        pool = strata[key]
        k_pick = max(1, round(len(pool) * 0.15))
        stratified_picks.extend(rng.sample(pool, min(k_pick, len(pool))))
    for sha in stratified_picks:
        flag(sha, "stratified_15pct")

    # Prioritize: all wet + all eval disputes + all low_grade_conf + balanced sample up to max_review
    def priority_key(sha: str):
        rs = set(reasons_by_sha[sha])
        score = 0
        if "wet_candidate" in rs or "old_wet_positive" in rs:
            score -= 100
        if "label_disagreement_human" in rs or "label_disagreement_bv1" in rs:
            score -= 60
        if "eval_collapse_positive" in rs:
            score -= 50
        if "grade_disagreement_human" in rs:
            score -= 40
        if "low_grade_confidence" in rs:
            score -= 30
        if labeled[sha].get("split") in ("val", "test", "personal_extra"):
            score -= 20
        return (score, sha)

    selected_shas = sorted(reasons_by_sha.keys(), key=priority_key)[: args.max_review]
    print(f"Total flagged: {len(reasons_by_sha)} | Selected for Neon blind sheets: {len(selected_shas)}")
    reason_counts = Counter(r for sha in selected_shas for r in reasons_by_sha[sha])
    print("Selected breakdown by reason:", dict(reason_counts))

    # Render blind contact sheets
    if SHEETS_DIR.exists():
        for f in SHEETS_DIR.glob("*.jpg"):
            f.unlink()
    SHEETS_DIR.mkdir(parents=True, exist_ok=True)

    queue_entries = []
    for idx, sha in enumerate(selected_shas, start=1):
        rec = labeled[sha]
        queue_entries.append(
            {
                "review_id": f"R{idx:03d}",
                "short_id": sha[:10],
                "sha256": sha,
                "path": rec["path"],
                "dataset": rec["dataset"],
                "split": rec["split"],
                "reasons": reasons_by_sha[sha],
            }
        )

    sheets_meta = []
    for start in range(0, len(queue_entries), args.sheet_size):
        chunk = queue_entries[start : start + args.sheet_size]
        sheet_idx = start // args.sheet_size + 1
        sheet_path = SHEETS_DIR / f"blind_sheet_{sheet_idx:02d}.jpg"
        render_contact_sheet(chunk, sheet_path)
        sheets_meta.append(
            {
                "sheet": str(sheet_path.relative_to(ROOT)),
                "review_ids": [x["review_id"] for x in chunk],
                "count": len(chunk),
            }
        )

    manifest_out = {
        "total_glm_labeled": len(labeled),
        "total_flagged": len(reasons_by_sha),
        "selected_for_blind_review": len(queue_entries),
        "reason_counts": dict(reason_counts),
        "sheets": sheets_meta,
        "items": queue_entries,
    }
    (ANN_DIR / "neon-review-queue.json").write_text(
        json.dumps(manifest_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Rendered {len(sheets_meta)} blind contact sheets to {SHEETS_DIR}", flush=True)


if __name__ == "__main__":
    main()
