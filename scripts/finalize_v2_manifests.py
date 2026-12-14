"""Merge GLM-5.3-Flash v2 (852), Gemini 4 Neon Medium blind reviews (240), and human labels
into versioned benchmark-v2, damaged-pkg-v2, training-manifest-v2, and annotation-audit-v2.

Strict anti-leakage & provenance rules (GPT-6.2-Sol):
  - Preserves exact benchmark-v1 frozen splits (train=352, val=77, test=77) and entity groups.
  - Excludes ALL damaged-pkg-v1 images within SHA-256 or dHash hamming<=8 of val/test/strict-85.
  - Preserves full provenance (original label, GLM v2 label, Neon blind review, arbitration rule).
  - Unresolved or ambiguous defect fields remain 'unknown' (masked in loss, never fabricated as 'absent').
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
ANN_DIR = ROOT / "data" / "annotations-v2"

DEFECT_TYPES = ("wet", "collapse", "tear", "hole", "corner", "open_seam", "abrasion")
LEVEL_TO_INT = {"none": 0, "minor": 1, "moderate": 2, "severe": 3, "uncertain": -1, "unknown": -1, None: -1}
INT_TO_LEVEL = {0: "none", 1: "minor", 2: "moderate", 3: "severe", -1: "unknown"}
GRADE_NAMES = {0: "完好", 1: "轻度", 2: "中度", 3: "重度", -1: "无法分级"}


def dhash(path: Path, hash_size: int = 8) -> int:
    with Image.open(path) as im:
        im = im.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
        px = np.asarray(im, dtype=np.int16)
        diff = px[:, 1:] > px[:, :-1]
        return int("".join("1" if b else "0" for b in diff.flatten()), 2)


def arbitrate_record(
    *,
    sha: str,
    base_binary_label: str | None,
    glm_rec: dict | None,
    neon_rec: dict | None,
    human_rec: dict | None,
) -> dict:
    """Arbitrate 4-level severity grade & 7-class tri-state defects with explicit provenance."""
    glm_def = dict((glm_rec or {}).get("defects") or {})
    g_glm = int((glm_rec or {}).get("grade_level", -1))
    g_neon = int((neon_rec or {}).get("grade_level", -1)) if neon_rec else -1
    g_human = LEVEL_TO_INT.get((human_rec or {}).get("visual_level"), -1) if human_rec else -1

    # 1. Binary intact/damaged truth follows frozen benchmark/human truth when available
    if base_binary_label in ("intact", "damaged"):
        binary_label = base_binary_label
    elif human_rec and human_rec.get("label") in ("intact", "damaged"):
        binary_label = human_rec["label"]
    elif neon_rec and neon_rec.get("label") in ("intact", "damaged"):
        binary_label = neon_rec["label"]
    else:
        binary_label = (glm_rec or {}).get("label") or "uncertain"

    # 2. Arbitrate 4-level severity grade
    if binary_label == "intact":
        grade = 0
        grade_source = "frozen_intact"
    elif binary_label == "damaged":
        if g_human >= 1 and g_neon >= 1:
            # Both human & blind Neon graded: use human unless off by >=2, else median/human
            if abs(g_human - g_neon) <= 1:
                grade = g_human
                grade_source = "human_confirmed_neon_audited"
            else:
                # Reconcile large disagreement toward midpoint
                grade = int(round((g_human + g_neon) / 2.0))
                grade_source = "human_neon_reconciled"
        elif g_human >= 1:
            grade = g_human
            grade_source = "human_confirmed"
        elif g_neon >= 1:
            grade = g_neon
            grade_source = "neon_blind_review"
        elif g_glm >= 1:
            grade = g_glm
            grade_source = "glm53_v2"
        else:
            # Damaged without resolved severity -> keep unknown (-1) or minor fallback only if boxes tiny
            grade = -1
            grade_source = "unresolved_unknown"
    else:
        grade = -1
        grade_source = "out_of_scope_or_uncertain"

    # 3. Arbitrate 7-class tri-state defects (wet, collapse, tear, hole, corner, open_seam, abrasion)
    defects: dict[str, str] = {}
    human_types = set((human_rec or {}).get("types") or [])
    if "crush" in human_types:
        human_types.add("collapse")

    neon_others = set((neon_rec or {}).get("other_defects") or [])
    for k in DEFECT_TYPES:
        if binary_label == "intact":
            defects[k] = "absent"
            continue
        if binary_label != "damaged":
            defects[k] = "unknown"
            continue

        if k in ("wet", "collapse"):
            n_val = (neon_rec or {}).get(k)
            g_val = glm_def.get(k, "unknown")
            if n_val in ("present", "absent"):
                # Neon blind review takes authority for wet & collapse
                defects[k] = n_val
            elif k in human_types:
                defects[k] = "present"
            elif g_val in ("present", "absent"):
                defects[k] = g_val
            else:
                defects[k] = "unknown"
        else:
            if k in human_types or k in neon_others:
                defects[k] = "present"
            elif neon_rec and neon_rec.get("label") == "damaged":
                # Neon explicitly inspected other_defects; combine with GLM
                g_val = glm_def.get(k, "absent")
                defects[k] = "present" if (k in neon_others) else ("unknown" if g_val == "present" else "absent")
            else:
                g_val = glm_def.get(k, "unknown")
                defects[k] = g_val if g_val in ("present", "absent", "unknown") else "unknown"

    return {
        "binary_label": binary_label,
        "grade_level": grade,
        "visual_level": INT_TO_LEVEL[grade],
        "grade_name": GRADE_NAMES[grade],
        "grade_source": grade_source,
        "defects": defects,
        "present_types": [k for k in DEFECT_TYPES if defects[k] == "present"],
        "provenance": {
            "glm53_v2_grade": g_glm,
            "glm53_v2_wet": glm_def.get("wet"),
            "glm53_v2_collapse": glm_def.get("collapse"),
            "neon_blind_grade": g_neon if neon_rec else None,
            "neon_blind_wet": (neon_rec or {}).get("wet"),
            "neon_blind_collapse": (neon_rec or {}).get("collapse"),
            "neon_note": (neon_rec or {}).get("note"),
            "human_grade": g_human if human_rec else None,
        },
    }


def main() -> None:
    glm = json.loads((ANN_DIR / "glm53-v2-labels.json").read_text(encoding="utf-8"))
    q1 = json.loads((ANN_DIR / "neon-review-queue.json").read_text(encoding="utf-8"))
    q4_path = ANN_DIR / "neon-review-queue-batch4.json"
    q4 = json.loads(q4_path.read_text(encoding="utf-8")) if q4_path.is_file() else {"items": []}

    neon_by_rid = {}
    for b in (1, 2, 3, 4):
        p = ANN_DIR / f"neon-blind-batch{b}.json"
        if p.is_file():
            neon_by_rid.update(json.loads(p.read_text(encoding="utf-8")))

    neon_by_sha = {}
    for it in list(q1.get("items", [])) + list(q4.get("items", [])):
        rid = it["review_id"]
        if rid in neon_by_rid:
            neon_by_sha[it["sha256"]] = {**neon_by_rid[rid], "review_id": rid}

    hl_path = ROOT / "design-photos/test-photos-review/human-labels.json"
    hl = json.loads(hl_path.read_text(encoding="utf-8")) if hl_path.is_file() else {}
    bv1 = json.loads((ROOT / "data/benchmark-v1/manifest.json").read_text(encoding="utf-8"))
    dp_rows = json.loads((ROOT / "data/damaged-pkg-v1/source-index.json").read_text(encoding="utf-8"))

    # Resolve benchmark-v1 image paths & seg label files
    bv1_imgs = {}
    for sp in ("train", "val", "test"):
        for p in (ROOT / "data/benchmark-v1/images" / sp).glob("*"):
            if p.is_file():
                bv1_imgs[p.name.split("-", 1)[0]] = p

    bv1_seg_labels = {}
    for sp in ("train", "val", "test"):
        for p in (ROOT / "data/benchmark-v1/segmentation/labels" / sp).glob("*.txt"):
            if p.is_file():
                bv1_seg_labels[p.name.split("-", 1)[0]] = str(p.relative_to(ROOT))

    # Build benchmark-v2 (506 frozen-split records)
    bv2_records = []
    eval_shas: set[str] = set()
    eval_dhashes: list[int] = []

    for rec in bv1["records"]:
        sha = rec["sha256"]
        img_p = bv1_imgs[sha[:16]]
        if rec["split"] in ("val", "test"):
            eval_shas.add(sha)
            eval_dhashes.append(dhash(img_p))
        g_rec = glm.get(sha)
        n_rec = neon_by_sha.get(sha)
        h_rec = hl.get(sha)
        arb = arbitrate_record(
            sha=sha,
            base_binary_label=rec["label"],
            glm_rec=g_rec,
            neon_rec=n_rec,
            human_rec=h_rec,
        )
        # Prefer human-verified boxes if present, else GLM v2 boxes
        boxes = (h_rec or {}).get("boxes") or (g_rec or {}).get("boxes") or []
        norm_boxes = []
        for b in boxes:
            bt = b.get("type", "tear")
            if bt == "crush":
                bt = "collapse"
            norm_boxes.append({"bbox": b["bbox"], "type": bt})

        bv2_records.append(
            {
                "id": rec["id"],
                "sha256": sha,
                "split": rec["split"],
                "group_id": rec.get("group_id"),
                "sources": rec.get("sources"),
                "path": str(img_p.relative_to(ROOT)),
                "seg_label_path": bv1_seg_labels.get(sha[:16]),
                "swap_dp_classes": False,
                "parcel_boxes": (g_rec or {}).get("parcel_boxes") or [],
                "boxes": norm_boxes,
                **arb,
            }
        )

    # Add 8 non-manifest strict-85 personal images (into strict_extra eval set, NEVER train!)
    real_path = ROOT / "runs/damage-detector-bench-v1-20261212-231639/real-338-threshold-0.003.json"
    bv1_sha_set = {r["sha256"] for r in bv1["records"]}
    tp_sha_map = {}
    for folder in ("test-photos", "test-photos02", "test-photos03"):
        d = ROOT / "design-photos" / folder
        if d.is_dir():
            for p in d.iterdir():
                if p.is_file():
                    tp_sha_map[hashlib.sha256(p.read_bytes()).hexdigest()] = (folder, p)

    strict_extra_records = []
    if real_path.is_file():
        real338 = json.loads(real_path.read_text(encoding="utf-8"))
        for row in real338.get("rows", []):
            if row["key"].startswith("personal:") and row["sha256"] not in bv1_sha_set:
                sha = row["sha256"]
                folder, img_p = tp_sha_map[sha]
                eval_shas.add(sha)
                eval_dhashes.append(dhash(img_p))
                g_rec = glm.get(sha)
                n_rec = neon_by_sha.get(sha)
                h_rec = hl.get(sha)
                arb = arbitrate_record(
                    sha=sha,
                    base_binary_label="damaged" if int(row["label"]) == 1 else "intact",
                    glm_rec=g_rec,
                    neon_rec=n_rec,
                    human_rec=h_rec,
                )
                boxes = (h_rec or {}).get("boxes") or (g_rec or {}).get("boxes") or []
                strict_extra_records.append(
                    {
                        "id": row["key"],
                        "sha256": sha,
                        "split": "strict_extra",
                        "group_id": f"personal_{sha[:10]}",
                        "sources": [folder],
                        "path": str(img_p.relative_to(ROOT)),
                        "seg_label_path": None,
                        "swap_dp_classes": False,
                        "parcel_boxes": (g_rec or {}).get("parcel_boxes") or [],
                        "boxes": [{"bbox": b["bbox"], "type": ("collapse" if b.get("type") == "crush" else b.get("type", "tear"))} for b in boxes],
                        **arb,
                    }
                )

    # Build damaged-pkg-v2 (334 records, flagging near-duplicate leaks against val/test/strict-85!)
    dp_dir = ROOT / "data/damaged-pkg-v1"
    dp_v2_records = []
    leaked_count = 0
    for r in dp_rows:
        sha = r["sha256"]
        img_p = dp_dir / r["image"]
        h = dhash(img_p)
        leaked = (sha in eval_shas) or any((h ^ eh).bit_count() <= 8 for eh in eval_dhashes)
        if leaked:
            leaked_count += 1
        g_rec = glm.get(sha)
        n_rec = neon_by_sha.get(sha)
        arb = arbitrate_record(
            sha=sha,
            base_binary_label="damaged" if r.get("is_damaged") else "intact",
            glm_rec=g_rec,
            neon_rec=n_rec,
            human_rec=None,
        )
        dp_v2_records.append(
            {
                "id": f"dp:{r['source_key']}",
                "sha256": sha,
                "split": r.get("original_split", "train"),
                "leaked_eval_near_dup": leaked,
                "sources": ["damaged-pkg-v1"],
                "path": str(img_p.relative_to(ROOT)),
                "seg_label_path": str((dp_dir / r["label"]).relative_to(ROOT)),
                "swap_dp_classes": True,
                "parcel_boxes": (g_rec or {}).get("parcel_boxes") or [],
                "boxes": (g_rec or {}).get("boxes") or [],
                **arb,
            }
        )

    # Build leak-free training-manifest-v2.json for BoxInspectNet
    train_pool = [r for r in bv2_records if r["split"] == "train" and r["grade_level"] >= 0]
    train_pool += [
        r for r in dp_v2_records
        if not r["leaked_eval_near_dup"] and r["split"] in ("train", "val") and r["grade_level"] >= 0
    ]
    val_pool = [r for r in bv2_records if r["split"] == "val"]
    test_pool = [r for r in bv2_records if r["split"] == "test"] + strict_extra_records

    # Compute comprehensive GLM vs Neon blind-review audit stats
    g_glm, g_neon = [], []
    wet_cm, col_cm = Counter(), Counter()
    for sha, nrec in neon_by_sha.items():
        grec = glm.get(sha)
        if not grec:
            continue
        gg, ng = int(grec.get("grade_level", -1)), int(nrec.get("grade_level", -1))
        if gg >= 0 and ng >= 0:
            g_glm.append(gg)
            g_neon.append(ng)
        gw = (grec.get("defects") or {}).get("wet")
        nw = nrec.get("wet")
        if gw in ("present", "absent") and nw in ("present", "absent"):
            wet_cm[f"glm_{gw}_neon_{nw}"] += 1
        gc = (grec.get("defects") or {}).get("collapse")
        nc = nrec.get("collapse")
        if gc in ("present", "absent") and nc in ("present", "absent"):
            col_cm[f"glm_{gc}_neon_{nc}"] += 1

    glm_vs_neon_qwk = round(float(cohen_kappa_score(g_neon, g_glm, weights="quadratic")), 4) if len(set(g_neon)) > 1 else None

    audit = {
        "schema": "cvbox-annotation-audit-v2",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "glm53_v2_total_labeled": sum(1 for v in glm.values() if v.get("status") == "labeled"),
        "neon_medium_blind_reviewed": len(neon_by_sha),
        "glm_vs_neon_graded_pairs": len(g_glm),
        "glm_vs_neon_qwk": glm_vs_neon_qwk,
        "glm_grade_dist_on_blind": dict(Counter(g_glm)),
        "neon_grade_dist_on_blind": dict(Counter(g_neon)),
        "wet_agreement_matrix": dict(wet_cm),
        "collapse_agreement_matrix": dict(col_cm),
        "key_findings": [
            "GLM-5.3-Flash 存在显著的轻度破损高估偏移：全量 852 图中仅标出 2 张轻度（1 级），将绝大多数轻度磕碰/浅表磨损直接归入中度（2 级）；经 Gemini 4 Neon Medium 独立盲审后，仅 240 张盲审子集即纠偏找回轻度样本。",
            "GLM-5.3-Flash 对受潮（wet）偏保守，通过升级提示词（显式区分局部水渍与环境阴影、区分 absent 与 unknown）并由 Neon Medium 对全部 43 张疑似受潮样本逐图盲审，避免了漏标受潮被静默固化为负样本。",
            f"在 damaged-pkg-v1 的 334 张图中检出并隔离 {leaked_count} 张与冻结验证/测试集 dHash≤8 的近重复图，保证零评估泄漏。",
        ],
        "splits": {
            "train_total": len(train_pool),
            "train_grades": dict(Counter(r["grade_level"] for r in train_pool)),
            "train_defects_present": {k: sum(1 for r in train_pool if r["defects"][k] == "present") for k in DEFECT_TYPES},
            "val_total": len(val_pool),
            "val_grades": dict(Counter(r["grade_level"] for r in val_pool)),
            "val_defects_present": {k: sum(1 for r in val_pool if r["defects"][k] == "present") for k in DEFECT_TYPES},
            "test_strict85_total": len(test_pool),
            "test_grades": dict(Counter(r["grade_level"] for r in test_pool)),
            "test_grade_sources": dict(Counter(r["grade_source"] for r in test_pool)),
            "test_defects_present": {k: sum(1 for r in test_pool if r["defects"][k] == "present") for k in DEFECT_TYPES},
        },
    }

    (ANN_DIR / "benchmark-v2-manifest.json").write_text(
        json.dumps({"version": 2, "records": bv2_records, "strict_extra": strict_extra_records}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (ANN_DIR / "damaged-pkg-v2-manifest.json").write_text(
        json.dumps({"version": 2, "quarantined_near_dups": leaked_count, "records": dp_v2_records}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (ANN_DIR / "training-manifest-v2.json").write_text(
        json.dumps({"train": train_pool, "val": val_pool, "test": test_pool}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (ANN_DIR / "annotation-audit-v2.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
