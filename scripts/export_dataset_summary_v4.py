#!/usr/bin/env python3
"""Export pure-metadata training dataset summary (docs/dataset-summary-v4.json)
and optional gitignored representative showcase thumbnails (samples/showcase/)."""
from __future__ import annotations

import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
MANIFEST_V4 = ROOT / "data/annotations-v2/training-manifest-v4.json"
OUT_SUMMARY = ROOT / "docs/dataset-summary-v4.json"
SHOWCASE_DIR = ROOT / "samples/showcase"

DEFECTS = ("wet", "collapse", "tear", "hole", "corner", "open_seam", "abrasion")
DEFECT_LABELS = {
    "wet": "箱子潮湿",
    "collapse": "箱子扁塌/压塌",
    "tear": "撕裂",
    "hole": "穿孔",
    "corner": "边角破损",
    "open_seam": "破损开缝",
    "abrasion": "表面磨损",
}
# Historical v2.0 counts (from initial 775-sample corpus before v4 expansion)
V20_DEFECT_COUNTS = {
    "tear": 408,
    "collapse": 330,
    "corner": 301,
    "open_seam": 222,
    "hole": 141,
    "abrasion": 62,
    "wet": 10,
}

SOURCE_BUCKETS = [
    (
        "damaged_pkg v1",
        lambda s: "damaged-pkg" in s or "damaged_pkg" in s,
        "实例分割多边形 + 4级/7类重标",
        "公开快递破损分割集，保留原始多边形并经 GLM-5.3-Flash + Neon 补全四级分级与 7 类三态标签（已隔离 10 张冻结集近重复）。",
    ),
    (
        "benchmark-v2 / 自建实拍",
        lambda s: any(k in s for k in ("benchmark", "self", "packages2", "parcel2d", "parcel3d", "tampar", "segmentation-v3")),
        "人工 + Neon 独立盲审",
        "原始自建快递箱实拍与基准样本，严格固定冻结 val-77 与 strict-85 零泄漏测试集。",
    ),
    (
        "chanllon 瓦楞纸箱开源库",
        lambda s: "chanllon" in s,
        "实拍快递箱 + 轻度/磨损复核",
        "真实国内驿站与手机俯拍瓦楞纸箱（dataset3 + post_station），重点补齐轻度磕碰、表面磨损与真实受潮样本。",
    ),
    (
        "Kaggle 破损包裹主动挖掘",
        lambda s: "kaggle" in s,
        "v2.2 主动挖掘 + GLM 预标 + 受潮核验",
        "从 8,503 张 Kaggle 公开包裹中去除 Roboflow 增广副本与 3D 渲染，经主动学习筛选与 8 向旋转去重入库。",
    ),
    (
        "HF & GitHub 13 开源纸箱仓",
        lambda s: s.startswith("harvest_hf_gh") or s.startswith("gh_") or s.startswith("hf_"),
        "多仓聚合 + GLM 预标 + 受潮核验",
        "聚合 13 个真实开源快递/仓储破损纸箱仓库（USPS/FedEx/仓储理赔/穿孔撕裂等），严格剔除渲染图与水印图。",
    ),
    (
        "多语种真实受潮专项 (EN/ZH/JA/KO/FR/DE)",
        lambda s: "harvest_wet_real" in s or "open_curated" in s or "wet_wave2" in s or "wave2" in s or "openverse" in s,
        "Neon 逐图视觉核验 (160 联系表)",
        "跨 6 语种开源图源专采并逐图确认的真实浸湿/淋雨/水渍/油渍纸箱（56% 为非塌陷纯受潮），解决潮湿稀缺短板。",
    ),
    (
        "Flickr / Wikimedia 轻度与稀有缺陷专项",
        lambda s: "harvest_rare_classes" in s or "flickr" in s or "wikimedia" in s,
        "Neon 逐图视觉核验 (85 联系表)",
        "面向轻度破损（1 级）、表面磨损（abrasion）、穿孔（hole）与开缝（open_seam）专项扩充的真实纸箱。",
    ),
]


def classify_source(row: dict) -> str:
    src = " ".join(row.get("sources") or ["unknown"]).lower()
    path = (row.get("path") or "").lower()
    combo = f"{src} {path}"
    for label, pred, _, _ in SOURCE_BUCKETS:
        if pred(combo):
            return label
    return "benchmark-v2 / 自建实拍"


def save_thumb(src_path: Path, dst_path: Path) -> bool:
    if not src_path.is_file():
        return False
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((420, 320), Image.Resampling.LANCZOS)
        im.save(dst_path, format="JPEG", quality=84)
    return True


def main() -> None:
    m = json.loads(MANIFEST_V4.read_text(encoding="utf-8"))
    train = m["train"]
    val_v4 = m["val_v4"]
    test_v4 = m["test_v4"]
    strict85 = m["test"]
    all_rows = train + val_v4 + test_v4
    train_ids = {r["id"] for r in train}

    # Per-source ledger
    bucket_meta = {label: (ann, note) for label, _, ann, note in SOURCE_BUCKETS}
    per_src: dict[str, dict] = {
        label: {
            "dataset": label,
            "total": 0,
            "damaged": 0,
            "intact": 0,
            "train_eligible": 0,
            "wet": 0,
            "mild": 0,
            "abrasion": 0,
            "annotation_type": ann,
            "note": note,
        }
        for label, _, ann, note in SOURCE_BUCKETS
    }
    for r in all_rows:
        bname = classify_source(r)
        st = per_src[bname]
        st["total"] += 1
        if r.get("binary_label") == "damaged" or int(r.get("grade_level", -1)) >= 1:
            st["damaged"] += 1
        else:
            st["intact"] += 1
        if r["id"] in train_ids:
            st["train_eligible"] += 1
        d = r.get("defects") or {}
        if d.get("wet") == "present":
            st["wet"] += 1
        if int(r.get("grade_level", -1)) == 1:
            st["mild"] += 1
        if d.get("abrasion") == "present":
            st["abrasion"] += 1

    sources_list = [v for v in per_src.values() if v["total"] > 0]

    # Split x Grade matrix
    def grade_vec(rows):
        c = Counter(int(r.get("grade_level", -1)) for r in rows)
        return {"完好": c[0], "轻度": c[1], "中度": c[2], "重度": c[3], "total": len(rows)}

    split_grades = {
        "train_v4": grade_vec(train),
        "val_v4": grade_vec(val_v4),
        "test_v4": grade_vec(test_v4),
        "strict_85": grade_vec(strict85),
    }

    # 7-defect before vs after + sampler weights
    full_def = Counter()
    train_def = Counter()
    val_def = Counter()
    test_def = Counter()
    for rows, counter in ((all_rows, full_def), (train, train_def), (val_v4, val_def), (test_v4, test_def)):
        for r in rows:
            for d in DEFECTS:
                if (r.get("defects") or {}).get(d) == "present":
                    counter[d] += 1

    n_train_wet = max(1, train_def["wet"])
    wet_boost = round(min(12.0, max(1.8, 360.0 / n_train_wet)), 2)
    sampler_boost = {
        "wet": wet_boost,
        "abrasion": 1.25,
        "collapse": 1.20,
        "hole": 1.15,
        "open_seam": 1.05,
        "corner": 1.0,
        "tear": 1.0,
    }
    defect_comparison = []
    for d in DEFECTS:
        old_n = V20_DEFECT_COUNTS[d]
        new_n = int(full_def[d])
        pos_tr = int(train_def[d])
        neg_tr = max(1, len(train) - pos_tr)
        pw = 2.2 if (d == "wet" and pos_tr >= 80) else round(min(3.5, max(1.0, math.sqrt(neg_tr / max(1, pos_tr)))), 2)
        defect_comparison.append({
            "code": d,
            "label": DEFECT_LABELS[d],
            "v20_count": old_n,
            "v40_count": new_n,
            "growth_x": round(new_n / max(1, old_n), 2),
            "train": pos_tr,
            "val": int(val_def[d]),
            "test": int(test_def[d]),
            "sampler_boost": sampler_boost[d],
            "loss_pos_weight": pw,
        })
    defect_comparison.sort(key=lambda x: x["v40_count"], reverse=True)

    # Pick 8 representative training samples (from train_v4 ONLY — never from test!) for visual showcase
    showcase_specs = [
        ("sc_wet_soaked", "箱子潮湿 · 大面积雨浸", "重度", ["wet"], lambda r: (r.get("defects") or {}).get("wet") == "present" and r.get("grade_level") == 3 and "harvest_wet_real" in str(r.get("sources") or "")),
        ("sc_wet_patch", "箱子潮湿 · 局部水渍（非塌陷）", "中度", ["wet"], lambda r: (r.get("defects") or {}).get("wet") == "present" and (r.get("defects") or {}).get("collapse") != "present" and r.get("grade_level") == 2 and "harvest_wet_real" in str(r.get("sources") or "")),
        ("sc_mild_corner", "轻度破损 · 边角磕碰/折痕", "轻度", ["corner"], lambda r: r.get("grade_level") == 1 and (r.get("defects") or {}).get("corner") == "present" and "harvest_rare_classes" in str(r.get("sources") or "")),
        ("sc_abrasion", "表面磨损 · 擦伤起毛", "轻度", ["abrasion"], lambda r: r.get("grade_level") == 1 and (r.get("defects") or {}).get("abrasion") == "present" and "harvest_rare_classes" in str(r.get("sources") or "")),
        ("sc_hole", "穿孔破洞 · 局部戳穿", "中度", ["hole"], lambda r: r.get("grade_level") == 2 and (r.get("defects") or {}).get("hole") == "present" and "harvest_rare_classes" in str(r.get("sources") or "")),
        ("sc_open_seam", "破损开缝 · 封口裂开", "中度", ["open_seam"], lambda r: r.get("grade_level") == 2 and (r.get("defects") or {}).get("open_seam") == "present" and "harvest_rare_classes" in str(r.get("sources") or "")),
        ("sc_collapse", "箱子扁塌 · 结构压扁变形", "重度", ["collapse"], lambda r: r.get("grade_level") == 3 and (r.get("defects") or {}).get("collapse") == "present" and (r.get("defects") or {}).get("wet") != "present" and "harvest_rare_classes" in str(r.get("sources") or "")),
        ("sc_intact", "完好标准箱 · 干净负样本", "完好", [], lambda r: r.get("grade_level") == 0 and "chanllon" in str(r.get("path") or "").lower()),
    ]
    used_ids = set()
    showcase_items = []
    for sid, title, grade_lbl, tags, pred in showcase_specs:
        match = next((r for r in train if r["id"] not in used_ids and pred(r) and (ROOT / r["path"]).is_file()), None)
        if match is None:
            continue
        used_ids.add(match["id"])
        fname = f"{sid}.jpg"
        save_thumb(ROOT / match["path"], SHOWCASE_DIR / fname)
        showcase_items.append({
            "id": sid,
            "title": title,
            "grade": grade_lbl,
            "defects": [DEFECT_LABELS[t] for t in tags if t in DEFECT_LABELS],
            "source": classify_source(match),
            "file": fname,
            "split": "train_v4",
            "note": (match.get("provenance") or {}).get("note") or f"训练集代表样本（ID: {match['id']}）",
        })

    elig_dmg = sum(1 for r in train if r.get("binary_label") == "damaged")
    elig_ok = len(train) - elig_dmg
    imbalance_ratio = round(max(elig_dmg, elig_ok) / max(1, min(elig_dmg, elig_ok)), 2)

    summary = {
        "schema": "cvbox-dataset-summary-v4",
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "version": "4.0.0",
        "dedup_policy": m.get("dedup_policy"),
        "kpis": {
            "corpus_total": len(all_rows),
            "train_total": len(train),
            "val_total": len(val_v4),
            "test_v4_total": len(test_v4),
            "test_strict85_total": len(strict85),
            "real_wet_total": int(full_def["wet"]),
            "wet_growth_x": round(full_def["wet"] / 10.0, 1),
            "mild_total": int(sum(1 for r in all_rows if int(r.get("grade_level", -1)) == 1)),
            "abrasion_total": int(full_def["abrasion"]),
            "sources_count": len(sources_list),
        },
        "balance": {
            "train_eligible_total": len(train),
            "damaged": elig_dmg,
            "intact": elig_ok,
            "damaged_ratio": round(elig_dmg / max(1, len(train)), 4),
            "intact_ratio": round(elig_ok / max(1, len(train)), 4),
            "imbalance_ratio": imbalance_ratio,
            "minority_class": "完好负样本" if elig_ok < elig_dmg else "破损正样本",
            "recommended_oversample_factor": round(max(1.0, min(4.0, imbalance_ratio)), 2),
            "excluded_frozen_benchmark": 162,
            "excluded_duplicates": 272,
        },
        "sources": sources_list,
        "split_grades": split_grades,
        "defect_comparison": defect_comparison,
        "showcase": showcase_items,
        "strategy": [
            f"聚合 7 大开源与自建数据渠道（总库 {len(all_rows):,} 张独特实拍，较 v2.0 扩充 4.1×），彻底缓解少样本与标签偏斜。",
            f"真实箱子潮湿由 10 张扩充至 {full_def['wet']} 张（24.7×，跨 6 语种逐图视觉核验，其中 56% 非塌陷纯受潮），表面磨损由 62 张扩充至 {full_def['abrasion']} 张（6.4×），轻度破损由 45 张扩充至 {sum(1 for r in all_rows if r.get('grade_level') == 1)} 张（10.0×）。",
            "执行全量 SHA-256 + 8 向旋转翻转 dHash≤8 防泄漏隔离，严格冻结 historical strict-85 (85 张) 与扩容均衡独立集 test_v4 (384 张，每级≥67 张、真实受潮 52 正例)。",
            f"训练阶段启用四级逆频率采样 + 稀缺缺陷加权（wet {wet_boost}×、abrasion 1.25×、collapse 1.20×）与 5 模态物理浸润/阴影难负样本增强。",
        ],
    }
    OUT_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_SUMMARY} ({len(sources_list)} sources, {len(showcase_items)} showcase thumbs in {SHOWCASE_DIR})")


if __name__ == "__main__":
    main()
