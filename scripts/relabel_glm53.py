"""Upgraded resumable GLM-5.3-Flash structured annotator (cvbox-glm53-v2.0).

Annotates all three queues deduplicated by SHA-256:
  - Queue A: benchmark-v1 (506 images, fixing 214 missing grades & adding wet/collapse/7-class tri-state)
  - Queue B: damaged-pkg-v1 (334 real segmented parcel images)
  - Queue C: 8 non-manifest strict-85 personal test images & any remaining personal review photos

Saves incremental checkpoints to data/annotations-v2/glm53-v2-labels.json.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import random
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from dotenv import load_dotenv
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
ENDPOINT = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
MODEL = "glm-5.3-flash"
PROMPT_VERSION = "cvbox-glm53-v2.0"

DEFECT_TYPES = ("wet", "collapse", "tear", "hole", "corner", "open_seam", "abrasion")
TRI_STATES = ("present", "absent", "unknown")
CONF_LEVELS = ("high", "medium", "low")
LABELS = ("intact", "damaged", "uncertain", "out_of_scope")
GRADE_NAMES = {0: "完好", 1: "轻度", 2: "中度", 3: "重度", -1: "无法分级"}
LEVEL_TO_INT = {"none": 0, "minor": 1, "moderate": 2, "severe": 3, "unknown": -1, "uncertain": -1}
INT_TO_LEVEL = {0: "none", 1: "minor", 2: "moderate", 3: "severe", -1: "unknown"}

PROMPT_V2 = """你是快递瓦楞纸箱外观质检标注员。仅依据图中清晰可见的客观视觉证据进行标注，不要猜测背面或被遮挡区域，不要转录任何面单文字、地址、电话或单号。

请严格按以下标准输出单个 JSON 对象：
1. label:
   - "intact": 可见纸箱无明显破损（正常封箱胶带、面单、正常压痕折线、极轻微正常运输浮尘、或正常人为开箱盖不算破损）。
   - "damaged": 至少一处明确可见的实际破损、受潮或结构扁塌变形。
   - "uncertain": 有纸箱但画面模糊/过暗/严重遮挡导致无法判断。
   - "out_of_scope": 图中不是纸箱（例如软质塑料袋、信封、无关物体）。

2. grade_level (整数 0/1/2/3 或 -1):
   - 0 (完好): 无可见缺陷。
   - 1 (轻度): 局部表面擦磨、小范围浅表划伤或轻微边角磕碰，箱体整体形态完整、封闭性良好。
   - 2 (中度): 明显撕裂/裂口、局部压塌凹陷变形、局部穿孔、破损导致开缝、或成片明确可见受潮水渍。
   - 3 (重度): 严重整体变形或大面积扁塌、大面积破裂或大破洞、或封闭性明显丧失/因破损导致内件外露。
   - -1 (无法分级): 仅当 label 为 uncertain 或 out_of_scope，或因遮挡无法确认等级时使用。

3. defects (对象，必须包含全部 7 个键，每个键的值只能是 "present" / "absent" / "unknown"):
   - "wet" (箱子潮湿): 纸箱表面出现局部或成片深色浸湿变暗、水渍晕染、水痕或受潮软化起皱。须与均匀环境阴影、深色印刷图案、胶带反光区分；若光线/反光导致无法确定则填 "unknown"。
   - "collapse" (箱子扁塌/压塌): 纸箱整体或局部明显被压扁、塌陷、箱壁/棱边严重弯折凹陷失去规整形状。须与透视角度区分；若裁切遮挡无法确定则填 "unknown"。
   - "tear" (撕裂): 纸板表层或贯穿性撕开、裂口。
   - "hole" (穿孔): 纸箱表面被刺穿或破出明显孔洞/暗腔。
   - "corner" (边角破损): 纸箱角部或棱角明显磕破、卷角、塌角或开裂。
   - "open_seam" (破损开缝): 封口或接缝处因受压/撕裂出现异常张开缝隙。
   - "abrasion" (磨损): 表面明显擦伤、磨毛或表纸脱落。

4. 置信度与辅助字段:
   - grade_confidence: "high" | "medium" | "low"（处于两个等级边界或视线受限时填 "low"）
   - wet_confidence: "high" | "medium" | "low"
   - collapse_confidence: "high" | "medium" | "low"
   - visibility: "clear" | "partial" | "poor"
   - contents_exposed: "yes" | "no" | "unknown"
   - evidence: 一句简短中文描述各缺陷位置与分级依据（不超过80字，不转录图中文字）。

5. boxes (数组，最多12项):
   - 每处明确可见缺陷给一个紧贴缺陷区域的归一化框 {"bbox":[x1,y1,x2,y2],"type":"tear"}，坐标为整图 0~1000 整数（左上角为原点，x1<x2, y1<y2）。
   - type 必须属于 wet, collapse, tear, hole, corner, open_seam, abrasion。不要框正常面单、胶带、阴影或整箱（除非整箱大面积扁塌/受潮）。无缺陷时返回 []。

6. parcel_boxes (数组，最多6项):
   - 每只可见纸箱的外接框 [x1,y1,x2,y2]（0~1000整数）。无纸箱返回 []。

只返回合法 JSON，示例结构（勿照抄内容）：
{"label":"damaged","grade_level":2,"grade_confidence":"high","defects":{"wet":"absent","collapse":"present","tear":"present","hole":"absent","corner":"absent","open_seam":"absent","abrasion":"absent"},"wet_confidence":"high","collapse_confidence":"high","visibility":"clear","contents_exposed":"no","evidence":"箱体右上侧明显压塌凹陷并伴随一条撕裂口","boxes":[{"bbox":[420,180,760,520],"type":"collapse"}],"parcel_boxes":[[120,90,890,880]]}"""


def _parse_int_box(coords) -> list[int] | None:
    if not isinstance(coords, (list, tuple)) or len(coords) != 4:
        return None
    try:
        vals = [int(round(float(v))) for v in coords]
    except (TypeError, ValueError):
        return None
    x1, y1, x2, y2 = [max(0, min(1000, v)) for v in vals]
    if x1 >= x2 or y1 >= y2:
        return None
    return [x1, y1, x2, y2]


def parse_v2_response(text: str) -> dict:
    start = text.index("{")
    end = text.rindex("}") + 1
    raw = json.loads(text[start:end])

    label = str(raw.get("label", "")).strip().lower()
    if label not in LABELS:
        raise ValueError(f"Invalid label: {label}")

    raw_grade = raw.get("grade_level")
    if isinstance(raw_grade, str):
        raw_grade = LEVEL_TO_INT.get(raw_grade.strip().lower(), raw_grade)
    grade_level = int(raw_grade)
    if grade_level not in (-1, 0, 1, 2, 3):
        raise ValueError(f"Invalid grade_level: {grade_level}")

    defects_raw = raw.get("defects")
    if not isinstance(defects_raw, dict):
        raise ValueError("Missing defects dict")
    defects = {}
    for k in DEFECT_TYPES:
        val = str(defects_raw.get(k, "unknown")).strip().lower()
        if val not in TRI_STATES:
            val = "unknown"
        defects[k] = val

    # Normalize semantic consistency without fabricating absent vs unknown
    if label == "intact":
        grade_level = 0
        for k in DEFECT_TYPES:
            if defects[k] == "present":
                defects[k] = "absent"
    elif label in ("uncertain", "out_of_scope"):
        grade_level = -1
        for k in DEFECT_TYPES:
            defects[k] = "unknown"
    elif label == "damaged" and grade_level == 0:
        grade_level = 1

    grade_conf = str(raw.get("grade_confidence", "medium")).strip().lower()
    if grade_conf not in CONF_LEVELS:
        grade_conf = "medium"
    wet_conf = str(raw.get("wet_confidence", "medium")).strip().lower()
    if wet_conf not in CONF_LEVELS:
        wet_conf = "medium"
    col_conf = str(raw.get("collapse_confidence", "medium")).strip().lower()
    if col_conf not in CONF_LEVELS:
        col_conf = "medium"
    visibility = str(raw.get("visibility", "clear")).strip().lower()
    if visibility not in ("clear", "partial", "poor"):
        visibility = "clear"
    exposed = str(raw.get("contents_exposed", "unknown")).strip().lower()
    if exposed not in ("yes", "no", "unknown"):
        exposed = "unknown"

    evidence = str(raw.get("evidence", "")).strip()[:220] or "依据可见外观判定"

    boxes = []
    if label == "damaged":
        for item in (raw.get("boxes") or [])[:12]:
            if not isinstance(item, dict):
                continue
            coords = _parse_int_box(item.get("bbox"))
            btype = str(item.get("type", "")).strip().lower()
            if btype == "crush":
                btype = "collapse"
            if coords and btype in DEFECT_TYPES:
                boxes.append({"bbox": coords, "type": btype})
                defects[btype] = "present"

    parcel_boxes = []
    for rect in (raw.get("parcel_boxes") or [])[:6]:
        coords = _parse_int_box(rect)
        if coords:
            parcel_boxes.append(coords)

    present_types = [k for k in DEFECT_TYPES if defects[k] == "present"]
    return {
        "label": label,
        "grade_level": grade_level,
        "visual_level": INT_TO_LEVEL[grade_level],
        "grade_name": GRADE_NAMES[grade_level],
        "grade_confidence": grade_conf,
        "defects": defects,
        "present_types": present_types,
        "wet_confidence": wet_conf,
        "collapse_confidence": col_conf,
        "visibility": visibility,
        "contents_exposed": exposed,
        "evidence": evidence,
        "boxes": boxes,
        "parcel_boxes": parcel_boxes,
    }


def encode_image_b64(path: Path, max_side: int = 896) -> str:
    with Image.open(path) as orig:
        im = ImageOps.exif_transpose(orig).convert("RGB")
    im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def call_glm53(image_path: Path, api_key: str, max_retries: int = 4) -> dict:
    encoded = encode_image_b64(image_path)
    payload = {
        "model": MODEL,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}},
                {"type": "text", "text": PROMPT_V2},
            ],
        }],
        "thinking": {"type": "enabled", "clear_thinking": True},
        "reasoning_effort": "low",
        "response_format": {"type": "json_object"},
        "max_tokens": 2048,
    }
    body = json.dumps(payload).encode("utf-8")
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    last_err = {"status": "error", "code": "unknown"}
    for attempt in range(max_retries):
        t0 = time.perf_counter()
        try:
            req = Request(ENDPOINT, body, headers, method="POST")
            with urlopen(req, timeout=55) as resp:
                data = json.load(resp)
            content = data["choices"][0]["message"]["content"]
            parsed = parse_v2_response(content)
            return {
                "status": "labeled",
                **parsed,
                "model": MODEL,
                "prompt_version": PROMPT_VERSION,
                "request_id": data.get("id"),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000),
                "labeled_at": datetime.now(timezone.utc).isoformat(),
            }
        except HTTPError as err:
            code = ""
            msg = ""
            try:
                pe = json.loads(err.read().decode("utf-8", errors="replace")).get("error", {})
                code = str(pe.get("code", ""))
                msg = str(pe.get("message", ""))[:160]
            except Exception:
                pass
            last_err = {"status": "error", "http": err.code, "code": code, "message": msg, "model": MODEL}
            if err.code in (401, 403) or code == "1113":
                return last_err
            if err.code == 429 or code in ("1302", "1305") or err.code >= 500:
                time.sleep(min(20.0, (2 ** attempt) * 1.5 + random.uniform(0.5, 2.0)))
                continue
            return last_err
        except (URLError, OSError, TimeoutError) as err:
            last_err = {"status": "error", "code": "network_error", "message": str(err)[:120], "model": MODEL}
            time.sleep(min(15.0, (2 ** attempt) * 1.5 + random.uniform(0.3, 1.5)))
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as err:
            last_err = {"status": "error", "code": "parse_error", "message": str(err)[:160], "model": MODEL}
            time.sleep(1.0 + random.uniform(0.2, 0.8))
    return last_err


def build_queues() -> list[dict]:
    """Build SHA-256 deduplicated queue across benchmark-v1, strict-85 extras, and damaged-pkg-v1."""
    items_by_sha: dict[str, dict] = {}

    # 1. benchmark-v1 (506 records)
    bv1_imgs = {}
    for sp in ("train", "val", "test"):
        for p in (ROOT / "data/benchmark-v1/images" / sp).glob("*"):
            if p.is_file():
                bv1_imgs[p.name.split("-", 1)[0]] = p

    bv1 = json.loads((ROOT / "data/benchmark-v1/manifest.json").read_text(encoding="utf-8"))
    for rec in bv1["records"]:
        sha = rec["sha256"]
        p = bv1_imgs.get(sha[:16])
        if not p or not p.is_file():
            continue
        queues = []
        if rec.get("visual_level") is None:
            queues.append("A_bv1_missing_grade")
        if any(s.startswith("test-photos") for s in (rec.get("sources") or [])):
            queues.append("C_personal_rescan")
        if not queues:
            queues.append("A_bv1_full_schema")
        items_by_sha[sha] = {
            "sha256": sha,
            "path": str(p.relative_to(ROOT)),
            "dataset": (rec.get("sources") or ["benchmark-v1"])[0],
            "split": rec.get("split"),
            "queues": queues,
            "priority": 0 if rec.get("split") in ("val", "test") or rec.get("visual_level") is None else 1,
        }

    # 2. 8 non-manifest strict-85 personal images & any remaining personal review images
    tp_sha_map = {}
    for folder in ("test-photos", "test-photos02", "test-photos03"):
        d = ROOT / "design-photos" / folder
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                sha = hashlib.sha256(p.read_bytes()).hexdigest()
                tp_sha_map[sha] = (folder, p)

    hl_path = ROOT / "design-photos/test-photos-review/human-labels.json"
    if hl_path.is_file():
        hl = json.loads(hl_path.read_text(encoding="utf-8"))
        for sha in hl:
            if sha not in items_by_sha and sha in tp_sha_map:
                folder, p = tp_sha_map[sha]
                items_by_sha[sha] = {
                    "sha256": sha,
                    "path": str(p.relative_to(ROOT)),
                    "dataset": folder,
                    "split": "personal_extra",
                    "queues": ["C_personal_rescan"],
                    "priority": 0,
                }

    # 3. damaged-pkg-v1 (334 records)
    dp_dir = ROOT / "data/damaged-pkg-v1"
    dp = json.loads((dp_dir / "source-index.json").read_text(encoding="utf-8"))
    for rec in dp:
        sha = rec["sha256"]
        p = dp_dir / rec["image"]
        if not p.is_file():
            continue
        if sha in items_by_sha:
            if "B_damaged_pkg" not in items_by_sha[sha]["queues"]:
                items_by_sha[sha]["queues"].append("B_damaged_pkg")
        else:
            items_by_sha[sha] = {
                "sha256": sha,
                "path": str(p.relative_to(ROOT)),
                "dataset": "damaged-pkg-v1",
                "split": rec.get("original_split"),
                "queues": ["B_damaged_pkg"],
                "priority": 1,
            }

    ordered = sorted(items_by_sha.values(), key=lambda x: (x["priority"], x["dataset"], x["sha256"]))
    return ordered


def save_atomic(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", type=Path, default=ROOT / "data/annotations-v2/glm53-v2-labels.json")
    parser.add_argument("--retry-errors", action="store_true")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    api_key = (os.getenv("ZHIPU_LABEL_API_KEY") or os.getenv("ZHIPU_API_KEY") or "").strip()
    if not api_key:
        raise SystemExit("Missing ZHIPU_LABEL_API_KEY / ZHIPU_API_KEY in .env")

    queue = build_queues()
    state = json.loads(args.out.read_text(encoding="utf-8")) if args.out.is_file() else {}
    pending = [
        item for item in queue
        if state.get(item["sha256"], {}).get("status") != "labeled"
        and (args.retry_errors or item["sha256"] not in state)
    ]
    if args.limit is not None:
        pending = pending[: args.limit]

    print(f"Total unique images: {len(queue)} | Already labeled: {sum(1 for v in state.values() if v.get('status')=='labeled')} | Pending: {len(pending)}", flush=True)
    if not pending:
        return

    lock = threading.Lock()
    done = 0
    started = time.perf_counter()

    def worker(item: dict):
        res = call_glm53(ROOT / item["path"], api_key)
        return item, {**res, "path": item["path"], "dataset": item["dataset"], "split": item["split"], "queues": item["queues"]}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(worker, item) for item in pending]
        for fut in as_completed(futures):
            item, record = fut.result()
            with lock:
                state[item["sha256"]] = record
                done += 1
                if done % 10 == 0 or done == len(pending):
                    save_atomic(args.out, state)
                if done % 25 == 0 or done == len(pending):
                    elapsed = time.perf_counter() - started
                    ok = sum(1 for v in state.values() if v.get("status") == "labeled")
                    errs = sum(1 for v in state.values() if v.get("status") != "labeled")
                    wet_p = sum(1 for v in state.values() if (v.get("defects") or {}).get("wet") == "present")
                    col_p = sum(1 for v in state.values() if (v.get("defects") or {}).get("collapse") == "present")
                    print(
                        f"[{done}/{len(pending)}] {elapsed:.1f}s | ok={ok} err={errs} | wet+={wet_p} collapse+={col_p}",
                        flush=True,
                    )

    save_atomic(args.out, state)
    grades = Counter(v.get("grade_level") for v in state.values() if v.get("status") == "labeled")
    print("FINAL grades:", dict(grades), flush=True)


if __name__ == "__main__":
    main()
