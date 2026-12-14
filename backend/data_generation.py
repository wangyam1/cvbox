"""Ingest new parcel photos and generate reviewable multi-class + severity-grade annotations."""

from __future__ import annotations

import json
import logging
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from io import BytesIO
from threading import Lock
from typing import Annotated
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

from fastapi import APIRouter, Depends, File, HTTPException, Path, Response, UploadFile

from scripts.relabel_glm53 import (
    DEFECT_TYPES,
    ENDPOINT,
    MODEL,
    PROMPT_V2,
    PROMPT_VERSION,
    parse_v2_response,
)
from . import parcel_store
from .access import current_user, require_inspect
from .detector import ROOT
from .dual_engine import v2_models_ready
from .parcel_annotations import GENERATED_LABELS, HUMAN_LABELS
from .parcel_api import UPLOAD_COUNT, store_operation, validated_uploads
from .photo_review import read_json
from .segmentation import ENGINE, segment_batch

router = APIRouter(prefix="/api/data-generation", tags=["数据生成"], dependencies=[Depends(current_user)])
logger = logging.getLogger(__name__)
JOB_DIR = ROOT / "instance" / "data-generation"
JobID = Annotated[str, Path(pattern=r"^[a-f0-9]{32}$")]
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="parcel-generation")
_active: set[str] = set()
_lock = Lock()


def _save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def api_key():
    return (os.getenv("ZHIPU_LABEL_API_KEY") or os.getenv("ZHIPU_API_KEY") or "").strip()


def job_path(job_id):
    return JOB_DIR / (job_id + ".json")


def get_job(job_id):
    with _lock:
        job = read_json(job_path(job_id), None)
        if job is None:
            raise HTTPException(404, "找不到该数据生成批次。")
        if job["status"] in ("queued", "running") and job_id not in _active:
            job["status"] = "interrupted"
    return job


def write_job(job):
    with _lock:
        _save_json(job_path(job["id"]), job)


def can_export(decision):
    return bool(
        decision
        and (
            decision["label"] == "intact"
            or (decision["label"] == "damaged" and (decision.get("boxes") or decision.get("visual_level")))
        )
    )


def result_view(job):
    decisions = read_json(HUMAN_LABELS, {})
    return {
        **job,
        "items": [
            {**item, "reviewed": bool(decision), "exportable": can_export(decision)}
            for item in job["items"]
            for decision in [decisions.get(str(item["id"]))]
        ],
    }


def _annotate_jpeg_v2(jpeg: bytes, key: str) -> dict:
    """Call GLM-5.3-Flash v2 with 4-level severity + 7-class tri-state wet/collapse rubric & backoff."""
    import base64
    from urllib.error import HTTPError, URLError
    from urllib.request import Request, urlopen
    from PIL import Image, ImageOps

    with Image.open(BytesIO(jpeg)) as orig:
        im = ImageOps.exif_transpose(orig).convert("RGB")
    im.thumbnail((896, 896), Image.Resampling.LANCZOS)
    buf = BytesIO()
    im.save(buf, "JPEG", quality=85)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}},
                    {"type": "text", "text": PROMPT_V2},
                ],
            }
        ],
        "thinking": {"type": "enabled", "clear_thinking": True},
        "reasoning_effort": "low",
        "response_format": {"type": "json_object"},
        "max_tokens": 2048,
    }
    body = json.dumps(payload).encode("utf-8")
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    last_err = {"status": "error", "code": "unknown", "model": MODEL}
    for attempt in range(3):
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
                "types": parsed["present_types"],
                "model": MODEL,
                "prompt_version": PROMPT_VERSION,
                "request_id": data.get("id"),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000),
            }
        except HTTPError as err:
            code = ""
            try:
                code = str(json.loads(err.read().decode("utf-8", errors="replace")).get("error", {}).get("code", ""))
            except Exception:
                pass
            last_err = {"status": "error", "http": err.code, "code": code, "model": MODEL}
            if err.code == 429 or code in ("1302", "1305"):
                time.sleep((2 ** attempt) * 2.0 + random.uniform(0.5, 2.0))
                continue
            return last_err
        except (URLError, OSError, TimeoutError):
            last_err = {"status": "error", "code": "connection_or_file_error", "model": MODEL}
            time.sleep(2.0 + random.uniform(0.5, 1.5))
        except (ValueError, KeyError, TypeError, json.JSONDecodeError):
            last_err = {"status": "error", "code": "invalid_response", "model": MODEL}
    return last_err


def prelabel(image, key):
    time.sleep(random.uniform(0.4, 1.2))
    return _annotate_jpeg_v2(image["jpeg"], key)


def process_job(job, key):
    try:
        job["status"] = "running"
        write_job(job)
        items = {item["id"]: item for item in job["items"]}
        images = parcel_store.select_parcels(ids=list(items))
        batch = segment_batch(images)
        if batch:
            batch_engine = "cvbox-v2-dual-onnx-cpu" if v2_models_ready() else ENGINE
            job["batch_id"] = parcel_store.save_batch(batch, engine=batch_engine)
        for entry in batch:
            item = items[entry["parcel_id"]]
            item["local"] = entry["status"]
            item["local_error"] = entry["error"]
            if entry["result"]:
                item["local_grade"] = entry["result"]["grading"]
                item["local_ms"] = entry["result"]["model_ms"]
        for item in items.values():
            if item["local"] == "pending":
                item.update(local="error", local_error="找不到入库图片。", cloud="error")
        write_job(job)
        labels = read_json(GENERATED_LABELS, {})
        # Concurrency capped at 2 to prevent API 429 rate-limit bursts
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = {pool.submit(prelabel, image, key): items[image["id"]] for image in images}
            for future in as_completed(jobs):
                item = jobs[future]
                try:
                    outcome = future.result()
                except Exception:
                    logger.exception("Prelabeling failed for parcel %s", item["id"])
                    outcome = {"status": "error"}
                item["cloud"] = outcome["status"]
                if outcome["status"] == "labeled":
                    labels[str(item["id"])] = {**outcome, "filename": item["name"]}
                    _save_json(GENERATED_LABELS, labels)
                    defects = outcome.get("defects") or {}
                    item.update(
                        label=outcome["label"],
                        grade_level=outcome.get("grade_level"),
                        grade_name=outcome.get("grade_name"),
                        visual_level=outcome.get("visual_level"),
                        grade_confidence=outcome.get("grade_confidence"),
                        wet=defects.get("wet", "unknown"),
                        collapse=defects.get("collapse", "unknown"),
                        present_types=outcome.get("present_types", []),
                        evidence=outcome.get("evidence", ""),
                        boxes=len(outcome.get("boxes") or []),
                    )
                else:
                    code = outcome.get("code")
                    item["cloud_error"] = {
                        "1302": "智谱接口限流（并发触发 429），重试后仍未完成。",
                        "1305": "智谱模型访问繁忙（1305），请稍后重试。",
                        "connection_or_file_error": "智谱接口连接失败。",
                    }.get(code, "智谱预标失败，可转人工标注。")
                write_job(job)
        job["status"] = "done"
        write_job(job)
    except Exception:
        logger.exception("Data generation job %s failed", job["id"])
        job["status"] = "error"
        write_job(job)
    finally:
        with _lock:
            _active.discard(job["id"])


@router.get("")
def list_jobs():
    paths = sorted(JOB_DIR.glob("*.json"), key=lambda path: path.stat().st_mtime, reverse=True) if JOB_DIR.is_dir() else []
    return {
        "model": MODEL,
        "prompt_version": PROMPT_VERSION,
        "configured": bool(api_key()),
        "items": [result_view(get_job(path.stem)) for path in paths[:20]],
    }


@router.post("", status_code=202, dependencies=[Depends(require_inspect)])
def generate_data(images: Annotated[list[UploadFile], File(min_length=1, max_length=UPLOAD_COUNT)]):
    key = api_key()
    if not key:
        raise HTTPException(503, "请配置服务端智谱标注密钥后再提交。")
    accepted = validated_uploads(images)
    with store_operation():
        reserved = parcel_store.personal_test_hashes([item["sha256"] for item in accepted])
        if any(item["sha256"] in reserved for item in accepted):
            raise HTTPException(409, "批次含有自建测试集原图，请从测试图复核入口处理。")
        uploaded = parcel_store.add_parcels(accepted, source="数据生成导入")
    job = {
        "id": uuid4().hex,
        "status": "queued",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": MODEL,
        "prompt_version": PROMPT_VERSION,
        "local_engine": "cvbox-v2-dual-onnx-cpu" if v2_models_ready() else ENGINE,
        "batch_id": None,
        "items": [
            {"id": item["id"], "name": item["name"], "local": "pending", "cloud": "pending"}
            for item in uploaded
        ],
    }
    with _lock:
        JOB_DIR.mkdir(parents=True, exist_ok=True)
        _save_json(job_path(job["id"]), job)
        _active.add(job["id"])
    pending = result_view(job)
    _executor.submit(process_job, job, key)
    return pending


@router.get("/{job_id}")
def job_status(job_id: JobID):
    return result_view(get_job(job_id))


@router.get("/{job_id}/annotations")
def download_annotations(job_id: JobID):
    job = get_job(job_id)
    labels = read_json(GENERATED_LABELS, {})
    return {
        "model": job["model"],
        "prompt_version": job.get("prompt_version", PROMPT_VERSION),
        "coordinate_format": "xyxy_normalized_0_1000",
        "defect_classes": list(DEFECT_TYPES),
        "status": "machine_proposed",
        "items": [
            {"id": item["id"], "name": item["name"], "annotation": labels[str(item["id"])]}
            for item in job["items"]
            if str(item["id"]) in labels
        ],
    }


@router.get("/{job_id}/verified.zip")
def download_verified_data(job_id: JobID):
    """Export multi-class YOLO labels + 4-level severity grade manifest (no longer collapsing to single class!)."""
    job = get_job(job_id)
    decisions = read_json(HUMAN_LABELS, {})
    eligible = {
        item["id"]: decision
        for item in job["items"]
        if can_export(decision := decisions.get(str(item["id"])))
    }
    if not eligible:
        raise HTTPException(409, "本批次还没有可导出的人工确认样本。")
    with store_operation():
        images = parcel_store.select_parcels(ids=list(eligible))

    class_to_id = {name: idx for idx, name in enumerate(DEFECT_TYPES)}
    manifest_rows = []
    output = BytesIO()
    with ZipFile(output, mode="w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("classes.txt", "\n".join(DEFECT_TYPES) + "\n")
        for row in images:
            dec = eligible[row["id"]]
            boxes = []
            for box in dec.get("boxes") or []:
                x1, y1, x2, y2 = box["bbox"]
                btype = box.get("type", "tear")
                if btype == "crush":
                    btype = "collapse"
                cid = class_to_id.get(btype, 2)
                boxes.append(
                    f"{cid} {(x1 + x2) / 2000:.6f} {(y1 + y2) / 2000:.6f} "
                    f"{(x2 - x1) / 1000:.6f} {(y2 - y1) / 1000:.6f}"
                )
            archive.writestr(f"images/{row['id']}.jpg", row["jpeg"])
            archive.writestr(f"labels/{row['id']}.txt", "".join(line + "\n" for line in boxes))
            manifest_rows.append(
                {
                    "id": row["id"],
                    "image": f"images/{row['id']}.jpg",
                    "label": dec.get("label"),
                    "visual_level": dec.get("visual_level"),
                    "types": dec.get("types", []),
                    "boxes": len(boxes),
                }
            )
        archive.writestr("grades_manifest.json", json.dumps(manifest_rows, ensure_ascii=False, indent=2) + "\n")
    return Response(
        output.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="reviewed-{job_id}.zip"'},
    )
