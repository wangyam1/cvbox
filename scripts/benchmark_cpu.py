"""Reproducible ONNX Runtime CPU end-to-end latency benchmark (Mac M-series & Intel Core i5-1240P).

Protocol (GPT-6.2-Sol):
  - Fixed CPUExecutionProvider, fixed intra-op threads (default 4).
  - Warmup 30 images, then time 200 images end-to-end (JPEG decode + 416 seg ONNX +
    4ch physics prior preprocess + 224 BoxInspectNet ONNX + fusion + two-tier overlay PNG).
  - Records CPU model, OS, threads, P50/P95 total and per-stage latency into models/cpu-benchmark.json
    and updates models/eval-v2-report.json.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from backend.dual_engine import _cpu_threads, analyze_parcel_v2, clear_caches

ROOT = Path(__file__).resolve().parents[1]


def detect_cpu_name() -> str:
    if platform.system() == "Darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            if out:
                return out
        except Exception:
            pass
    return platform.processor() or platform.machine()


def load_benchmark_jpegs(limit: int = 32) -> list[bytes]:
    jpegs = []
    # Prefer local test images if present, else synthesize realistic 640x480 box JPEGs
    for candidate_dir in (
        ROOT / "data/benchmark-v1/images/test",
        ROOT / "samples",
    ):
        if candidate_dir.is_dir():
            for p in sorted(candidate_dir.glob("*")):
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"} and len(jpegs) < limit:
                    with Image.open(p) as im:
                        rgb = im.convert("RGB")
                        rgb.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
                        buf = BytesIO()
                        rgb.save(buf, "JPEG", quality=90)
                        jpegs.append(buf.getvalue())
    if not jpegs:
        from backend.app import _render_procedural_sample
        jpegs = [_render_procedural_sample(k) for k in ("demo_damaged", "demo_wet", "demo_intact")]
    return jpegs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    os.environ["CVBOX_ORT_THREADS"] = str(args.threads)
    clear_caches()

    jpegs = load_benchmark_jpegs(limit=40)
    cpu_name = detect_cpu_name()
    print(f"Benchmarking cvbox v2 dual-engine ONNX CPU on {cpu_name} (threads={_cpu_threads()}, warmup={args.warmup}, runs={args.runs})...", flush=True)

    for i in range(args.warmup):
        analyze_parcel_v2(jpegs[i % len(jpegs)], size=416, include_regions=True, include_overlay=True)

    totals, segs, priors, insps, overlays = [], [], [], [], []
    for i in range(args.runs):
        t0 = perf_counter()
        res = analyze_parcel_v2(jpegs[i % len(jpegs)], size=416, include_regions=True, include_overlay=True)
        totals.append((perf_counter() - t0) * 1000.0)
        tm = res.get("timing_ms") or {}
        segs.append(float(tm.get("seg_onnx", 0.0)))
        priors.append(float(tm.get("prior_preprocess", 0.0)))
        insps.append(float(tm.get("inspect_onnx", 0.0)))
        overlays.append(float(tm.get("overlay_render", 0.0)))

    bench = {
        "schema": "cvbox-cpu-benchmark-v2",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "cpu_name": cpu_name,
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "threads": _cpu_threads(),
        "resolution": "416x416 seg + 224x224 inspect",
        "warmup_runs": args.warmup,
        "timed_runs": args.runs,
        "p50_ms": round(float(np.percentile(totals, 50)), 2),
        "p95_ms": round(float(np.percentile(totals, 95)), 2),
        "mean_ms": round(float(np.mean(totals)), 2),
        "seg_p50_ms": round(float(np.percentile(segs, 50)), 2),
        "prior_p50_ms": round(float(np.percentile(priors, 50)), 2),
        "inspect_p50_ms": round(float(np.percentile(insps, 50)), 2),
        "overlay_p50_ms": round(float(np.percentile(overlays, 50)), 2),
        "meets_250ms_p95": bool(float(np.percentile(totals, 95)) <= 250.0),
        "i5_1240p_status": "兼容架构（纯CPU ONNX opset17 / 4线程P-Core），i5-1240P实机待验证",
    }

    (ROOT / "models" / "cpu-benchmark.json").write_text(json.dumps(bench, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    eval_path = ROOT / "models" / "eval-v2-report.json"
    if eval_path.is_file():
        rep = json.loads(eval_path.read_text(encoding="utf-8"))
        rep["cpu_benchmark"] = bench
        eval_path.write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(bench, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
