"""Train upgraded YOLO11n-seg (416x416, parcel + damage) on Apple MPS / CPU and export ONNX.

Exports release candidate to models/cvbox-seg-v2-416.onnx (< 50 MB).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/seg-v2-416/data.yaml")
    parser.add_argument("--weights", type=Path, default=ROOT / "models/yolo11n-seg.pt")
    parser.add_argument("--epochs", type=int, default=55)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patience", type=int, default=18)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--out-onnx", type=Path, default=ROOT / "models/cvbox-seg-v2-416.onnx")
    args = parser.parse_args()

    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("MPLBACKEND", "Agg")

    run_name = "seg-v2-416-" + datetime.now().strftime("%Y%m%d-%H%M%S")
    started = perf_counter()
    model = YOLO(str(args.weights), task="segment")
    metrics = model.train(
        data=str(args.data.resolve()),
        device=args.device,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=2,
        amp=False,
        seed=42,
        patience=args.patience,
        optimizer="AdamW",
        lr0=0.002,
        lrf=0.05,
        cos_lr=True,
        mosaic=0.8,
        mixup=0.1,
        copy_paste=0.15,
        hsv_h=0.012,
        hsv_s=0.35,
        hsv_v=0.30,
        degrees=10.0,
        scale=0.35,
        fliplr=0.5,
        overlap_mask=True,
        mask_ratio=2,
        plots=False,
        project=str(ROOT / "runs"),
        name=run_name,
    )

    save_dir = Path(model.trainer.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.is_file():
        raise RuntimeError(f"Missing trained weights: {best_pt}")

    # Export clean FP32 ONNX for CPU Runtime (Mac + Intel i5)
    export_model = YOLO(str(best_pt), task="segment")
    exported = Path(export_model.export(format="onnx", imgsz=args.imgsz, opset=17, simplify=False, dynamic=False))
    args.out_onnx.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(exported, args.out_onnx)

    size_bytes = args.out_onnx.stat().st_size
    sha = hashlib.sha256(args.out_onnx.read_bytes()).hexdigest()
    report = {
        "schema": "cvbox-seg-v2-train",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "run_name": run_name,
        "device": args.device,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "elapsed_seconds": round(perf_counter() - started, 2),
        "box_map50": round(float(metrics.box.map50), 5),
        "box_map50_95": round(float(metrics.box.map), 5),
        "seg_map50": round(float(metrics.seg.map50), 5),
        "seg_map50_95": round(float(metrics.seg.map), 5),
        "best_pt": str(best_pt.relative_to(ROOT)),
        "onnx_path": str(args.out_onnx.resolve().relative_to(ROOT.resolve())),
        "onnx_bytes": size_bytes,
        "onnx_sha256": sha,
    }
    (save_dir / "train-v2-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
