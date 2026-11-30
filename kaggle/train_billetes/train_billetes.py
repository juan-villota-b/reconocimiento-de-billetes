"""Kaggle training script: YOLOv8n on the Colombian banknote detection dataset.

Run as a private Kaggle script kernel with:
  - dataset_sources: juandavid03/billetes-det-v1  (contains billetes_det_v1.zip)
  - enable_gpu: true, enable_internet: true

It unzips the dataset into /kaggle/working, trains at 640 px for 50 epochs on a
single Tesla T4, validates on val and test, exports ONNX (opset 17) and copies
every artifact to /kaggle/working/output.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
OUT = WORK / "output"
RUN_NAME = "billetes_yolov8n_e50"
EPOCHS = 50
SEED = 42
IMGSZ = 640
BATCH = 32
WORKERS = 4
DEVICE = "0"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    # 1) Dependencies (Kaggle already ships torch/CUDA and OpenCV).
    log("Installing ultralytics + ONNX export dependencies")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q",
         "ultralytics==8.4.220", "onnx", "onnxslim"],
        check=True,
    )
    import torch
    import ultralytics
    from ultralytics import YOLO

    log(f"ultralytics={ultralytics.__version__} torch={torch.__version__} "
        f"cuda={torch.version.cuda} available={torch.cuda.is_available()} "
        f"gpus={torch.cuda.device_count()}")

    # 2) Dataset: prefer the single-file zip payload (sequential read, fast).
    ds = WORK / "billetes_det_v1"
    if not (ds / "images" / "train").is_dir():
        payloads = sorted(INPUT.rglob("billetes_det_v1.zip.bin"))
        if payloads:
            import zipfile
            log(f"Extracting payload {payloads[0]} -> {ds}")
            t_extract = time.time()
            with zipfile.ZipFile(payloads[0]) as zf:
                zf.extractall(ds)
            log(f"Payload extracted in {time.time() - t_extract:.1f}s")
        else:
            # Fallback: use an already-extracted dataset directory.
            roots = [p.parent for p in INPUT.rglob("data.yaml")
                     if (p.parent / "images" / "train").is_dir()]
            if not roots:
                raise SystemExit(f"dataset not found under {INPUT}: {list(INPUT.iterdir())}")
            log(f"Copying extracted dataset {roots[0]} -> {ds}")
            shutil.copytree(roots[0], ds)
    data_yaml = WORK / "billetes_data.yaml"
    data_yaml.write_text(
        "path: /kaggle/working/billetes_det_v1\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: '100000'\n"
        "  1: '5000'\n"
        "  2: '50000'\n"
        "  3: '10000'\n"
        "  4: '2000'\n"
        "  5: '20000'\n"
    )
    for split in ("train", "val", "test"):
        n_img = len(list((ds / "images" / split).glob("*.jpg")))
        n_lbl = len(list((ds / "labels" / split).glob("*.txt")))
        log(f"{split}: {n_img} images / {n_lbl} labels")
        if n_img == 0 or n_img != n_lbl:
            raise SystemExit(f"dataset integrity failure in {split}")

    # 3) Train (transfer learning from COCO weights).
    model = YOLO("yolov8n.pt")
    t0 = time.time()
    model.train(
        data=str(data_yaml),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        device=DEVICE,
        workers=WORKERS,
        seed=SEED,
        deterministic=True,
        patience=EPOCHS,          # no early stop: fixed 50-epoch budget
        optimizer="auto",
        cos_lr=True,
        close_mosaic=10,
        cache="ram",
        project=str(WORK / "runs"),
        name=RUN_NAME,
        exist_ok=True,
        plots=True,
        verbose=True,
    )
    train_seconds = time.time() - t0
    run_dir = WORK / "runs" / RUN_NAME
    best = run_dir / "weights" / "best.pt"
    last = run_dir / "weights" / "last.pt"
    if not best.exists():
        raise SystemExit("best.pt not found after training")
    log(f"training finished in {train_seconds/60:.1f} min; best={best}")

    # 4) Validate the best checkpoint on val and test (no test used for model selection).
    def evaluate(split: str) -> dict:
        m = YOLO(str(best))
        r = m.val(
            data=str(data_yaml), split=split, imgsz=IMGSZ, batch=BATCH,
            device=DEVICE, plots=True, project=str(WORK / "eval"), name=split,
            exist_ok=True,
        )
        box = r.box
        names = r.names
        maps = [float(x) for x in box.maps]
        have_ap50 = hasattr(box, "ap50")
        return {
            "split": split,
            "class_names": [names[i] for i in range(len(names))],
            "map50_95": float(box.map),
            "map50": float(box.map50),
            "precision": float(box.mp),
            "recall": float(box.mr),
            "per_class_map50_95": dict(zip([names[i] for i in range(len(names))], maps)),
            "per_class_ap50": (
                dict(zip([names[i] for i in range(len(names))],
                         [float(x) for x in box.ap50])) if have_ap50 else {}
            ),
            "speed_ms_per_image": {k: float(v) for k, v in r.speed.items()},
            "save_dir": str(r.save_dir),
        }

    metrics = {"val": evaluate("val"), "test": evaluate("test")}
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # 5) Export ONNX (static shape, NMS outside the graph, matching deployment).
    log("Exporting ONNX (opset 17, simplify, fixed shape, nms=False)")
    exported = YOLO(str(best)).export(
        format="onnx", imgsz=IMGSZ, opset=17, simplify=True,
        dynamic=False, nms=False,
    )
    onnx_path = Path(str(exported))
    log(f"ONNX exported: {onnx_path} ({onnx_path.stat().st_size/1e6:.2f} MB)")

    # 6) Model summary.
    summary_model = YOLO(str(best)).model
    n_params = sum(p.numel() for p in summary_model.parameters())
    try:
        from ultralytics.utils.torch_utils import get_flops
        gflops = float(get_flops(summary_model, imgsz=IMGSZ))
    except Exception:
        gflops = None
    meta = {
        "run": RUN_NAME,
        "epochs": EPOCHS,
        "imgsz": IMGSZ,
        "batch": BATCH,
        "seed": SEED,
        "device": DEVICE,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "train_seconds": round(train_seconds, 1),
        "train_minutes": round(train_seconds / 60, 2),
        "params": int(n_params),
        "gflops": gflops,
        "best_pt_bytes": best.stat().st_size,
        "best_pt_sha256": sha256(best),
        "onnx_bytes": onnx_path.stat().st_size,
        "onnx_sha256": sha256(onnx_path),
    }
    (OUT / "train_meta.json").write_text(json.dumps(meta, indent=2))
    log(json.dumps(meta, indent=2))

    # 7) Copy deliverables and plots.
    shutil.copy2(best, OUT / "billetes_yolov8n_best.pt")
    shutil.copy2(last, OUT / "billetes_yolov8n_last.pt")
    shutil.copy2(onnx_path, OUT / "billetes_yolov8n.onnx")
    for name in (
        "results.csv", "args.yaml", "results.png", "confusion_matrix.png",
        "confusion_matrix_normalized.png", "PR_curve.png", "F1_curve.png",
        "P_curve.png", "R_curve.png", "labels.jpg", "train_batch0.jpg",
        "val_batch0_labels.jpg", "val_batch0_pred.jpg",
    ):
        src = run_dir / name
        if src.exists():
            shutil.copy2(src, OUT / name)
    for split in ("val", "test"):
        eval_dir = WORK / "eval" / split
        for p in eval_dir.glob("*.png"):
            shutil.copy2(p, OUT / f"{split}_{p.name}")
    shutil.copy2(data_yaml, OUT / "billetes_data.yaml")

    # 8) Keep the kernel output small: drop the working dataset copy and run dir.
    log("Cleaning working directory (dataset copy, runs, eval)")
    shutil.rmtree(ds, ignore_errors=True)
    shutil.rmtree(WORK / "runs", ignore_errors=True)
    shutil.rmtree(WORK / "eval", ignore_errors=True)

    log("output tree:")
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            log(f"  {p.relative_to(OUT)}  {p.stat().st_size/1e6:.2f} MB")
    log("DONE")


if __name__ == "__main__":
    main()
