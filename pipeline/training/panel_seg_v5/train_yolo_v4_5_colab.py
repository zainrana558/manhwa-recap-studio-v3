"""
Autonomous Colab T4 GPU Training + ONNX Export + Dual-Domain Val for Hybrid YOLO11n-Seg v4.5
Pulls dataset + v3 checkpoint at datacenter speed via rclone and pushes v4.5 outputs back to Drive.
"""

import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

RCLONE_CFG = "/content/rclone.conf"
assert os.path.exists(RCLONE_CFG), f"Missing {RCLONE_CFG}"

if shutil.which("rclone") is None:
    print("=== Installing rclone ===", flush=True)
    subprocess.run(["apt-get", "update", "-qq"], check=True)
    subprocess.run(["apt-get", "install", "-y", "-qq", "rclone"], check=True)

print("=== Installing Ultralytics + ONNX tools ===", flush=True)
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "ultralytics>=8.3.0", "onnx", "onnxslim", "onnxruntime-gpu"],
    check=True,
)

import torch
import onnxruntime as ort
from ultralytics import YOLO

assert torch.cuda.is_available(), "FATAL: CUDA GPU is not available!"
print(
    f"GPU Ready: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB",
    flush=True,
)

STAGE_DIR = Path("/content/stage_v4_5")
STAGE_DIR.mkdir(parents=True, exist_ok=True)
ZIP_PATH = STAGE_DIR / "yolo_seg_hybrid_v4_5.zip"
V3_PT_PATH = STAGE_DIR / "v3_best.pt"

if not ZIP_PATH.exists():
    print("Pulling yolo_seg_hybrid_v4_5.zip from Drive via rclone...", flush=True)
    subprocess.run(
        ["rclone", "--config", RCLONE_CFG, "copyto", "gdrive:yolo_training/yolo_seg_hybrid_v4_5.zip", str(ZIP_PATH)],
        check=True,
    )
if not V3_PT_PATH.exists():
    print("Pulling v3 best.pt from Drive via rclone...", flush=True)
    subprocess.run(
        ["rclone", "--config", RCLONE_CFG, "copyto", "gdrive:models/phase3_yolo11n_seg_v3/best.pt", str(V3_PT_PATH)],
        check=True,
    )

WORK_DIR = Path("/content/yolo_seg_hybrid_v4_5")
LOCAL_OUT = Path("/content/out_v4_5")
LOCAL_OUT.mkdir(parents=True, exist_ok=True)

DS_ROOT = WORK_DIR / "hybrid_v4_5_ready"
if not (DS_ROOT / "images" / "train").exists():
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Unzipping {ZIP_PATH} ({ZIP_PATH.stat().st_size / 1e6:.1f} MB)...", flush=True)
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(WORK_DIR)
    if not (DS_ROOT / "images").exists():
        DS_ROOT = WORK_DIR

DATA_YAML = DS_ROOT / "data.yaml"
DATA_YAML.write_text(
    f"path: {DS_ROOT}\ntrain: images/train\nval: images/val\nnames:\n  0: panel\n",
    encoding="utf-8",
)

n_train = len(list((DS_ROOT / "images" / "train").glob("*")))
n_val = len(list((DS_ROOT / "images" / "val").glob("*")))
print(f"Dataset ready at {DS_ROOT}: train={n_train}, val={n_val}", flush=True)
print(f"Starting checkpoint: {V3_PT_PATH}", flush=True)

# Gentle Hybrid Fine-Tune from v3 best.pt on T4 GPU
t0 = time.time()
model = YOLO(str(V3_PT_PATH))

def on_fit_epoch_end(trainer):
    ep = trainer.epoch + 1
    tot = trainer.epochs
    m = trainer.metrics or {}
    box_map = m.get("metrics/mAP50(B)", 0.0)
    seg_map = m.get("metrics/mAP50(M)", 0.0)
    seg_map95 = m.get("metrics/mAP50-95(M)", 0.0)
    elapsed = (time.time() - t0) / 60.0
    print(
        f"[EPOCH {ep:02d}/{tot}] {elapsed:.1f}m | Box mAP50={box_map:.4f} | Mask mAP50={seg_map:.4f} | Mask mAP50-95={seg_map95:.4f}",
        flush=True,
    )

model.add_callback("on_fit_epoch_end", on_fit_epoch_end)

model.train(
    data=str(DATA_YAML),
    device=0,
    epochs=45,
    imgsz=640,
    batch=16,
    patience=12,
    optimizer="AdamW",
    lr0=0.0006,
    lrf=0.01,
    warmup_epochs=3.0,
    cos_lr=True,
    mosaic=0.20,
    close_mosaic=10,
    fliplr=0.5,
    flipud=0.0,
    degrees=0.0,
    scale=0.30,
    hsv_h=0.015,
    hsv_s=0.35,
    hsv_v=0.30,
    overlap_mask=False,
    project="/content/runs_v4_5",
    name="yolo11n_panel_seg_v4_5",
    exist_ok=True,
    workers=2,
    verbose=False,
)

BEST_PT = Path("/content/runs_v4_5/yolo11n_panel_seg_v4_5/weights/best.pt")
assert BEST_PT.exists(), f"Missing best.pt at {BEST_PT}"
print(f"Training completed in {(time.time() - t0)/60:.2f} min! Best checkpoint: {BEST_PT}", flush=True)

# Export exact drop-in ONNX ([1,3,640,640] -> output0 [1,37,8400], output1 [1,32,160,160])
best_model = YOLO(str(BEST_PT))
exported_path = Path(
    best_model.export(
        format="onnx",
        imgsz=640,
        dynamic=False,
        simplify=True,
        opset=17,
    )
)

V45_ONNX_LOCAL = LOCAL_OUT / "yolo11n_manhwa_panel_seg_v4_5_640.onnx"
V45_PT_LOCAL = LOCAL_OUT / "yolo11n_manhwa_panel_seg_v4_5_640.pt"
shutil.copy2(exported_path, V45_ONNX_LOCAL)
shutil.copy2(BEST_PT, V45_PT_LOCAL)
if Path("/content/runs_v4_5/yolo11n_panel_seg_v4_5/results.csv").exists():
    shutil.copy2("/content/runs_v4_5/yolo11n_panel_seg_v4_5/results.csv", LOCAL_OUT / "results.csv")

sess = ort.InferenceSession(str(V45_ONNX_LOCAL), providers=["CPUExecutionProvider"])
print("v4.5 Inputs :", [(i.name, i.shape, i.type) for i in sess.get_inputs()], flush=True)
print("v4.5 Outputs:", [(o.name, o.shape, o.type) for o in sess.get_outputs()], flush=True)

# Dual-Domain Val A/B Check on Colab
def make_subset_yaml(prefix: str, name: str) -> Path:
    sub_dir = WORK_DIR / f"val_subset_{name}"
    if sub_dir.exists():
        shutil.rmtree(sub_dir)
    (sub_dir / "images" / "val").mkdir(parents=True)
    (sub_dir / "labels" / "val").mkdir(parents=True)
    n = 0
    for im_p in sorted((DS_ROOT / "images" / "val").glob(f"{prefix}*")):
        lb_p = DS_ROOT / "labels" / "val" / f"{im_p.stem}.txt"
        if lb_p.exists():
            os.symlink(im_p, sub_dir / "images" / "val" / im_p.name)
            os.symlink(lb_p, sub_dir / "labels" / "val" / lb_p.name)
            n += 1
    yp = sub_dir / "data.yaml"
    yp.write_text(f"path: {sub_dir}\ntrain: images/val\nval: images/val\nnames:\n  0: panel\n")
    print(f"Subset {name}: {n} val images", flush=True)
    return yp

y_real = make_subset_yaml("v3real_", "real_webtoon")
y_mc = make_subset_yaml("v4mc_", "multichannel_recap")

m_v45 = YOLO(str(BEST_PT))
m_v3 = YOLO(str(V3_PT_PATH))

def eval_pair(yaml_p):
    r3 = m_v3.val(data=str(yaml_p), imgsz=640, split="val", device=0, verbose=False)
    r45 = m_v45.val(data=str(yaml_p), imgsz=640, split="val", device=0, verbose=False)
    return {
        "v3": {
            "box_mAP50": round(float(r3.box.map50), 4),
            "box_mAP50_95": round(float(r3.box.map), 4),
            "mask_mAP50": round(float(r3.seg.map50), 4),
            "mask_mAP50_95": round(float(r3.seg.map), 4),
        },
        "v4_5": {
            "box_mAP50": round(float(r45.box.map50), 4),
            "box_mAP50_95": round(float(r45.box.map), 4),
            "mask_mAP50": round(float(r45.seg.map50), 4),
            "mask_mAP50_95": round(float(r45.seg.map), 4),
        },
    }

report = {
    "combined_val": eval_pair(DATA_YAML),
    "real_webtoon_val": eval_pair(y_real),
    "multichannel_recap_val": eval_pair(y_mc),
}

for split_name, res in report.items():
    print(f"\n=== {split_name.upper()} ===", flush=True)
    for k in res["v3"]:
        a, b = res["v3"][k], res["v4_5"][k]
        print(f"  {k:<16}: v3={a:.4f} | v4.5={b:.4f} ({b - a:+.4f})", flush=True)

(LOCAL_OUT / "ab_test_v3_vs_v4_5_colab.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

print("\nSyncing output_v4_5 to Google Drive via rclone...", flush=True)
subprocess.run(
    ["rclone", "--config", RCLONE_CFG, "copy", str(LOCAL_OUT), "gdrive:yolo_training/output_v4_5"],
    check=True,
)
print("YOLO_V4_5_TRAINING_COMPLETE", flush=True)
