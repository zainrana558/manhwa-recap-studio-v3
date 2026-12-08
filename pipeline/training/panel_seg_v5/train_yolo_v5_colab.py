"""
Train YOLO11n-Seg v5 on Colab T4 GPU:
- Starting checkpoint: Hybrid v4.5 best.pt (preserves 0.9396 real + 0.9209 multi-channel recap)
- Dataset mix:
    1) 100% Hybrid v4.5 (3,654 real webtoon + 1,065 multi-channel recap train)
    2) 2x oversampled Pro Super-Teacher hard tiles (Qwen3-VL-8B + SAM 2.1 Large + Comic-Text-Segmenter)
       covering slanted diagonal gutters, dark-mode horror fades (Pigpen/Sweet Home), and bleeding action (ORV/NM)
- Evaluates v3 vs v4.5 vs v5 across ALL 3 validation domains (real_webtoon, multichannel_recap, super_teacher_hard)
- Exports drop-in yolo11n_manhwa_panel_seg_v5_640.onnx and syncs to gdrive:yolo_training/output_v5/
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
    subprocess.run(["apt-get", "update", "-qq"], check=True)
    subprocess.run(["apt-get", "install", "-y", "-qq", "rclone"], check=True)

subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "ultralytics>=8.3.0", "onnx", "onnxslim", "onnxruntime-gpu"],
    check=True,
)

import cv2
import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO

assert torch.cuda.is_available(), "FATAL: CUDA GPU required!"
print(f"GPU Ready: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB", flush=True)

STAGE = Path("/content/stage_v5")
STAGE.mkdir(parents=True, exist_ok=True)
V45_ZIP = STAGE / "yolo_seg_hybrid_v4_5.zip"
TEACHER_ZIP = Path("/content/v5_super_teacher/v5_super_teacher_labels.zip")
V45_PT = STAGE / "v4_5_best.pt"
V3_PT = STAGE / "v3_best.pt"

if not V45_ZIP.exists():
    print("Pulling yolo_seg_hybrid_v4_5.zip from Drive...", flush=True)
    subprocess.run(["rclone", "--config", RCLONE_CFG, "copyto", "gdrive:yolo_training/yolo_seg_hybrid_v4_5.zip", str(V45_ZIP)], check=True)
if not TEACHER_ZIP.exists():
    TEACHER_ZIP = STAGE / "v5_super_teacher_labels.zip"
    if not TEACHER_ZIP.exists():
        print("Pulling v5_super_teacher_labels.zip from Drive...", flush=True)
        subprocess.run(["rclone", "--config", RCLONE_CFG, "copyto", "gdrive:yolo_training/v5_super_teacher_labels.zip", str(TEACHER_ZIP)], check=True)
if not V45_PT.exists():
    print("Pulling v4.5 best.pt from Drive...", flush=True)
    subprocess.run(["rclone", "--config", RCLONE_CFG, "copyto", "gdrive:yolo_training/output_v4_5/yolo11n_manhwa_panel_seg_v4_5_640.pt", str(V45_PT)], check=True)
if not V3_PT.exists():
    print("Pulling v3 best.pt from Drive...", flush=True)
    subprocess.run(["rclone", "--config", RCLONE_CFG, "copyto", "gdrive:models/phase3_yolo11n_seg_v3/best.pt", str(V3_PT)], check=True)

DS_V5 = Path("/content/yolo_seg_v5_merged")
if DS_V5.exists():
    shutil.rmtree(DS_V5)
for sp in ("train", "val"):
    (DS_V5 / "images" / sp).mkdir(parents=True)
    (DS_V5 / "labels" / sp).mkdir(parents=True)

# 1. Extract Hybrid v4.5 base
BASE_DIR = STAGE / "base_v4_5"
if not (BASE_DIR / "hybrid_v4_5_ready" / "images").exists():
    if BASE_DIR.exists():
        shutil.rmtree(BASE_DIR)
    with zipfile.ZipFile(V45_ZIP) as zf:
        zf.extractall(BASE_DIR)
BASE_ROOT = BASE_DIR / "hybrid_v4_5_ready" if (BASE_DIR / "hybrid_v4_5_ready" / "images").exists() else BASE_DIR

# 2. Extract Super-Teacher v5 hard tiles & apply QA pixel filter
#    (removes any solid-color dark gutter strips & tiny standalone bubble ovals caught in visual QA!)
TCH_DIR = STAGE / "teacher_v5"
if TCH_DIR.exists():
    shutil.rmtree(TCH_DIR)
with zipfile.ZipFile(TEACHER_ZIP) as zf:
    zf.extractall(TCH_DIR)

def clean_teacher_labels(root: Path):
    dropped_solid = 0
    dropped_bub = 0
    kept = 0
    for sp in ("train", "val"):
        for lb_p in sorted((root / "labels" / sp).glob("*.txt")):
            im_p = root / "images" / sp / f"{lb_p.stem}.jpg"
            if not im_p.exists():
                continue
            gray = cv2.imread(str(im_p), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            H, W = gray.shape[:2]
            good_lines = []
            for raw in lb_p.read_text(encoding="utf-8").splitlines():
                parts = raw.strip().split()
                if len(parts) < 7:
                    continue
                coords = np.array([float(x) for x in parts[1:]], dtype=np.float32).reshape(-1, 2)
                pts = np.stack([coords[:, 0] * W, coords[:, 1] * H], axis=1).astype(np.int32)
                x1, y1 = max(0, int(pts[:, 0].min())), max(0, int(pts[:, 1].min()))
                x2, y2 = min(W, int(pts[:, 0].max())), min(H, int(pts[:, 1].max()))
                bw, bh = x2 - x1, y2 - y1
                if bw < 60 or bh < 60:
                    continue
                mask = np.zeros((bh, bw), dtype=np.uint8)
                cv2.fillPoly(mask, [pts - np.array([x1, y1])], 1)
                pix = gray[y1:y2, x1:x2][mask == 1]
                if pix.size < 2000:
                    continue
                # Filter 1: Solid dark/light gutter void (zero real artwork texture)
                if float(np.std(pix)) < 15.0:
                    dropped_solid += 1
                    continue
                # Filter 2: Tiny standalone speech bubble oval sitting in uniform void
                if bh < 230 and bw < 430 and float(np.mean(pix > 225)) > 0.55:
                    dropped_bub += 1
                    continue
                good_lines.append(raw.strip())
                kept += 1
            if good_lines:
                lb_p.write_text("\n".join(good_lines) + "\n", encoding="utf-8")
            else:
                lb_p.unlink()
    print(f"Super-Teacher QA Pixel Filter: kept={kept}, dropped_solid_gutters={dropped_solid}, dropped_tiny_bubbles={dropped_bub}", flush=True)

clean_teacher_labels(TCH_DIR)

def link_split(src_root: Path, split: str, prefix: str = "", repeat: int = 1):
    n = 0
    for im_p in sorted((src_root / "images" / split).glob("*.*")):
        lb_p = src_root / "labels" / split / f"{im_p.stem}.txt"
        if not lb_p.exists() or lb_p.stat().st_size == 0:
            continue
        for rep in range(repeat):
            tag = f"{prefix}r{rep}_" if repeat > 1 else prefix
            dst_im = DS_V5 / "images" / split / f"{tag}{im_p.name}"
            dst_lb = DS_V5 / "labels" / split / f"{tag}{im_p.stem}.txt"
            if not dst_im.exists():
                os.symlink(im_p.resolve(), dst_im)
                os.symlink(lb_p.resolve(), dst_lb)
                n += 1
    return n

n_base_tr = link_split(BASE_ROOT, "train", prefix="", repeat=1)
n_base_va = link_split(BASE_ROOT, "val", prefix="", repeat=1)
# Oversample Pro Super-Teacher hard slanted/dark-mode tiles 2x in train (1x in val)
n_tch_tr = link_split(TCH_DIR, "train", prefix="v5tch_", repeat=2)
n_tch_va = link_split(TCH_DIR, "val", prefix="v5tch_", repeat=1)

print(f"Merged v5 Dataset: train={n_base_tr + n_tch_tr} (base={n_base_tr}, teacher_2x={n_tch_tr}) | val={n_base_va + n_tch_va} (base={n_base_va}, teacher={n_tch_va})", flush=True)

DATA_YAML = DS_V5 / "data.yaml"
DATA_YAML.write_text(f"path: {DS_V5}\ntrain: images/train\nval: images/val\nnames:\n  0: panel\n", encoding="utf-8")

# 3. Fine-tune from v4.5 best.pt on T4 GPU (30 epochs, gentle lr0=0.00035)
t0 = time.time()
model = YOLO(str(V45_PT))

def on_fit_epoch_end(trainer):
    ep = trainer.epoch + 1
    tot = trainer.epochs
    m = trainer.metrics or {}
    print(
        f"[V5 EPOCH {ep:02d}/{tot}] {(time.time()-t0)/60:.1f}m | Box mAP50={m.get('metrics/mAP50(B)', 0):.4f} | "
        f"Mask mAP50={m.get('metrics/mAP50(M)', 0):.4f} | Mask mAP50-95={m.get('metrics/mAP50-95(M)', 0):.4f}",
        flush=True,
    )

model.add_callback("on_fit_epoch_end", on_fit_epoch_end)

model.train(
    data=str(DATA_YAML),
    device=0,
    epochs=25,
    imgsz=640,
    batch=16,
    patience=8,
    optimizer="AdamW",
    lr0=0.00035,
    lrf=0.01,
    warmup_epochs=2.0,
    cos_lr=True,
    mosaic=0.15,
    close_mosaic=6,
    fliplr=0.5,
    flipud=0.0,
    degrees=0.0,
    scale=0.30,
    hsv_h=0.015,
    hsv_s=0.35,
    hsv_v=0.30,
    overlap_mask=False,
    project="/content/runs_v5",
    name="yolo11n_panel_seg_v5",
    exist_ok=True,
    workers=2,
    verbose=False,
)

BEST_PT = Path("/content/runs_v5/yolo11n_panel_seg_v5/weights/best.pt")
assert BEST_PT.exists(), f"Missing best.pt at {BEST_PT}"
print(f"v5 training completed in {(time.time()-t0)/60:.2f} min!", flush=True)

# 4. Export exact drop-in ONNX
LOCAL_OUT = Path("/content/out_v5")
LOCAL_OUT.mkdir(parents=True, exist_ok=True)
exported = Path(YOLO(str(BEST_PT)).export(format="onnx", imgsz=640, dynamic=False, simplify=True, opset=17))
V5_ONNX = LOCAL_OUT / "yolo11n_manhwa_panel_seg_v5_640.onnx"
V5_PT_OUT = LOCAL_OUT / "yolo11n_manhwa_panel_seg_v5_640.pt"
shutil.copy2(exported, V5_ONNX)
shutil.copy2(BEST_PT, V5_PT_OUT)
if Path("/content/runs_v5/yolo11n_panel_seg_v5/results.csv").exists():
    shutil.copy2("/content/runs_v5/yolo11n_panel_seg_v5/results.csv", LOCAL_OUT / "results.csv")

sess = ort.InferenceSession(str(V5_ONNX), providers=["CPUExecutionProvider"])
print("v5 Inputs :", [(i.name, i.shape, i.type) for i in sess.get_inputs()], flush=True)
print("v5 Outputs:", [(o.name, o.shape, o.type) for o in sess.get_outputs()], flush=True)

# 5. Tri-Domain Val Benchmark: v3 vs v4.5 vs v5
def make_subset_yaml(prefix: str, name: str) -> Path:
    sub = STAGE / f"val_sub_{name}"
    if sub.exists():
        shutil.rmtree(sub)
    (sub / "images" / "val").mkdir(parents=True)
    (sub / "labels" / "val").mkdir(parents=True)
    n = 0
    for im_p in sorted((DS_V5 / "images" / "val").glob(f"{prefix}*")):
        lb_p = DS_V5 / "labels" / "val" / f"{im_p.stem}.txt"
        if lb_p.exists():
            os.symlink(im_p.resolve(), sub / "images" / "val" / im_p.name)
            os.symlink(lb_p.resolve(), sub / "labels" / "val" / lb_p.name)
            n += 1
    yp = sub / "data.yaml"
    yp.write_text(f"path: {sub}\ntrain: images/val\nval: images/val\nnames:\n  0: panel\n")
    print(f"Val subset {name}: {n} images", flush=True)
    return yp

y_real = make_subset_yaml("v3real_", "real_webtoon")
y_mc = make_subset_yaml("v4mc_", "multichannel_recap")
y_hard = make_subset_yaml("v5tch_", "super_teacher_hard")

models_eval = {"v3": YOLO(str(V3_PT)), "v4_5": YOLO(str(V45_PT)), "v5": YOLO(str(BEST_PT))}
report = {}
for sname, yp in [("real_webtoon_val", y_real), ("multichannel_recap_val", y_mc), ("super_teacher_hard_val", y_hard)]:
    report[sname] = {}
    for mtag, mobj in models_eval.items():
        r = mobj.val(data=str(yp), imgsz=640, split="val", device=0, verbose=False)
        report[sname][mtag] = {
            "box_mAP50": round(float(r.box.map50), 4),
            "box_mAP50_95": round(float(r.box.map), 4),
            "mask_mAP50": round(float(r.seg.map50), 4),
            "mask_mAP50_95": round(float(r.seg.map), 4),
        }

for sname, res in report.items():
    print(f"\n=== {sname.upper()} ===", flush=True)
    for k in ("box_mAP50", "mask_mAP50", "mask_mAP50_95"):
        print(f"  {k:<15}: v3={res['v3'][k]:.4f} | v4.5={res['v4_5'][k]:.4f} | v5={res['v5'][k]:.4f} (v5-v3={res['v5'][k]-res['v3'][k]:+.4f})", flush=True)

(LOCAL_OUT / "ab_test_v3_v45_v5_colab.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print("\nSyncing output_v5 to Google Drive via rclone...", flush=True)
subprocess.run(["rclone", "--config", RCLONE_CFG, "copy", str(LOCAL_OUT), "gdrive:yolo_training/output_v5"], check=True)
print("YOLO_V5_TRAINING_COMPLETE", flush=True)
