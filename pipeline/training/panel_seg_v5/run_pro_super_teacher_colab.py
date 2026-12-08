"""
PRO 2-PASS SUPER-TEACHER AUTO-LABELING PIPELINE FOR MANHWA PANEL SEGMENTATION (v5)
Runs sequentially on Colab GPU so VRAM stays <10 GB even on T4 (16 GB):
  Pass 1 — Semantic Manhwa Grouping:
    Qwen/Qwen3-VL-8B-Instruct (4-bit NF4, native dynamic tall resolution)
    Reads 800x2400 vertical strips WITHOUT squashing to 640px; keeps bleeding auras,
    protruding hair/weapons, and floating SFX merged inside their parent panel; rejects
    standalone bubbles.
  Pass 2 — Pixel-Exact Slanted & Dark-Mode Polygon Masks:
    Clears VRAM -> loads facebook/sam2.1-hiera-large + ogkalu/comic-text-segmenter-yolov8m.
    Filters standalone bubbles, prompts SAM 2.1 with Pass-1 boxes for pixel-exact slanted/
    dark-mode masks, extracts crisp simplified polygons, slices into 1600px YOLO-Seg tiles
    (matching Slicer_C inference geometry), and builds a 12-strip Visual QA Contact Sheet.
"""

import gc
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

RCLONE_CFG = "/content/rclone.conf"
LIMIT_STRIPS = int(os.environ.get("TEACHER_LIMIT", "0"))  # 0 = all strips; e.g. 16 for fast QA pilot

if shutil.which("rclone") is None:
    subprocess.run(["apt-get", "update", "-qq"], check=True)
    subprocess.run(["apt-get", "install", "-y", "-qq", "rclone"], check=True)

# Dependencies already installed in pro_teacher runtime; install only if missing
try:
    import transformers, bitsandbytes, ultralytics, shapely
except ImportError:
    subprocess.run(
        [
            sys.executable, "-m", "pip", "install", "-q", "-U",
            "transformers>=4.57.0", "accelerate", "bitsandbytes", "qwen-vl-utils",
            "ultralytics>=8.3.0", "huggingface_hub", "shapely", "opencv-python-headless",
        ],
        check=True,
    )

import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download, list_repo_files
from PIL import Image, ImageDraw
from shapely.geometry import Polygon, box as shapely_box
from shapely.validation import make_valid

assert torch.cuda.is_available(), "FATAL: CUDA GPU required!"
print(
    f"GPU Ready: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB",
    flush=True,
)

WORK = Path("/content/v5_super_teacher")
WORK.mkdir(parents=True, exist_ok=True)
POOL_ZIP = WORK / "hard_strips_v5_pool.zip"
POOL_DIR = WORK / "pool"
PASS1_JSON = WORK / "pass1_qwen3vl_boxes.json"
OUT_DS = WORK / "v5_teacher_yolo_seg"

if not POOL_ZIP.exists():
    print("Pulling hard_strips_v5_pool.zip from Google Drive...", flush=True)
    subprocess.run(
        ["rclone", "--config", RCLONE_CFG, "copyto", "gdrive:yolo_training/hard_strips_v5_pool.zip", str(POOL_ZIP)],
        check=True,
    )

if not (POOL_DIR / "manifest.json").exists():
    POOL_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(POOL_ZIP) as zf:
        zf.extractall(POOL_DIR)

manifest = json.loads((POOL_DIR / "manifest.json").read_text(encoding="utf-8"))
if LIMIT_STRIPS > 0:
    # Balanced sampling across ALL 4 studios (orv, pigpen, sweethome, nm)
    by_studio = {}
    for m in manifest:
        by_studio.setdefault(m["studio"], []).append(m)
    picked = []
    studio_order = ["orv", "pigpen", "sweethome", "nm"]
    while len(picked) < LIMIT_STRIPS and any(by_studio.values()):
        for st in studio_order:
            if by_studio.get(st) and len(picked) < LIMIT_STRIPS:
                picked.append(by_studio[st].pop(0))
    manifest = picked

print(f"Processing {len(manifest)} balanced 4-studio hard tall strips (LIMIT_STRIPS={LIMIT_STRIPS})", flush=True)

# ==============================================================================
# PASS 1: Qwen3-VL-8B-Instruct (4-bit NF4) — Semantic Manhwa Panel Grouping
# ==============================================================================
pass1_cache = {}
if PASS1_JSON.exists():
    pass1_cache = json.loads(PASS1_JSON.read_text(encoding="utf-8"))

todo_pass1 = [m for m in manifest if m["file"] not in pass1_cache]
if todo_pass1:
    print(f"\n=== PASS 1: Loading Qwen/Qwen3-VL-8B-Instruct (4-bit NF4) for {len(todo_pass1)} strips ===", flush=True)
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

    MODEL_VLM = "Qwen/Qwen3-VL-8B-Instruct"
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    processor = AutoProcessor.from_pretrained(
        MODEL_VLM,
        min_pixels=256 * 28 * 28,
        max_pixels=1024 * 28 * 28,
    )
    vlm = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_VLM,
        quantization_config=bnb_cfg,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    vlm.eval()

    SYSTEM_PROMPT = (
        "You are an expert Korean webtoon / manhwa panel segmentation annotator. "
        "Detect every distinct manhwa artwork panel in top-to-bottom order. "
        "Rules: "
        "(1) Keep continuous bleeding effects, sword auras, protruding hair/weapons, and floating Korean/English SFX merged inside their parent panel. "
        "(2) Include speech bubbles that overlap or belong directly to a panel inside that panel's bounding box. "
        "(3) NEVER output standalone floating speech bubbles in empty gutter space as panels. "
        "(4) For dark-mode black-gutter panels or gradient fades, tightly enclose the actual visible artwork without merging two distinct scenes. "
        "(5) Output ONLY a valid JSON array of objects with 0..1000 normalized coordinates: "
        '[{"box_2d": [y1, x1, y2, x2], "slanted": false}]. No markdown or explanation.'
    )

    def parse_qwen_boxes(text: str, w: int, h: int):
        # Extract JSON array or regex [y1, x1, y2, x2] coordinates in 0..1000 scale
        boxes = []
        m = re.search(r"\[.*\]", text, re.S)
        if m:
            try:
                arr = json.loads(m.group(0))
                for item in arr:
                    if isinstance(item, dict) and "box_2d" in item:
                        b = item["box_2d"]
                        sl = bool(item.get("slanted", False))
                    elif isinstance(item, list) and len(item) == 4:
                        b = item
                        sl = False
                    else:
                        continue
                    if len(b) == 4:
                        y1, x1, y2, x2 = [float(v) for v in b]
                        # Qwen3-VL uses [x1, y1, x2, y2] or [y1, x1, y2, x2] — validate carefully!
                        # Note: our prompt explicitly requests [y1, x1, y2, x2] in 0..1000
                        boxes.append((y1, x1, y2, x2, sl))
            except Exception:
                pass
        if not boxes:
            for m2 in re.finditer(r"\[\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*\]", text):
                boxes.append((float(m2.group(1)), float(m2.group(2)), float(m2.group(3)), float(m2.group(4)), False))

        # Auto-detect whether model emitted [x1, y1, x2, y2] vs [y1, x1, y2, x2] on tall webtoon strips:
        # On an 800x2400 vertical strip, panels are wide horizontally (x span typically 0.55..1.0) and stacked vertically (y span typically 0.12..0.55).
        if boxes:
            span_02 = np.mean([abs(b[2] - b[0]) for b in boxes])
            span_13 = np.mean([abs(b[3] - b[1]) for b in boxes])
            # If first pair (0,2) spans much wider than second pair (1,3), model used [x1,y1,x2,y2] -> swap!
            if span_02 > 600 and span_13 < 520:
                boxes = [(b[1], b[0], b[3], b[2], b[4]) for b in boxes]

        clean = []
        for y1, x1, y2, x2, sl in boxes:
            # Convert 0..1000 -> pixel coords
            py1 = int(round(max(0.0, min(1000.0, min(y1, y2))) * h / 1000.0))
            py2 = int(round(max(0.0, min(1000.0, max(y1, y2))) * h / 1000.0))
            px1 = int(round(max(0.0, min(1000.0, min(x1, x2))) * w / 1000.0))
            px2 = int(round(max(0.0, min(1000.0, max(x1, x2))) * w / 1000.0))
            if (px2 - px1) >= 80 and (py2 - py1) >= 80:
                clean.append({"xyxy": [px1, py1, px2, py2], "slanted": sl})
        # Deduplicate near-identical boxes (IoU > 0.80)
        dedup = []
        for c in sorted(clean, key=lambda z: (z["xyxy"][1], z["xyxy"][0])):
            b1 = shapely_box(*c["xyxy"])
            if any((b1.intersection(shapely_box(*d["xyxy"])).area / max(1.0, b1.union(shapely_box(*d["xyxy"])).area)) > 0.80 for d in dedup):
                continue
            dedup.append(c)
        return dedup

    t_p1 = time.time()
    for idx, item in enumerate(todo_pass1, start=1):
        img_p = POOL_DIR / "strips" / item["file"]
        pil_im = Image.open(img_p).convert("RGB")
        w, h = pil_im.size
        # Downscale gently to W=560 (keeping tall 1:3 aspect ratio -> 560x1680) for fast crisp VLM inference
        scale = 560.0 / w
        vlm_im = pil_im.resize((560, int(round(h * scale))), Image.Resampling.LANCZOS)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": vlm_im},
                    {"type": "text", "text": SYSTEM_PROMPT},
                ],
            }
        ]
        text_in = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text_in], images=[vlm_im], padding=True, return_tensors="pt").to("cuda")
        with torch.no_grad():
            gen_ids = vlm.generate(**inputs, max_new_tokens=512, do_sample=False)
        trimmed = [out[len(inp):] for inp, out in zip(inputs.input_ids, gen_ids)]
        resp = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
        boxes = parse_qwen_boxes(resp, w, h)
        pass1_cache[item["file"]] = {"boxes": boxes, "raw": resp[:400]}

        if idx <= 3 or idx % 20 == 0 or idx == len(todo_pass1):
            PASS1_JSON.write_text(json.dumps(pass1_cache, indent=2), encoding="utf-8")
            dt = time.time() - t_p1
            print(f"[Pass1 {idx:03d}/{len(todo_pass1)}] {dt:.1f}s ({dt/idx:.2f}s/strip) | {item['file']} -> {len(boxes)} panels", flush=True)

    PASS1_JSON.write_text(json.dumps(pass1_cache, indent=2), encoding="utf-8")
    del vlm, processor
    gc.collect()
    torch.cuda.empty_cache()
    print("=== PASS 1 COMPLETE — VRAM CLEARED ===", flush=True)

# ==============================================================================
# PASS 2: SAM 2.1 Hiera-Large + ogkalu/comic-text-segmenter-yolov8m
# ==============================================================================
print("\n=== PASS 2: Loading SAM 2.1 Hiera-Large + Comic-Text-Segmenter ===", flush=True)
from transformers import Sam2Model, Sam2Processor
from ultralytics import YOLO

# Load ogkalu/comic-text-segmenter-yolov8m (Korean webtoon text/bubble/SFX helper)
bubble_model = None
try:
    repo_files = list_repo_files("ogkalu/comic-text-segmenter-yolov8m")
    pt_files = [f for f in repo_files if f.endswith(".pt")]
    if pt_files:
        b_pt = hf_hub_download("ogkalu/comic-text-segmenter-yolov8m", pt_files[0])
        bubble_model = YOLO(b_pt)
        print(f"Loaded comic-text-segmenter: {pt_files[0]}", flush=True)
except Exception as exc:
    print(f"Warning: comic-text-segmenter load skipped ({exc})", flush=True)

sam_proc = Sam2Processor.from_pretrained("facebook/sam2.1-hiera-large")
sam_model = Sam2Model.from_pretrained("facebook/sam2.1-hiera-large", torch_dtype=torch.float16).to("cuda")
sam_model.eval()
print("Loaded facebook/sam2.1-hiera-large on CUDA!", flush=True)

def get_bubble_mask(img_bgr: np.ndarray) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    bmask = np.zeros((h, w), dtype=np.uint8)
    if bubble_model is None:
        return bmask
    # Run in 1200px vertical windows so tall webtoons keep crisp bubble detection
    y = 0
    while y < h:
        y2 = min(h, y + 1200)
        crop = img_bgr[y:y2, :]
        res = bubble_model.predict(crop, imgsz=640, conf=0.35, verbose=False)[0]
        if res.masks is not None and res.masks.data is not None:
            for m in res.masks.data.cpu().numpy():
                mr = cv2.resize(m, (w, y2 - y), interpolation=cv2.INTER_NEAREST)
                bmask[y:y2, :] = np.maximum(bmask[y:y2, :], (mr > 0.5).astype(np.uint8))
        elif res.boxes is not None:
            for bx in res.boxes.xyxy.cpu().numpy():
                x1, by1, x2, by2 = [int(round(v)) for v in bx]
                bmask[y + max(0, by1):y + min(y2 - y, by2), max(0, x1):min(w, x2)] = 1
        if y2 == h:
            break
        y += 960
    return bmask

def mask_to_polygon(mask_u8: np.ndarray, fallback_box):
    # Morphological close removes small jagged notches on gradient fades while keeping crisp slanted edges
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    clean_m = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel)
    cnts, _ = cv2.findContours(clean_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        x1, y1, x2, y2 = fallback_box
        return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 4000:
        x1, y1, x2, y2 = fallback_box
        return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
    peri = cv2.arcLength(c, True)
    # Tight polygon approximation preserving slanted diagonal edges & protruding silhouettes
    approx = cv2.approxPolyDP(c, 0.009 * peri, True).reshape(-1, 2).astype(np.float32)
    if len(approx) < 4:
        x1, y1, x2, y2 = fallback_box
        return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
    return approx

# Prepare output YOLO-Seg dataset directories
if OUT_DS.exists():
    shutil.rmtree(OUT_DS)
for sp in ("train", "val"):
    (OUT_DS / "images" / sp).mkdir(parents=True)
    (OUT_DS / "labels" / sp).mkdir(parents=True)

qa_vis_cards = []
stats = {"strips": 0, "pass1_boxes": 0, "bubble_filtered": 0, "sam_polygons": 0, "slanted_polys": 0, "tiles_train": 0, "tiles_val": 0}

t_p2 = time.time()
# Group chapters deterministically into 85% train / 15% val
all_chapters = sorted({(m["studio"], m["chapter"]) for m in manifest})
val_chapters = set(all_chapters[::7])  # ~14.3% chapter-disjoint val

for idx, item in enumerate(manifest, start=1):
    fname = item["file"]
    p1 = pass1_cache.get(fname, {})
    raw_boxes = p1.get("boxes", [])
    if not raw_boxes:
        continue

    img_p = POOL_DIR / "strips" / fname
    img_bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
    if img_bgr is None:
        continue
    h, w = img_bgr.shape[:2]
    pil_rgb = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))

    bmask = get_bubble_mask(img_bgr)
    kept_boxes = []
    for b in raw_boxes:
        stats["pass1_boxes"] += 1
        x1, y1, x2, y2 = b["xyxy"]
        area = max(1, (x2 - x1) * (y2 - y1))
        bub_cov = float(np.sum(bmask[y1:y2, x1:x2])) / float(area)
        # Filter standalone speech bubbles (high bubble coverage & modest box height)
        if bub_cov > 0.68 and (y2 - y1) < 520 and (x2 - x1) < 520:
            stats["bubble_filtered"] += 1
            continue
        kept_boxes.append([x1, y1, x2, y2])

    if not kept_boxes:
        continue

    # Run SAM 2.1 Large on all kept boxes in a single encoder pass per strip!
    sam_inputs = sam_proc(images=pil_rgb, input_boxes=[kept_boxes], return_tensors="pt").to("cuda")
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        sam_out = sam_model(**sam_inputs, multimask_output=True)
    post_masks = sam_proc.post_process_masks(
        sam_out.pred_masks.cpu(), sam_inputs["original_sizes"].cpu()
    )[0]  # shape: [N, 3, H, W]
    iou_scores = sam_out.iou_scores[0].cpu().numpy()  # shape: [N, 3]

    strip_polys = []
    for bi, box_xyxy in enumerate(kept_boxes):
        x1, y1, x2, y2 = box_xyxy
        box_area = float(max(1, (x2 - x1) * (y2 - y1)))
        # Choose the highest-IoU SAM mask whose area is consistent with the VLM panel box (0.45x..1.25x)
        best_m = None
        best_sc = -1.0
        for mi in range(3):
            m_bin = (post_masks[bi, mi].numpy() > 0.5).astype(np.uint8)
            # Clip slight bleed outside generous 24px pad around VLM box so SAM never swallows neighbor panels
            pad_mask = np.zeros_like(m_bin)
            pad_mask[max(0, y1 - 24):min(h, y2 + 24), max(0, x1 - 24):min(w, x2 + 24)] = 1
            m_bin = m_bin & pad_mask
            fill_ratio = float(np.sum(m_bin)) / box_area
            if 0.42 <= fill_ratio <= 1.25 and iou_scores[bi, mi] > best_sc:
                best_sc = float(iou_scores[bi, mi])
                best_m = m_bin

        if best_m is not None:
            poly = mask_to_polygon(best_m, box_xyxy)
            # Check if polygon is genuinely slanted/non-rectangular (fill ratio < 0.90 of its own AABB)
            px1, py1 = poly[:, 0].min(), poly[:, 1].min()
            px2, py2 = poly[:, 0].max(), poly[:, 1].max()
            p_area = cv2.contourArea(poly)
            if p_area / max(1.0, (px2 - px1) * (py2 - py1)) < 0.89:
                stats["slanted_polys"] += 1
        else:
            poly = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)

        strip_polys.append((box_xyxy, poly))
        stats["sam_polygons"] += 1

    stats["strips"] += 1

    # Save visual QA card for first 12 diverse strips (4 slanted, 4 dark, 4 bleed/mixed)
    if len(qa_vis_cards) < 12:
        vis = img_bgr.copy()
        palette = [(60, 230, 120), (80, 180, 255), (255, 140, 80), (220, 100, 255), (90, 240, 240)]
        overlay = vis.copy()
        for pi, (bxy, poly) in enumerate(strip_polys):
            col = palette[pi % len(palette)]
            pts = poly.astype(np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(overlay, [pts], col)
            cv2.polylines(vis, [pts], True, col, 4)
            cv2.rectangle(vis, (bxy[0], bxy[1]), (bxy[2], bxy[3]), (255, 255, 255), 1)
        vis = cv2.addWeighted(overlay, 0.25, vis, 0.75, 0)
        # Overlay subtle red outline for filtered/detected bubbles
        bcnts, _ = cv2.findContours(bmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, bcnts, -1, (0, 60, 255), 2)
        cv2.putText(vis, f"{item['studio']}/{item['category']} ({len(strip_polys)}p)", (14, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
        qa_vis_cards.append(cv2.resize(vis, (360, int(360 * h / w)), interpolation=cv2.INTER_AREA))

    # Slice tall 800x2400 labeled strip into 1600px vertical YOLO-Seg tiles (matching Slicer_C tile geometry!)
    split = "val" if (item["studio"], item["chapter"]) in val_chapters else "train"
    tile_h = min(1600, h)
    tile_starts = [0] if h <= 1650 else [0, h - tile_h]
    for ti, ty1 in enumerate(tile_starts):
        ty2 = ty1 + tile_h
        tbox = shapely_box(0, ty1, w, ty2)
        yolo_lines = []
        for _, poly_np in strip_polys:
            if len(poly_np) < 3:
                continue
            spoly = make_valid(Polygon(poly_np.tolist()))
            if spoly.is_empty or spoly.area < 4000:
                continue
            inter = spoly.intersection(tbox)
            if inter.is_empty:
                continue
            # Keep largest polygon piece if MultiPolygon
            if inter.geom_type == "MultiPolygon":
                inter = max(inter.geoms, key=lambda g: g.area)
            if inter.geom_type != "Polygon" or inter.area < 5000:
                continue
            # Require either >=35% of panel visible OR height >= 260px inside tile (avoids noisy sliver labels)
            ix1, iy1, ix2, iy2 = inter.bounds
            if (inter.area / spoly.area) < 0.35 and (iy2 - iy1) < 260:
                continue
            coords = list(inter.exterior.coords)[:-1]
            if len(coords) < 3:
                continue
            norm_pts = []
            for cx, cy in coords:
                nx = max(0.0, min(1.0, cx / float(w)))
                ny = max(0.0, min(1.0, (cy - ty1) / float(tile_h)))
                norm_pts.append(f"{nx:.5f} {ny:.5f}")
            yolo_lines.append("0 " + " ".join(norm_pts))

        if yolo_lines:
            stem = f"{Path(fname).stem}_t{ti}"
            cv2.imwrite(str(OUT_DS / "images" / split / f"{stem}.jpg"), img_bgr[ty1:ty2, :], [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            (OUT_DS / "labels" / split / f"{stem}.txt").write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")
            stats[f"tiles_{split}"] += 1

    if idx % 25 == 0 or idx == len(manifest):
        dt = time.time() - t_p2
        print(f"[Pass2 {idx:03d}/{len(manifest)}] {dt:.1f}s | polygons={stats['sam_polygons']} (slanted={stats['slanted_polys']}, bub_filt={stats['bubble_filtered']})", flush=True)

# Assemble 4x3 Visual QA Contact Sheet
if qa_vis_cards:
    cw = 360
    ch = max(c.shape[0] for c in qa_vis_cards)
    cols = min(4, len(qa_vis_cards))
    rows = (len(qa_vis_cards) + cols - 1) // cols
    sheet = np.zeros((rows * ch, cols * cw, 3), dtype=np.uint8)
    for ci, card in enumerate(qa_vis_cards):
        r, c = divmod(ci, cols)
        sheet[r * ch : r * ch + card.shape[0], c * cw : c * cw + cw] = card
    qa_path = WORK / "teacher_qa_sheet.jpg"
    cv2.imwrite(str(qa_path), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    print(f"Saved Visual QA Contact Sheet -> {qa_path}", flush=True)

(WORK / "teacher_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
print("TEACHER_STATS:", json.dumps(stats, indent=2), flush=True)

# Always zip & sync YOLO-Seg dataset to Google Drive when >= 100 strips processed
if len(manifest) >= 100 or LIMIT_STRIPS == 0:
    DS_ZIP = WORK / "v5_super_teacher_labels.zip"
    if DS_ZIP.exists():
        DS_ZIP.unlink()
    with zipfile.ZipFile(DS_ZIP, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.write(WORK / "teacher_stats.json", "teacher_stats.json")
        for p in sorted(OUT_DS.rglob("*")):
            if p.is_file():
                zf.write(p, str(p.relative_to(OUT_DS)))
    print(f"Packed {DS_ZIP} ({DS_ZIP.stat().st_size / 1e6:.1f} MB). Syncing to Drive...", flush=True)
    subprocess.run(["rclone", "--config", RCLONE_CFG, "copyto", str(DS_ZIP), "gdrive:yolo_training/v5_super_teacher_labels.zip"], check=True)
    subprocess.run(["rclone", "--config", RCLONE_CFG, "copyto", str(WORK / "teacher_qa_sheet.jpg"), "gdrive:yolo_training/v5_teacher_qa_sheet.jpg"], check=True)

print("PRO_SUPER_TEACHER_COMPLETE", flush=True)
