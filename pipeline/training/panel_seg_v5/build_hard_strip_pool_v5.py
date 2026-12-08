#!/usr/bin/env python3
"""
Build a 100% LEAK-FREE, multi-studio Hard Manhwa Strip Pool (~550 tall strips @ W=800, H=2400)
targeting YOLO11n-seg v5's exact failure modes:
  1. Slanted / diagonal action gutters (ORV ch 10-25, Nano Machine disjoint ch, Mount Hua ch 2+)
  2. Dark-mode horror fades & black gutters (Pigpen ch 5-16, Sweet Home ch 5-16)
  3. Borderless / bleeding vertical continuity (zero-gutter action strips)

Strictly EXCLUDES every evaluation chapter (Suite 1/2 ledger_110, chap_009, Suite 3 mount-hua ch001,
Suite 4 ch 015/050/100/160/225/290, pigpen ch002, sweet_home ch002, omniscient_reader ch040).
"""

import json
import math
import os
import re
import shutil
import subprocess
import zipfile
from pathlib import Path

import cv2
import numpy as np

BUN = "/home/azureuser/.bun/bin/bun"
SCRAPER_DIR = "/home/azureuser/manhwa-recap-studio-v3/mini-services/pipeline-service"
POOL_WORK = Path("/tmp/v5_hard_pool")
SCRAPE_ROOT = POOL_WORK / "scraped"
STRIPS_OUT = POOL_WORK / "strips"
ZIP_OUT = Path("/tmp/hard_strips_v5_pool.zip")

POOL_WORK.mkdir(parents=True, exist_ok=True)
SCRAPE_ROOT.mkdir(parents=True, exist_ok=True)
if STRIPS_OUT.exists():
    shutil.rmtree(STRIPS_OUT)
STRIPS_OUT.mkdir(parents=True, exist_ok=True)

# 1. Compute exact set of forbidden Nano Machine chapters (ZERO leakage!)
with open("/tmp/ab_bench/ab_benchmark_results_v2.json", encoding="utf-8") as f:
    ledger = json.load(f)["ledger_110"]

FORBIDDEN_NM = {9, 15, 50, 100, 160, 225, 290}
for item in ledger:
    m = re.search(r"(\d+)", item["chapter"])
    if m:
        FORBIDDEN_NM.add(int(m.group(1)))
print(f"Forbidden Nano Machine eval chapters: {len(FORBIDDEN_NM)} chapters locked out.", flush=True)

# 2. Scrape strictly disjoint multi-studio chapters from WeebCentral
SCRAPE_JOBS = [
    ("orv", "wc-01J76XYDMWWJX3T4BFWR84FQQK", 10, 25),       # eval is ch040
    ("pigpen", "wc-01J76XYGXRHTJ8JP6AYMBB57CZ", 5, 16),    # eval is ch002
    ("sweethome", "wc-01J76XYD408AB9GAJGGK2Z25S6", 5, 16), # eval is ch002
]

for tag, sid, ch_from, ch_to in SCRAPE_JOBS:
    out_d = SCRAPE_ROOT / tag
    out_d.mkdir(parents=True, exist_ok=True)
    existing = [d for d in out_d.glob("chapter_*") if d.is_dir() and len(list(d.glob("*.*"))) >= 3]
    if len(existing) < (ch_to - ch_from + 1) - 2:
        print(f"Scraping {tag} chapters {ch_from}-{ch_to}...", flush=True)
        res = subprocess.run(
            [
                BUN, "scrape_chapters.ts", "--source", "weebcentral",
                "--id", sid, "--from", str(ch_from), "--to", str(ch_to),
                "--delay", "120", "--out", str(out_d),
            ],
            cwd=SCRAPER_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600,
        )
        print(f"  {tag} scrape rc={res.returncode}, chapters={len(list(out_d.glob('chapter_*')))}", flush=True)
    else:
        print(f"  {tag} already scraped ({len(existing)} chapters).", flush=True)

# 3. Extract disjoint Nano Machine chapters (22 action chapters NOT in FORBIDDEN_NM)
NM_ZIP = Path("/tmp/ab_bench/nano_machine_raw_strips.zip")
NM_DISJOINT_DIR = POOL_WORK / "nm_disjoint"
NM_DISJOINT_DIR.mkdir(parents=True, exist_ok=True)

with zipfile.ZipFile(NM_ZIP) as z:
    all_nm_chs = sorted({
        info.filename.split("/")[1]
        for info in z.infolist()
        if len(info.filename.split("/")) >= 3 and info.filename.split("/")[1].startswith("chapter_")
    })
    safe_nm = []
    for ch in all_nm_chs:
        m = re.search(r"(\d+)", ch)
        if m and int(m.group(1)) not in FORBIDDEN_NM:
            safe_nm.append(ch)
    # Pick 22 evenly spaced non-eval action chapters across the whole series
    step = max(1, len(safe_nm) // 22)
    picked_nm = safe_nm[::step][:22]
    print(f"Extracting {len(picked_nm)} strictly disjoint Nano Machine chapters...", flush=True)
    need_nm = [c for c in picked_nm if not (NM_DISJOINT_DIR / c).is_dir() or len(list((NM_DISJOINT_DIR / c).glob("*.*"))) < 3]
    if need_nm:
        need_set = set(need_nm)
        for info in z.infolist():
            parts = info.filename.split("/")
            if len(parts) >= 3 and parts[1] in need_set and not info.is_dir():
                cd = NM_DISJOINT_DIR / parts[1]
                cd.mkdir(parents=True, exist_ok=True)
                tp = cd / parts[2]
                if not tp.exists():
                    with z.open(info) as src, open(tp, "wb") as dst:
                        dst.write(src.read())

# 4. Also check Mount Hua chapters > 1 (if available in mount-hua.zip)
MH_ZIP = Path("/tmp/ab_bench/mount-hua.zip")
MH_DISJOINT_DIR = POOL_WORK / "mh_disjoint"
MH_DISJOINT_DIR.mkdir(parents=True, exist_ok=True)
if MH_ZIP.exists():
    with zipfile.ZipFile(MH_ZIP) as z:
        for info in z.infolist():
            parts = info.filename.split("/")
            if len(parts) >= 3 and "chapter_001" not in info.filename and not info.is_dir():
                cd = MH_DISJOINT_DIR / parts[1]
                cd.mkdir(parents=True, exist_ok=True)
                tp = cd / parts[-1]
                if not tp.exists():
                    with z.open(info) as src, open(tp, "wb") as dst:
                        dst.write(src.read())

def stitch_chapter(ch_dir: Path, target_w: int = 800):
    files = sorted([p for p in ch_dir.glob("*.*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}])
    if len(files) < 2:
        return None
    imgs = []
    for p in files:
        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if im is None or im.shape[0] < 32 or im.shape[1] < 32:
            continue
        h, w = im.shape[:2]
        if w != target_w:
            nh = max(1, int(round(h * (target_w / float(w)))))
            im = cv2.resize(im, (target_w, nh), interpolation=cv2.INTER_AREA)
        imgs.append(im)
    if not imgs:
        return None
    return np.vstack(imgs)

def score_strip(img_bgr: np.ndarray):
    """Score a tall 800x2400 strip for hard manhwa characteristics:
    - diag_score: strong non-orthogonal slanted lines (8..42 deg from horizontal)
    - dark_score: dark-mode low-key background
    - bleed_score: lack of clean white/uniform horizontal gutters
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    mean_luma = float(np.mean(gray))
    # Skip almost blank/solid strips
    if float(np.std(gray)) < 18.0:
        return -1.0, "blank"

    # Diagonal gutter/panel edge score via HoughLinesP on downsampled strip
    small = cv2.resize(gray, (400, int(400 * h / w)), interpolation=cv2.INTER_AREA)
    edges = cv2.Canny(small, 60, 160)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=70, minLineLength=110, maxLineGap=12)
    diag_len = 0.0
    if lines is not None:
        for l in lines[:, 0]:
            dx = abs(l[2] - l[0])
            dy = abs(l[3] - l[1])
            if dx < 20:
                continue
            ang = math.degrees(math.atan2(dy, dx))
            if 7.0 <= ang <= 42.0:
                diag_len += math.hypot(dx, dy)
    diag_score = min(3.0, diag_len / 450.0)

    # Dark-mode score
    row_std = np.std(gray, axis=1)
    row_mean = np.mean(gray, axis=1)
    dark_rows = float(np.mean(row_mean < 38.0))
    dark_score = 1.5 if (mean_luma < 68.0 and dark_rows > 0.25) else (0.7 if mean_luma < 95.0 else 0.0)

    # Borderless / bleeding score (few pure flat white/black gutter rows)
    gutter_frac = float(np.mean(row_std < 6.0))
    bleed_score = 1.4 if gutter_frac < 0.08 else (0.6 if gutter_frac < 0.16 else 0.0)

    total = diag_score * 1.4 + dark_score + bleed_score
    if diag_score >= 0.9:
        cat = "slanted"
    elif dark_score >= 1.5:
        cat = "dark"
    elif bleed_score >= 1.4:
        cat = "bleed"
    else:
        cat = "mixed"
    return total, cat

# 5. Slice all disjoint chapters into tall 800x2400 overlapping strips & select top hardest per studio
STUDIO_QUOTAS = [
    ("orv", SCRAPE_ROOT / "orv", 160),
    ("pigpen", SCRAPE_ROOT / "pigpen", 110),
    ("sweethome", SCRAPE_ROOT / "sweethome", 110),
    ("nm", NM_DISJOINT_DIR, 140),
    ("mh", MH_DISJOINT_DIR, 40),
]

manifest = []
STRIP_H = 2400
STRIDE = 1800

for studio, root_dir, quota in STUDIO_QUOTAS:
    ch_dirs = sorted([d for d in root_dir.glob("chapter_*") if d.is_dir()])
    cands = []
    for ch_d in ch_dirs:
        # Double-check zero eval leakage!
        ch_num = int(re.search(r"(\d+)", ch_d.name).group(1))
        if studio == "orv" and ch_num == 40:
            continue
        if studio in ("pigpen", "sweethome") and ch_num == 2:
            continue
        if studio == "mh" and ch_num == 1:
            continue
        if studio == "nm" and ch_num in FORBIDDEN_NM:
            continue

        strip = stitch_chapter(ch_d, target_w=800)
        if strip is None or strip.shape[0] < 1600:
            continue
        H = strip.shape[0]
        # Skip very top/bottom 600px (avoid scanlation credit banners)
        y = 400
        idx = 0
        while y + 1400 < H - 400:
            y2 = min(H - 300, y + STRIP_H)
            crop = strip[y:y2, :]
            if crop.shape[0] >= 1400:
                sc, cat = score_strip(crop)
                if sc > 0:
                    cands.append((sc, cat, studio, ch_d.name, idx, y, y2, crop))
            y += STRIDE
            idx += 1

    # Sort descending by hardness score, while keeping chapter diversity (max 14 strips per chapter)
    cands.sort(key=lambda x: x[0], reverse=True)
    selected = []
    ch_counts = {}
    for item in cands:
        ch_name = item[3]
        if ch_counts.get(ch_name, 0) >= 14:
            continue
        ch_counts[ch_name] = ch_counts.get(ch_name, 0) + 1
        selected.append(item)
        if len(selected) >= quota:
            break

    cats = {}
    for sc, cat, st, ch_name, idx, y1, y2, crop in selected:
        cats[cat] = cats.get(cat, 0) + 1
        fname = f"v5hard_{st}_{ch_name}_s{idx:02d}_{cat}.jpg"
        cv2.imwrite(str(STRIPS_OUT / fname), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        manifest.append({
            "file": fname, "studio": st, "chapter": ch_name,
            "y1": y1, "y2": y2, "h": int(crop.shape[0]), "w": int(crop.shape[1]),
            "score": round(sc, 3), "category": cat,
        })
    print(f"Studio {studio:<10}: chapters={len(ch_dirs):2d} | cands={len(cands):4d} | selected={len(selected):3d} | cats={cats}", flush=True)

(POOL_WORK / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(f"\nTotal hard tall strips mined: {len(manifest)}", flush=True)

# 6. Zip & sync to Google Drive
if ZIP_OUT.exists():
    ZIP_OUT.unlink()
with zipfile.ZipFile(ZIP_OUT, "w", compression=zipfile.ZIP_STORED) as zf:
    zf.write(POOL_WORK / "manifest.json", "manifest.json")
    for p in sorted(STRIPS_OUT.glob("*.jpg")):
        zf.write(p, f"strips/{p.name}")

print(f"Packed {ZIP_OUT} ({ZIP_OUT.stat().st_size / 1e6:.1f} MB). Uploading to Drive...", flush=True)
subprocess.run(["rclone", "copyto", str(ZIP_OUT), "gdrive:yolo_training/hard_strips_v5_pool.zip"], check=True)
print("HARD_POOL_V5_READY", flush=True)
