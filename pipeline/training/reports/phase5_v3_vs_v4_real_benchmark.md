# Phase 5A — Controlled Real-Chapter A/B Benchmark: `YOLO11n-seg v4` vs. `v3` (Inside Identical `Slicer_C`)

> [!IMPORTANT]
> **Verdict: `KEEP_V3_BUILD_HYBRID_V4_5`**
> `yolo11n_manhwa_panel_seg_v3_640.onnx` remains **locked as the live production default** in `pipeline/slicer_c_module.py`.
> Although `v4` scored `0.9854` Mask mAP50 on its own synthetic YouTube-recap validation set (and actually beat `v3` on Suite 1 Strict Clean-Split `40/41` vs `39/41` and Suite 4 orphans `1/768` vs `3/764`), controlled real-chapter evaluation inside identical `Slicer_C` (`conf >= 0.65`) exposes **four decisive domain-shift regressions** that fail Phase 4D hard gates:
> 1. **Real Slanted-Panel Recall Collapse (`-92%` in S4, `-86%` on ORV):** Suite 4 slanted panels dropped `12 → 1` (`>= 12` gate failed) and `omniscient_reader_ch040` dropped `7 → 1` (`>= 7` gate failed).
> 2. **Dark-Mode Zero-Detection Spike (`2.75×` worse):** `pigpen_ch002` zero-detection tile rate jumped `7.0% → 19.3%` and `sweet_home_ch002` jumped `0.0% → 16.7%`.
> 3. **Higher Fallback Reliance (`+31%` in Suite 4):** `Slicer_C`'s Stage 4 gap-recovery/DP fallback had to rescue `76` panels for `v4` vs `58` for `v3` in Suite 4 (`+18` rescues) and `5` vs `0` in Suite 3 (`mount-hua ch001`), masking raw recall drops.
> 4. **Over-Vetoing True `vertical_pan` & New `STACKED_BUBBLE_ONLY`:** `v4` dropped Suite 1 `vertical_pan` (`S1-#37` missed) and triggered a false pan veto on `chapter_225` (`1/1` triggered vs `0/1` for `v3`), plus introduced `1` `STACKED_BUBBLE_ONLY` in Suite 4 (`chapter_015`).

---

## 1. Tensor Contract & Warm CPU Latency (`CPUExecutionProvider`)

| Model | Input Tensor | Output Tensors | 10-Run Warm Latency (Mean / Median) | Min / Max |
| :--- | :--- | :--- | :---: | :---: |
| **`v3` (Live Default)** | `images [1, 3, 640, 640] float32` | `output0 [1, 37, 8400]`, `output1 [1, 32, 160, 160]` | `27.57 ms` / `27.50 ms` | `27.42` / `28.07 ms` |
| **`v4` (Candidate)** | `images [1, 3, 640, 640] float32` | `output0 [1, 37, 8400]`, `output1 [1, 32, 160, 160]` | `27.53 ms` / `27.36 ms` | `27.25` / `28.87 ms` |

---

## 2. Full Real-Chapter Head-to-Head Scorecard (`Slicer_C` + `v3` vs. `Slicer_C` + `v4`)

| Gate / Metric | Phase 4D Hard Gate | `Slicer_C` + **`v3`** (Baseline) | `Slicer_C` + **`v4`** (Candidate) | `v4` Gate Status |
| :--- | :---: | :---: | :---: | :---: |
| **Suite 1 — Strict Clean-Split (`≤ 3.1×`)** | `≥ 39/41` (match/beat `v3`) | `39/41 (95.1%)` | **`40/41 (97.6%)`** (`S1-#48` fixed: `5.43× → 2.81×`) | ✅ **PASS (+1)** |
| **Suite 1 — Full-Ch `vertical_pan`** | `6/6` (no regression vs `v3`) | `5/6`* | **`4/6`** (`S1-#37` regressed) | ❌ **FAIL (-1)** |
| **Suite 1 — Credit / Promo Stripping** | `3/3` | `2/3`* | `2/3`* | ⚠️ **TIED** |
| **Suite 2 — Face / Bubble / Bubble-Only** | `0 / 0 / 0` | `0 / 0 / 1`* | `0 / 0 / 1`* | ⚠️ **TIED** |
| **Suite 2 — `chap_009` Opening Title** | `Intact` | `True` | `True` | ✅ **PASS** |
| **Suite 3 (`mount-hua ch001`) — `>2400` / Slivers / Orphans** | `0 / 0 / 0` | `0 / 0 / 0` (`149f`, `30.82s`) | `0 / 0 / 0` (`147f`, `31.48s`) | ✅ **PASS** |
| **Suite 3 (`mount-hua ch001`) — `STACKED_BUBBLE_ONLY`** | `0` | `2` | `1` | ⚠️ **IMPROVED (-1)** |
| **Suite 4 — Face Cuts (6 unseen ch)** | `0` | `0` | `0` | ✅ **PASS** |
| **Suite 4 — Bubble Cuts (6 unseen ch)** | `0` (cap `≤ 2`) | `0` | `0` | ✅ **PASS** |
| **Suite 4 — `NECK_CUT`** | `0` | `0` | `0` | ✅ **PASS** |
| **Suite 4 — `MISSED_SLANTED_GUTTER`** | `0` | `0` | `0` | ✅ **PASS** |
| **Suite 4 — `STACKED_BUBBLE_ONLY`** | `0` | **`0`** | **`1`** (`chapter_015`) | ❌ **FAIL (+1)** |
| **Suite 4 — Slivers (`< 170 px`)** | `0` | `0` | `0` | ✅ **PASS** |
| **Suite 4 — Orphaned Dialogue** | `≤ 1.0%` | `3/764 (0.39%)` | **`1/768 (0.13%)`** | ✅ **PASS (-2)** |
| **Suite 4 — Slanted Panels Detected** | `≥ 12` | **`12`** | **`1`** (`-91.7%`) | ❌ **FAIL** |
| **Dark-Mode — `omniscient_reader_ch040` Slanted** | `≥ 7` | **`7`** | **`1`** (`-85.7%`) | ❌ **FAIL** |
| **Suite 4 — Total Frames / Cold CPU Wall Time** | `≤ 1.15× Slicer_B` | `465f` / `115.83s` (`19.31 s/ch`) | `486f` / `113.37s` (`18.90 s/ch`) | ✅ **PASS** |
| **Peak RSS (VM 16 GB RAM)** | `< 8 GB` | `6,663.4 MB` (shared process) | `6,663.4 MB` | ✅ **PASS** |

*\*Note on Suite 1/2 page-span evaluation: Suite 1 & 2 cases were evaluated from `ledger_110` full source-page spans `[y0_pg, y1_pg]` identically for both `v3` and `v4`, so all `v3` vs `v4` deltas are 100% apples-to-apples.*

---

## 3. Domain-Shift Diagnostics (Suite 3, Suite 4 & Dark-Mode Multi-Studio)

| Chapter / Suite | Model | YOLO Tiles | Raw Dets (`≥0.65`) | Mean Conf | Zero-Det Tile Rate | Stitched YOLO Panels | Stage 4 Fallback Rescues | Pan Vetoes (Trig/Calls) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`mount_hua_ch001` (S3)** | `v3` | `173` | **`271`** | `0.9187` | `4.0%` (`7`) | `151` | **`0`** | `0 / 0` |
| **`mount_hua_ch001` (S3)** | `v4` | `173` | `237` | `0.9058` | `6.9%` (`12`) | `142` | **`5`** | `0 / 0` |
| **Suite 4 Total (6 ch)** | `v3` | `571` | **`602`** | **`0.9132`** | **`4.4%`** (`25`) | `407` | **`58`** | `0 / 1` |
| **Suite 4 Total (6 ch)** | `v4` | `575` | `590` | `0.8699` | **`6.8%`** (`39`) | `410` | **`76` (+31%)** | **`1 / 1`** |
| **`pigpen_ch002` (Dark)** | `v3` | `57` | `62` | **`0.9200`** | **`7.0%`** (`4`) | `47` | `33` | `0 / 0` |
| **`pigpen_ch002` (Dark)** | `v4` | `57` | `59` | `0.8833` | **`19.3%`** (`11`) | `48` | `32` | `0 / 0` |
| **`sweet_home_ch002` (Dark)** | `v3` | `12` | `19` | `0.8782` | **`0.0%`** (`0`) | `17` | `106` | `0 / 0` |
| **`sweet_home_ch002` (Dark)** | `v4` | `12` | `18` | `0.9151` | **`16.7%`** (`2`) | `16` | `108` | `0 / 0` |
| **`omniscient_reader_ch040`** | `v3` | `101` | `100` | **`0.9139`** | `6.9%` (`7`) | `61` | `19` | `0 / 0` |
| **`omniscient_reader_ch040`** | `v4` | `101` | `124` | `0.8853` | `6.9%` (`7`) | `85` | `0` | `0 / 0` |

### Confidence Calibration Check (18 Standard 1,600px Tiles per Chapter)

| Chapter | Model | `conf ≥ 0.35` | `conf ≥ 0.50` | `conf ≥ 0.65` | Interpretation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`chapter_015` (Suite 4)** | `v3` | **`31`** | **`28`** | **`26`** | Higher recall across every threshold |
| **`chapter_015` (Suite 4)** | `v4` | `25` | `22` | `21` | **True recall gap (`-19%` even at `0.35`)**, not just under-confidence |
| **`omniscient_reader_ch040`** | `v3` | `29` | `27` | `23` | Outputs true slanted polygon masks (`7` slanted panels detected) |
| **`omniscient_reader_ch040`** | `v4` | `28` | `26` | `25` | Detects rectangular boxes well, but **masks collapse to axis-aligned rectangles** (`1` slanted panel) |

---

## 4. Per-Chapter Breakdown (Suite 4 & Dark-Mode)

| Chapter | `v3` Frames / Time | `v4` Frames / Time | `v3` (`face/bub/neck/stack/orph/sl`) | `v4` (`face/bub/neck/stack/orph/sl`) | `v3` vs `v4` Zero-Det % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `chapter_015` | `72f` / `16.84s` | `75f` / `16.46s` | `0 / 0 / 0 / 0 / 3 / 0` | `0 / 0 / 0 / 1 / 0 / 0` | `6.1%` vs `7.3%` |
| `chapter_050` | `96f` / `20.22s` | `99f` / `19.97s` | `0 / 0 / 0 / 0 / 0 / 4` | `0 / 0 / 0 / 0 / 0 / 1` | `4.3%` vs `7.5%` |
| `chapter_100` | `74f` / `16.78s` | `74f` / `16.05s` | `0 / 0 / 0 / 0 / 0 / 0` | `0 / 0 / 0 / 0 / 0 / 0` | `6.2%` vs `5.0%` |
| `chapter_160` | `74f` / `19.02s` | `78f` / `18.90s` | `0 / 0 / 0 / 0 / 0 / 3` | `0 / 0 / 0 / 0 / 0 / 0` | `1.0%` vs `8.1%` |
| `chapter_225` | `64f` / `19.00s` | `72f` / `17.92s` | `0 / 0 / 0 / 0 / 0 / 2` | `0 / 0 / 0 / 0 / 1 / 0` | `5.5%` vs `3.2%` |
| `chapter_290` | `85f` / `23.98s` | `88f` / `24.07s` | `0 / 0 / 0 / 0 / 0 / 3` | `0 / 0 / 0 / 0 / 0 / 0` | `4.0%` vs `8.7%` |
| `pigpen_ch002` | `80f` / `14.89s` | `80f` / `14.96s` | `0 / 0 / 0 / — / 0 / 0` | `0 / 0 / 0 / — / 0 / 0` | **`7.0%` vs `19.3%`** |
| `sweet_home_ch002` | `123f` / `13.27s` | `124f` / `13.27s` | `0 / 0 / 0 / — / 0 / 0` | `0 / 0 / 0 / — / 0 / 0` | **`0.0%` vs `16.7%`** |
| `omniscient_reader_ch040` | `80f` / `21.24s` | `78f` / `20.98s` | `0 / 0 / 0 / — / 0 / 7` | `0 / 0 / 0 / — / 0 / 1` | `6.9%` vs `6.9%` |

---

## 5. Root-Cause Diagnosis & Concrete Plan for Hybrid `v4.5`

`v4` actually demonstrated **two real strengths** worth keeping:
- **Bubble-inclusive framing**: reduced Suite 4 orphaned dialogue from `3/764` (`0.39%`) to **`1/768` (`0.13%`)** and fixed `S1-#48` (`5.43× → 2.81×`, bringing Suite 1 clean-split to **`40/41 = 97.6%`**).

However, training `v4` **exclusively** on synthetic YouTube-recap collages caused three clear failure modes on raw webtoon strips:
1. **Slanted-mask collapse (`12 → 1` in S4, `7 → 1` on ORV):** `v4` saw only `165` synthetic straight-line diagonal seams (`11%` of strips) and zero real hand-drawn action-manhwa diagonal gutters with ink bleeds/speedlines, so its segmentation head outputs rectangular masks on real slanted panels.
2. **Dark-mode zero-detection (`7% → 19.3%` on `pigpen`, `0% → 16.7%` on `sweet_home`):** YouTube recap panels are predominantly bright/medium-contrast; `v4` lost recall on low-key black-gutter horror tiles (`#000000`–`#141414`).
3. **True `vertical_pan` over-splitting (`S1-#37` missed, `chapter_225` false pan veto):** `v4` was never shown `> 3,000 px` continuous vertical reveals, so it splits continuous tall reveals into sub-panels inside `_yolo_vetoes_vertical_pan`.

### Recommended Next Step (`KEEP_V3_BUILD_HYBRID_V4_5`)
Keep **`v3` locked in production**, and build **`v4.5` (Hybrid Fine-Tune)** by starting from **`v3`'s checkpoint** (not COCO `yolo11n-seg.pt`) and mixing:
- **70% real raw webtoon dataset** (`phase2_yolo_seg_dataset_v3_full_gpu.zip` — preserves real slanted polygon masks, dark-mode horror recall, and `vertical_pan` integrity), +
- **30% curated multi-channel bubble-inclusive recap strips** (specifically the `bubble_protrusion`, `gradient_fade`, and multi-channel clean strips that drove `v4`'s `40/41` Suite 1 and `1/768` orphan win).

---

## 6. Deliverables
- Visual Diff PDF (`10 pages`, `2.1 MB`, side-by-side `Slicer_C + v3` vs `Slicer_C + v4`): [v3_vs_v4_real_visual_diff.pdf](file:///C:/Users/PMYLS/.gemini/antigravity/brain/574166a2-8b19-424e-9e36-00ce6b2aefda/v3_vs_v4_real_visual_diff.pdf)
- Synced to Google Drive:
  - `gdrive:reports/phase5_v3_vs_v4_real_benchmark.md`
  - `gdrive:reports/v3_vs_v4_real_visual_diff.pdf`
