#!/usr/bin/env python3
"""
Fast non-invasive confidence-floor sweep on YOLO11n-seg v5:
  conf = 0.65 (baseline) vs 0.58 vs 0.55
Evaluates Suite 3 (mount-hua ch001), Suite 4 (6 unseen chapters),
Dark-Mode Multi-Studio (pigpen_ch002, sweet_home_ch002, omniscient_reader_ch040),
and chap_009 Opening Title — zero edits to Slicer_C or live default v3.
"""
import gc, json, os, sys, threading
from pathlib import Path
import numpy as np

sys.path.insert(0, "/home/azureuser/manhwa-recap-studio-v3")
import pipeline.slicer_b_module as sb
import pipeline.slicer_c_module as sc

V5_ONNX = "/home/azureuser/manhwa-recap-studio-v3/pipeline/models/panel-seg/yolo11n_manhwa_panel_seg_v5_640.onnx"
RAW_ROOT = Path("/tmp/ab_bench/nano_raw")
MH_DIR = Path("/tmp/ab_bench/mount_hua_src/mount-hua/chapter_001")
DARK_TMP = Path("/tmp/ab_bench/dark_sample")

S4_CHS = ["chapter_015", "chapter_050", "chapter_100", "chapter_160", "chapter_225", "chapter_290"]
DARK_CHS = [
    ("pigpen_ch002", DARK_TMP / "pigpen_ch002" / "chapter_002"),
    ("sweet_home_ch002", DARK_TMP / "sweet_home_ch002" / "chapter_002"),
    ("omniscient_reader_ch040", DARK_TMP / "omniscient_reader_ch040" / "chapter_040"),
]
CONFS = [0.65, 0.58, 0.55]

_lock = threading.Lock()
_active_diag = None
_override_conf = 0.65
_orig_infer = sc._infer_tile_yolo11_seg
_orig_veto = sc._yolo_vetoes_vertical_pan
_orig_stitch = sc._stitch_detections

def _wrapped_infer(sess, tile_rgb, conf_thresh=0.65, iou_thresh=0.45, imgsz=640):
    # Only override main panel-seg calls (0.65); leave _yolo_vetoes_vertical_pan (0.72) untouched!
    is_main = abs(conf_thresh - 0.65) < 1e-6
    eff_conf = _override_conf if is_main else conf_thresh
    dets = _orig_infer(sess, tile_rgb, conf_thresh=eff_conf, iou_thresh=iou_thresh, imgsz=imgsz)
    if _active_diag is not None and is_main:
        with _lock:
            _active_diag["tiles"] += 1
            if len(dets) == 0:
                _active_diag["zero_det_tiles"] += 1
            else:
                _active_diag["raw_dets"] += len(dets)
                for d in dets:
                    _active_diag["confs"].append(float(d.get("conf", 0.0)))
    return dets

def _wrapped_veto(sessions, strip, sa, sb_y, W, H):
    res = _orig_veto(sessions, strip, sa, sb_y, W, H)
    if _active_diag is not None:
        with _lock:
            _active_diag["pan_veto_calls"] += 1
            if res:
                _active_diag["pan_veto_triggered"] += 1
    return res

def _wrapped_stitch(all_dets, H, W):
    stitched = _orig_stitch(all_dets, H, W)
    if _active_diag is not None:
        with _lock:
            _active_diag["stitched_yolo_panels"] += len(stitched)
    return stitched

sc._infer_tile_yolo11_seg = _wrapped_infer
sc._yolo_vetoes_vertical_pan = _wrapped_veto
sc._stitch_detections = _wrapped_stitch

def count_orphans(frames, dialogue_boxes, dropped_ranges=None):
    dropped_ranges = dropped_ranges or []
    orphans = total_story = 0
    for db in dialogue_boxes:
        bx1, by1, bx2, by2 = float(db[0]), float(db[1]), float(db[2]), float(db[3])
        if any(min(by2, dy2) - max(by1, dy1) > 0.5 * max(1.0, by2 - by1) for (dy1, dy2) in dropped_ranges):
            continue
        total_story += 1
        ba = max(1.0, (bx2 - bx1) * (by2 - by1))
        best_ov = 0.0
        for f in frames:
            fx1, fy1, fx2, fy2 = f["global_box"]
            ix = max(0.0, min(bx2, fx2) - max(bx1, fx1))
            iy = max(0.0, min(by2, fy2) - max(by1, fy1))
            best_ov = max(best_ov, (ix * iy) / ba)
        if best_ov < 0.40:
            orphans += 1
    return orphans, total_story

def eval_chapter_confs(ch_dir: Path, tag: str):
    global _active_diag, _override_conf
    pages = sorted([p for p in ch_dir.glob("*.*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")])
    os.environ["RECAP_PANEL_SEG_ONNX"] = V5_ONNX
    per_c = {}
    strip = None
    for c in CONFS:
        _override_conf = c
        _active_diag = {"tiles": 0, "zero_det_tiles": 0, "raw_dets": 0, "confs": [], "pan_veto_calls": 0, "pan_veto_triggered": 0, "stitched_yolo_panels": 0}
        frames, st, sp, dt, drops = sc.run_slicer_c_on_chapter(pages, chapter_tag=f"{tag}_c{int(c*100)}", return_dropped_ranges=True)
        d = _active_diag
        _active_diag = None
        if strip is None:
            strip = st
        fb = sum(1 for f in frames if f.get("src_t") in ("gap_dp", "gap_recover") or f.get("src_b") in ("gap_dp", "gap_recover"))
        if fb == 0 and len(frames) > d["stitched_yolo_panels"]:
            fb = max(0, len(frames) - d["stitched_yolo_panels"])
        per_c[str(c)] = {
            "frames": frames, "dt": round(dt, 2), "drops": drops,
            "diag": {
                "tiles": d["tiles"],
                "zero_det_tiles": d["zero_det_tiles"],
                "zero_det_rate_pct": round(100.0 * d["zero_det_tiles"] / max(1, d["tiles"]), 1),
                "raw_dets": d["raw_dets"],
                "mean_conf": round(float(np.mean(d["confs"])), 4) if d["confs"] else 0.0,
                "stitched_yolo_panels": d["stitched_yolo_panels"],
                "fallback_rescues": fb,
                "pan_veto_calls": d["pan_veto_calls"],
                "pan_veto_triggered": d["pan_veto_triggered"],
            },
        }
    os.environ.pop("RECAP_PANEL_SEG_ONNX", None)
    faces, all_b, _, _, _, dial = sb.detect_faces_and_bubbles_b(strip, stride_overlap=0.20, fast_bub=False)
    out = {}
    for c in CONFS:
        k = str(c)
        fr = per_c[k]["frames"]
        qa = sb.run_qa_checks_on_chapter_b(strip, fr, faces, dial, all_b)
        orph, tot_d = count_orphans(fr, dial, per_c[k]["drops"])
        unint_2400 = sum(1 for f in fr if (f["global_box"][3] - f["global_box"][1]) > 2400 and f.get("panel_type") != "vertical_pan")
        out[k] = {
            "frames": len(fr), "dt": per_c[k]["dt"],
            "face": qa["face_cuts"], "bub": qa["bubble_cuts"], "neck": qa["neck_cuts"],
            "miss_sl": qa.get("missed_slanted_gutters", 0), "stack": qa.get("stacked_bubble_only", 0),
            "slivers": qa.get("slivers", 0), "unint_2400": unint_2400,
            "orph": orph, "tot_dial": tot_d,
            "slanted": sum(1 for f in fr if f["angle_top"] != 0 or f["angle_bot"] != 0),
            "diag": per_c[k]["diag"],
        }
    del strip; gc.collect()
    return out

results = {"suite3": {}, "suite4": {}, "dark": {}, "chap009_title_ok": {}}

print("=== SUITE 3 (mount-hua ch001) ===", flush=True)
results["suite3"] = eval_chapter_confs(MH_DIR, "mh001")
for c in CONFS:
    r = results["suite3"][str(c)]
    print(f"  conf={c:.2f}: frames={r['frames']} face={r['face']} bub={r['bub']} stack={r['stack']} sliv={r['slivers']} >2400={r['unint_2400']} orph={r['orph']} | dets={r['diag']['raw_dets']} zdet={r['diag']['zero_det_rate_pct']}% rescues={r['diag']['fallback_rescues']}", flush=True)

print("\n=== SUITE 4 (6 Held-Out Unseen Chapters) ===", flush=True)
s4_agg = {str(c): {"frames": 0, "face": 0, "bub": 0, "neck": 0, "miss_sl": 0, "stack": 0, "slivers": 0, "orph": 0, "tot_dial": 0, "slanted": 0, "tiles": 0, "zdet": 0, "raw_dets": 0, "stitched": 0, "rescues": 0, "veto_trig": 0, "veto_calls": 0, "dt": 0.0} for c in CONFS}
for ch in S4_CHS:
    res = eval_chapter_confs(RAW_ROOT / ch, ch)
    results["suite4"][ch] = res
    line = f"  {ch}:"
    for c in CONFS:
        k = str(c)
        r = res[k]
        d = r["diag"]
        a = s4_agg[k]
        for f_k in ("frames", "face", "bub", "neck", "miss_sl", "stack", "slivers", "orph", "tot_dial", "slanted"):
            a[f_k] += r[f_k]
        a["tiles"] += d["tiles"]; a["zdet"] += d["zero_det_tiles"]; a["raw_dets"] += d["raw_dets"]
        a["stitched"] += d["stitched_yolo_panels"]; a["rescues"] += d["fallback_rescues"]
        a["veto_trig"] += d["pan_veto_triggered"]; a["veto_calls"] += d["pan_veto_calls"]
        a["dt"] += r["dt"]
        line += f" | c={c:.2f}: sl={r['slanted']} zdet={d['zero_det_rate_pct']}% rsc={d['fallback_rescues']} def={r['face']}/{r['bub']}/{r['neck']}/{r['stack']}/{r['slivers']}"
    print(line, flush=True)

print("\n--- SUITE 4 AGGREGATE ---", flush=True)
for c in CONFS:
    a = s4_agg[str(c)]
    zpct = round(100.0 * a["zdet"] / max(1, a["tiles"]), 2)
    opct = round(100.0 * a["orph"] / max(1, a["tot_dial"]), 2)
    print(f"  conf={c:.2f}: frames={a['frames']} face={a['face']} bub={a['bub']} neck={a['neck']} miss_sl={a['miss_sl']} stack={a['stack']} sliv={a['slivers']} orph={a['orph']}/{a['tot_dial']}({opct}%) slanted={a['slanted']} | raw_dets={a['raw_dets']} zdet={zpct}%({a['zdet']}/{a['tiles']}) stitched={a['stitched']} rescues={a['rescues']} vetoes={a['veto_trig']}/{a['veto_calls']} wall={a['dt']:.1f}s", flush=True)
results["suite4_agg"] = s4_agg

print("\n=== DARK-MODE MULTI-STUDIO ===", flush=True)
for tag, cdir in DARK_CHS:
    res = eval_chapter_confs(cdir, tag)
    results["dark"][tag] = res
    for c in CONFS:
        r = res[str(c)]
        d = r["diag"]
        print(f"  {tag:<24} c={c:.2f}: f={r['frames']} sl={r['slanted']:2d} face={r['face']} bub={r['bub']} neck={r['neck']} orph={r['orph']} | dets={d['raw_dets']:3d} zdet={d['zero_det_rate_pct']:4.1f}% stitched={d['stitched_yolo_panels']:2d} rescues={d['fallback_rescues']:3d}", flush=True)

# Check chap_009 Opening Title intact at each conf
ch09_pages = sorted([p for p in (RAW_ROOT / "chapter_009").glob("*.*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")])
os.environ["RECAP_PANEL_SEG_ONNX"] = V5_ONNX
for c in CONFS:
    _override_conf = c
    fr09, _, _, _, _ = sc.run_slicer_c_on_chapter(ch09_pages, chapter_tag=f"ch09_c{int(c*100)}", return_dropped_ranges=True)
    ok09 = bool(fr09 and fr09[0]["global_box"][1] <= 300 and (fr09[0]["global_box"][3] - fr09[0]["global_box"][1]) >= 400)
    results["chap009_title_ok"][str(c)] = ok09
os.environ.pop("RECAP_PANEL_SEG_ONNX", None)
print("\nchap_009 title intact:", results["chap009_title_ok"], flush=True)

Path("/tmp/v5_conf_sweep_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
print("V5_CONF_SWEEP_COMPLETE", flush=True)
