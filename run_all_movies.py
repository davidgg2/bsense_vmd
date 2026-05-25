"""Batch driver: walk movie folders, run the fusion pipeline on each.

Default scan:
    D:\\bsense\\movies
    D:\\bsense\\movies180526
    D:\\bsense\\movies_from_bsense

Supports --recursive to walk subfolders too.
Skips videos whose fused output already exists (unless --overwrite).
Writes D:\\bsense\\fusion_tracker\\run_summary.json at the end.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dual_fusion_tracker import load_config, process_video  # noqa: E402


VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v"}
DEFAULT_FOLDERS = [
    r"D:\bsense\movies",
    r"D:\bsense\movies180526",
    r"D:\bsense\movies_from_bsense",
]


def _scan(roots: List[Path], recursive: bool) -> List[Path]:
    out: List[Path] = []
    seen: set = set()
    for r in roots:
        if not r.exists():
            print(f"[scan] skipping missing: {r}", flush=True)
            continue
        if r.is_file():
            if r.suffix.lower() in VIDEO_EXTS:
                out.append(r)
            continue
        it = r.rglob("*") if recursive else r.iterdir()
        for f in it:
            if not f.is_file():
                continue
            if f.suffix.lower() not in VIDEO_EXTS:
                continue
            rp = f.resolve()
            if rp in seen:
                continue
            seen.add(rp)
            out.append(f)
    return sorted(out)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--movies-root", action="append", default=None,
                   help="Root folder(s) to scan. Repeat for many. "
                        f"Defaults to: {', '.join(DEFAULT_FOLDERS)}")
    p.add_argument("--recursive", action="store_true",
                   help="Walk subfolders recursively")
    p.add_argument("--output-root", default=r"D:\bsense\fusion_tracker")
    p.add_argument("--config", default=None)
    p.add_argument("--side-by-side", action="store_true")
    p.add_argument("--no-yolo", action="store_true")
    p.add_argument("--no-vmd", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--frame-skip-yolo", type=int, default=None)
    p.add_argument("--frame-skip-vmd", type=int, default=None)
    p.add_argument("--imgsz", type=int, default=None)
    p.add_argument("--half", action="store_true", default=None)
    p.add_argument("--yolo-model", default=None)
    p.add_argument("--tinycnn-model", default=None)
    p.add_argument("--limit", type=int, default=0,
                   help="Process only the first N videos (debug)")
    args = p.parse_args()

    roots = ([Path(s) for s in args.movies_root]
             if args.movies_root else [Path(s) for s in DEFAULT_FOLDERS])
    videos = _scan(roots, args.recursive)
    if args.limit > 0:
        videos = videos[:args.limit]
    print(f"[batch] {len(videos)} video(s) to process.", flush=True)

    cfg = load_config(args.config)
    if args.side_by_side:
        cfg.setdefault("output", {})["side_by_side"] = True
    if args.no_yolo:
        cfg["run_yolo"] = False
    if args.no_vmd:
        cfg["run_vmd"] = False
    if args.frame_skip_yolo is not None:
        cfg["frame_skip_yolo"] = args.frame_skip_yolo
    if args.frame_skip_vmd is not None:
        cfg["frame_skip_vmd"] = args.frame_skip_vmd
    if args.imgsz is not None:
        cfg.setdefault("yolo", {})["imgsz"] = args.imgsz
    if args.half:
        cfg["half"] = True
    if args.yolo_model:
        cfg.setdefault("yolo", {})["model_path"] = args.yolo_model
    if args.tinycnn_model:
        cfg.setdefault("vmd", {})["tinycnn_model_path"] = args.tinycnn_model

    out_root = Path(args.output_root)
    per_video: List[Dict] = []
    t0 = time.time()
    processed = 0
    skipped = 0
    total_frames = 0
    total_tracks = 0
    for i, v in enumerate(videos, 1):
        print(f"[batch] [{i}/{len(videos)}] {v.name}", flush=True)
        try:
            info = process_video(v, out_root, cfg,
                                 overwrite=args.overwrite)
        except Exception as e:  # noqa: BLE001
            print(f"  ERROR: {type(e).__name__}: {e}", flush=True)
            info = {"video": v.name, "status": "error",
                    "reason": f"{type(e).__name__}: {e}"}
        per_video.append(info)
        if info.get("status") == "ok":
            processed += 1
            total_frames += info.get("frames", 0)
            total_tracks += info.get("tracks_exported", 0)
        elif info.get("status") == "skipped":
            skipped += 1

    elapsed = time.time() - t0
    summary = {
        "movies_processed":  processed,
        "movies_skipped":    skipped,
        "movies_total":      len(videos),
        "total_frames":      total_frames,
        "total_tracks":      total_tracks,
        "elapsed_seconds":   round(elapsed, 1),
        "average_fps":       round(total_frames / max(elapsed, 1e-6), 2),
        "per_video":         per_video,
    }
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "run_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8",
    )
    print(f"\n[batch] done.  processed={processed}  skipped={skipped}  "
          f"elapsed={elapsed:.1f}s  avg_fps={summary['average_fps']:.1f}",
          flush=True)
    print(f"[batch] summary -> {out_root / 'run_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
