"""Per-video runtime: YOLO branch + VMD+TinyCNN branch -> FusionCore -> outputs.

Usage:
    python dual_fusion_tracker.py \
        --input  D:\\bsense\\movies\\night_20260511_111600.mp4 \
        --output-dir D:\\bsense\\fusion_tracker \
        --config config.yaml \
        --side-by-side

Outputs (all under --output-dir):
    out/<stem>_fused.mp4         fused boxes + class + id drawn on the frame
    out/<stem>_4pane.mp4         (when --side-by-side) original | yolo | vmd | fused
    json/<stem>.tracks.json      tracks + per-frame annotations
    logs/<stem>.log              per-frame timing summary
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fusion_core import FusionCore, GlobalTrack  # noqa: E402
from simple_track import Detection  # noqa: E402
from vmd_tinycnn_branch import VmdTinyCnnBranch  # noqa: E402
from yolo_branch import YoloBranch  # noqa: E402


CLASS_COLORS = {
    "person":  (0, 255, 0),
    "vehicle": (0, 165, 255),
    "car":     (0, 165, 255),
    "truck":   (255, 0, 255),
    "bus":     (255, 255, 0),
    "clutter": (128, 128, 128),
}
SOURCE_TAG_COLOR = {
    "yolo_only": (255, 255, 255),
    "vmd_only":  (180, 180, 180),
    "fused":     (255, 200, 0),
}


def load_config(path: Optional[str]) -> Dict:
    if not path:
        path = str(Path(__file__).resolve().parent / "config.yaml")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _deep_update(dst: Dict, src: Dict) -> Dict:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_update(dst[k], v)
        else:
            dst[k] = v
    return dst


def _draw_global_tracks(canvas: np.ndarray, tracks: List[GlobalTrack],
                        draw_trail: bool, trail_len: int,
                        min_frames_to_draw: int = 0) -> None:
    for t in tracks:
        if t.missed != 0:
            continue
        if t.frames_seen < min_frames_to_draw:
            # V3: don't draw boxes that the JSON gate would reject.
            continue
        x, y, w, h = t.bbox
        color = CLASS_COLORS.get(t.class_name, (200, 200, 200))
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)
        label = f"#{t.id} {t.class_name} {t.confidence:.2f}"
        cv2.putText(canvas, label, (x, max(15, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(canvas, label, (x, max(15, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        # Source badge under the box
        src_color = SOURCE_TAG_COLOR.get(t.current_source, (200, 200, 200))
        cv2.putText(canvas, t.current_source, (x, y + h + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, src_color, 1, cv2.LINE_AA)
        if draw_trail and len(t.trail) > 1:
            pts = list(t.trail)[-trail_len:]
            for a, b in zip(pts[:-1], pts[1:]):
                cv2.line(canvas, a, b, color, 1, cv2.LINE_AA)


def _draw_branch_dets(canvas: np.ndarray, dets: List[Detection],
                      color: tuple) -> None:
    for d in dets:
        x, y, w, h = d.bbox
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)
        cv2.putText(canvas, f"{d.class_name} {d.conf:.2f}",
                    (x, max(15, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)


def process_video(input_path: Path, output_root: Path, cfg: Dict,
                  overwrite: bool = False) -> Dict:
    out_dir = output_root / "out"
    json_dir = output_root / "json"
    log_dir = output_root / "logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    fused_path = out_dir / f"{input_path.stem}_fused.mp4"
    sbs_path   = out_dir / f"{input_path.stem}_4pane.mp4"
    json_path  = json_dir / f"{input_path.stem}.tracks.json"
    log_path   = log_dir / f"{input_path.stem}.log"

    if not overwrite and fused_path.exists():
        return {"video": input_path.name, "status": "skipped",
                "reason": "fused output exists"}

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        return {"video": input_path.name, "status": "error",
                "reason": "cannot open input"}
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    side_by_side = bool(cfg.get("output", {}).get("side_by_side", False))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer_fused = cv2.VideoWriter(str(fused_path), fourcc, fps, (W, H))
    writer_sbs = (cv2.VideoWriter(str(sbs_path), fourcc, fps, (W * 4, H))
                  if side_by_side else None)

    frame_skip_yolo = max(1, int(cfg.get("frame_skip_yolo", 1)))
    frame_skip_vmd  = max(1, int(cfg.get("frame_skip_vmd",  1)))

    # Build branches.
    branches = []
    yolo: Optional[YoloBranch] = None
    vmd: Optional[VmdTinyCnnBranch] = None
    if cfg.get("run_yolo", True):
        yc = cfg["yolo"]
        yolo = YoloBranch(
            model_path=yc["model_path"],
            fps=fps,
            imgsz=yc.get("imgsz", 640),
            conf=yc.get("conf", 0.40),
            iou_nms=yc.get("iou_nms", 0.45),
            iou_track=yc.get("iou_track", 0.30),
            max_age=yc.get("max_age", 15),
            min_hits=yc.get("min_hits", 1),
            device=cfg.get("device", "cuda"),
            half=cfg.get("half", False),
            min_seconds=yc.get("min_seconds", 0.5),
            high_conf=yc.get("high_conf", 0.65),
            min_high_conf_hits=yc.get("min_high_conf_hits", 2),
            publish_conf=yc.get("publish_conf", 0.0),
            min_bbox_area=yc.get("min_bbox_area", 0),
            frame_skip=frame_skip_yolo,
            # Default centroid_gate scales with frame_skip so we can
            # still match the same object across multi-frame YOLO steps.
            # Capped at 200 px to avoid linking unrelated objects in
            # busy scenes.
            centroid_gate=yc.get(
                "centroid_gate",
                min(50.0 * frame_skip_yolo, 200.0),
            ),
        )
        branches.append(("yolo", yolo))
    if cfg.get("run_vmd", True):
        vc = cfg["vmd"]
        vmd = VmdTinyCnnBranch(
            tinycnn_model_path=vc["tinycnn_model_path"],
            fps=fps,
            channels=vc.get("channels", 1),
            img_size=vc.get("img_size", 96),
            bbox_scale=vc.get("bbox_scale", 4.0),
            conf_thresh=vc.get("conf_thresh", 0.50),
            min_seconds=vc.get("min_seconds", 1.5),
            min_hits=vc.get("min_hits", 0),
            max_distance=vc.get("max_distance", 30.0),
            max_age=vc.get("max_age", 10),
            mog2_history=vc.get("mog2_history", 300),
            mog2_var_thr=vc.get("mog2_var_thr", 12.0),
            morph_open_ksize=vc.get("morph_open_ksize", 3),
            morph_close_ksize=vc.get("morph_close_ksize", 5),
            morph_close_iters=vc.get("morph_close_iters", 2),
            min_contour_area=vc.get("min_contour_area", 10),
            max_contour_area=vc.get("max_contour_area", 3000),
            aspect_min=vc.get("aspect_min", 0.2),
            aspect_max=vc.get("aspect_max", 5.0),
            min_bbox_area=vc.get("min_bbox_area", 0),
            frame_skip=frame_skip_vmd,
            device=cfg.get("device", "cuda"),
        )
        branches.append(("vmd", vmd))

    fusion = FusionCore(
        iou_match=cfg["fusion"].get("iou_match", 0.25),
        centroid_match=cfg["fusion"].get("centroid_match", 30.0),
        max_age=cfg["fusion"].get("max_age", 20),
        prefer_yolo_above=cfg["fusion"].get("prefer_yolo_above", 0.50),
    )

    last_yolo_dets: List[Detection] = []
    draw_trail = cfg["output"].get("draw_trajectories", True)
    trail_len = int(cfg["output"].get("trail_len", 30))
    min_frames_to_draw = int(cfg["output"].get("min_frames_to_draw", 0))

    print(f"[{input_path.name}] {W}x{H} @ {fps:.1f} fps  frames={total}",
          flush=True)
    if yolo is not None:
        print(f"  branch: {yolo.description}", flush=True)
    if vmd is not None:
        print(f"  branch: {vmd.description}", flush=True)

    frame_idx = 0
    t0 = time.time()
    log_lines: List[str] = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = (cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if frame.ndim == 3 else frame)

        # YOLO branch (with optional frame skip)
        if yolo is not None and (frame_idx % frame_skip_yolo) == 0:
            last_yolo_dets = yolo.step(frame, frame_idx)
        yolo_dets = last_yolo_dets if yolo is not None else []

        # VMD branch (MOG2 always sees every frame; NN call only on
        # non-skipped frames)
        vmd_dets: List[Detection] = []
        if vmd is not None:
            classify = (frame_idx % frame_skip_vmd) == 0
            vmd_dets = vmd.step(gray, frame_idx, classify=classify)

        live = fusion.step(frame_idx, yolo_dets, vmd_dets)

        # ---- drawing ----
        fused_canvas = (cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                        if frame.ndim != 3 else frame.copy())
        _draw_global_tracks(fused_canvas, fusion.tracks, draw_trail,
                            trail_len, min_frames_to_draw)
        cv2.putText(fused_canvas,
                    f"f{frame_idx}/{total}  tracks_live={len(live)}  "
                    f"total_ids={fusion._next_id - 1}",
                    (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 255, 255), 1, cv2.LINE_AA)
        writer_fused.write(fused_canvas)

        if writer_sbs is not None:
            base_bgr = (cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                        if frame.ndim != 3 else frame.copy())
            yolo_panel = base_bgr.copy()
            vmd_panel  = base_bgr.copy()
            _draw_branch_dets(yolo_panel, yolo_dets, (0, 200, 255))
            _draw_branch_dets(vmd_panel,  vmd_dets, (255, 200, 0))
            cv2.putText(base_bgr,  "original",  (8, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(yolo_panel, "yolo",     (8, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(vmd_panel,  "vmd+nn",   (8, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(fused_canvas, "fused",  (8, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 255, 255), 1, cv2.LINE_AA)
            sbs = np.concatenate([base_bgr, yolo_panel, vmd_panel,
                                  fused_canvas], axis=1)
            writer_sbs.write(sbs)

        frame_idx += 1
        if frame_idx % 100 == 0 or frame_idx == total:
            dt = time.time() - t0
            line = (f"  f{frame_idx}/{total}  "
                    f"{frame_idx / max(dt, 1e-6):.1f} fps  "
                    f"yolo_dets={len(yolo_dets)} vmd_dets={len(vmd_dets)} "
                    f"global_live={len(live)}")
            print(line, flush=True)
            log_lines.append(line)

    cap.release()
    writer_fused.release()
    if writer_sbs is not None:
        writer_sbs.release()

    elapsed = time.time() - t0
    log_lines.append(f"DONE {input_path.name}  "
                     f"frames={frame_idx}  elapsed={elapsed:.1f}s  "
                     f"avg_fps={frame_idx / max(elapsed, 1e-6):.1f}")
    log_path.write_text("\n".join(log_lines), encoding="utf-8")

    # Export JSON
    video_meta = {
        "video":  str(input_path),
        "fps":    fps,
        "width":  W,
        "height": H,
        "frames": frame_idx,
    }
    export = fusion.export_dict(
        video_meta,
        min_frames_for_export=cfg["fusion"].get("min_frames_for_export", 1),
    )

    # Per-source counts on exported tracks (yolo-only / vmd-only / fused).
    yolo_only = 0
    vmd_only  = 0
    fused_n   = 0
    for tr in export["tracks"]:
        srcs = set(tr.get("sources", []))
        if srcs == {"yolo"}:
            yolo_only += 1
        elif srcs == {"vmd"}:
            vmd_only += 1
        elif srcs == {"yolo", "vmd"}:
            fused_n += 1

    # Average publish delay across whichever branches actually published.
    branch_delays: List[float] = []
    if yolo is not None:
        branch_delays += yolo.publish_delays
    if vmd is not None:
        branch_delays += vmd.publish_delays
    avg_publish_delay_sec = (sum(branch_delays) / len(branch_delays)
                             if branch_delays else 0.0)

    metrics = {
        "tracks_published":            len(export["tracks"]),
        "yolo_only_tracks":            yolo_only,
        "vmd_only_tracks":             vmd_only,
        "fused_tracks":                fused_n,
        "avg_publish_delay_seconds":   round(avg_publish_delay_sec, 3),
        "publish_delay_samples":       len(branch_delays),
        "yolo_rejected_lifetime":      (yolo.rejected_lifetime
                                        if yolo is not None else 0),
        "vmd_rejected_lifetime":       (vmd.rejected_lifetime
                                        if vmd is not None else 0),
        "yolo_publish_delays_sec":     [round(d, 3) for d in (
            yolo.publish_delays if yolo is not None else [])],
        "vmd_publish_delays_sec":      [round(d, 3) for d in (
            vmd.publish_delays if vmd is not None else [])],
    }
    export["metrics"] = metrics
    json_path.write_text(json.dumps(export, indent=2), encoding="utf-8")

    return {
        "video":              input_path.name,
        "status":             "ok",
        "frames":             frame_idx,
        "elapsed_seconds":    elapsed,
        "avg_fps":            frame_idx / max(elapsed, 1e-6),
        "tracks_exported":    len(export["tracks"]),
        "fused_video":        str(fused_path),
        "sbs_video":          str(sbs_path) if writer_sbs is not None else "",
        "json":               str(json_path),
        "log":                str(log_path),
        **metrics,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True)
    p.add_argument("--output-dir", default=r"D:\bsense\fusion_tracker")
    p.add_argument("--config", default=None)
    p.add_argument("--side-by-side", action="store_true",
                   help="Write the 4-pane debug video (overrides config)")
    p.add_argument("--no-yolo", action="store_true",
                   help="Disable YOLO branch (overrides config)")
    p.add_argument("--no-vmd", action="store_true",
                   help="Disable VMD branch (overrides config)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--frame-skip-yolo", type=int, default=None)
    p.add_argument("--frame-skip-vmd", type=int, default=None)
    p.add_argument("--imgsz", type=int, default=None)
    p.add_argument("--half", action="store_true", default=None)
    p.add_argument("--yolo-model", default=None)
    p.add_argument("--tinycnn-model", default=None)
    args = p.parse_args()

    cfg = load_config(args.config)
    # CLI overrides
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

    info = process_video(Path(args.input), Path(args.output_dir),
                         cfg, overwrite=args.overwrite)
    print(json.dumps(info, indent=2), flush=True)
    return 0 if info.get("status") in ("ok", "skipped") else 1


if __name__ == "__main__":
    sys.exit(main())
