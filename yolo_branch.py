"""YOLO inference branch with a lightweight per-class IoU tracker.

Reuses `D:\\bsense\\best_shalom\\best 1.pt` (or any .pt / .engine /
.onnx that ultralytics can load).  YOLO produces detections; the local
`SimpleTrack` instance grows IDs across frames.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from simple_track import Detection, SimpleTrack, step_simple_tracker


class YoloBranch:
    def __init__(
        self,
        model_path: str,
        fps: float = 25.0,
        imgsz: int = 640,
        conf: float = 0.40,
        iou_nms: float = 0.45,
        iou_track: float = 0.30,
        max_age: int = 15,
        min_hits: int = 1,
        device: str = "cuda",
        half: bool = False,
        # False-alarm filter: track is only published after it has lived
        # `min_seconds` AND has `min_high_conf_hits` updates with conf
        # >= `high_conf`.  Set min_seconds=0 + min_high_conf_hits=0 to
        # disable.
        min_seconds: float = 0.5,
        high_conf: float = 0.65,
        min_high_conf_hits: int = 2,
        # V3: non-sticky publication. When > 0, a confirmed track stops
        # being emitted if its CURRENT frame conf falls below this. Without
        # this, a track that briefly hit `high_conf` twice keeps drawing
        # forever even when conf drifts back to the floor.
        publish_conf: float = 0.0,
        # V3.3: drop detections whose bbox area (w*h, in pixels^2) is below
        # this floor. 0 disables. Suppresses small blip detections that
        # birthed false tracks in featureless terrain.
        min_bbox_area: int = 0,
        # V3.3: how many source frames pass between two consecutive
        # YoloBranch.step() calls. The branch needs this to convert
        # `t.lifetime` (a step-call count) into a real-time span when
        # frame-skipping is active. Set to 1 when step is called every
        # frame.
        frame_skip: int = 1,
        # V3.3.1: centroid_gate is the max pixel distance allowed between
        # a track's predicted centroid and a new detection for fallback
        # matching (after IoU). Tuned for skip=1; at skip>1 the same
        # object can move much further between YOLO inferences (~12 px/
        # frame x skip), so the gate must grow with frame_skip or no
        # match ever lands and every step births a new one-hit track.
        # Caller may override; otherwise dual_fusion_tracker passes a
        # scaled default.
        centroid_gate: float = 50.0,
    ) -> None:
        from ultralytics import YOLO

        self.model_path = model_path
        self.fps = float(fps)
        self.frame_skip = max(1, int(frame_skip))
        self.imgsz = imgsz
        self.conf = conf
        self.iou_nms = iou_nms
        self.iou_track = iou_track
        self.max_age = max_age
        self.min_hits = min_hits
        self.device = device
        self.half = half
        self.min_seconds = float(min_seconds)
        self.high_conf = high_conf
        self.min_high_conf_hits = min_high_conf_hits
        self.publish_conf = publish_conf
        self.min_bbox_area = max(0, int(min_bbox_area))
        self.centroid_gate = float(centroid_gate)
        self.model = YOLO(model_path)
        self.class_names: Dict[int, str] = self.model.names

        self.tracks: List[SimpleTrack] = []
        self.next_id: int = 1
        # Counters for the metrics summary.
        self.rejected_lifetime: int = 0
        self.publish_delays: List[float] = []   # seconds, one per track first publish

    @property
    def description(self) -> str:
        step_interval = self.frame_skip / max(self.fps, 1e-6)
        return (f"YOLO[{Path(self.model_path).name}, imgsz={self.imgsz}, "
                f"conf={self.conf}, frame_skip={self.frame_skip} "
                f"(step={step_interval*1000:.0f}ms), "
                f"track: iou>={self.iou_track} or cdist<={self.centroid_gate:.0f}px, "
                f"confirm: span>={self.min_seconds:.2f}s & "
                f">={self.min_hits}x hits & "
                f">={self.min_high_conf_hits}x conf>={self.high_conf}, "
                f"classes={list(self.class_names.values())}]")

    def step(self, frame_bgr: np.ndarray, frame_idx: int) -> List[Detection]:
        """Run YOLO on this frame, advance the per-class IoU tracker."""
        results = self.model.predict(
            source=frame_bgr,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou_nms,
            device=self.device,
            half=self.half,
            verbose=False,
        )
        r = results[0]
        dets: List[Detection] = []
        if r.boxes is not None and len(r.boxes) > 0:
            xywh = r.boxes.xywh.cpu().numpy()
            cls = r.boxes.cls.cpu().numpy().astype(int)
            confs = r.boxes.conf.cpu().numpy()
            for (cx, cy, bw, bh), c, cf in zip(xywh, cls, confs):
                x = int(round(cx - bw / 2.0))
                y = int(round(cy - bh / 2.0))
                w = int(round(bw))
                h = int(round(bh))
                if self.min_bbox_area > 0 and w * h < self.min_bbox_area:
                    continue
                dets.append(Detection(
                    bbox=(x, y, w, h),
                    class_name=self.class_names.get(int(c), str(int(c))),
                    conf=float(cf),
                ))

        self.next_id = step_simple_tracker(
            self.tracks, dets, frame_idx,
            next_id=self.next_id,
            iou_gate=self.iou_track,
            centroid_gate=self.centroid_gate,
            max_age=self.max_age,
            per_class=True,
            high_conf_threshold=self.high_conf,
        )
        # Publication gates:
        #   (a) currently matched (missed == 0)
        #   (b) hits >= min_hits
        #   (c) observed span >= min_seconds, where
        #       span = (lifetime - 1) * frame_skip / fps   (real time)
        #   (d) high_conf_hits >= min_high_conf_hits
        #   (e) publish_conf gate (non-sticky)
        # We compute the gates separately so we can count which gate is
        # responsible for rejection (specifically lifetime/span).
        out: List[Detection] = []
        for t in self.tracks:
            if t.missed != 0:
                continue
            if t.hits < self.min_hits:
                continue
            span_sec = (t.lifetime - 1) * self.frame_skip / max(self.fps, 1e-6)
            if span_sec < self.min_seconds:
                # Track would otherwise be a publish candidate (matched this
                # frame, enough hits). Mark it as a lifetime-rejection only
                # when it has at least one chance: i.e. has hits >= min_hits.
                self.rejected_lifetime += 1
                continue
            if t.high_conf_hits < self.min_high_conf_hits:
                continue
            if self.publish_conf > 0.0 and t.conf < self.publish_conf:
                # V3: non-sticky gate — don't keep drawing a confirmed
                # track once its current detection conf collapses.
                continue
            if t.first_publish_frame < 0:
                t.first_publish_frame = frame_idx
                # Record real-time delay between first observation and
                # first publication.
                delay_sec = (frame_idx - t.first_frame) / max(self.fps, 1e-6)
                self.publish_delays.append(delay_sec)
            out.append(Detection(
                bbox=t.bbox,
                class_name=t.class_name,
                conf=t.conf,
                source_track_id=t.id,
            ))
        return out

    def stale_track_ids(self) -> List[int]:
        """All currently-known track IDs (matched or coasting)."""
        return [t.id for t in self.tracks]
