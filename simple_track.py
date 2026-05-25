"""Shared lightweight tracker used by both branches AND fusion.

Design goals (Jetson Nano / Maxwell):
  - no Hungarian, no scipy, no lap
  - no Kalman covariance (just a 1-step constant-velocity predict)
  - greedy IoU-first, then centroid-distance gate fallback
  - per-class matching where applicable
  - pure NumPy / Python

Each `SimpleTrack` carries a stable integer id, the latest bbox + class +
confidence, hit/miss counters, and the centroid trail used for drawing.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple


@dataclass
class Detection:
    """Per-frame detection from either branch.

    bbox: x, y, w, h (ints, pixel coords on the original frame).
    class_name: branch-native label.  e.g. YOLO emits 'person' / 'vehicle',
        VMD branch emits 'person' / 'car' (after dropping clutter).
    conf: detector / classifier confidence in [0, 1].
    source_track_id: optional id of the source-branch track that produced
        this detection.  Used by fusion to keep cross-branch IDs.
    """
    bbox: Tuple[int, int, int, int]
    class_name: str
    conf: float
    source_track_id: int = -1


@dataclass
class SimpleTrack:
    id: int
    bbox: Tuple[int, int, int, int]
    class_name: str
    conf: float
    hits: int = 1
    missed: int = 0
    lifetime: int = 1
    first_frame: int = 0
    last_frame: int = 0
    vx: float = 0.0
    vy: float = 0.0
    # Counts updates where the detector confidence was >= the
    # `high_conf_threshold` passed to step_simple_tracker. Lets a branch
    # require multiple "very confident" hits before publishing a track
    # (e.g. YOLO false-alarm filter).
    high_conf_hits: int = 0
    # Frame index at which this track first satisfied the branch's
    # publication gates. -1 means it has never been published. Used to
    # measure publish-delay against `first_frame`.
    first_publish_frame: int = -1
    trail: Deque[Tuple[int, int]] = field(default_factory=lambda: deque(maxlen=64))

    @property
    def centroid(self) -> Tuple[float, float]:
        x, y, w, h = self.bbox
        return x + w / 2.0, y + h / 2.0

    def predict_centroid(self) -> Tuple[float, float]:
        cx, cy = self.centroid
        return cx + self.vx, cy + self.vy

    def update(self, bbox: Tuple[int, int, int, int], class_name: str,
               conf: float, frame_idx: int) -> None:
        new_cx = bbox[0] + bbox[2] / 2.0
        new_cy = bbox[1] + bbox[3] / 2.0
        old_cx, old_cy = self.centroid
        self.vx = new_cx - old_cx
        self.vy = new_cy - old_cy
        self.bbox = bbox
        self.class_name = class_name
        self.conf = conf
        self.hits += 1
        self.missed = 0
        self.last_frame = frame_idx
        self.trail.append((int(new_cx), int(new_cy)))


# ----- geometry helpers -----

def iou_xywh(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]
             ) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh
    inter_x1 = max(ax, bx)
    inter_y1 = max(ay, by)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    iw = max(0, inter_x2 - inter_x1)
    ih = max(0, inter_y2 - inter_y1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / float(union) if union > 0 else 0.0


def centroid_dist(a: Tuple[int, int, int, int],
                  b: Tuple[int, int, int, int]) -> float:
    acx, acy = a[0] + a[2] / 2.0, a[1] + a[3] / 2.0
    bcx, bcy = b[0] + b[2] / 2.0, b[1] + b[3] / 2.0
    dx, dy = acx - bcx, acy - bcy
    return (dx * dx + dy * dy) ** 0.5


# ----- tracker step -----

def step_simple_tracker(
    tracks: List[SimpleTrack],
    detections: List[Detection],
    frame_idx: int,
    next_id: int,
    iou_gate: float = 0.30,
    centroid_gate: float = 50.0,
    max_age: int = 15,
    per_class: bool = True,
    high_conf_threshold: float = 0.0,
) -> int:
    """Advance the tracker by one frame.

    Greedy two-pass matching:
      1. Sort pairs by IoU descending, accept while IoU >= iou_gate.
      2. For tracks still unmatched, sort remaining pairs by centroid
         distance ascending, accept while distance <= centroid_gate.
    If `per_class` is True, only same-class pairs may match.

    Mutates `tracks` (matched → update, unmatched → missed++ then cull,
    unmatched detections → new SimpleTrack appended).
    Returns the new `next_id`.
    """
    # Predict centroids for tracks (used to widen the gate against motion).
    n_t = len(tracks)
    n_d = len(detections)
    matched_t: set = set()
    matched_d: set = set()

    if n_t and n_d:
        # Build (iou, ti, di) and (dist, ti, di) tables, filtered by class.
        iou_pairs: List[Tuple[float, int, int]] = []
        for ti, t in enumerate(tracks):
            for di, d in enumerate(detections):
                if per_class and t.class_name != d.class_name:
                    continue
                iou = iou_xywh(t.bbox, d.bbox)
                if iou >= iou_gate:
                    iou_pairs.append((iou, ti, di))
        # Greedy IoU first (highest IoU wins).
        iou_pairs.sort(reverse=True)
        for iou, ti, di in iou_pairs:
            if ti in matched_t or di in matched_d:
                continue
            tracks[ti].update(detections[di].bbox, detections[di].class_name,
                              detections[di].conf, frame_idx)
            if detections[di].conf >= high_conf_threshold:
                tracks[ti].high_conf_hits += 1
            matched_t.add(ti)
            matched_d.add(di)

        # Fallback: centroid distance for still-unmatched.
        cent_pairs: List[Tuple[float, int, int]] = []
        for ti, t in enumerate(tracks):
            if ti in matched_t:
                continue
            tcx, tcy = t.predict_centroid()
            for di, d in enumerate(detections):
                if di in matched_d:
                    continue
                if per_class and t.class_name != d.class_name:
                    continue
                dcx = d.bbox[0] + d.bbox[2] / 2.0
                dcy = d.bbox[1] + d.bbox[3] / 2.0
                dist = ((tcx - dcx) ** 2 + (tcy - dcy) ** 2) ** 0.5
                if dist <= centroid_gate:
                    cent_pairs.append((dist, ti, di))
        cent_pairs.sort()
        for dist, ti, di in cent_pairs:
            if ti in matched_t or di in matched_d:
                continue
            tracks[ti].update(detections[di].bbox, detections[di].class_name,
                              detections[di].conf, frame_idx)
            if detections[di].conf >= high_conf_threshold:
                tracks[ti].high_conf_hits += 1
            matched_t.add(ti)
            matched_d.add(di)

    # Age unmatched tracks; cull old ones.
    for ti, t in enumerate(tracks):
        if ti not in matched_t:
            t.missed += 1
        t.lifetime += 1
    tracks[:] = [t for t in tracks if t.missed <= max_age]

    # Birth new tracks for unmatched detections.
    for di, d in enumerate(detections):
        if di in matched_d:
            continue
        t = SimpleTrack(
            id=next_id, bbox=d.bbox, class_name=d.class_name, conf=d.conf,
            first_frame=frame_idx, last_frame=frame_idx,
            high_conf_hits=(1 if d.conf >= high_conf_threshold else 0),
        )
        cx, cy = d.bbox[0] + d.bbox[2] / 2.0, d.bbox[1] + d.bbox[3] / 2.0
        t.trail.append((int(cx), int(cy)))
        tracks.append(t)
        next_id += 1
    return next_id
