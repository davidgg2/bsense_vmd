"""Global fusion tracker.

Receives Detection lists from the YOLO branch and the VMD+TinyCNN branch
each frame, associates them across branches AND across time, and emits a
list of `GlobalTrack` objects.

Fusion rules (lightweight, no Hungarian):
  - canonical class normalisation:
        person  -> person
        car / truck / bus / vehicle -> vehicle
  - candidate matches global track if:
        canonical-class match AND
        (IoU >= iou_match OR centroid distance <= centroid_match)
  - greedy: highest IoU first; ties broken by lower centroid distance.
  - bbox preference when both sources update the same global track:
        if YOLO conf >= prefer_yolo_above:  use YOLO bbox
        elif YOLO present:                  use YOLO bbox (lower conf still)
        else:                               use VMD bbox
  - max_confidence is the highest detector conf ever seen for that track.
  - global track dies after `max_age` frames missing from BOTH branches.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Set, Tuple

from simple_track import Detection, centroid_dist, iou_xywh


# Canonical class mapping. Any name not present is left as-is.
CANON: Dict[str, str] = {
    "person":  "person",
    "vehicle": "vehicle",
    "car":     "vehicle",
    "truck":   "vehicle",
    "bus":     "vehicle",
}


def canon(name: str) -> str:
    return CANON.get(name, name)


@dataclass
class GlobalTrack:
    id: int
    bbox: Tuple[int, int, int, int]
    class_name: str
    raw_class: str
    confidence: float
    max_confidence: float
    first_frame: int
    last_frame: int
    frames_seen: int = 1
    age: int = 1
    missed: int = 0
    current_source: str = "yolo_only"      # yolo_only / vmd_only / fused
    trail: Deque[Tuple[int, int]] = field(default_factory=lambda: deque(maxlen=128))
    yolo_track_ids: Set[int] = field(default_factory=set)
    vmd_track_ids:  Set[int] = field(default_factory=set)
    # one (frame_idx, source) entry every frame the track is updated
    source_history: List[Tuple[int, str]] = field(default_factory=list)

    @property
    def centroid(self) -> Tuple[float, float]:
        x, y, w, h = self.bbox
        return x + w / 2.0, y + h / 2.0

    def sources_seen(self) -> List[str]:
        s: List[str] = []
        if self.yolo_track_ids:
            s.append("yolo")
        if self.vmd_track_ids:
            s.append("vmd")
        return s

    def to_export_dict(self) -> Dict:
        return {
            "global_track_id":  self.id,
            "class":            self.class_name,
            "raw_class":        self.raw_class,
            "first_frame":      self.first_frame,
            "last_frame":       self.last_frame,
            "frames_seen":      self.frames_seen,
            "sources":          self.sources_seen(),
            "yolo_track_ids":   sorted(self.yolo_track_ids),
            "vmd_track_ids":    sorted(self.vmd_track_ids),
            "max_confidence":   round(self.max_confidence, 4),
        }


class FusionCore:
    def __init__(
        self,
        iou_match: float = 0.25,
        centroid_match: float = 30.0,
        max_age: int = 20,
        prefer_yolo_above: float = 0.50,
    ) -> None:
        self.iou_match = iou_match
        self.centroid_match = centroid_match
        self.max_age = max_age
        self.prefer_yolo_above = prefer_yolo_above

        self.tracks: List[GlobalTrack] = []
        self._next_id: int = 1

        # Accumulators for the JSON exporter.
        self._per_frame_annotations: Dict[int, List[Dict]] = {}

    # ----- per-frame entry point -----

    def step(self, frame_idx: int,
             yolo_dets: List[Detection],
             vmd_dets: List[Detection]) -> List[GlobalTrack]:
        # Combine inputs once with their source tag.
        tagged: List[Tuple[Detection, str]] = (
            [(d, "yolo") for d in yolo_dets]
            + [(d, "vmd") for d in vmd_dets]
        )

        # For each (det, src), find the best global-track match (greedy
        # IoU first, then centroid). Each det matches at most one track.
        # Multiple dets may map to the same track (e.g. yolo + vmd both
        # see the same object); we collect them and apply once.
        per_track_dets: Dict[int, List[Tuple[Detection, str]]] = {}
        matched_det_idx: Set[int] = set()

        # IoU pairs first.
        iou_pairs: List[Tuple[float, int, int]] = []
        for di, (d, _src) in enumerate(tagged):
            for ti, t in enumerate(self.tracks):
                if canon(d.class_name) != t.class_name:
                    continue
                iou = iou_xywh(d.bbox, t.bbox)
                if iou >= self.iou_match:
                    iou_pairs.append((iou, di, ti))
        iou_pairs.sort(reverse=True)
        used_t_now: Set[int] = set()  # one track can be matched by many dets
        for _iou, di, ti in iou_pairs:
            if di in matched_det_idx:
                continue
            # We allow multiple dets to map to the same track (fusion!), but
            # only ONE det per source per track per frame.
            d, src = tagged[di]
            existing = per_track_dets.get(ti, [])
            if any(s == src for _, s in existing):
                continue
            per_track_dets.setdefault(ti, []).append((d, src))
            matched_det_idx.add(di)
            used_t_now.add(ti)

        # Centroid fallback for still-unmatched dets.
        cent_pairs: List[Tuple[float, int, int]] = []
        for di, (d, _src) in enumerate(tagged):
            if di in matched_det_idx:
                continue
            for ti, t in enumerate(self.tracks):
                if canon(d.class_name) != t.class_name:
                    continue
                dist = centroid_dist(d.bbox, t.bbox)
                if dist <= self.centroid_match:
                    cent_pairs.append((dist, di, ti))
        cent_pairs.sort()
        for _dist, di, ti in cent_pairs:
            if di in matched_det_idx:
                continue
            d, src = tagged[di]
            existing = per_track_dets.get(ti, [])
            if any(s == src for _, s in existing):
                continue
            per_track_dets.setdefault(ti, []).append((d, src))
            matched_det_idx.add(di)

        # Apply updates to matched global tracks.
        for ti, dets_srcs in per_track_dets.items():
            self._apply_update(self.tracks[ti], dets_srcs, frame_idx)

        # Birth new tracks for unmatched detections.
        for di, (d, src) in enumerate(tagged):
            if di in matched_det_idx:
                continue
            self._birth(d, src, frame_idx)

        # Age unmatched tracks, cull dead ones.
        for t in self.tracks:
            t.age += 1
            if t.last_frame != frame_idx:
                t.missed += 1
        self.tracks = [t for t in self.tracks if t.missed <= self.max_age]

        # Record per-frame annotations (only tracks just updated).
        live_now = [t for t in self.tracks if t.last_frame == frame_idx]
        if live_now:
            self._per_frame_annotations[frame_idx] = [
                {
                    "global_track_id": t.id,
                    "class":           t.class_name,
                    "bbox":            list(t.bbox),
                    "confidence":      round(t.confidence, 4),
                    "source":          t.current_source,
                }
                for t in live_now
            ]
        return live_now

    # ----- helpers -----

    def _apply_update(self, t: GlobalTrack,
                      dets_srcs: List[Tuple[Detection, str]],
                      frame_idx: int) -> None:
        yolo = [d for d, s in dets_srcs if s == "yolo"]
        vmd  = [d for d, s in dets_srcs if s == "vmd"]
        # Bbox selection
        if yolo and yolo[0].conf >= self.prefer_yolo_above:
            chosen = yolo[0]
            cur_src = "fused" if vmd else "yolo_only"
        elif yolo:
            chosen = yolo[0]
            cur_src = "fused" if vmd else "yolo_only"
        else:
            chosen = vmd[0]
            cur_src = "vmd_only"
        t.bbox = chosen.bbox
        t.class_name = canon(chosen.class_name)
        t.raw_class = chosen.class_name
        t.confidence = chosen.conf
        for d, _ in dets_srcs:
            if d.conf > t.max_confidence:
                t.max_confidence = d.conf
        for d in yolo:
            if d.source_track_id >= 0:
                t.yolo_track_ids.add(d.source_track_id)
        for d in vmd:
            if d.source_track_id >= 0:
                t.vmd_track_ids.add(d.source_track_id)
        t.last_frame = frame_idx
        t.frames_seen += 1
        t.missed = 0
        cx = chosen.bbox[0] + chosen.bbox[2] / 2.0
        cy = chosen.bbox[1] + chosen.bbox[3] / 2.0
        t.trail.append((int(cx), int(cy)))
        t.current_source = cur_src
        t.source_history.append((frame_idx, cur_src))

    def _birth(self, d: Detection, src: str, frame_idx: int) -> None:
        cur_src = "yolo_only" if src == "yolo" else "vmd_only"
        t = GlobalTrack(
            id=self._next_id,
            bbox=d.bbox,
            class_name=canon(d.class_name),
            raw_class=d.class_name,
            confidence=d.conf,
            max_confidence=d.conf,
            first_frame=frame_idx,
            last_frame=frame_idx,
            current_source=cur_src,
        )
        if src == "yolo" and d.source_track_id >= 0:
            t.yolo_track_ids.add(d.source_track_id)
        if src == "vmd" and d.source_track_id >= 0:
            t.vmd_track_ids.add(d.source_track_id)
        cx = d.bbox[0] + d.bbox[2] / 2.0
        cy = d.bbox[1] + d.bbox[3] / 2.0
        t.trail.append((int(cx), int(cy)))
        t.source_history.append((frame_idx, cur_src))
        self.tracks.append(t)
        self._next_id += 1

    # ----- export -----

    def export_dict(self, video_meta: Dict,
                    min_frames_for_export: int = 1) -> Dict:
        keep = [t for t in self.tracks
                if t.frames_seen >= min_frames_for_export]
        # Tracks already culled by max_age — include them via the recorded
        # annotations: any track id ever referenced is kept.
        all_track_ids = set(t.id for t in keep)
        # Re-scan annotations to discover tracks that died early but had
        # frames_seen >= min_frames_for_export at the time they died.
        # (Simpler: union over annotations.)
        track_seen_count: Dict[int, int] = {}
        for ann_list in self._per_frame_annotations.values():
            for a in ann_list:
                track_seen_count[a["global_track_id"]] = (
                    track_seen_count.get(a["global_track_id"], 0) + 1
                )
        for tid, cnt in track_seen_count.items():
            if cnt >= min_frames_for_export:
                all_track_ids.add(tid)
        keep_ids = sorted(all_track_ids)

        # Build per-id summary from live tracks where available; for dead
        # ones, reconstruct what we can from annotations — including the
        # set of sources the track was ever attributed to (yolo_only /
        # vmd_only / fused), so downstream metrics can categorise dead
        # tracks correctly.
        live_by_id = {t.id: t for t in self.tracks}
        tracks_out: List[Dict] = []
        for tid in keep_ids:
            if tid in live_by_id:
                tracks_out.append(live_by_id[tid].to_export_dict())
            else:
                # Single pass over annotations for this id.
                frames: List[int] = []
                cls = None
                max_c = 0.0
                per_frame_sources: List[str] = []
                for fi, anns in self._per_frame_annotations.items():
                    for a in anns:
                        if a["global_track_id"] != tid:
                            continue
                        frames.append(fi)
                        if cls is None:
                            cls = a["class"]
                        if a["confidence"] > max_c:
                            max_c = a["confidence"]
                        per_frame_sources.append(a["source"])
                if not frames:
                    continue
                frames.sort()
                # Translate per-frame current_source labels into the
                # canonical sources_seen() list.
                src_set: Set[str] = set()
                if any(s == "fused" or s == "yolo_only" for s in per_frame_sources):
                    src_set.add("yolo")
                if any(s == "fused" or s == "vmd_only" for s in per_frame_sources):
                    src_set.add("vmd")
                sources_list = [s for s in ("yolo", "vmd") if s in src_set]
                tracks_out.append({
                    "global_track_id": tid,
                    "class":           cls,
                    "first_frame":     frames[0],
                    "last_frame":      frames[-1],
                    "frames_seen":     len(frames),
                    "sources":         sources_list,
                    "yolo_track_ids":  [],
                    "vmd_track_ids":   [],
                    "max_confidence":  round(max_c, 4),
                })

        # Per-frame annotations filtered to kept tracks.
        ann_out: Dict[str, List[Dict]] = {}
        keep_set = set(keep_ids)
        for fi, anns in sorted(self._per_frame_annotations.items()):
            filt = [a for a in anns if a["global_track_id"] in keep_set]
            if filt:
                ann_out[str(fi)] = filt

        return {
            **video_meta,
            "tracks":      tracks_out,
            "annotations": ann_out,
        }
