"""VMD (MOG2 + morphology) -> lightweight tracker -> TinyCNN classifier.

Algorithm mirrors `D:\\bsense\\small_target_nn\\infer_video.py`:
    MOG2(history, varThreshold, no shadows)
    -> threshold > 200 -> open 3x3 -> close 5x5 x2
    -> findContours filtered by area + aspect
    -> greedy NN tracker
    -> for each track that survives `min_seconds`, classify the current
       square crop with TinyCNN.  Lock the class on first confident
       non-clutter call; clutter / low-conf tracks stay unlocked and try
       again on later frames.

TinyCNN architecture is duplicated here (small, ~60 k params) to keep
this project self-contained -- the spec says do NOT import from
small_target_nn.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn

from simple_track import Detection


# ----- TinyCNN model (copied from small_target_nn/train_crop_classifier.py) -----

class TinyCNN(nn.Module):
    def __init__(self, n_classes: int, in_channels: int = 1) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.2), nn.Linear(64, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def _square_crop_around(gray: np.ndarray, x: int, y: int, w: int, h: int,
                        scale: float, target: int = 96) -> np.ndarray:
    """Square crop centered on the bbox, clipped to frame, resized to target.

    Same logic as `_crop_utils.square_crop_around`, inlined.
    """
    H, W = gray.shape[:2]
    side = max(1, int(round(max(w, h) * scale)))
    side = min(side, W, H)
    cx_f = x + w / 2.0
    cy_f = y + h / 2.0
    half = side / 2.0
    x0 = int(round(cx_f - half))
    y0 = int(round(cy_f - half))
    if x0 < 0:
        x0 = 0
    if y0 < 0:
        y0 = 0
    if x0 + side > W:
        x0 = W - side
    if y0 + side > H:
        y0 = H - side
    x0, y0 = max(0, x0), max(0, y0)
    crop = gray[y0:y0 + side, x0:x0 + side]
    if crop.shape[0] != target or crop.shape[1] != target:
        interp = cv2.INTER_AREA if side > target else cv2.INTER_LINEAR
        crop = cv2.resize(crop, (target, target), interpolation=interp)
    return crop


# ----- Minimal track type local to this branch (carries locked class). -----

class _VmdTrack:
    __slots__ = ("id", "cx", "cy", "vx", "vy", "bbox", "hits", "missed",
                 "lifetime", "locked_class", "locked_conf",
                 "first_frame", "last_frame", "first_publish_frame")

    def __init__(self, tid: int, cx: float, cy: float,
                 bbox: Tuple[int, int, int, int], frame_idx: int) -> None:
        self.id = tid
        self.cx = cx
        self.cy = cy
        self.vx = 0.0
        self.vy = 0.0
        self.bbox = bbox
        self.hits = 1
        self.missed = 0
        self.lifetime = 1
        self.locked_class: Optional[str] = None
        self.locked_conf: float = 0.0
        self.first_frame = frame_idx
        self.last_frame = frame_idx
        self.first_publish_frame: int = -1

    def predict(self) -> Tuple[float, float]:
        return self.cx + self.vx, self.cy + self.vy

    def update(self, cx: float, cy: float,
               bbox: Tuple[int, int, int, int], frame_idx: int) -> None:
        self.vx = cx - self.cx
        self.vy = cy - self.cy
        self.cx = cx
        self.cy = cy
        self.bbox = bbox
        self.hits += 1
        self.missed = 0
        self.last_frame = frame_idx


def _step_vmd_tracker(tracks: List[_VmdTrack], dets: List[dict],
                      next_id: int, max_distance: float,
                      frame_idx: int) -> int:
    if not tracks:
        for d in dets:
            tracks.append(_VmdTrack(next_id, d["cx"], d["cy"], d["bbox"],
                                    frame_idx))
            next_id += 1
        return next_id
    predicted = [t.predict() for t in tracks]
    used_t, used_d = set(), set()
    pairs: List[Tuple[float, int, int]] = []
    for ti, (px, py) in enumerate(predicted):
        for di, d in enumerate(dets):
            dist = float(np.hypot(px - d["cx"], py - d["cy"]))
            if dist <= max_distance:
                pairs.append((dist, ti, di))
    pairs.sort()
    for _, ti, di in pairs:
        if ti in used_t or di in used_d:
            continue
        d = dets[di]
        tracks[ti].update(d["cx"], d["cy"], d["bbox"], frame_idx)
        used_t.add(ti)
        used_d.add(di)
    for ti, t in enumerate(tracks):
        if ti not in used_t:
            t.missed += 1
    for di, d in enumerate(dets):
        if di not in used_d:
            tracks.append(_VmdTrack(next_id, d["cx"], d["cy"], d["bbox"],
                                    frame_idx))
            next_id += 1
    return next_id


# ----- The branch -----

class VmdTinyCnnBranch:
    def __init__(
        self,
        tinycnn_model_path: str,
        fps: float,
        channels: int = 1,
        img_size: int = 96,
        bbox_scale: float = 4.0,
        conf_thresh: float = 0.50,
        min_seconds: float = 1.5,
        # V3: actual matched-detection floor. `lifetime` is incremented every
        # frame for every alive track (incl. coast frames up to max_age), so
        # the old `lifetime >= min_lifetime` gate let intermittent flicker
        # past in as few as 4 real hits. min_hits requires real contour
        # matches, not coast frames.
        min_hits: int = 0,
        max_distance: float = 30.0,
        max_age: int = 10,
        mog2_history: int = 300,
        mog2_var_thr: float = 12.0,
        morph_open_ksize: int = 3,
        morph_close_ksize: int = 5,
        morph_close_iters: int = 2,
        min_contour_area: int = 10,
        max_contour_area: int = 3000,
        aspect_min: float = 0.2,
        aspect_max: float = 5.0,
        # V3.3: drop blobs whose bbox area (w*h) is below this floor.
        # 0 disables. Different from min_contour_area (which uses the
        # contour's filled pixel count); this is the bounding rectangle.
        min_bbox_area: int = 0,
        # V3.3: how many source frames pass between two consecutive
        # VmdTinyCnnBranch.step(classify=True) calls. Needed to convert
        # `t.lifetime` (a step-call count) into a real-time span when
        # frame_skip_vmd > 1.
        frame_skip: int = 1,
        device: str = "cuda",
    ) -> None:
        self.fps = float(fps)
        self.frame_skip = max(1, int(frame_skip))
        self.channels = channels
        self.img_size = img_size
        self.bbox_scale = bbox_scale
        self.conf_thresh = conf_thresh
        self.min_seconds = float(min_seconds)
        self.min_hits = max(0, int(min_hits))
        self.max_distance = max_distance
        self.max_age = max_age
        self.min_contour_area = min_contour_area
        self.max_contour_area = max_contour_area
        self.aspect_min = aspect_min
        self.aspect_max = aspect_max
        self.min_bbox_area = max(0, int(min_bbox_area))

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(tinycnn_model_path, map_location=self.device)
        self.class_names: List[str] = ckpt["class_names"]
        ck_img = int(ckpt.get("img_size", img_size))
        ck_ch = int(ckpt.get("channels", channels))
        # Respect the checkpoint's own size/channels (override the configured
        # ones if they disagree, so we never feed the wrong shape).
        self.img_size = ck_img
        self.channels = ck_ch
        self.model = TinyCNN(len(self.class_names), in_channels=ck_ch).to(
            self.device,
        )
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

        self.mog2 = cv2.createBackgroundSubtractorMOG2(
            history=mog2_history, varThreshold=mog2_var_thr,
            detectShadows=False,
        )
        self.k_open = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (morph_open_ksize, morph_open_ksize),
        )
        self.k_close = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (morph_close_ksize, morph_close_ksize),
        )
        self.morph_close_iters = morph_close_iters

        self.tracks: List[_VmdTrack] = []
        self.next_id: int = 1
        # Counters for the metrics summary.
        self.rejected_lifetime: int = 0
        self.publish_delays: List[float] = []   # seconds, per first publish

    @property
    def description(self) -> str:
        step_interval = self.frame_skip / max(self.fps, 1e-6)
        return (f"VMD+TinyCNN[classes={self.class_names}, "
                f"frame_skip={self.frame_skip} "
                f"(step={step_interval*1000:.0f}ms), "
                f"confirm: span>={self.min_seconds:.2f}s & "
                f">={self.min_hits}x hits]")

    def _mog2_mask(self, gray: np.ndarray) -> np.ndarray:
        gray_blur = cv2.GaussianBlur(gray, (3, 3), 0)
        fg = self.mog2.apply(gray_blur)
        _, mask = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.k_open, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.k_close,
                                iterations=self.morph_close_iters)
        return mask

    def step(self, gray: np.ndarray, frame_idx: int,
             classify: bool = True) -> List[Detection]:
        """Process one frame.

        `gray` MUST be a single-channel uint8 image.  Returns the list of
        Detection objects for tracks whose locked_class is set and that are
        matched this frame.

        `classify=False` short-circuits the NN call (used when frame-skipping
        VMD inference on Maxwell; MOG2 still updates).
        """
        mask = self._mog2_mask(gray)
        if not classify:
            return []
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        raw_boxes: List[Tuple[int, int, int, int]] = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < self.min_contour_area or area > self.max_contour_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            aspect = w / float(h + 1e-6)
            if aspect < self.aspect_min or aspect > self.aspect_max:
                continue
            if self.min_bbox_area > 0 and w * h < self.min_bbox_area:
                continue
            raw_boxes.append((x, y, w, h))

        dets = [{"cx": x + w / 2.0, "cy": y + h / 2.0, "bbox": (x, y, w, h)}
                for (x, y, w, h) in raw_boxes]
        self.next_id = _step_vmd_tracker(
            self.tracks, dets, self.next_id, self.max_distance, frame_idx,
        )
        for t in self.tracks:
            t.lifetime += 1
        self.tracks = [t for t in self.tracks if t.missed <= self.max_age]

        # Classify tracks that have been alive long enough.
        # Real-time span = (lifetime - 1) * frame_skip / fps.
        unlocked: List[_VmdTrack] = []
        for t in self.tracks:
            if t.missed != 0 or t.locked_class is not None:
                continue
            if t.hits < self.min_hits:
                continue
            span_sec = (t.lifetime - 1) * self.frame_skip / max(self.fps, 1e-6)
            if span_sec < self.min_seconds:
                continue
            unlocked.append(t)
        if unlocked:
            crops: List[np.ndarray] = []
            keep: List[_VmdTrack] = []
            for t in unlocked:
                x, y, w, h = t.bbox
                sq = _square_crop_around(gray, x, y, w, h, self.bbox_scale,
                                         self.img_size)
                if sq.size == 0:
                    continue
                crops.append(sq)
                keep.append(t)
            if crops:
                arr = np.stack(crops).astype(np.float32) / 255.0
                if self.channels == 3:
                    arr = np.repeat(arr[:, None, :, :], 3, axis=1)
                else:
                    arr = arr[:, None, :, :]
                t_imgs = torch.from_numpy(arr).to(self.device, non_blocking=True)
                with torch.no_grad():
                    logits = self.model(t_imgs)
                    probs = torch.softmax(logits, dim=1).cpu().numpy()
                for t, p_row in zip(keep, probs):
                    cls = int(np.argmax(p_row))
                    cname = self.class_names[cls]
                    conf = float(p_row[cls])
                    if cname != "clutter" and conf >= self.conf_thresh:
                        t.locked_class = cname
                        t.locked_conf = conf

        # Publication gates — using explicit per-track span in real seconds
        # rather than a derived min_lifetime. Count lifetime rejections.
        out: List[Detection] = []
        for t in self.tracks:
            if t.missed != 0:
                continue
            if t.hits < self.min_hits:
                continue
            span_sec = (t.lifetime - 1) * self.frame_skip / max(self.fps, 1e-6)
            if span_sec < self.min_seconds:
                self.rejected_lifetime += 1
                continue
            if t.locked_class is None:
                continue
            if t.first_publish_frame < 0:
                t.first_publish_frame = frame_idx
                delay_sec = (frame_idx - t.first_frame) / max(self.fps, 1e-6)
                self.publish_delays.append(delay_sec)
            out.append(Detection(
                bbox=t.bbox,
                class_name=t.locked_class,
                conf=t.locked_conf,
                source_track_id=t.id,
            ))
        return out
