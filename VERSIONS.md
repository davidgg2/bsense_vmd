# Fusion Tracker — V3.1 and V3.3

Reference for the two production configurations of the dual-branch
(YOLO + VMD/TinyCNN) thermal-night fusion tracker.

The Python code in this repo (`yolo_branch.py`, `vmd_tinycnn_branch.py`,
`fusion_core.py`, `dual_fusion_tracker.py`, `simple_track.py`) implements
both versions; the only thing that differs between V3.1 and V3.3 is the
YAML config and which knobs it sets. The current code is
backwards-compatible: running `config_v3_1.yaml` produces V3.1 behaviour,
running `config_v3_3.yaml` produces V3.3.

---

## 1. Pipeline (shared)

```
                ┌──────────────────┐
 source frame ──┤  YOLO branch     ├── confirmed YOLO Detections ──┐
                │  (YoloBranch)    │                               │
                └──────────────────┘                               │
                                                                   ▼
                ┌──────────────────┐                       ┌───────────────┐
 source frame ──┤  VMD + TinyCNN   ├── confirmed VMD       │  FusionCore   ├──► GlobalTracks
                │  (VmdTinyCnn-    │   Detections   ──────►│   (global     │   + per-frame
                │   Branch)        │                       │    tracker)   │   annotations
                └──────────────────┘                       └───────────────┘
```

Each branch runs an independent detector + lightweight single-branch
tracker, then emits only "confirmed" Detections (i.e. tracks that have
passed the branch's gates). `FusionCore` consumes both streams every
source frame and maintains a single set of `GlobalTrack` objects that
are written to disk.

### 1.1 YOLO branch — `yolo_branch.py` (`YoloBranch`)

**Algorithm.** Each step:

1. `model.predict(frame)` — ultralytics YOLO inference at `imgsz`/`conf`/`iou_nms`.
2. **Per-detection bbox-area filter** (V3.3): drop boxes with `w*h < min_bbox_area`.
3. Update internal per-class IoU/centroid tracker (`SimpleTrack`):
   - IoU-greedy match first (`iou >= iou_track`),
   - then centroid fallback for unmatched tracks (`dist <= centroid_gate`).
   - Unmatched detections → new SimpleTrack.
   - Unmatched tracks → `missed += 1`; tracks with `missed > max_age` are culled.
4. **Confirmation gates** — a track is published in this frame iff ALL of:
   - `missed == 0` (matched in this step),
   - `hits >= min_hits`,
   - `(lifetime - 1) * frame_skip / fps >= min_seconds` (real-time span),
   - `high_conf_hits >= min_high_conf_hits`,
   - if `publish_conf > 0`: `t.conf >= publish_conf` (non-sticky gate).

**Step interval.** Outer loop calls `yolo.step(...)` only on frames where
`frame_idx % frame_skip_yolo == 0`. Cached detections from the most
recent call are reused on the in-between frames.

### 1.2 VMD + TinyCNN branch — `vmd_tinycnn_branch.py` (`VmdTinyCnnBranch`)

**Algorithm.** Per step (when `classify=True`):

1. `mog2_mask = MOG2.apply(GaussianBlur(gray))`, threshold > 200, morph open(3×3), close(5×5)×2.
2. `findContours` on the binary mask. Per contour:
   - keep if `min_contour_area <= contourArea <= max_contour_area`,
   - keep if `aspect_min <= w/h <= aspect_max`,
   - **(V3.3)** keep if `w*h >= min_bbox_area`.
3. Greedy nearest-neighbour data association on contour centroids
   (`_step_vmd_tracker`, gate `max_distance`).
4. Tracks with `lifetime` and `hits` past the floor get their square
   bbox crop fed to TinyCNN (`64 → 16 → 32 → 64 → 64` conv with
   AdaptiveAvgPool, ~60 k params). Locked-class assignment: first
   non-"clutter" prediction with `softmax conf >= conf_thresh` sticks
   on the track for life.
5. **Confirmation gates** — a track is published iff:
   - `missed == 0`,
   - `hits >= min_hits` (V3 added; V3.1=15, V3.3=15),
   - `(lifetime - 1) * frame_skip / fps >= min_seconds`,
   - `locked_class is not None`.

**Step interval.** Outer loop calls `vmd.step(..., classify=True)` only
on frames where `frame_idx % frame_skip_vmd == 0`. On other frames it
calls with `classify=False` so MOG2 still updates its background model
but TinyCNN is skipped.

### 1.3 FusionCore — `fusion_core.py`

**Algorithm.** Every source frame:

1. Tag inputs: `(det, "yolo")` ⊕ `(det, "vmd")`.
2. Canonicalise class names (`car/truck/bus → vehicle`, `person → person`,
   anything else passes through).
3. **Match** detections to existing `GlobalTrack`s, per canonical class:
   - **IoU pass**: pairs with `iou >= iou_match`, greedy by descending IoU.
   - **Centroid fallback**: still-unmatched pairs with `dist <= centroid_match`,
     greedy by ascending distance.
   - A given track may collect at most one detection per source per frame
     (so a YOLO det and a VMD det can BOTH update the same track →
     `current_source = "fused"`).
4. **Birth** for any detection still unmatched → new GlobalTrack.
5. **Age & cull**: any track not matched this frame → `missed += 1`;
   tracks with `missed > max_age` are dropped.
6. **bbox selection** when both branches feed the same track:
   - YOLO conf ≥ `prefer_yolo_above` → use YOLO bbox,
   - else if YOLO present (low conf) → still use YOLO bbox,
   - else → use VMD bbox.

### 1.4 Track export — `FusionCore.export_dict`

Only tracks with `frames_seen >= fusion.min_frames_for_export` are kept.
For tracks alive at end-of-video the export uses the live object's data
(`yolo_track_ids` / `vmd_track_ids` sets populated as the run went).
For tracks already culled by `max_age` the export is reconstructed from
the per-frame annotations and the `sources` list is derived from the
per-frame `current_source` history (`yolo_only`, `vmd_only`, `fused`).

---

## 2. V3.1

**Goal.** Relax the four V3 gates that were over-filtering legitimate
vehicles (observed 2026-05-24 review of `night_20260511_111746`).

### 2.1 V3.1 config — `config_v3_1.yaml`

| Section | Key | Value | Purpose |
|---|---|---|---|
| top-level | `frame_skip_yolo` | 1 | YOLO every source frame |
| top-level | `frame_skip_vmd` | 1 | VMD every source frame |
| `yolo` | `conf` | 0.50 | base ultralytics conf threshold |
| `yolo` | `iou_nms` | 0.45 | NMS within ultralytics |
| `yolo` | `iou_track` | 0.30 | IoU gate inside SimpleTrack |
| `yolo` | `max_age` | 15 | coast frames before SimpleTrack drops a track |
| `yolo` | `min_hits` | 1 | matched hits needed before considering publish |
| `yolo` | `min_seconds` | 0.8 | real-time span required |
| `yolo` | `high_conf` | 0.70 | "high-conf" threshold for counting hits |
| `yolo` | `min_high_conf_hits` | 3 | at least 3 high-conf hits needed |
| `yolo` | `publish_conf` | 0.55 | non-sticky gate on current det conf |
| `vmd` | `conf_thresh` | 0.70 | TinyCNN softmax floor for non-clutter lock |
| `vmd` | `min_seconds` | 1.5 | real-time span required |
| `vmd` | `min_hits` | 15 | matched contour-hits needed |
| `vmd` | `max_age` | 6 | coast frames before VMD tracker drops a track |
| `vmd` | `min_contour_area` | 10 | filled-pixel count (cv2.contourArea) |
| `vmd` | `max_contour_area` | 3000 | upper bound |
| `vmd` | `aspect_min/max` | 0.2 / 5.0 | w/h aspect range |
| `vmd` | `mog2_history` | 300 | MOG2 background-model length |
| `vmd` | `mog2_var_thr` | 12.0 | MOG2 variance threshold |
| `fusion` | `iou_match` | 0.25 | global IoU gate |
| `fusion` | `centroid_match` | 30 | global centroid fallback gate (px) |
| `fusion` | `max_age` | 20 | coast frames before global track culled |
| `fusion` | `prefer_yolo_above` | 0.50 | YOLO conf threshold for bbox preference |
| `fusion` | `min_frames_for_export` | 8 | only export tracks seen ≥ 8 frames |
| `output` | `side_by_side` | true | also write the 4-pane debug video |
| `output` | `min_frames_to_draw` | 5 | overlay starts at 5 frames of life |

### 2.2 V3.1 phases (per source frame)

1. Read frame; convert to gray for VMD.
2. **VMD branch step every frame** → confirmed VMD Detection list.
3. **YOLO branch step every frame** → confirmed YOLO Detection list.
4. **FusionCore.step**(frame_idx, yolo_dets, vmd_dets).
5. Draw overlays (boxes + trails) on fused canvas; optionally write 4-pane.

### 2.3 V3.1 known quirks (fixed in V3.3)

- **min_lifetime off-by-one.** Old `YoloBranch` derived
  `min_lifetime = round(fps * min_seconds)`, but `t.lifetime` is 1 on
  creation (not 0), so the actual gate was satisfied at
  `(min_lifetime - 1) / fps` seconds — strictly less than `min_seconds`.
- **Hardcoded SimpleTrack `centroid_gate = 50`.** Fine at
  `frame_skip_yolo = 1` (cars move ~12 px/source-frame), but breaks if
  frame-skip is increased — see §3 below.
- **FusionCore reconstruction loses `sources`.** When a global track was
  culled by `max_age` before export, the dead-track reconstruction
  branch returned `sources: []`, so downstream per-source counts were
  wrong for tracks that died mid-video. Fixed in V3.3.

---

## 3. V3.3

**Goal.** Two things, both motivated by the prior review:

- Cut tiny-blip false alarms by enforcing a minimum bounding-box area
  on raw detections from both branches (`min_bbox_area = 200 px²`).
- Free up GPU budget by running YOLO at ~3 fps (frame_skip 8) instead
  of every source frame, while still meeting "≥ 2 hits ≥ 0.8 s apart"
  as the YOLO publication rule.

### 3.1 V3.3 config — `config_v3_3.yaml` (delta vs V3.1)

| Section | Key | V3.1 | V3.3 | Why |
|---|---|---:|---:|---|
| top-level | `frame_skip_yolo` | 1 | **8** | 25 fps / 8 ≈ 3.1 fps YOLO — compute budget |
| `yolo` | `min_hits` | 1 | **2** | "≥ 2 samples" rule |
| `yolo` | `min_high_conf_hits` | 3 | **0** | drop the separate high-conf gate — single span+hits rule |
| `yolo` | `min_bbox_area` | (none) | **200** | drop tiny blip detections |
| `yolo` | `centroid_gate` | (50 hardcoded) | **200** | tolerate ~100 px car motion across 8-frame YOLO gaps |
| `vmd` | `min_bbox_area` | (none) | **200** | same idea on the VMD branch |
| `fusion` | `centroid_match` | 30 | **150** | tolerate ~96 px global-track motion across YOLO gaps |
| `output` | `overwrite` | false | **true** | rerun-friendly default |

All other knobs are inherited from V3.1.

### 3.2 V3.3 algorithmic changes (the actual code edits)

1. **Explicit per-track real-time span** instead of a derived
   `min_lifetime`:
   ```
   span_sec = (t.lifetime - 1) * frame_skip / fps
   if span_sec < min_seconds: reject
   ```
   Applied to both `YoloBranch` and `VmdTinyCnnBranch`. Fixes the V3.1
   off-by-one; the rule now strictly means "≥ `min_seconds` of source
   time observed".
2. **Bounding-box area floor on raw detections.** YOLO drops dets with
   `w*h < min_bbox_area` before they reach the SimpleTrack tracker;
   VMD drops contours after the existing contour-area + aspect gates
   but before TinyCNN classification.
3. **`SimpleTrack.centroid_gate` is now a config knob.** Auto-default
   in `dual_fusion_tracker.py`:
   `centroid_gate = min(50 * frame_skip_yolo, 200)`.
4. **`FusionCore.centroid_match` raised to 150 px** so the per-frame
   global tracker can link a stale `GlobalTrack.bbox` (cached from the
   last YOLO step) to a fresh detection ~100 px away.
5. **Source-aware dead-track reconstruction.** `FusionCore.export_dict`
   now walks the per-frame annotation history of any culled track and
   reconstructs `sources` from the per-frame `current_source` labels
   (`yolo_only`/`vmd_only`/`fused`), so the exported `sources` list is
   correct even for tracks that died before end-of-video.
6. **Branch instrumentation.** `YoloBranch` and `VmdTinyCnnBranch` now
   expose two counters used by the run-metrics JSON:
   - `rejected_lifetime` — number of step iterations where a candidate
     would have published except for the span gate;
   - `publish_delays` — list of (`first_publish_frame - first_frame`) / fps
     for each track at first publish.
7. **Per-video metrics block** added to the exported JSON
   (`metrics: {tracks_published, yolo_only_tracks, vmd_only_tracks,
   fused_tracks, avg_publish_delay_seconds, ...}`) and mirrored into
   `run_summary.json`.

### 3.3 V3.3 phases (per source frame)

1. Read frame; convert to gray for VMD.
2. **VMD branch step every frame** (frame_skip_vmd = 1) — full pipeline.
3. **YOLO branch step every 8th frame** (frame_skip_yolo = 8); on the
   other 7 frames re-use the cached YOLO detection list.
4. **FusionCore.step** with the merged inputs.
5. Draw overlays; write fused + 4-pane.

---

## 4. Outputs

For each video the pipeline writes (under `--output-root`):

| Path | Contents |
|---|---|
| `out/<stem>_fused.mp4` | annotated single-pane video (mp4v codec) |
| `out/<stem>_4pane.mp4` | side-by-side: raw / VMD mask / YOLO / fused |
| `json/<stem>.tracks.json` | tracks + per-frame annotations + **metrics block** (V3.3) |
| `logs/<stem>.log` | per-100-frame counters: `yolo_dets / vmd_dets / global_live` |
| `run_summary.json` | top-level batch summary across all videos in the run |

The mp4v codec used by OpenCV's VideoWriter doesn't open in Windows
"Movies & TV"; transcode with `ffmpeg -i in.mp4 -c:v libx264 -pix_fmt yuv420p out.mp4`
if you need broader player support, or just use VLC.

---

## 5. Running

```
# V3.1
python run_all_movies.py \
    --movies-root  D:\bsense\movies \
    --movies-root  D:\bsense\movies180526 \
    --movies-root  D:\bsense\movies_from_bsense \
    --config       config_v3_1.yaml \
    --output-root  D:\bsense\fusion_tracker\results_v3_1

# V3.3
python run_all_movies.py \
    --movies-root  D:\bsense\movies \
    --movies-root  D:\bsense\movies180526 \
    --movies-root  D:\bsense\movies_from_bsense \
    --config       config_v3_3.yaml \
    --output-root  D:\bsense\fusion_tracker\results_v3_3 \
    --overwrite
```

Per-file runs accept the same `--movies-root <file.mp4>` form;
`--limit N` clamps to the first N videos for debugging.

---

## 6. Required external assets

These are NOT in this repo (too large / shared) and must be present at
the paths the configs reference:

| Path | Used by |
|---|---|
| `D:\bsense\best_shalom\best 1.pt` | YOLO weights (person + vehicle, thermal) |
| `D:\bsense\small_target_nn\crop_dataset\models\best_model.pth` | TinyCNN classifier (person / car / clutter) |
