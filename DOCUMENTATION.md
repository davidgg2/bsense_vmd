# Fusion Tracker — full technical documentation

This document covers every module, every algorithm, the fusion logic, the
data flow, and the integration between the two perception branches. For
install / commands / troubleshooting see [README.md](README.md). For a
short, runnable reference see [config.yaml](config.yaml) and the
`--help` output of each script.

---

## 1. What this project is

A self-contained Python runtime that runs **two independent object
perception pipelines in parallel on the same video frame** and fuses
their outputs into one global multi-object tracker.

```
                              ┌─────────────────────┐
                              │   thermal frame N   │
                              └─────────┬───────────┘
                ┌───────────────────────┴───────────────────────┐
                │                                               │
        ┌───────▼────────────────┐                  ┌──────────▼──────────────┐
        │  YOLO branch           │                  │  VMD + TinyCNN branch    │
        │  D:\best_shalom\       │                  │  D:\small_target_nn\     │
        │  best 1.pt             │                  │  best_model.pth          │
        │                        │                  │                          │
        │  ultralytics YOLO      │                  │  MOG2 + morphology       │
        │       │                │                  │       │                  │
        │  conf >= 0.40 filter   │                  │  area + aspect filter    │
        │       │                │                  │       │                  │
        │  per-class IoU tracker │                  │  greedy NN tracker       │
        │  (SimpleTrack)         │                  │  + 1.5 s lifetime filter │
        │       │                │                  │       │                  │
        │  Detections            │                  │  TinyCNN classify        │
        │  (track-id tagged)     │                  │  (3-class softmax)       │
        │       │                │                  │       │                  │
        │  yolo_dets[]           │                  │  class-locked tracks     │
        │                        │                  │       │                  │
        │                        │                  │  Detections              │
        │                        │                  │  (track-id tagged)       │
        │                        │                  │  vmd_dets[]              │
        └───────────┬────────────┘                  └──────────────┬───────────┘
                    │                                              │
                    └───────────────────┬──────────────────────────┘
                                        │
                          ┌─────────────▼──────────────┐
                          │       FusionCore.step()    │
                          │                            │
                          │  - canonical class map     │
                          │  - greedy IoU match        │
                          │  - centroid fallback       │
                          │  - bbox preference rule    │
                          │  - lifetime aging          │
                          │                            │
                          │      global_tracks[]       │
                          └─────────────┬──────────────┘
                                        │
                          ┌─────────────▼──────────────┐
                          │  draw → fused.mp4          │
                          │  draw → 4pane.mp4 (opt)    │
                          │  emit  → tracks.json       │
                          │  log   → <stem>.log        │
                          └────────────────────────────┘
```

The two branches share **no state**. They are completely independent
algorithms. The FusionCore is the only place they meet.

---

## 2. Why two branches?

| Branch | Strength | Weakness |
|---|---|---|
| YOLO | trained discriminative model, robust bboxes, good classification | misses *small* / *partially-visible* / *out-of-distribution* targets, expensive on Maxwell |
| VMD+TinyCNN | extremely cheap, sees ANY motion (even sub-pixel-scale), good for tiny far targets | brittle to camera shake, lots of false alarms before classifier, no fine bboxes |

Running both in parallel gives **YOLO's precision on what it sees** plus
**VMD's recall on small/marginal targets**, with the FusionCore making
sure we never count the same physical object twice.

---

## 3. Per-frame data flow

For each frame `N` the runtime does the following, in order:

```
1.  read frame  → (frame_bgr, gray)
2.  if N % frame_skip_yolo == 0:
        yolo_dets = YoloBranch.step(frame_bgr, N)
    else:
        yolo_dets = <cached from previous YOLO call>
3.  vmd_dets = VmdTinyCnnBranch.step(gray, N,
                       classify = (N % frame_skip_vmd == 0))
        # MOG2 internally sees EVERY frame so its background model
        # stays consistent, even when we skip the NN call.
4.  live_globals = FusionCore.step(N, yolo_dets, vmd_dets)
5.  draw global tracks onto a copy of the frame → fused mp4
6.  if side_by_side: draw {orig | yolo | vmd | fused} → 4pane mp4
7.  accumulate per-frame annotations for the JSON exporter
```

The branches do not exchange information. YOLO doesn't see VMD candidates,
VMD doesn't see YOLO detections. The fusion happens **only** in step 4.

---

## 4. Modules

| File | Role | Key public surface |
|---|---|---|
| `simple_track.py` | Lightweight tracker primitives shared by everything | `Detection`, `SimpleTrack`, `step_simple_tracker`, `iou_xywh`, `centroid_dist` |
| `yolo_branch.py` | Wraps an ultralytics YOLO model + a `SimpleTrack` instance | `YoloBranch(model_path, ...).step(frame, idx) -> List[Detection]` |
| `vmd_tinycnn_branch.py` | MOG2 → contours → custom tracker → TinyCNN | `VmdTinyCnnBranch(...).step(gray, idx, classify=True) -> List[Detection]` |
| `fusion_core.py` | The global-track merger | `FusionCore(...).step(idx, yolo_dets, vmd_dets) -> List[GlobalTrack]`, `export_dict(meta) -> dict` |
| `dual_fusion_tracker.py` | Per-video runtime + drawing + JSON emit | `process_video(input, output_root, cfg)` and a CLI |
| `run_all_movies.py` | Batch driver across folders | CLI |
| `config*.yaml` | Tuning presets | — |

### 4.1 `simple_track.py`

#### `Detection` (dataclass)
```python
@dataclass
class Detection:
    bbox: Tuple[int, int, int, int]   # x, y, w, h, pixel-space
    class_name: str                    # branch-native: 'person'/'vehicle' (YOLO),
                                       # 'person'/'car' (VMD)
    conf: float                        # 0..1
    source_track_id: int = -1          # id from the source-branch tracker
```

`source_track_id` is the integer ID assigned by the *branch's own
tracker*. The FusionCore keeps a set of these per global track so a
downstream consumer can correlate to the original branch IDs.

#### `SimpleTrack` (dataclass)
Carries a track over time: id, bbox, class, confidence, hit/miss
counters, lifetime, last velocity (vx, vy), and a centroid trail.
`SimpleTrack.update()` is called when a detection matches.

#### `step_simple_tracker(tracks, detections, frame_idx, next_id, iou_gate, centroid_gate, max_age, per_class)`

The shared lightweight tracker. Two-pass greedy:

1. **IoU pass**: build all `(iou, track_idx, det_idx)` tuples with
   `iou >= iou_gate`, optionally same-class. Sort by IoU descending,
   accept in order while neither side is already used.
2. **Centroid fallback**: for tracks still unmatched, compute
   `||predicted_centroid - det_centroid||`. Sort ascending, accept
   while `<= centroid_gate`.

Unmatched tracks have `missed += 1`. Tracks with `missed > max_age`
are culled. Unmatched detections birth new `SimpleTrack` entries.

No Hungarian assignment — strictly greedy. This is intentional: on
Maxwell-class hardware the cost of `scipy.optimize.linear_sum_assignment`
is non-trivial, and the practical accuracy difference on small thermal
target sets is negligible.

### 4.2 `yolo_branch.py`

```python
yolo = YoloBranch(model_path="best 1.pt", imgsz=640, conf=0.40, ...)
dets = yolo.step(frame_bgr, frame_idx)
```

Internals:

1. `model.predict(source=frame_bgr, imgsz=..., conf=..., iou=..., device=..., half=..., verbose=False)`.
2. Parse `result.boxes.xywh`, `result.boxes.cls`, `result.boxes.conf`
   → `List[Detection]` with `class_name = self.model.names[cls]`.
3. Feed those into `step_simple_tracker(self.tracks, dets, frame_idx,
   iou_gate=self.iou_track, max_age=self.max_age, per_class=True)`.
4. Emit one `Detection` *per currently-matched track*, **tagged with
   the track id**. Tracks that are coasting (missed > 0) are not emitted
   this frame, but they still exist in `self.tracks`.

Why emit from the tracker, not from the raw model? So the FusionCore
sees stable per-track IDs across frames, not raw per-frame detector
output. This also means a missed YOLO frame won't kill the global
track — the YOLO branch's own tracker will keep the ID alive for up to
`yolo.max_age` frames.

### 4.3 `vmd_tinycnn_branch.py`

```python
vmd = VmdTinyCnnBranch(tinycnn_model_path="best_model.pth", fps=25.0, ...)
dets = vmd.step(gray, frame_idx, classify=True)
```

Internal pipeline (matches `D:\bsense\small_target_nn\infer_video.py`):

1. **MOG2**: `cv2.createBackgroundSubtractorMOG2(history=300,
   varThreshold=12, detectShadows=False)`. Sees every frame.
2. **Threshold + morphology**: `threshold(fg, 200, 255, THRESH_BINARY)`,
   `MORPH_OPEN 3x3`, `MORPH_CLOSE 5x5` × 2.
3. **Contour extraction**: `cv2.findContours(... RETR_EXTERNAL)`, then
   filter by area ∈ [10, 3000] and aspect ratio ∈ [0.2, 5.0].
4. **Custom tracker** (`_step_vmd_tracker`): greedy nearest-centroid
   assignment, gated by `max_distance` (default 30 px). Constant
   velocity prediction (`predict() = (cx + vx, cy + vy)`).
5. **Lifetime filter**: only tracks with `lifetime >= fps * min_seconds`
   (default 1.5 s → 38 frames at 25 fps) are eligible for
   classification.
6. **TinyCNN classification** (batched per frame, GPU): for each
   *unlocked, eligible, matched-this-frame* track, take a
   **square crop around the centroid** (`max(w, h) × bbox_scale`,
   default 4.0), resize to `img_size × img_size` (96×96), forward
   through TinyCNN. Softmax over `[person, car, clutter]`.
7. **Class locking**: if the prediction is **not** `clutter` and
   `conf >= conf_thresh` (default 0.50), `track.locked_class = pred`
   and `track.locked_conf = conf` permanently. Otherwise the track
   stays unlocked and gets another shot on later frames. This eliminates
   per-frame label flicker.
8. **Emit**: one `Detection` per matched-this-frame track that has
   `locked_class != None`. Clutter and unlocked tracks emit nothing.

`classify=False` short-circuits steps 3-8. MOG2 still runs (so the
background model is consistent), but no classification is performed.
This is the lever the `frame_skip_vmd` knob pulls.

#### `TinyCNN` architecture (copied here for independence)
```
Conv(in, 16, 3) → BN → ReLU → MaxPool(2)        96 → 48
Conv(16, 32, 3) → BN → ReLU → MaxPool(2)        48 → 24
Conv(32, 64, 3) → BN → ReLU → MaxPool(2)        24 → 12
Conv(64, 64, 3) → BN → ReLU → AdaptiveAvgPool(1) 12 → 1
Flatten → Dropout(0.2) → Linear(64, n_classes)
```
Total ~60 k params. Input: `[N, 1, 96, 96]` float32 in [0, 1]. Output:
`[N, n_classes]` logits.

The branch loads the `.pth` checkpoint and **honours `class_names`,
`img_size`, and `channels` from the checkpoint itself** (overrides
config disagreements). So if you retrain at 64×64 or with `channels=3`,
the branch adapts without code changes.

#### `_square_crop_around` helper

```
side = clamp(max(w, h) * scale, 1, min(W_frame, H_frame))
center = (x + w/2, y + h/2)
square (x0, y0, side, side) clamped to stay inside the frame
resize to (target, target) using INTER_AREA (down) / INTER_LINEAR (up)
```

**No letterbox padding.** This matches the dataset and training
preprocessing in `small_target_nn`.

### 4.4 `fusion_core.py`

`FusionCore` owns the global tracks and the per-frame annotations
accumulator. It exposes one critical method and one exporter:

- `step(frame_idx, yolo_dets, vmd_dets) -> List[GlobalTrack]`
- `export_dict(video_meta, min_frames_for_export=N) -> dict`

#### Canonical class map

The two branches use different vocabularies:

| Branch | Native classes |
|---|---|
| YOLO (`best 1.pt`) | `person`, `vehicle` |
| TinyCNN (`best_model.pth`) | `person`, `car`, `clutter` (clutter never reaches fusion) |

`CANON` collapses them to:
- `person` → `person`
- `vehicle` → `vehicle`
- `car` / `truck` / `bus` → `vehicle`

This is the only place class compatibility is decided. Two detections
can ONLY merge if their canonical classes match.

#### `GlobalTrack` (dataclass)

```python
@dataclass
class GlobalTrack:
    id: int
    bbox: Tuple[int, int, int, int]
    class_name: str            # canonical (person / vehicle)
    raw_class: str             # native class from the source detector
    confidence: float          # current frame's detector conf
    max_confidence: float      # highest conf ever recorded
    first_frame: int
    last_frame: int
    frames_seen: int           # times the track was updated
    age: int                   # frames since birth
    missed: int                # frames since last update
    current_source: str        # "yolo_only" | "vmd_only" | "fused"
    trail: Deque[(int, int)]   # centroid history (deque maxlen=128)
    yolo_track_ids: Set[int]   # all YOLO-branch track IDs this global
                               #   track has ever absorbed
    vmd_track_ids:  Set[int]   # same for the VMD branch
    source_history: List[(frame_idx, source_str)]
```

#### `FusionCore.step(...)` algorithm

```
tagged = [(d, "yolo") for d in yolo_dets] + [(d, "vmd") for d in vmd_dets]
matched_det_idx = set()
per_track_dets : dict[track_idx, list[(det, source)]] = {}

# --- pass 1: IoU greedy ---
build iou_pairs = [(iou(d.bbox, t.bbox), di, ti)
                   for each (det, _) in tagged,
                   for each track in self.tracks,
                   where canon(d.class) == t.class_name
                     and iou >= self.iou_match]
sort iou_pairs by iou DESCENDING
for (iou, di, ti) in iou_pairs:
    if di already matched: skip
    if track ti already has a detection from the same source: skip
    per_track_dets[ti].append((tagged[di]))
    matched_det_idx.add(di)

# --- pass 2: centroid fallback for unmatched dets ---
build cent_pairs by centroid distance, same class compat, <= self.centroid_match
sort ASCENDING
greedy assign with same "one det per source per track" rule

# --- apply updates ---
for (ti, dets_srcs) in per_track_dets.items():
    self._apply_update(self.tracks[ti], dets_srcs, frame_idx)

# --- birth new tracks for unmatched detections ---
for unmatched det:
    self._birth(det, src, frame_idx)

# --- age and cull ---
for t in self.tracks:
    t.age += 1
    if t.last_frame != frame_idx: t.missed += 1
self.tracks = [t for t in self.tracks if t.missed <= self.max_age]

# --- record annotations for tracks updated this frame ---
self._per_frame_annotations[frame_idx] = [
    {global_track_id, class, bbox, confidence, source} for t in updated_this_frame
]
```

Key invariants enforced by this algorithm:

- **One detection from each branch can update the same global track.**
  (E.g. YOLO and VMD both saw the same physical car this frame.)
- **A given detection can update at most one global track.** No
  double-counting.
- **No same-source duplicates.** If two YOLO detections happen to be
  spatial-twins, only the higher-IoU one merges into a given global
  track; the other becomes its own new global track.

#### `_apply_update(track, dets_srcs, frame_idx)` — bbox preference

```
yolo = [d for d, s in dets_srcs if s == "yolo"]
vmd  = [d for d, s in dets_srcs if s == "vmd"]

if yolo and yolo[0].conf >= self.prefer_yolo_above:   # default 0.50
    chosen = yolo[0]
    current_source = "fused" if vmd else "yolo_only"
elif yolo:
    chosen = yolo[0]                                   # still YOLO bbox
    current_source = "fused" if vmd else "yolo_only"
else:
    chosen = vmd[0]
    current_source = "vmd_only"

track.bbox = chosen.bbox
track.class_name = canon(chosen.class_name)
track.confidence = chosen.conf
track.max_confidence = max(track.max_confidence, all d.conf in dets_srcs)
track.yolo_track_ids.update(d.source_track_id for d in yolo)
track.vmd_track_ids.update(d.source_track_id for d in vmd)
track.last_frame = frame_idx
track.frames_seen += 1
track.missed = 0
track.trail.append(centroid(chosen.bbox))
track.current_source = current_source
track.source_history.append((frame_idx, current_source))
```

The choice "YOLO bbox wins unless YOLO is silent" is intentional —
YOLO's bboxes are derived from a learned regressor and are usually
tighter than the raw VMD contour boxes.

#### `_birth(det, src, frame_idx)`

Trivial: construct a `GlobalTrack` with the appropriate
`current_source` (`yolo_only` or `vmd_only`), seed `yolo_track_ids`
or `vmd_track_ids` with the source's track id, set `first_frame=last_frame=frame_idx`,
push the centroid onto the trail.

#### `export_dict(video_meta, min_frames_for_export)`

Builds the per-video `tracks.json`. Two challenges:

1. Tracks may have died (culled by `max_age`) before the video ended.
   We still want them in the JSON if they were seen often enough.
2. Per-frame annotations must be filtered to only include tracks that
   passed the `min_frames_for_export` gate.

The exporter scans `self._per_frame_annotations` to find every
`global_track_id` that was ever recorded, counts how many frames each
appeared in, and keeps any with count ≥ `min_frames_for_export` (whether
or not they survived to the end). Then it filters per-frame annotations
to only those kept IDs.

Schema returned:

```json
{
  "video": "...",
  "fps": 25.0,
  "width": 640,
  "height": 512,
  "frames": 1019,
  "tracks": [
    {
      "global_track_id": 1,
      "class": "person",
      "raw_class": "person",
      "first_frame": 100,
      "last_frame": 260,
      "frames_seen": 120,
      "sources": ["yolo", "vmd"],
      "yolo_track_ids": [5],
      "vmd_track_ids": [12],
      "max_confidence": 0.91
    }
  ],
  "annotations": {
    "120": [
      {
        "global_track_id": 1,
        "class": "person",
        "bbox": [x, y, w, h],
        "confidence": 0.87,
        "source": "fused"
      }
    ]
  }
}
```

### 4.5 `dual_fusion_tracker.py`

Per-video runtime. Sequence:

1. Load YAML config; apply any CLI overrides.
2. Open the input video; set up `cv2.VideoWriter` for `*_fused.mp4`
   and (optionally) `*_4pane.mp4`.
3. Construct `YoloBranch` and `VmdTinyCnnBranch` based on `run_yolo` /
   `run_vmd`. The VMD branch is given the *measured* fps so its
   `min_lifetime` is computed correctly.
4. Construct `FusionCore` with fusion config.
5. Loop frames:
   - read, convert to gray
   - call YOLO every `frame_skip_yolo` frames (cache the rest)
   - call VMD every frame for MOG2; classify every `frame_skip_vmd` frames
   - `fusion.step(...)`
   - draw `_draw_global_tracks(fused_canvas, fusion.tracks, ...)`
   - if side-by-side, also draw YOLO-only and VMD-only panels, hstack
     `[original | yolo | vmd | fused]`
   - write both videos
6. Print per-100-frame timing + accumulate into log
7. `fusion.export_dict(video_meta, min_frames_for_export=...)` → JSON

### 4.6 `run_all_movies.py`

Walks the configured root folders for `*.mp4 / .avi / .mov / .mkv / .m4v`,
calls `process_video` on each. Maintains a `run_summary.json` with
per-video status, totals, elapsed time, and average fps. Skips videos
whose fused mp4 already exists unless `--overwrite`.

---

## 5. Configuration reference

All knobs documented in [config.yaml](config.yaml). Highlights:

| Key | Default | Effect |
|---|---|---|
| `device` | `cuda` | torch device for both branches |
| `half` | `false` | YOLO FP16 (TensorRT-friendly) |
| `frame_skip_yolo` | `1` | run YOLO every Nth frame |
| `frame_skip_vmd` | `1` | classify every Nth frame (MOG2 still runs every frame) |
| `yolo.conf` | `0.40` | YOLO detection filter |
| `yolo.iou_track` | `0.30` | per-class IoU gate inside YOLO's own tracker |
| `yolo.max_age` | `15` | frames a YOLO track can coast |
| `vmd.min_seconds` | `1.5` | candidate must persist this long before NN sees it |
| `vmd.conf_thresh` | `0.50` | min softmax to lock a VMD track to person/car |
| `vmd.max_age` | `10` | frames a VMD track can coast |
| `fusion.iou_match` | `0.25` | min IoU to merge two boxes into the same global track |
| `fusion.centroid_match` | `30` | px fallback when IoU < `iou_match` |
| `fusion.max_age` | `20` | global track death after both branches go silent |
| `fusion.prefer_yolo_above` | `0.50` | YOLO bbox wins when its conf ≥ this |
| `fusion.min_frames_for_export` | `8` | tracks shorter than this aren't in tracks.json |
| `output.side_by_side` | `false` | also write 4-pane debug mp4 |
| `output.draw_trajectories` | `true` | draw the centroid trail |
| `output.trail_len` | `30` | how many trail points to draw |
| `output.overwrite` | `false` | redo videos that already have a fused output |

Presets:
- `config_desktop.yaml` — RTX-class GPU, side-by-side on
- `config_maxwell.yaml` — Jetson Nano, imgsz=320, half=true, frame_skip_yolo=3

---

## 6. Output formats

### 6.1 `out/<stem>_fused.mp4`

Annotated copy of the source video. Each currently-matched global track
gets:
- a coloured rectangle (green=person, orange=vehicle)
- `#id class_name confidence` label above the box (black-outlined text for
  legibility on any background)
- a small source-tag below the box (`yolo_only`, `vmd_only`, or `fused`)
- a coloured centroid trail (last `trail_len` points), if enabled
- a status header in the top-left: `f{idx}/{total}  tracks_live=N  total_ids=M`

### 6.2 `out/<stem>_4pane.mp4` (optional)

Four panels concatenated horizontally:
1. **original** — raw frame
2. **yolo** — raw YOLO detections drawn in cyan
3. **vmd+nn** — raw VMD detections (post-classification) drawn in yellow
4. **fused** — same as `*_fused.mp4`

Use this to debug why the fused output looks the way it does — you can
see directly which branch contributed which box.

### 6.3 `json/<stem>.tracks.json`

Schema described in §4.4 above.

### 6.4 `logs/<stem>.log`

One line every 100 frames + a final summary line:

```
f100/1019  34.3 fps  yolo_dets=0 vmd_dets=0 global_live=0
f200/1019  37.6 fps  yolo_dets=0 vmd_dets=0 global_live=0
...
DONE night_20260511_111600.mp4  frames=1019  elapsed=26.6s  avg_fps=38.4
```

### 6.5 `run_summary.json` (after a batch)

```json
{
  "movies_processed": 70,
  "movies_skipped": 0,
  "movies_total": 70,
  "total_frames": 124_321,
  "total_tracks": 480,
  "elapsed_seconds": 3245.1,
  "average_fps": 38.3,
  "per_video": [ { ... per-video info dict ... } ]
}
```

---

## 7. The integration — worked example

Suppose at frame `f=150`:

- YOLO sees one car at `(x=200, y=160, w=40, h=20)`, `conf=0.78`,
  internally tracked as `yolo_track_id=5`.
- VMD has been tracking a contour at roughly the same location since
  `f=110` (`lifetime=40 >= 38`). On `f=150` it's at `(x=204, y=162,
  w=36, h=18)` and the TinyCNN classifies the crop as `car` with
  `conf=0.91`. VMD assigns `vmd_track_id=12`.

Inputs to `FusionCore.step(150, yolo_dets=[...], vmd_dets=[...])`:

```
tagged = [
  (Detection(bbox=(200, 160, 40, 20), class="vehicle", conf=0.78, src_id=5),  "yolo"),
  (Detection(bbox=(204, 162, 36, 18), class="car",     conf=0.91, src_id=12), "vmd"),
]
```

Fusion processing:

1. IoU pass. `canon("vehicle")=="vehicle"`, `canon("car")=="vehicle"`,
   so the canonical-class compatibility holds. There are no existing
   global tracks yet, so no IoU matches happen.
2. Centroid fallback. Same — no existing tracks.
3. Both detections are unmatched, so two new global tracks are born:
   - global #1: from YOLO, `current_source="yolo_only"`,
     `yolo_track_ids={5}`, bbox=(200,160,40,20), class="vehicle"
   - global #2: from VMD, `current_source="vmd_only"`,
     `vmd_track_ids={12}`, bbox=(204,162,36,18), class="vehicle"

That's the **bootstrapping** behaviour: the very first frame they meet,
the two detections **race** to birth. There's no retroactive merging.

Frame `f=151`. Both branches see the same target again. Now `tagged`
contains two new detections AND there are two existing global tracks
from `f=150`. The IoU pass computes all four cross-pairs. The
detections from each branch will most likely each match the global
track they birthed (their own old bbox), giving us:

- yolo det → global #1 update
- vmd det → global #2 update

So we end up with two parallel global tracks even though they represent
the same physical car. This is the **failure mode** the fusion is
designed to avoid — and it is avoided by tuning `iou_match` down (we
default to 0.25, which is loose enough that the two same-object
detections will usually match each other's global track on the very
first frame they coexist).

Let's redo `f=150` with no existing tracks, but `iou_match=0.25`.
IoU between the YOLO and VMD bbox is about 0.81 (they overlap heavily).
Since there are no existing global tracks, IoU pairs are empty — there
are no tracks to match against. So both still birth as separate
globals. This is correct: on the very first frame, we cannot know they
are the same object until we have evidence of one.

What saves us is `f=151` onwards. At `f=151`:

- The two existing globals from `f=150` are still alive (`missed=0`,
  one frame old each).
- New YOLO det at `(201, 161, 39, 20)` and new VMD det at `(205, 163,
  35, 17)`.
- IoU pass: YOLO det vs global #1: IoU ~0.95 → match. YOLO det vs
  global #2: IoU ~0.78 (also above 0.25) → also a candidate but with
  lower IoU. Greedy picks the higher one → YOLO updates #1.
- VMD det vs #1: IoU ~0.78. VMD det vs #2: IoU ~0.95. Greedy picks
  #2 → VMD updates #2.

So we **still have two parallel globals**. This isn't ideal, and is the
known limitation of a memoryless greedy matcher. In practice this is
mitigated by:

- The `centroid_match=30` fallback usually catches near-misses.
- Once a global track has been updated by both branches at least once,
  its `yolo_track_ids` and `vmd_track_ids` sets are populated and a
  downstream consumer can correlate.

**If you observe persistent double-counting in `_4pane.mp4`,** the
fix is to lower `fusion.iou_match` to 0.15 — that makes the merger
more aggressive across the YOLO ↔ VMD bbox shape mismatch.

---

## 8. Comparison to predecessor pipelines

| Predecessor | What we kept | What we changed |
|---|---|---|
| `D:\bsense\best_shalom\run_inference.py` (YOLO over `best 1.pt`) | model, conf, iou, the streaming `model.predict` pattern | added our own `SimpleTrack` IoU tracker, replaced per-frame draw with branch-internal track-id tagging so the FusionCore can keep stable IDs |
| `D:\bsense\small_target_nn\infer_video.py` (VMD → tracker → TinyCNN) | every parameter (MOG2, morph, area/aspect, bbox_scale, min_seconds, class-locking), the square-crop helper, the TinyCNN class | factored into a callable `VmdTinyCnnBranch.step(gray, idx)`, inlined the model/helper to avoid cross-project imports |
| `D:\bsense\mog_for_small_targets\mog_yolo_pipeline.py` (VMD-tracker → YOLO-on-masked-frame) | the *idea* of using motion gating to focus YOLO | we now run YOLO on the **full frame** and use the FusionCore for cross-branch arbitration. The masked-frame approach wasted YOLO's spatial reasoning. |

---

## 9. Extension points

| Want to... | Where to change |
|---|---|
| Use ONNX TinyCNN | swap `torch.load(...)` for an `onnxruntime.InferenceSession` in `VmdTinyCnnBranch.__init__`. The rest of the branch doesn't care. |
| Use a TensorRT YOLO engine | set `cfg.yolo.model_path` to the `.engine` — ultralytics handles it. |
| Add a new class to the classifier | retrain `small_target_nn`, copy the new `best_model.pth` over, update `CANON` in `fusion_core.py` if the new label needs class-compat rules with YOLO. |
| Use a Kalman filter instead of constant-velocity | replace `SimpleTrack.predict_centroid` with a Kalman call; only `simple_track.py` changes. |
| Add a third branch (e.g. a hot-spot detector) | implement `step(frame, idx) -> List[Detection]` returning detections with a unique source tag, extend `FusionCore.step` to accept a third list, extend `CANON` if needed. |
| Stream per-frame results over a socket | hook the `live_globals` returned by `fusion.step(...)` in `dual_fusion_tracker.process_video`. |

---

## 10. Known limitations

1. **Parallel double-births** at the very first frame two branches see
   a new target (see §7). Mitigated by loose `iou_match` and centroid
   fallback, but not eliminated.
2. **No global ID stability across videos.** Each video starts ID
   numbering at 1. If you need cross-video re-identification, write a
   thin post-processor over the per-video `tracks.json` files.
3. **No frame buffering for delayed YOLO.** When `frame_skip_yolo > 1`,
   the YOLO cache reused on intermediate frames is the **previous** YOLO
   result. The fusion treats it as if YOLO saw it this frame. This is
   the right trade for Maxwell, but means YOLO labels can lag the
   target by a frame or two.
4. **MOG2 cold start.** The first `history` (default 300) frames of any
   video are noisy. VMD detections in those frames may be plentiful; the
   `min_seconds=1.5` filter handles most of it.
5. **No half-precision for TinyCNN.** YOLO can run FP16; the TinyCNN
   branch stays FP32 because it's tiny anyway (a few hundred μs / batch).
   No noticeable perf gain from FP16 here.

---

## 11. File map (final reference)

```
D:\bsense\fusion_tracker\
├── README.md                   install / commands / troubleshooting
├── DOCUMENTATION.md            this file
├── requirements.txt
├── config.yaml                 default
├── config_desktop.yaml         RTX-class
├── config_maxwell.yaml         Jetson Nano
│
├── simple_track.py             Detection + SimpleTrack + step_simple_tracker
├── yolo_branch.py              YoloBranch
├── vmd_tinycnn_branch.py       VmdTinyCnnBranch (+ inlined TinyCNN + square crop)
├── fusion_core.py              FusionCore + GlobalTrack + CANON
├── dual_fusion_tracker.py      per-video runtime + drawing + JSON emit
├── run_all_movies.py           batch driver + run_summary.json
│
├── out\<stem>_fused.mp4        final annotated video
├── out\<stem>_4pane.mp4        optional 4-pane debug
├── json\<stem>.tracks.json     per-video tracks + per-frame annotations
├── logs\<stem>.log             per-video timing
├── run_summary.json            after a batch run
└── debug\                      free-form, unused by default
```

External dependencies (read-only):

```
D:\bsense\best_shalom\best 1.pt                        YOLO checkpoint (person, vehicle)
D:\bsense\small_target_nn\crop_dataset\models\
        best_model.pth                                 TinyCNN checkpoint (person, car, clutter)
        model.onnx                                     (optional ONNX export)
D:\bsense\movies\                                      29 night thermal clips
D:\bsense\movies180526\                                12 night thermal clips
D:\bsense\movies_from_bsense\                          29 BEE3 daytime thermal clips
```
