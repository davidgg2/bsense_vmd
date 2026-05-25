# Fusion Tracker — unified thermal video pipeline for BSense

Combines two independent perception branches into one global tracker:

1. **YOLO branch** — reuses `D:\bsense\best_shalom\best 1.pt` for
   person/vehicle detection, then a lightweight greedy-IoU tracker.
2. **VMD + TinyCNN branch** — MOG2 + morphology produces motion
   candidates, a tiny CNN trained in `D:\bsense\small_target_nn\`
   classifies the persistent tracks (person / car / clutter).
3. **FusionCore** — merges both streams into global tracks (IoU- or
   centroid-matching + canonical class compat), preferring YOLO bboxes
   above a confidence floor and falling back to VMD when YOLO is silent.

Designed for **Jetson Nano / Maxwell**: no Hungarian / scipy / lap / ReID
networks; OpenCV + NumPy + PyTorch only.

## Layout

```
D:\bsense\fusion_tracker\
├── dual_fusion_tracker.py        per-video runtime
├── run_all_movies.py             batch driver
├── fusion_core.py                global-track merge logic
├── yolo_branch.py                YOLO + per-class IoU tracker
├── vmd_tinycnn_branch.py         MOG2 + TinyCNN + class-locked tracker
├── simple_track.py               shared Detection / SimpleTrack helpers
├── config.yaml                   desktop-leaning default config
├── config_desktop.yaml           higher fidelity (4-pane debug video)
├── config_maxwell.yaml           Jetson Nano preset (small imgsz, frame skip)
├── requirements.txt
├── README.md
├── out\                          fused mp4 + (optional) 4-pane mp4
├── json\                         <stem>.tracks.json per video
├── logs\                         <stem>.log per video
└── debug\                        free-form (unused by default)
```

## Install — Windows (desktop)

```bat
cd D:\bsense\fusion_tracker
python -m pip install -r requirements.txt
```

Then run a single video:

```bat
python dual_fusion_tracker.py ^
  --input D:\bsense\movies\night_20260511_111600.mp4 ^
  --output-dir D:\bsense\fusion_tracker ^
  --config config_desktop.yaml ^
  --side-by-side
```

Or batch over every movie in `D:\bsense\`:

```bat
python run_all_movies.py ^
  --movies-root D:\bsense\movies ^
  --movies-root D:\bsense\movies180526 ^
  --movies-root D:\bsense\movies_from_bsense ^
  --output-root D:\bsense\fusion_tracker ^
  --config config_desktop.yaml ^
  --side-by-side
```

Add `--overwrite` to redo videos that already have a fused output.

## Install — Jetson Nano (Maxwell)

Jetson needs JetPack-matching wheels for torch / torchvision. The
ultralytics package and opencv-python are pip-installable. Recommended
setup:

```bash
sudo apt-get install -y python3-pip python3-numpy python3-yaml
# Pre-built torch wheel for your JetPack release:
#   https://forums.developer.nvidia.com/t/pytorch-for-jetson/72048
pip3 install --user opencv-contrib-python ultralytics PyYAML
# Optional, if you want ONNX runtime:
pip3 install --user onnxruntime-gpu==1.16.0  # match your JetPack
```

Run with the Maxwell preset:

```bash
python3 run_all_movies.py \
  --movies-root /data/movies \
  --output-root /data/fusion_tracker \
  --config config_maxwell.yaml
```

`config_maxwell.yaml` keys you'll typically tune:

- `frame_skip_yolo: 3` — biggest speedup. MOG2 still runs every frame.
- `yolo.imgsz: 320` — drop to 320 on Maxwell; 416 fits if you have power.
- `half: true` — FP16. Helps a lot with TensorRT engines.
- `vmd.min_seconds: 1.5` — leave; the NN only sees stable tracks.

## TensorRT / ONNX export (optional, Jetson)

Both models can be converted offline on the desktop and copied to Jetson.

YOLO -> TensorRT engine (ultralytics handles this):

```bat
yolo export model="D:\bsense\best_shalom\best 1.pt" format=engine half=True imgsz=320
```

Then set `yolo.model_path` in `config_maxwell.yaml` to the `.engine`.

TinyCNN ONNX is already exported by the training script. To rebuild:

```bat
python D:\bsense\small_target_nn\train_crop_classifier.py --export-onnx
```

The fusion project currently consumes the `.pth` directly. If you want
TinyCNN over `onnxruntime` instead, drop a thin `_load_onnx_classifier`
swap-in into `vmd_tinycnn_branch.py` (the rest of the pipeline doesn't
care which backend produced the probabilities).

## Outputs per video

For input `<stem>.mp4` you'll get:

| File | Contents |
|---|---|
| `out/<stem>_fused.mp4`  | Final annotated video (fused tracks only) |
| `out/<stem>_4pane.mp4`  | Original | YOLO | VMD+NN | Fused (only if `side_by_side`) |
| `json/<stem>.tracks.json` | Per-track summary + per-frame annotations (schema below) |
| `logs/<stem>.log`       | Per-100-frame timing + FPS |

After a batch run: `run_summary.json` at the output root.

JSON schema:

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

`source` values are `yolo_only`, `vmd_only`, or `fused`.

## Fusion logic in plain English

Two detections (one from each branch) are merged into one global track
when **all three** hold:

1. **Canonical class match** — `person==person`, or one is `vehicle` and
   the other is `car/truck/bus`.
2. **Spatial match** — IoU ≥ `iou_match` (default 0.25) *or* centroid
   distance ≤ `centroid_match` (default 30 px).
3. **Temporal overlap** — both saw the same frame, or the global track
   has been missing for fewer than `max_age` frames.

When both branches update the same global track on the same frame:

- bbox uses **YOLO's** box if `yolo.conf >= prefer_yolo_above` (default
  0.50), else still YOLO when present, else VMD's box.
- `max_confidence = max(yolo.conf, vmd.conf, prev_max)`.
- `current_source` is `fused`.

When only one branch produced a detection, the track is born / updated
as `yolo_only` or `vmd_only`. If the other branch later sees it, the
existing track is updated (no duplicate is created).

Tracks die when **both branches** have missed them for `max_age` frames.

## Tuning quick reference

| Symptom | Knob | Direction |
|---|---|---|
| Too many false positives | `vmd.min_seconds` | up (1.7 / 2.0) |
| Too many false positives | `yolo.conf` | up (0.5 / 0.6) |
| Real targets dropping | `vmd.min_seconds` | down (1.0) |
| Real targets dropping | `yolo.conf` | down (0.3) |
| ID switches between yolo/vmd same target | `fusion.iou_match` | down (0.15) |
| Wrong objects getting merged together | `fusion.iou_match` | up (0.35) |
| Jetson too slow | `frame_skip_yolo` | up (2 / 3) |
| Jetson too slow | `yolo.imgsz` | down (320) |
| Jetson too slow | `half: true` | on |

## Performance notes

- Desktop RTX 4070, 640x512 thermal at 25 fps: ~60-100 fps end-to-end
  with `config_desktop.yaml` (`side_by_side` off).
- Maxwell with `frame_skip_yolo=3, imgsz=320, half=true`: roughly
  real-time (~25 fps) for 640x512 thermal — actual numbers depend on
  power mode (`sudo nvpmodel -m 0` / `sudo jetson_clocks`).
- YOLO is the bottleneck on Maxwell; VMD+TinyCNN is cheap.

## Troubleshooting

- **"ModuleNotFoundError: ultralytics"** — `pip install ultralytics`.
- **YOLO model loads but says "best 1.pt is not a valid"** — your install
  may need a newer ultralytics version; try `pip install -U ultralytics`.
- **TinyCNN error: "size mismatch for features.0.weight"** — the
  checkpoint and `vmd.channels` disagree. The branch auto-overrides to
  the checkpoint's value, but check that `vmd.tinycnn_model_path` points
  at the right `.pth`.
- **All tracks show as `yolo_only`** — VMD branch failed silently. Check
  the per-video log; `vmd.tinycnn_model_path` is the usual culprit.
- **CUDA OOM on Maxwell** — drop `yolo.imgsz` to 320 and enable `half:
  true`. Make sure `frame_skip_yolo >= 2`.
- **Outputs are wrong-rotated / black** — your source video may have an
  orientation flag; OpenCV ignores those. Re-encode with
  `ffmpeg -i in.mp4 -metadata:s:v:0 rotate=0 -c copy fixed.mp4` or
  `-vf "transpose=..."`.
```
