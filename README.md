# Underwater Gate Detection

A YOLOv8 detector that finds competition gates in underwater video. I trained it only on synthetic images from Unity Perception, exported it to OpenVINO so it runs on a CPU, and tested it on real footage.

![The same underwater frame twice: no detection on the uncorrected video, and a box around the gate after color balancing and padding](images/before-after.jpg)

## Results

| Tested on | mAP@50 | Precision | Recall |
|---|---|---|---|
| Synthetic test images | 99% | Not recorded | Not recorded |
| Real video, uncorrected | 36% | 100% (1 of 1) | 3% (1 of 40) |
| Real video, color-balanced and padded | **95%** | **100%** (29 of 29) | **73%** (29 of 40) |

The real-video scores are approximate:

- They come from one 13-second clip, with 40 labeled frames that contain a gate.
- Precision and recall use a 0.25 confidence threshold.
- The labels cover the gate's frame but not its feet. Counting the feet gives 77% mAP@50, 86% precision and 63% recall.
- The correction was tuned on this same clip, so expect lower scores in different water.

## Quick start

You need Python 3 and a video to test on.

```bash
git clone https://github.com/arshia-dhar/Underwater-gate-detection-model.git
cd Underwater-gate-detection-model
pip install ultralytics openvino opencv-python numpy
```

Show detections in a window (press Esc to quit):

```bash
python inference.py your_video.mp4
```

Save an annotated video instead:

```bash
python inference.py your_video.mp4 output.mp4
```

A box is orange at first and turns green after three detections in a row. The script prints how many frames contained a gate when it finishes.

## How it works

1. **Balance the colors.** Each color channel is scaled to the same average, which reduces the blue-green cast of real water.
2. **Pad the frame.** The frame is placed on a larger grey square, so a close-up gate looks smaller to the model.
3. **Detect.** The model runs on the padded frame, and the most confident box is kept.
4. **Map the box back** to the original frame and draw it.

The correction was needed because the synthetic water is dark and saturated, while the real water was pale and hazy, with the gate often filling the frame.

### Settings

These are at the top of `inference.py`:

| Setting | Default | What it does |
|---|---|---|
| `CONF` | `0.25` | Lowest confidence that counts as a detection |
| `FRAME_SHARE` | `0.6` | Share of the padded square that the frame fills |
| `COLOUR` | `"balance"` | Color correction: `"balance"`, `"swap"` or `"none"` |
| `HOLD` | `3` | Detections in a row before a box turns green |

## Training data

![Samples from the training set with the gate labels outlined](images/training-samples.jpg)

- 2,500 images rendered and labeled automatically in Unity Perception
- One class: `Gate`
- Scripts vary the camera, the gate and the lighting between images
- Split: 70% training, 10% testing, 20% validation

## Limitations

Detections drop in:

- extreme brightness or at night
- very shaky video
- murky water

Boxes often stop above the gate's feet, so box height isn't a reliable way to estimate distance.

## Files

```
├── inference.py             Runs the detector on a video
├── best_openvino_model/     Exported model
│   ├── best.xml
│   ├── best.bin
│   └── metadata.yaml
└── images/                  Pictures used in this README
```

## Model details

| | |
|---|---|
| Architecture | YOLOv8 (Ultralytics) |
| Input | 640 × 640 RGB |
| Format | OpenVINO, 32-bit floating point |

The model was trained and exported with [Ultralytics](https://docs.ultralytics.com), which is licensed under [AGPL-3.0](https://ultralytics.com/license).
