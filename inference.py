"""Gate detection with colour correction and padding.

    python detect_gate.py                     # test.mp4, shows a window
    python detect_gate.py clip.mp4 out.mp4    # writes a video instead
"""
import sys

import cv2
import numpy as np
from ultralytics import YOLO

MODEL = "best_openvino_model"
CONF = 0.25          # lower than 0.4; the hold rule below filters one-frame flickers
FRAME_SHARE = 0.6    # the frame fills 60% of the model's input, grey padding fills the rest
COLOUR = "balance"   # "balance", "swap" (red and blue exchanged, for testing) or "none"
HOLD = 3             # count the gate as found after this many frames in a row


def fix_colour(frame):
    if COLOUR == "swap":
        return frame[..., ::-1].copy()
    if COLOUR == "balance":  # grey-world: scale each channel to the same average
        f = frame.astype(np.float32)
        return np.clip(f * (f.mean() / f.mean(axis=(0, 1))), 0, 255).astype(np.uint8)
    return frame


def pad(frame):
    """Centre the frame on a larger grey square. Returns the square and the offset."""
    h, w = frame.shape[:2]
    side = round(max(h, w) / FRAME_SHARE)
    x, y = (side - w) // 2, (side - h) // 2
    canvas = np.full((side, side, 3), 114, np.uint8)
    canvas[y:y + h, x:x + w] = frame
    return canvas, x, y


def detect(model, frame):
    """Best gate as (x1, y1, x2, y2, confidence) in frame pixels, or None."""
    canvas, dx, dy = pad(fix_colour(frame))
    boxes = model(canvas, conf=CONF, device="cpu", verbose=False)[0].boxes
    if len(boxes) == 0:
        return None
    best = boxes[int(boxes.conf.argmax())]
    x1, y1, x2, y2 = best.xyxy[0].tolist()
    h, w = frame.shape[:2]
    return (max(0, x1 - dx), max(0, y1 - dy), min(w, x2 - dx), min(h, y2 - dy), float(best.conf))


def main():
    source = sys.argv[1] if len(sys.argv) > 1 else "test.mp4"
    target = sys.argv[2] if len(sys.argv) > 2 else None
    model = YOLO(MODEL, task="detect")
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        sys.exit(f"Could not open {source}")
    writer, streak, frames, found = None, 0, 0, 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gate = detect(model, frame)
        streak = streak + 1 if gate else 0
        frames += 1
        found += gate is not None
        if gate:
            x1, y1, x2, y2, conf = gate
            colour = (0, 220, 0) if streak >= HOLD else (0, 160, 255)  # green once confirmed
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), colour, 3)
            cv2.putText(frame, f"Gate {conf:.2f}", (int(x1) + 6, int(y1) + 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
        if target:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(target, cv2.VideoWriter_fourcc(*"mp4v"),
                                         cap.get(cv2.CAP_PROP_FPS) or 30, (w, h))
            writer.write(frame)
        else:
            cv2.imshow("Gate Detection", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break

    cap.release()
    if writer:
        writer.release()
    else:
        cv2.destroyAllWindows()
    print(f"Gate found in {found} of {frames} frames")


if __name__ == "__main__":
    main()
