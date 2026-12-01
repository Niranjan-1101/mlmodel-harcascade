
import csv
import os
import time

import cv2
import numpy as np
from insightface.app import FaceAnalysis
from insightface.utils import face_align

# ------------------------- SETTINGS (tune these) -------------------------
VIDEO = "classroom.mp4"
OUT = "output_full"

START_SEC = 0
END_SEC = None              # None = until the end of the video
SAMPLE_EVERY_SEC = 10

TILE = 320
OVERLAP = 0.25
TILE_UPSCALE = 2.0
DET_THRESH = 0.35
MIN_FACE = 14
MAX_FACE = 120
NMS_IOU = 0.4

ROI = None                  # (x1, y1, x2, y2) in original pixels, or None
# --------------------------------------------------------------------------

app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"],
                   allowed_modules=["detection"])
app.prepare(ctx_id=-1, det_thresh=DET_THRESH,
            det_size=(int(TILE * TILE_UPSCALE), int(TILE * TILE_UPSCALE)))


def detect_frame(frame):
    H, W = frame.shape[:2]
    x0r, y0r, x1r, y1r = ROI if ROI else (0, 0, W, H)
    stride = int(TILE * (1 - OVERLAP))
    boxes, scores, kpss = [], [], []
    for ty in range(y0r, max(y1r - 40, y0r + 1), stride):
        for tx in range(x0r, max(x1r - 40, x0r + 1), stride):
            tile = frame[ty:min(ty + TILE, y1r), tx:min(tx + TILE, x1r)]
            if tile.shape[0] < 40 or tile.shape[1] < 40:
                continue
            up = cv2.resize(tile, None, fx=TILE_UPSCALE, fy=TILE_UPSCALE,
                            interpolation=cv2.INTER_CUBIC)
            for f in app.get(up):
                x1, y1, x2, y2 = f.bbox / TILE_UPSCALE
                w, h = x2 - x1, y2 - y1
                if not (MIN_FACE <= max(w, h) <= MAX_FACE):
                    continue
                boxes.append([int(x1 + tx), int(y1 + ty), int(w), int(h)])
                scores.append(float(f.det_score))
                kpss.append(f.kps / TILE_UPSCALE + np.array([tx, ty], dtype=np.float32))
    if not boxes:
        return []
    idx = cv2.dnn.NMSBoxes(boxes, scores, 0.0, NMS_IOU)
    idx = np.array(idx).flatten() if len(idx) else []
    return [(*boxes[i], scores[i], kpss[i]) for i in idx]


def main():
    for d in ("annotated", "crops", "aligned"):
        os.makedirs(f"{OUT}/{d}", exist_ok=True)

    cap = cv2.VideoCapture(VIDEO)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {VIDEO}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start = int(START_SEC * fps)
    end = total if END_SEC is None else min(total, int(END_SEC * fps))
    step = max(1, int(round(fps * SAMPLE_EVERY_SEC)))
    frames = list(range(start, end, step))
    print(f"{len(frames)} frames to process")

    t0, n_faces = time.time(), 0
    with open(f"{OUT}/detections.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "time_sec", "x", "y", "w", "h", "score",
                     "crop_path", "aligned_path"])
        for n, idx in enumerate(frames, 1):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:
                continue
            faces = detect_frame(frame)
            vis = frame.copy()
            for k, (x, y, w, h, s, kps) in enumerate(faces):
                p = int(0.2 * max(w, h))
                cx0, cy0 = max(0, x - p), max(0, y - p)
                cx1, cy1 = min(frame.shape[1], x + w + p), min(frame.shape[0], y + h + p)
                cpath = f"{OUT}/crops/f{idx:06d}_{k:02d}.jpg"
                apath = f"{OUT}/aligned/f{idx:06d}_{k:02d}.jpg"
                cv2.imwrite(cpath, frame[cy0:cy1, cx0:cx1])
                aligned = face_align.norm_crop(frame, landmark=kps.astype(np.float32),
                                               image_size=112)
                cv2.imwrite(apath, aligned)
                wr.writerow([idx, round(idx / fps, 2), x, y, w, h, round(s, 3), cpath, apath])
                cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(vis, f"{s:.2f}", (x, max(12, y - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            cv2.putText(vis, f"faces: {len(faces)}", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
            cv2.imwrite(f"{OUT}/annotated/frame_{idx:06d}.jpg", vis,
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
            f.flush()
            n_faces += len(faces)
            el = time.time() - t0
            print(f"[{n}/{len(frames)}] frame {idx}: {len(faces)} faces | "
                  f"ETA {el / n * (len(frames) - n) / 60:.1f} min")
    cap.release()
    print(f"Done. Avg faces/frame = {n_faces / max(1, len(frames)):.1f}")


if __name__ == "__main__":
    main()
