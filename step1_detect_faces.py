
import csv
import os
import time
from multiprocessing import Pool, cpu_count

import cv2
import numpy as np

# ------------------------- SETTINGS (tune these) -------------------------
VIDEO = "classroom.mp4"
OUT = "output"

START_SEC = 600             # test window start (seconds)
END_SEC = 720               # test window end; set to None for the whole video
SAMPLE_EVERY_SEC = 5        # 5 s -> ~720 frames for a full 60-min class

UPSCALE = 2.0               # try 2.0 - 3.0 (higher = slower, finds smaller faces)
TILE = 640                  # tile size in original pixels
OVERLAP = 0.25
MIN_FACE = 20               # smallest face in ORIGINAL pixels
SCALE_FACTOR = 1.05
MIN_NEIGHBORS = 3           # raise if too many false boxes, lower if too few faces
NMS_IOU = 0.4
USE_PROFILE = True

# Region of interest in 1920x1080 coordinates: (x1, y1, x2, y2).
# Set this to just the seating area to skip walls/board/ceiling (faster + fewer false positives).
ROI = None                  # e.g. (0, 300, 1920, 1080)

WORKERS = max(1, cpu_count() - 1)
# --------------------------------------------------------------------------

base = cv2.data.haarcascades
cascades = [
    cv2.CascadeClassifier(base + "haarcascade_frontalface_default.xml"),
    cv2.CascadeClassifier(base + "haarcascade_frontalface_alt2.xml"),
]
profile = cv2.CascadeClassifier(base + "haarcascade_profileface.xml") if USE_PROFILE else None
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

_cap = None  # one VideoCapture per worker process


def init_worker():
    global _cap
    cv2.setNumThreads(1)  # avoid CPU oversubscription across workers
    _cap = cv2.VideoCapture(VIDEO)


def detect_in_tile(gray_tile):
    g = cv2.resize(gray_tile, None, fx=UPSCALE, fy=UPSCALE, interpolation=cv2.INTER_CUBIC)
    g = clahe.apply(g)
    ms = (int(MIN_FACE * UPSCALE), int(MIN_FACE * UPSCALE))
    boxes = []
    for c in cascades:
        boxes += [tuple(b) for b in c.detectMultiScale(g, SCALE_FACTOR, MIN_NEIGHBORS, minSize=ms)]
    if profile is not None:
        boxes += [tuple(b) for b in profile.detectMultiScale(g, SCALE_FACTOR, MIN_NEIGHBORS, minSize=ms)]
        fl = cv2.flip(g, 1)
        for (x, y, w, h) in profile.detectMultiScale(fl, SCALE_FACTOR, MIN_NEIGHBORS, minSize=ms):
            boxes.append((g.shape[1] - x - w, y, w, h))
    return [(int(x / UPSCALE), int(y / UPSCALE), int(w / UPSCALE), int(h / UPSCALE)) for x, y, w, h in boxes]


def nms(boxes):
    if not boxes:
        return []
    rects = [list(map(int, b)) for b in boxes]
    idx = cv2.dnn.NMSBoxes(rects, [1.0] * len(rects), 0.0, NMS_IOU)
    idx = np.array(idx).flatten() if len(idx) else []
    return [tuple(rects[i]) for i in idx]


def detect_frame(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    x0r, y0r, x1r, y1r = ROI if ROI else (0, 0, W, H)
    stride = int(TILE * (1 - OVERLAP))
    found = []
    for ty in range(y0r, y1r - 40, stride):
        for tx in range(x0r, x1r - 40, stride):
            tile = gray[ty:min(ty + TILE, y1r), tx:min(tx + TILE, x1r)]
            for (x, y, w, h) in detect_in_tile(tile):
                found.append((x + tx, y + ty, w, h))
    return nms(found)


def process(frame_idx):
    """Runs in a worker: seek to frame, detect, save crops + annotated image."""
    _cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = _cap.read()
    if not ok:
        return frame_idx, []
    fps = _cap.get(cv2.CAP_PROP_FPS) or 25
    faces = detect_frame(frame)
    vis = frame.copy()
    rows = []
    for k, (x, y, w, h) in enumerate(faces):
        p = int(0.2 * max(w, h))
        cx0, cy0 = max(0, x - p), max(0, y - p)
        cx1, cy1 = min(frame.shape[1], x + w + p), min(frame.shape[0], y + h + p)
        path = f"{OUT}/crops/f{frame_idx:06d}_{k:02d}.jpg"
        cv2.imwrite(path, frame[cy0:cy1, cx0:cx1])
        rows.append([frame_idx, round(frame_idx / fps, 2), x, y, w, h, path])
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 255, 0), 2)
    if ROI:
        cv2.rectangle(vis, (ROI[0], ROI[1]), (ROI[2], ROI[3]), (255, 0, 0), 2)
    cv2.putText(vis, f"faces: {len(faces)}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
    # save a smaller JPEG for quick viewing
    cv2.imwrite(f"{OUT}/annotated/frame_{frame_idx:06d}.jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return frame_idx, rows


def main():
    os.makedirs(f"{OUT}/annotated", exist_ok=True)
    os.makedirs(f"{OUT}/crops", exist_ok=True)

    cap = cv2.VideoCapture(VIDEO)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {VIDEO}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    start = int(START_SEC * fps)
    end = total if END_SEC is None else min(total, int(END_SEC * fps))
    step = max(1, int(round(fps * SAMPLE_EVERY_SEC)))
    frames = list(range(start, end, step))
    print(f"FPS={fps:.2f}  frames to process={len(frames)}  workers={WORKERS}")

    t0 = time.time()
    done = 0
    total_faces = 0
    with open(f"{OUT}/detections.csv", "w", newline="") as f, \
            Pool(WORKERS, initializer=init_worker) as pool:
        wr = csv.writer(f)
        wr.writerow(["frame", "time_sec", "x", "y", "w", "h", "crop_path"])
        for frame_idx, rows in pool.imap(process, frames):
            wr.writerows(rows)
            f.flush()
            done += 1
            total_faces += len(rows)
            elapsed = time.time() - t0
            eta = elapsed / done * (len(frames) - done)
            print(f"[{done}/{len(frames)}] frame {frame_idx}: {len(rows)} faces | "
                  f"elapsed {elapsed/60:.1f} min, ETA {eta/60:.1f} min")

    print(f"Done. Avg faces/frame = {total_faces / max(1, done):.1f}. "
          f"Check {OUT}/annotated to judge quality.")


if __name__ == "__main__":   # required on Windows for multiprocessing
    main()
