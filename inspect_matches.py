
import csv
import glob
import os
import random

import cv2
import numpy as np
from insightface.app import FaceAnalysis

STUDENT_DIR = "students"
DET = "output_scrfd/detections.csv"
OUT = "output_scrfd"
N = 30
T = 150   # tile size in pixels

app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"],
                   allowed_modules=["detection", "recognition"])
app.prepare(ctx_id=-1, det_size=(640, 640))
rec = app.models["recognition"]


def norm(v):
    return v / (np.linalg.norm(v) + 1e-9)


def emb_crop(img):
    img = cv2.resize(img, (112, 112), interpolation=cv2.INTER_CUBIC)
    return norm(rec.get_feat(img).flatten())


# ---- gallery (same as step 2) plus a display crop of each student's face ----
ids, G, disp = [], [], {}
for e in sorted(os.listdir(STUDENT_DIR)):
    p = os.path.join(STUDENT_DIR, e)
    if os.path.isdir(p):
        sid, files = e, sorted(glob.glob(os.path.join(p, "*")))
        fp = files[0] if files else None
    else:
        sid, fp = os.path.splitext(e)[0], p
    img = cv2.imread(fp) if fp else None
    if img is None:
        continue
    faces = app.get(img)
    if not faces:
        continue
    f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    x1, y1, x2, y2 = [int(v) for v in f.bbox]
    pad = int(0.2 * max(x2 - x1, y2 - y1))
    disp[sid] = img[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
    ids.append(sid)
    G.append(norm(f.normed_embedding))
G = np.stack(G)

# ---- crops ----
rows = list(csv.DictReader(open(DET)))
sizes = np.array([max(int(r["w"]), int(r["h"])) for r in rows])
print(f"detections: {len(rows)}")
print(f"face size (px, longest side): min={sizes.min()} p25={np.percentile(sizes, 25):.0f} "
      f"median={np.median(sizes):.0f} p75={np.percentile(sizes, 75):.0f} max={sizes.max()}")

results = []
for r in rows:
    img = cv2.imread(r["crop_path"])
    if img is None:
        continue
    sims = G @ emb_crop(img)
    j = int(np.argmax(sims))
    results.append((float(sims[j]), img, ids[j]))
results.sort(key=lambda t: -t[0])


def make_tile(crop, sid, sim):
    a = cv2.resize(crop, (T, T), interpolation=cv2.INTER_CUBIC)
    b = cv2.resize(disp[sid], (T, T))
    t = np.hstack([a, b])
    cv2.putText(t, f"{sid[-3:]}  {sim:.2f}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (0, 255, 255), 1)
    return t


def save_grid(items, name, cols=3):
    tiles = [make_tile(c, s, sim) for sim, c, s in items]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    cv2.imwrite(f"{OUT}/{name}", grid)
    print("saved", f"{OUT}/{name}")


save_grid(results[:N], "top_matches.jpg")
random.seed(0)
save_grid(random.sample(results, min(N, len(results))), "random_crops.jpg")
