
import csv
import glob
import os

import cv2
import numpy as np
from insightface.app import FaceAnalysis

STUDENT_DIR = "students"
MATCHES = "output_scrfd/matches.csv"
SIZES = [112, 64, 40, 28, 20]     # face sizes in pixels to simulate

# ---------------- Part A ----------------
print("=== PART A: similarity stats from matches.csv ===")
if os.path.exists(MATCHES):
    sims = []
    with open(MATCHES) as f:
        for r in csv.DictReader(f):
            sims.append(float(r["similarity"]))
    if sims:
        s = np.array(sims)
        print(f"crops matched against gallery: {len(s)}")
        print(f"max={s.max():.3f}  p95={np.percentile(s, 95):.3f}  "
              f"median={np.median(s):.3f}  min={s.min():.3f}")
        print(f"crops above 0.35: {(s >= 0.35).sum()}, above 0.25: {(s >= 0.25).sum()}, "
              f"above 0.20: {(s >= 0.20).sum()}")
    else:
        print("matches.csv is empty -> no crops were processed (check detections.csv)")
else:
    print("matches.csv not found")

# ---------------- Part B ----------------
print("\n=== PART B: accuracy vs. face size (student photos degraded) ===")
app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"],
                   allowed_modules=["detection", "recognition"])
app.prepare(ctx_id=-1, det_size=(640, 640))
rec = app.models["recognition"]


def norm(v):
    return v / (np.linalg.norm(v) + 1e-9)


def emb_crop(img):
    img = cv2.resize(img, (112, 112), interpolation=cv2.INTER_CUBIC)
    return norm(rec.get_feat(img).flatten())


ids, crops, g_aligned, g_crop = [], [], [], []
for e in sorted(os.listdir(STUDENT_DIR)):
    p = os.path.join(STUDENT_DIR, e)
    if os.path.isdir(p):
        sid = e
        files = sorted(glob.glob(os.path.join(p, "*")))
        fp = files[0] if files else None
    else:
        sid, fp = os.path.splitext(e)[0], p
    img = cv2.imread(fp) if fp else None
    if img is None:
        print(f"  skip {sid}: unreadable")
        continue
    faces = app.get(img)
    if not faces:
        print(f"  skip {sid}: no face found in enrollment photo")
        continue
    f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    x1, y1, x2, y2 = [int(v) for v in f.bbox]
    pad = int(0.2 * max(x2 - x1, y2 - y1))
    crop = img[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
    if crop.size == 0:
        continue
    ids.append(sid)
    crops.append(crop)
    g_aligned.append(norm(f.normed_embedding))
    g_crop.append(emb_crop(crop))

print(f"usable students: {len(ids)}")
GA, GC = np.stack(g_aligned), np.stack(g_crop)
print("(note: test faces come from the same photos as the gallery, so this is an")
print(" optimistic upper bound; what matters is HOW FAST accuracy falls with size)\n")
print(f"{'face size':>10} | {'aligned gallery':>22} | {'crop-style gallery':>22}")
for s in SIZES:
    res = {}
    for name, G in (("aligned", GA), ("crop", GC)):
        correct, true_sims = 0, []
        for i, c in enumerate(crops):
            small = cv2.resize(c, (s, s), interpolation=cv2.INTER_AREA)
            sims = G @ emb_crop(small)
            correct += int(np.argmax(sims) == i)
            true_sims.append(sims[i])
        res[name] = (correct / len(crops), float(np.mean(true_sims)))
    print(f"{s:>7} px | acc={res['aligned'][0]:.2f} sim={res['aligned'][1]:.2f}   "
          f"| acc={res['crop'][0]:.2f} sim={res['crop'][1]:.2f}")