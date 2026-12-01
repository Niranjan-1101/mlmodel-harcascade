
import csv
import glob
import os
from collections import defaultdict

import cv2
import numpy as np
from insightface.app import FaceAnalysis

# ------------------------- SETTINGS (tune these) -------------------------
STUDENT_DIR = "students"
DETECTIONS = "output_scrfd/detections.csv"
OUT = "output_scrfd"
THRESHOLD = 0.35     # cosine similarity needed for a match (CCTV is low quality, so keep it low-ish)
MARGIN = 0.03        # best match must beat second-best by this much (reduces false matches)
MIN_VOTES = 2        # student is "present" if matched in at least this many crops
# --------------------------------------------------------------------------

app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"],
                   allowed_modules=["detection", "recognition"])
app.prepare(ctx_id=-1, det_size=(640, 640))
rec_model = app.models["recognition"]


def normalize(v):
    return v / (np.linalg.norm(v) + 1e-9)


def embed_crop(img):
    """Embedding for a small/blurry crop: resize to 112x112 and run the recognition model directly."""
    img = cv2.resize(img, (112, 112), interpolation=cv2.INTER_CUBIC)
    return normalize(rec_model.get_feat(img).flatten())


def embed_student_photo(img):
    """Use the full detector for clean enrollment photos; fall back to direct embedding."""
    faces = app.get(img)
    if faces:
        f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        return normalize(f.normed_embedding)
    return embed_crop(img)


def build_gallery():
    gallery = {}
    entries = sorted(os.listdir(STUDENT_DIR))
    for e in entries:
        p = os.path.join(STUDENT_DIR, e)
        if os.path.isdir(p):
            sid, files = e, glob.glob(os.path.join(p, "*"))
        else:
            sid, files = os.path.splitext(e)[0], [p]
        embs = []
        for fp in files:
            img = cv2.imread(fp)
            if img is not None:
                embs.append(embed_student_photo(img))
        if embs:
            gallery[sid] = normalize(np.mean(embs, axis=0))
        else:
            print(f"WARNING: no readable image for {sid}")
    print(f"Enrolled {len(gallery)} students")
    return gallery


def main():
    gallery = build_gallery()
    ids = list(gallery.keys())
    G = np.stack([gallery[i] for i in ids])          # (N, 512)

    votes = defaultdict(int)
    best_sim = defaultdict(float)
    rows = []

    with open(DETECTIONS) as f:
        for r in csv.DictReader(f):
            img = cv2.imread(r["crop_path"])
            if img is None:
                continue
            sims = G @ embed_crop(img)
            order = np.argsort(sims)[::-1]
            top, second = sims[order[0]], sims[order[1]] if len(order) > 1 else -1
            if top >= THRESHOLD and (top - second) >= MARGIN:
                sid = ids[order[0]]
                votes[sid] += 1
                best_sim[sid] = max(best_sim[sid], float(top))
                rows.append([r["crop_path"], sid, round(float(top), 3)])
            else:
                rows.append([r["crop_path"], "unknown", round(float(top), 3)])

    with open(f"{OUT}/matches.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["crop_path", "matched_id", "similarity"])
        wr.writerows(rows)

    with open(f"{OUT}/attendance.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["student_id", "votes", "best_similarity", "status"])
        for sid in ids:
            status = "PRESENT" if votes[sid] >= MIN_VOTES else "ABSENT"
            wr.writerow([sid, votes[sid], round(best_sim[sid], 3), status])
            print(f"{sid}: votes={votes[sid]:3d}  {status}")


if __name__ == "__main__":
    main()
