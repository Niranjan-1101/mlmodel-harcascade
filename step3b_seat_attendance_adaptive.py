"""
STEP 3b: Seat-based attendance (size-adaptive clustering + top-k scoring).

1. Cluster detections by position across frames (one cluster ~ one seat).
2. Average the embeddings of all aligned crops in each cluster.
3. Assign students to seats one-to-one (Hungarian algorithm).

Outputs (in the folder set by OUT below):
  seats.csv       seat cluster, center, crops, frames seen, assigned student, similarity, margin
  attendance.csv  student, seat, similarity, status
  seat_map.jpg    a frame with each seat cluster and its assigned student (last 3 digits)

Install:  pip install scikit-learn scipy
Run:      python step3b_seat_attendance_adaptive.py
"""
import csv
import glob
import os

import cv2
import numpy as np
from insightface.app import FaceAnalysis
from insightface.utils import face_align
from scipy.optimize import linear_sum_assignment

# ------------------------- SETTINGS (tune these) -------------------------
VIDEO = "classroom.mp4"
STUDENT_DIR = "students"
DET = "output_scrfd_aligned/detections.csv"
OUT = "results_adaptive_topk"    # new folder so earlier results are not overwritten

MIN_SCORE = 0.45            # ignore weak detections (likely false positives)
EPS_FACTOR = 0.8            # a detection joins a seat if within EPS_FACTOR x ITS OWN face size of the seat center
                            # (near/large faces move more, so they get a larger radius automatically)
MIN_FRAME_FRACTION = 0.05    # a seat must be seen in at least this share of frames (low: students are often heads-down)
AUGMENT = True              # add degraded copies of student photos to the gallery
ACCEPT_SIM = 0.10           # assigned student counts as PRESENT only above this similarity
AGG = "topk"                # "topk": score a seat by its best crops (faces are often turned down);
                            # "mean": average all crops of the seat
TOPK = 5                    # number of best crops used per seat/student pair
IGNORE_REGIONS = []         # areas to ignore (doorway, wall, invigilator walkway), 1920x1080 pixels:
                            # [(x1, y1, x2, y2), ...]  read the coordinates off seat_map.jpg in Paint
# --------------------------------------------------------------------------

app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"],
                   allowed_modules=["detection", "recognition"])
app.prepare(ctx_id=-1, det_size=(640, 640))
rec = app.models["recognition"]


def norm(v):
    return v / (np.linalg.norm(v) + 1e-9)


def embed_aligned(img112):
    return norm(rec.get_feat(img112).flatten())


def degrade(face112, size):
    small = cv2.resize(face112, (size, size), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (3, 3), 0)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 40])
    small = cv2.imdecode(buf, 1)
    return cv2.resize(small, (112, 112), interpolation=cv2.INTER_CUBIC)


def build_gallery():
    ids, embs = [], []
    for e in sorted(os.listdir(STUDENT_DIR)):
        p = os.path.join(STUDENT_DIR, e)
        if os.path.isdir(p):
            sid, files = e, sorted(glob.glob(os.path.join(p, "*")))
        else:
            sid, files = os.path.splitext(e)[0], [p]
        vecs = []
        for fp in files:
            img = cv2.imread(fp)
            if img is None:
                continue
            faces = app.get(img)
            if not faces:
                continue
            f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            face112 = face_align.norm_crop(img, landmark=f.kps, image_size=112)
            vecs.append(embed_aligned(face112))
            if AUGMENT:
                for size in (20, 28, 36):
                    vecs.append(embed_aligned(degrade(face112, size)))
        if vecs:
            ids.append(sid)
            embs.append(norm(np.mean(vecs, axis=0)))
        else:
            print(f"WARNING: no usable face for {sid}")
    print(f"Enrolled {len(ids)} students (augment={AUGMENT})")
    return ids, np.stack(embs)


def cluster_by_position(centers, sizes, scores, eps_factor, min_samples):
    """Greedy, size-adaptive clustering of detection centers into seats.
    A detection joins the nearest seat if it lies within eps_factor x face size of the
    seat center, otherwise it starts a new seat. Seats with fewer than min_samples
    detections are dropped (label -1)."""
    order = np.argsort(-scores)                  # strongest detections seed the seats
    cc, cs, cn = [], [], []                      # seat centers, mean sizes, counts
    labels = np.full(len(centers), -1)
    for i in order:
        best, bd = -1, 1e18
        for k in range(len(cc)):
            d = float(np.hypot(centers[i][0] - cc[k][0], centers[i][1] - cc[k][1]))
            if d < bd:
                best, bd = k, d
        if best >= 0 and bd <= eps_factor * max(sizes[i], cs[best]):
            n = cn[best]
            cc[best] = (cc[best] * n + centers[i]) / (n + 1)
            cs[best] = (cs[best] * n + sizes[i]) / (n + 1)
            cn[best] = n + 1
            labels[i] = best
        else:
            cc.append(np.array(centers[i], dtype=float))
            cs.append(float(sizes[i]))
            cn.append(1)
            labels[i] = len(cc) - 1
    keep = sorted(k for k in range(len(cc)) if cn[k] >= min_samples)
    remap = {k: j for j, k in enumerate(keep)}
    return np.array([remap.get(int(l), -1) if l >= 0 else -1 for l in labels])


def in_ignored(r):
    cx = int(r["x"]) + int(r["w"]) / 2
    cy = int(r["y"]) + int(r["h"]) / 2
    return any(x1 <= cx <= x2 and y1 <= cy <= y2 for x1, y1, x2, y2 in IGNORE_REGIONS)


def topk_scores(seat_info, G):
    """Score each (seat, student) by the mean of the TOPK best crop similarities.
    Heads-down or blurry crops then do not drag down the few good ones."""
    C = np.zeros((len(seat_info), len(G)))
    for r, s in enumerate(seat_info):
        S = s["vecs"] @ G.T                       # crops x students
        k = min(TOPK, S.shape[0])
        C[r] = np.sort(S, axis=0)[-k:].mean(axis=0)
    return C


def main():
    os.makedirs(OUT, exist_ok=True)
    ids, G = build_gallery()

    all_rows = list(csv.DictReader(open(DET)))
    rows = [r for r in all_rows if float(r["score"]) >= MIN_SCORE and not in_ignored(r)]
    if not rows:
        raise SystemExit("No detections above MIN_SCORE")
    n_frames = len({int(r["frame"]) for r in rows})
    centers = np.array([[int(r["x"]) + int(r["w"]) / 2, int(r["y"]) + int(r["h"]) / 2]
                        for r in rows])
    sizes = np.array([max(int(r["w"]), int(r["h"])) for r in rows], dtype=float)
    scores = np.array([float(r["score"]) for r in rows])
    med_size = float(np.median(sizes))
    min_samples = max(3, int(MIN_FRAME_FRACTION * n_frames))
    labels = cluster_by_position(centers, sizes, scores, EPS_FACTOR, min_samples)
    seat_ids = sorted(set(labels) - {-1})
    print(f"{len(rows)} detections over {n_frames} frames -> {len(seat_ids)} seat clusters "
          f"(radius={EPS_FACTOR} x face size, min_samples={min_samples}, median face={med_size:.0f}px)")
    if not seat_ids:
        raise SystemExit("No clusters found: lower MIN_FRAME_FRACTION or MIN_SCORE")

    # --- cluster embeddings ---
    seat_info = []
    for s in seat_ids:
        idx = np.where(labels == s)[0]
        vecs, weights, paths = [], [], []
        for i in idx:
            img = cv2.imread(rows[i]["aligned_path"])
            if img is None:
                continue
            vecs.append(embed_aligned(img))
            weights.append(float(rows[i]["score"]))
            paths.append(rows[i]["aligned_path"])
        if not vecs:
            continue
        emb = norm(np.average(np.stack(vecs), axis=0, weights=weights))
        seat_info.append({
            "seat": s, "emb": emb, "vecs": np.stack(vecs), "n": len(vecs),
            "paths": paths, "weights": weights,
            "frames": len({rows[i]["frame"] for i in idx}),
            "cx": float(centers[idx, 0].mean()), "cy": float(centers[idx, 1].mean()),
        })

    E = np.stack([s["emb"] for s in seat_info])
    C = topk_scores(seat_info, G) if AGG == "topk" else E @ G.T                                   # seats x students
    r_idx, c_idx = linear_sum_assignment(-C)      # maximize total similarity
    assigned = {r: c for r, c in zip(r_idx, c_idx)}

    # --- candidates per seat (used by label_seats.py) ---
    with open(f"{OUT}/seat_candidates.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["seat", "cx", "cy", "assigned_id", "assigned_sim",
                     "cand1", "sim1", "cand2", "sim2", "cand3", "sim3",
                     "crop1", "crop2", "crop3"])
        for r, s in enumerate(seat_info):
            order = np.argsort(-C[r])[:3]
            best = [s["paths"][j] for j in np.argsort(-np.array(s["weights"]))[:3]]
            best += [""] * (3 - len(best))
            a = assigned.get(r)
            row = [s["seat"], round(s["cx"]), round(s["cy"]),
                   ids[a] if a is not None else "",
                   round(float(C[r, a]), 3) if a is not None else ""]
            for j in order:
                row += [ids[j], round(float(C[r, j]), 3)]
            wr.writerow(row + best)

    # --- outputs ---
    with open(f"{OUT}/seats.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["seat", "cx", "cy", "crops", "frames_seen", "student_id",
                     "similarity", "margin_vs_best_other"])
        for r, s in enumerate(seat_info):
            if r in assigned:
                c = assigned[r]
                others = np.delete(C[r], c)
                margin = C[r, c] - others.max() if len(others) else 0.0
                wr.writerow([s["seat"], round(s["cx"]), round(s["cy"]), s["n"], s["frames"],
                             ids[c], round(float(C[r, c]), 3), round(float(margin), 3)])
            else:
                wr.writerow([s["seat"], round(s["cx"]), round(s["cy"]), s["n"], s["frames"],
                             "none", "", ""])

    seat_of = {ids[c]: (seat_info[r]["seat"], float(C[r, c])) for r, c in assigned.items()}
    with open(f"{OUT}/attendance.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["student_id", "seat", "similarity", "status"])
        for sid in ids:
            if sid in seat_of and seat_of[sid][1] >= ACCEPT_SIM:
                wr.writerow([sid, seat_of[sid][0], round(seat_of[sid][1], 3), "PRESENT"])
                print(f"{sid}: seat {seat_of[sid][0]:>2}  sim={seat_of[sid][1]:.3f}  PRESENT")
            else:
                wr.writerow([sid, "", "", "ABSENT"])
                print(f"{sid}: ABSENT")

    # --- seat map for visual checking ---
    cap = cv2.VideoCapture(VIDEO)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(rows[0]["frame"]))
    ok, frame = cap.read()
    cap.release()
    if ok:
        # diagnostic dots: blue = dropped (score < MIN_SCORE), red = no seat cluster, green = in a seat
        for (x1, y1, x2, y2) in IGNORE_REGIONS:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
        n_low = 0
        for r_ in all_rows:
            if float(r_["score"]) < MIN_SCORE:
                n_low += 1
                cv2.circle(frame, (int(r_["x"]) + int(r_["w"]) // 2,
                                   int(r_["y"]) + int(r_["h"]) // 2), 2, (255, 0, 0), -1)
        n_unclustered = 0
        for i in range(len(rows)):
            if labels[i] < 0:
                n_unclustered += 1
            col = (0, 200, 0) if labels[i] >= 0 else (0, 0, 255)
            cv2.circle(frame, (int(centers[i, 0]), int(centers[i, 1])), 2, col, -1)
        print(f"dropped detections: {n_low} below MIN_SCORE (blue), "
              f"{n_unclustered} not in any seat (red)")
        for r, s in enumerate(seat_info):
            x, y = int(s["cx"]), int(s["cy"])
            cv2.circle(frame, (x, y), 18, (0, 255, 0), 2)
            label = f"S{s['seat']}"
            if r in assigned:
                label += f" {ids[assigned[r]][-3:]} {C[r, assigned[r]]:.2f}"
            cv2.putText(frame, label, (x - 30, y - 24), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 255), 2)
        cv2.imwrite(f"{OUT}/seat_map.jpg", frame)
        print(f"saved {OUT}/seat_map.jpg")


if __name__ == "__main__":
    main()