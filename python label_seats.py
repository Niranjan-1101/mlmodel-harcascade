"""
Label seats: verify the system's guesses and build ground truth in one pass.

For every seat cluster a window shows:
  left   : the room around the seat (green circle = seat center)
  top    : the 3 best face crops from that seat
  bottom : the 3 candidate student photos (1, 2, 3), best first

Keys (click the window first):
  1 / 2 / 3 : that candidate is the correct student
  m         : none of them - type the true ID in the terminal (full or last 3 digits)
  n         : not a student (doorway, invigilator, wall, duplicate of another seat)
  s         : skip (cannot tell)
  q         : save and quit

Labels are saved after every seat to <RESULTS>/ground_truth.csv, and re-running
the script resumes where you stopped. A summary (accuracy + suggested ACCEPT_SIM)
is printed at the end.

Run:  python label_seats.py
"""
import csv
import glob
import os

import cv2
import numpy as np

# ------------------------- SETTINGS -------------------------
VIDEO = "classroom.mp4"
STUDENT_DIR = "students"
DET = "output_scrfd_aligned/detections.csv"
RESULTS = "results_adaptive_topk"
CTX = 150                      # half-size (px) of the room view around each seat
RELABEL_SKIPPED = True         # True: seats you skipped earlier are shown again on the next run
# -------------------------------------------------------------
CAND = f"{RESULTS}/seat_candidates.csv"
GT = f"{RESULTS}/ground_truth.csv"


def load_photos():
    photos = {}
    for e in sorted(os.listdir(STUDENT_DIR)):
        p = os.path.join(STUDENT_DIR, e)
        if os.path.isdir(p):
            files = sorted(glob.glob(os.path.join(p, "*")))
            sid, fp = e, (files[0] if files else None)
        else:
            sid, fp = os.path.splitext(e)[0], p
        img = cv2.imread(fp) if fp else None
        if img is not None:
            photos[sid] = img
    return photos


def box(img, w, h):
    """Resize keeping aspect ratio, centered on a black w x h canvas."""
    if img is None:
        return np.zeros((h, w, 3), np.uint8)
    s = min(w / img.shape[1], h / img.shape[0])
    r = cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))),
                   interpolation=cv2.INTER_CUBIC)
    out = np.zeros((h, w, 3), np.uint8)
    y, x = (h - r.shape[0]) // 2, (w - r.shape[1]) // 2
    out[y:y + r.shape[0], x:x + r.shape[1]] = r
    return out


def build_canvas(r, frame, photos):
    cx, cy = int(r["cx"]), int(r["cy"])
    x0, y0 = max(0, cx - CTX), max(0, cy - CTX)
    view = frame[y0:y0 + 2 * CTX, x0:x0 + 2 * CTX].copy()
    cv2.circle(view, (cx - x0, cy - y0), 14, (0, 255, 0), 1)
    left = box(view, 450, 450)

    crops = []
    for k in (1, 2, 3):
        p = r[f"crop{k}"]
        crops.append(box(cv2.imread(p) if p else None, 160, 160))
    top = np.hstack(crops)

    cands = []
    for k in (1, 2, 3):
        sid = r[f"cand{k}"]
        tile = box(photos.get(sid), 160, 200)
        cv2.putText(tile, f"{k}: {sid[-3:]}  {float(r[f'sim{k}']):.2f}", (4, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cands.append(tile)
    bottom = np.hstack(cands)

    right = np.vstack([top, bottom, np.zeros((450 - 360, 480, 3), np.uint8)])
    canvas = np.hstack([left, right])
    cv2.putText(canvas, f"seat {r['seat']}   keys: 1 2 3 = correct, m = other, n = not student, "
                        f"s = skip, q = quit", (8, 440),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return canvas


def save_gt(labels):
    with open(GT, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["seat", "true_id"])
        for s, l in labels.items():
            wr.writerow([s, l])


def summarize(rows, labels):
    by = {r["seat"]: r for r in rows}
    stu = [(s, l) for s, l in labels.items() if l not in ("none", "skip") and s in by]
    print("\n=== SUMMARY ===")
    print(f"labeled seats: {len(labels)}  | students: {len(stu)}  | "
          f"not-student: {sum(l == 'none' for l in labels.values())}  | "
          f"skipped: {sum(l == 'skip' for l in labels.values())}")
    if stu:
        top1 = sum(by[s]["assigned_id"] == l for s, l in stu)
        top3 = sum(l in (by[s]["cand1"], by[s]["cand2"], by[s]["cand3"]) for s, l in stu)
        print(f"assigned student correct (top-1): {top1}/{len(stu)} = {top1 / len(stu):.0%}")
        print(f"true student among top-3 candidates: {top3}/{len(stu)} = {top3 / len(stu):.0%}")

    pts = []   # (assigned similarity, was the assignment correct?)
    for s, l in labels.items():
        if l == "skip" or s not in by or by[s]["assigned_sim"] == "":
            continue
        pts.append((float(by[s]["assigned_sim"]),
                    l != "none" and by[s]["assigned_id"] == l))
    if len(pts) >= 5:
        best_t, best_acc = None, -1
        for t in sorted({p[0] for p in pts}):
            acc = sum((sim >= t) == ok for sim, ok in pts) / len(pts)
            if acc > best_acc:
                best_t, best_acc = t, acc
        right = [sim for sim, ok in pts if ok]
        wrong = [sim for sim, ok in pts if not ok]
        if right:
            print(f"mean sim when correct: {np.mean(right):.3f} (n={len(right)})")
        if wrong:
            print(f"mean sim when wrong / not a student: {np.mean(wrong):.3f} (n={len(wrong)})")
        print(f"suggested ACCEPT_SIM ~ {best_t:.3f} "
              f"(separates correct from wrong on {best_acc:.0%} of labeled seats; "
              f"small sample, treat as a rough guide)")


def main():
    rows = list(csv.DictReader(open(CAND)))
    photos = load_photos()
    frames = sorted(int(r["frame"]) for r in csv.DictReader(open(DET)))
    cap = cv2.VideoCapture(VIDEO)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frames[len(frames) // 2])
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("Cannot read a reference frame from the video")

    labels = {}
    if os.path.exists(GT):
        labels = {r["seat"]: r["true_id"] for r in csv.DictReader(open(GT))}
        if RELABEL_SKIPPED:
            labels = {s: l for s, l in labels.items() if l != "skip"}
        print(f"resuming: {len(labels)} seats already labeled")

    for r in rows:
        if r["seat"] in labels:
            continue
        canvas = build_canvas(r, frame, photos)
        while True:
            cv2.imshow("label seats", canvas)
            key = cv2.waitKey(0) & 0xFF
            if key in (ord("1"), ord("2"), ord("3")):
                labels[r["seat"]] = r[f"cand{chr(key)}"]
                break
            if key == ord("n"):
                labels[r["seat"]] = "none"
                break
            if key == ord("s"):
                labels[r["seat"]] = "skip"
                break
            if key == ord("m"):
                txt = input("true student ID (full or last 3 digits): ").strip()
                hits = [i for i in photos if i == txt or i.endswith(txt)] if txt else []
                if len(hits) == 1:
                    labels[r["seat"]] = hits[0]
                    break
                print("no unique match, try again")
            if key == ord("q"):
                save_gt(labels)
                cv2.destroyAllWindows()
                summarize(rows, labels)
                return
        save_gt(labels)

    cv2.destroyAllWindows()
    summarize(rows, labels)


if __name__ == "__main__":
    main()