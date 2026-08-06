"""
D-RISE validation loop.

Runs D-RISE on every detection in the image, computes the hit rate and the
peak-to-centre distance for each detection, and saves the 146 distances to a
CSV so they can be plotted as a histogram.

This assumes you already have, from your existing notebook:
  - `model`      : your trained YOLOv8 model
  - `drise(...)` : the D-RISE function from your earlier code
  - `image_paths`: list of test image paths
  - `device`     : 'cuda' or 'cpu'

Adjust variable names to match your notebook if they differ.
"""

import cv2
import numpy as np
import pandas as pd

# ======================================================================
# WHAT THIS SCRIPT DOES:
# Validates D-RISE quantitatively. For every detection in the image it:
#   1. computes the D-RISE saliency map,
#   2. finds the saliency peak (argmax),
#   3. checks whether that peak falls inside the correct cell's box (a "hit"),
#   4. measures how far the peak is from the box centre,
#   5. compares against a random-peak baseline.
# The per-detection results are saved to a CSV, and a summary is printed
# (hit rate, random baseline, median distance) that should match the paper.
# ======================================================================

# ---- run the detector on the representative image ----
img_bgr = cv2.resize(cv2.imread(image_paths[0]), (640, 640))
det = model(img_bgr, verbose=False, device=device)[0]

# all detections (not just top 6 — we validate over every box)
boxes = [(b.xyxy[0].cpu().numpy(), int(b.cls[0]), float(b.conf[0])) for b in det.boxes]
print(f"{len(boxes)} detections to validate")

records = []
rng = np.random.default_rng(0)

# loop over every detection and score its explanation
for k, (bx, cl, cf) in enumerate(boxes):
    sal = drise(img_bgr, bx, target_cls=cl, n_masks=4000, s=16)   # match your thesis settings

    # peak of the saliency map (argmax) -> (row, col) = (y, x)
    peak_y, peak_x = np.unravel_index(np.argmax(sal), sal.shape)

    x1, y1, x2, y2 = bx
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0            # box centre

    hit = (x1 <= peak_x <= x2) and (y1 <= peak_y <= y2)  # peak inside box?
    dist = np.sqrt((peak_x - cx) ** 2 + (peak_y - cy) ** 2)

    # random-peak baseline: draw a random pixel, check if it lands in the box
    ry, rx = rng.integers(0, sal.shape[0]), rng.integers(0, sal.shape[1])
    rand_hit = (x1 <= rx <= x2) and (y1 <= ry <= y2)

    records.append({
        "cls": cl, "conf": cf,
        "peak_to_centre_px": dist,
        "hit": int(hit), "rand_hit": int(rand_hit),
    })
    if (k + 1) % 20 == 0:
        print(f"  {k+1}/{len(boxes)} done")

df = pd.DataFrame(records)
df.to_csv("drise_distances.csv", index=False)

# ---- summary (should match your thesis: 0.938, 0.0044, median 5.6) ----
print("\n=== D-RISE validation summary ===")
print(f"n detections        : {len(df)}")
print(f"hit rate            : {df['hit'].mean():.3f}")
print(f"random baseline     : {df['rand_hit'].mean():.4f}")
print(f"median distance px  : {df['peak_to_centre_px'].median():.2f}")
q1, q3 = df['peak_to_centre_px'].quantile([0.25, 0.75])
print(f"IQR px              : {q1:.1f}–{q3:.1f}")
print("\nby class:")
for c, g in df.groupby("cls"):
    print(f"  cls {c}: n={len(g)}  hit={g['hit'].mean():.3f}  median={g['peak_to_centre_px'].median():.2f} px")
print("\nsaved drise_distances.csv  ->  feed this to drise_validation_figures.py")
