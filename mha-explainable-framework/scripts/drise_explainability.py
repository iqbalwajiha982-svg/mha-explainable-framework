"""
D-RISE explainability for the YOLOv8 red-blood-cell detector.

This module implements the D-RISE (Detector Randomised Input Sampling for
Explanation) analysis used in the paper to explain and validate the detector's
per-detection decisions.

DEPENDENCIES ON YOUR NOTEBOOK
-----------------------------
This module expects the following objects to already exist in your environment,
created by your own detection notebook:
  - model        : the trained YOLOv8 model (Ultralytics)
  - device       : 'cuda' or 'cpu'
  - image_paths  : list of test image paths
  - iou(a, b)    : IoU between two xyxy boxes (helper you defined)
  - get_cell_crop(image_path, idx) : returns (crop_rgb, box_xyxy, conf) for a detection

Author: Wajiha Iqbal
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------
# STEP 1: Mask generation (RISE-style coarse binary masks)
# ----------------------------------------------------------------------
# WHAT THIS DOES:
# Creates thousands of random binary masks that each hide part of the image.
# A coarse 16x16 grid is randomly filled (each cell kept with probability p),
# then smoothly upsampled to full image size. These masks are what D-RISE
# perturbs the image with to see which regions the detection depends on.
def make_masks(n, h, w, s=16, p=0.5, seed=0):
    """Generate n coarse random binary masks of size (h, w).

    s = grid resolution (16 gives ~40 px blocks at 640x640, ~one cell each).
    p = probability a grid cell is kept visible.
    """
    rng = np.random.default_rng(seed)
    grid = (rng.random((n, s + 1, s + 1)) < p).astype(np.float32)
    bh, bw = int(np.ceil(h / s)), int(np.ceil(w / s))
    masks = np.empty((n, h, w), dtype=np.float32)
    for i in range(n):
        big = cv2.resize(grid[i], ((s + 1) * bw, (s + 1) * bh),
                         interpolation=cv2.INTER_LINEAR)
        ox, oy = rng.integers(0, bw), rng.integers(0, bh)
        masks[i] = big[oy:oy + h, ox:ox + w]
    return masks


# ----------------------------------------------------------------------
# STEP 2: D-RISE saliency for a single target detection
# ----------------------------------------------------------------------
# WHAT THIS DOES:
# The core D-RISE algorithm. It masks the image thousands of times, runs the
# detector on each masked copy, and scores every mask by how well the target
# detection survives -- using the product of spatial overlap (IoU),
# detection confidence, and class agreement (cosine similarity). The final
# saliency map is the mask-weighted sum of these scores: bright regions are
# the ones the detection actually relied on.
def drise(img_bgr, target_box, target_cls, model, device, iou,
          n_masks=4000, s=16, p=0.5, batch=32):
    """Compute a D-RISE saliency map for one target detection.

    The per-mask score is the maximum over the detector's outputs of
        s_iou * objectness * s_class
    i.e. the product of spatial overlap (IoU), detection confidence, and
    class-probability agreement (cosine). The saliency map is the
    mask-weighted sum of these scores.
    """
    h, w = img_bgr.shape[:2]
    masks = make_masks(n_masks, h, w, s, p)
    sal = np.zeros((h, w), dtype=np.float32)

    for i in range(0, n_masks, batch):
        mb = masks[i:i + batch]
        imgs = [(img_bgr * m[..., None]).astype(np.uint8) for m in mb]
        res = model(imgs, verbose=False, device=device, conf=0.05)
        for j, r in enumerate(res):
            best = 0.0
            for b in r.boxes:
                xy = b.xyxy[0].cpu().numpy()
                s_iou = iou(xy, target_box)
                if s_iou == 0:
                    continue
                probs = np.zeros(3); probs[int(b.cls[0])] = float(b.conf[0])
                tgt = np.zeros(3); tgt[target_cls] = 1.0
                s_cls = float(probs @ tgt /
                              (np.linalg.norm(probs) * np.linalg.norm(tgt) + 1e-9))
                best = max(best, s_iou * float(b.conf[0]) * s_cls)
            sal += best * mb[j]

    sal -= sal.min()
    sal /= (sal.max() + 1e-9)
    return sal


# ----------------------------------------------------------------------
# STEP 3: Visualize one explanation (helper)
# ----------------------------------------------------------------------
# WHAT THIS DOES:
# Convenience function that runs D-RISE on one chosen detection and draws a
# 3-panel figure: the original image, the saliency map, and the two
# overlaid. Used to produce the per-detection explanation figures.
def explain_one(img_path, det_idx, model, device, iou, get_cell_crop,
                target_cls=0, out_png="drise.png"):
    img_bgr = cv2.resize(cv2.imread(img_path), (640, 640))
    _, box, conf = get_cell_crop(img_path, det_idx)
    sal = drise(img_bgr, box, target_cls, model, device, iou)

    hm = cv2.applyColorMap(np.uint8(255 * sal), cv2.COLORMAP_JET)
    ov = cv2.addWeighted(img_bgr, 0.5, hm, 0.5, 0)
    fig, ax = plt.subplots(1, 3, figsize=(16, 6))
    ax[0].imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)); ax[0].set_title("Original")
    ax[1].imshow(sal, cmap="jet"); ax[1].set_title("D-RISE saliency")
    ax[2].imshow(cv2.cvtColor(ov, cv2.COLOR_BGR2RGB)); ax[2].set_title("Overlay")
    for a in ax: a.axis("off")
    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.show()
    return sal
