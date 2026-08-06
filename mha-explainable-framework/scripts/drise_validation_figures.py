"""
D-RISE validation figures for the thesis.

Produces two panels:
  (a) Histogram of peak-to-centre distances (px) for all explained detections,
      with the median marked.
  (b) Bar comparing the observed hit rate (peak inside box) against the
      random-peak baseline.

HOW TO USE
----------
Replace the placeholder data loading in `load_distances()` with your real
per-detection peak-to-centre distances (one value per explained detection).
Everything else (median line, cell-diameter reference, bar values) is computed
or set from your reported numbers. Run:  python drise_validation_figures.py
Outputs: drise_distance_hist.png  and  drise_hitrate_bar.png  (300 dpi).
"""

import numpy as np
import matplotlib.pyplot as plt

# ---- your reported numbers (edit if they change) ----
HIT_RATE = 93.8          # percent, peak inside target box
RANDOM_BASELINE = 0.44   # percent, random-peak baseline
MEDIAN_DIST = 5.6        # px, median peak-to-centre distance
CELL_DIAMETER = 39.0     # px, average grid-cell / cell diameter for reference
N_DETECTIONS = 146


# WHAT THIS DOES: loads the per-detection peak-to-centre distances
# produced by drise_validation_loop.py (one distance per detection).
def load_distances():
    """
    Return a 1-D numpy array of peak-to-centre distances (in pixels),
    one entry per explained detection.

    REPLACE THIS with your real data, e.g.:
        import pandas as pd
        return pd.read_csv('drise_distances.csv')['peak_to_centre_px'].values

    Reads the per-detection distances produced by drise_validation_loop.py.
    """
    import pandas as pd
    return pd.read_csv('drise_distances.csv')['peak_to_centre_px'].values


# WHAT THIS DOES: draws the histogram of peak-to-centre distances, with the
# median marked and the mean cell diameter shown for reference. Most peaks
# fall well within one cell diameter, showing precise localization.
def panel_a_histogram(distances):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(distances, bins=20, color="#4C72B0", edgecolor="white", linewidth=0.6)
    ax.axvline(np.median(distances), color="#C44E52", linestyle="--", linewidth=1.5,
               label=f"Median = {np.median(distances):.1f} px")
    ax.axvline(CELL_DIAMETER, color="#555555", linestyle=":", linewidth=1.5,
               label=f"Mean cell diameter \u2248 {CELL_DIAMETER:.0f} px")
    ax.set_xlabel("Peak-to-centre distance (px)")
    ax.set_ylabel("Number of detections")
    ax.set_title("Localisation precision of D-RISE saliency peaks")
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("drise_distance_hist.png", dpi=300)
    print("saved drise_distance_hist.png")


# WHAT THIS DOES: draws the bar chart comparing the observed D-RISE hit rate
# (peak inside the target box) against the random-peak baseline.
def panel_b_hitrate():
    fig, ax = plt.subplots(figsize=(4.2, 4))
    labels = ["Observed\n(D-RISE)", "Random-peak\nbaseline"]
    values = [HIT_RATE, RANDOM_BASELINE]
    colors = ["#55A868", "#999999"]
    bars = ax.bar(labels, values, color=colors, width=0.6, edgecolor="white")
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.2f}%",
                ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("Peak inside target box (%)")
    ax.set_ylim(0, 100)
    ax.set_title(f"Hit rate vs chance (n = {N_DETECTIONS})")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("drise_hitrate_bar.png", dpi=300)
    print("saved drise_hitrate_bar.png")


if __name__ == "__main__":
    distances = load_distances()
    panel_a_histogram(distances)
    panel_b_hitrate()
    print(f"\nUsing median = {np.median(distances):.2f} px over {len(distances)} detections.")
    print("Remember to replace load_distances() with your real per-detection values.")
