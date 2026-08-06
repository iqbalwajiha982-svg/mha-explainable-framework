# Explainable Multimodal Framework for Microcytic Hypochromic Anemia

Code and trained model for the paper *"Towards Interpretable Deep Learning: An
Explainable Multimodal Framework for the Detection of Microcytic Hypochromic
Anemia."*

## Overview

This project detects microcytic hypochromic anemia from peripheral blood smears
using an interpretable, detection-based, multimodal pipeline:

1. **Detection** — a YOLOv8 detector localizes and classifies each red blood cell
   as *microcytic hypochromic*, *normal*, or *other*.
2. **Morphometric extraction** — each detected cell is segmented and measured
   (equivalent diameter, area, circularity, central pallor ratio, mean intensity).
3. **Multimodal fusion** — the image-derived features are concatenated with routine
   complete blood count (CBC) indices and classified by a multilayer perceptron,
   evaluated with five-fold stratified cross-validation.
4. **Explainability** — Grad-CAM (EigenCAM) and D-RISE explain the detector, and
   SHAP explains the fusion model, at both the global and per-patient level.

## Repository structure

```
├── README.md
├── requirements.txt
├── best.pt                         # trained YOLOv8s weights
├── data.yaml                       # YOLO dataset configuration (3 classes)
│
├── notebooks/
│   ├── 1_yolo_v1_training.ipynb    # detector training (early stopping, final model)
│   ├── 2_yolo_v2_100epochs.ipynb   # comparison run (no early stopping, 100 epochs)
│   └── 3_full_pipeline_morphometrics_fusion_xai.ipynb
│                                   # inference -> morphometrics -> fusion ->
│                                   # SHAP, Grad-CAM, D-RISE, evaluation/reports
│
└── scripts/
    ├── drise_explainability.py     # D-RISE saliency for detections
    ├── drise_validation_loop.py    # hit-rate and peak-to-centre validation
    └── drise_validation_figures.py # validation figures (hit-rate bar, histogram)
```

## How to run

The pipeline is split into training and analysis:

1. **Train the detector** with `notebooks/1_yolo_v1_training.ipynb`. This produces
   `best.pt`. `notebooks/2_yolo_v2_100epochs.ipynb` reproduces the no-early-stopping
   comparison run used in the training-duration ablation.
2. **Run the full downstream pipeline** with
   `notebooks/3_full_pipeline_morphometrics_fusion_xai.ipynb`, which loads `best.pt`,
   extracts morphometric features, builds the multimodal feature vector, trains and
   evaluates the fusion classifier, and generates the Grad-CAM, D-RISE, and SHAP
   explanations and the reported figures.
3. The standalone D-RISE utilities in `scripts/` reproduce the detection-stage
   saliency analysis and its quantitative validation.

## Requirements

Install dependencies with:

```
pip install -r requirements.txt
```

Core libraries: `ultralytics` (YOLOv8), `torch`, `opencv-python`, `numpy`, `pandas`,
`scikit-learn`, `shap`, `matplotlib`.

Before running the training notebooks, set your own Roboflow API key where indicated
(`api_key="YOUR_ROBOFLOW_API_KEY"`).

## Data

The peripheral blood smear images are derived from the publicly available
**Anemic Red Blood Cell (AneRBC)** benchmark dataset. The object-detection annotation
set and the multimodal patient-level dataset constructed in this work are archived on
Mendeley Data; see the paper's *Data and Code Availability* statement for the DOI.

## Citation

If you use this code or the trained model, please cite the associated paper
(full citation to be added upon publication).

## Author

**Wajiha Iqbal** — MS Bioinformatics, School of Interdisciplinary Engineering and
Sciences (SINES), National University of Sciences and Technology (NUST), Islamabad.
Supervisor: Dr. Muhammad Shahzad.
