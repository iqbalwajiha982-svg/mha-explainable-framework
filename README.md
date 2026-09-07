# Explainable Multimodal AI for Microcytic Hypochromic Anemia Detection

A two-stage, interpretable deep learning pipeline that detects microcytic hypochromic anemia from peripheral blood smear microscopy images and CBC laboratory indices — with explainability built in and **quantitatively validated**, not just visualised.

Developed as MS Bioinformatics thesis work at SINES, NUST (awarded A grade). Associated manuscript currently under review at *IEEE Access*.

---

## Results

| Stage | Metric | Score |
|---|---|---|
| RBC detection (YOLOv8s) | mAP@0.5 (validation) | **0.851** |
| Patient-level diagnosis | Accuracy | **92.8%** |
| Patient-level diagnosis | AUC | **0.974** |
| Grad-CAM / D-RISE | Saliency hit-rate | **93.8%** (vs 0.44% random baseline) |
| Grouped SHAP | Modality contribution | 54.5% laboratory / 45.5% image |

Evaluated on a 417-patient cohort.

---

## How it works

**Stage 1 — Cell-level detection.** A YOLOv8s object detector localises and classifies individual red blood cells across whole-smear images, producing per-cell morphological classifications rather than a single whole-image label.

**Stage 2 — Multimodal fusion.** Image-derived morphometric features from Stage 1 are fused with CBC laboratory indices in a multilayer perceptron that produces a patient-level diagnosis. Neither modality alone matches the fused model.

**Explainability at both stages.** Grad-CAM and D-RISE explain the detector; grouped SHAP explains the fusion model. Crucially, these explanations are *evaluated*: saliency maps are scored against ground-truth cell locations to produce a hit-rate, and SHAP quantifies how much each modality genuinely contributes. Most published work in this area shows a heatmap and stops there.

---

## Dataset

Built on the publicly available **AneRBC** benchmark of de-identified peripheral blood smear images.

- 1,002 whole-smear images hand-annotated
- 94,221 labelled cell instances
- Annotation performed in Roboflow; models trained on Kaggle GPUs

The object-detection annotation set and the multimodal patient-level dataset constructed in this work are archived on Mendeley Data — see Links below.

---

## Repository contents

```
notebooks/         Training and evaluation notebooks
scripts/           Pipeline and utility scripts
best.pt            Trained YOLOv8s detection weights
data.yaml          Dataset configuration for Ultralytics
requirements.txt   Python dependencies
```

## Getting started

```bash
git clone https://github.com/iqbalwajiha982-svg/mha-explainable-framework.git
cd mha-explainable-framework
pip install -r requirements.txt
```

Run inference with the trained detector:

```python
from ultralytics import YOLO

model = YOLO("best.pt")
results = model.predict("path/to/smear_image.jpg", conf=0.25)
results[0].show()
```

See `notebooks/` for the full training, fusion and explainability workflow.

---

## Links

- **Archived code (Zenodo):** https://doi.org/10.5281/zenodo.21818898
- **Dataset (Mendeley Data):** https://data.mendeley.com/datasets/pr5mr5h3rc/1
- **Paper:** under review at *IEEE Access*

## Citation

If you use this work, please cite:

```bibtex
@misc{iqbal2026mha,
  author = {Iqbal, Wajiha and Shahzad, Muhammad and Khan, Zakir},
  title  = {Towards Interpretable Deep Learning: An Explainable Multimodal AI
            Framework for the Detection of Microcytic Hypochromic Anemia
            from RBC Microscopy Images},
  year   = {2026},
  doi    = {10.5281/zenodo.21818898}
}
```

## Author

**Wajiha Iqbal** — MS Bioinformatics, SINES, NUST
[LinkedIn](https://www.linkedin.com/in/wajeeha-iqbal-2bb935430) · iqbalwajiha982@gmail.com

Supervised by Dr. Muhammad Shahzad.

## License

Released under the MIT License.
