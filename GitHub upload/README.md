# Explainable Multimodal AI for Microcytic Hypochromic Anemia

Code for the manuscript *Towards Interpretable Deep Learning: An Explainable AI Multimodal Framework
for the Detection of Microcytic Hypochromic Anemia* (Wajiha Iqbal, Muhammad Shahzad; under revision
at IEEE Access).

## Which code gives the paper's results

**Use the `revision/` folder.** All results in the revised manuscript use patient-level five-fold
cross-validation, with the detector retrained inside each fold. See `revision/README.txt` for the
order in which to run the scripts.

The `mha-explainable-framework/` folder holds the earlier thesis-stage code and weights. It is kept
for the record only. In that pipeline the detector was not separated from the test patients, so its
results are superseded and should not be cited. `best.pt` there is the thesis-stage detector, not
one of the fold detectors behind the reported results.

## Main results (363 patients: 250 anemic, 113 healthy controls)

| Measure | Value |
|---|---|
| Detector mAP@0.5 on unseen patients (mean of 5 folds) | 0.821 (SD 0.022) |
| Fused model (MLP) accuracy | 95.6% (95% CI 93.4-97.5) |
| Fused model F1-score / AUC | 0.968 / 0.981 |
| Logistic-regression baseline accuracy | 97.5% |
| D-RISE peak inside target cell (78 patients, correct detections) | 82.5% |

This is a case-control evaluation on a single benchmark. It is not a validated diagnostic tool.

## Data

Images come from the public AneRBC benchmark. The annotation set and patient-level dataset are at
https://data.mendeley.com/datasets/pr5mr5h3rc/1

## License

Released under the MIT License.
