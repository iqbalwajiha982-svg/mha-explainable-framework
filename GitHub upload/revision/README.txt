Supplementary material, Access-2026-43099

Order of use
1. leakage_free_cv.py        patient-level five-fold training of the detector (per fold) and features
2. analysis_363.py           fusion results on the 363-patient cohort (MLP ensemble, baselines)
3. detector_validation_ci.py detector test metrics and patient-bootstrap 95% intervals (no training)
4. drise_all_folds.py        D-RISE, deletion/insertion, EigenCAM, test-tile properties (no training)

Result files
patient_allocation.csv       role of every patient in every fold
features_fold*.csv, predictions_fold*.csv
detector_test_results.csv    detector test metrics per fold
detector_ci_standard.csv     AP@0.5 with 95% intervals, per fold and class
drise_all_detections.csv     D-RISE result for each of 5,740 detections
test_image_properties.csv    properties of the held-out tiles

Folds are numbered 0-4 in the files and 1-5 in the paper.

Note on detector metrics: during the training run the validation routine exceeded its
non-maximum-suppression time limit in some test evaluations, which leaves images without
detections (folds 0 and 4 were visibly affected). The values here come from a repeat
evaluation of the same saved models, with no retraining, in which the limit was not reached.
leakage_free_cv.py can show the same behaviour on a slow machine.
