# Fetal Health Classification from Cardiotocography (CTG) — Medical DSS Model

A reproducible machine-learning pipeline that classifies the **fetal state** recorded by a
cardiotocograph as **Normal**, **Suspect** or **Pathological**, and exports a ready-to-use
**ONNX model** for integration into a Medical Decision Support System (DSS) — no retraining needed.

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/Model-LightGBM-2c7bb6)
![ONNX](https://img.shields.io/badge/Export-ONNX-005CED?logo=onnx&logoColor=white)
![Task](https://img.shields.io/badge/Task-3--class%20classification-6a4ce2)

> Based on: I. Nazli, E. Korbeko, S. Dogru, E. Kugu, O. K. Sahingoz,
> *Early Detection of Fetal Health Conditions Using Machine Learning for Classifying Imbalanced Cardiotocographic Data*,
> **Diagnostics** 2025, 15, 1250. DOI: [10.3390/diagnostics15101250](https://doi.org/10.3390/diagnostics15101250)

**Author:** Taha Can Tuzunler

---

## Results at a glance

| | Value |
|---|---|
| Final algorithm | **LightGBM** (300 trees, learning rate 0.05, 31 leaves) trained with **SMOTE** |
| Model inputs | 21 numeric CTG features (float32) |
| Grouped 5-fold CV balanced accuracy (training split) | **0.880 ± 0.028** |
| Test accuracy | **0.891** |
| Test balanced accuracy (macro recall) | **0.825** |
| Test macro F1 | 0.805 |
| Test ROC-AUC (one-vs-rest, macro) | 0.967 |
| Pathological sensitivity / specificity | **0.886** / 0.959 |
| Saved model | `submission/Trained_Model.onnx`, verified by a reload-and-predict test |

Test figures come from **422 held-out records of 36 patient groups never seen during training**.
After evaluation, the same configuration was retrained on all 2,114 eligible records, and that refitted model is
the exported one. The test figures describe the evaluated model; they are not an independent test of the final file.

---

## Repository structure

```
├── submission/                  # the three deliverables
│   ├── Trained_Model.onnx       # final model (retrained on all eligible records)
│   ├── Final_Dataset.csv        # 2,114 real records: RecordID, GroupID, 21 features, NSP
│   └── Model_Info.txt           # model card: schema, preprocessing, metrics, verification
├── data/raw/CTG.xls             # original dataset (read-only input)
├── src/                         # pipeline, run in numeric order
│   ├── config.py                # paths, feature order, seed, final hyperparameters
│   ├── 01_explore_data.py       # data quality assessment  -> results/data_assessment.txt
│   ├── 02_prepare_dataset.py    # cleaning, de-identification -> submission/Final_Dataset.csv
│   ├── 03_make_split.py         # grouped stratified 80/20 split -> results/split.csv
│   ├── 04_compare_models.py     # 8 algorithms x 3 imbalance strategies, grouped CV
│   ├── 05_evaluate_test.py      # one-time evaluation on the held-out test set
│   ├── 06_train_final_and_export.py  # full-data refit + ONNX export
│   ├── 07_verify_onnx.py        # reload ONNX in a fresh process, check outputs
│   ├── 08_write_model_info.py   # generates Model_Info.txt from real metadata
│   └── 09_make_figures.py       # figures in images/
├── results/                     # metrics, CV table, predictions, verification logs
├── images/                      # figures used in this README
├── examples/predict_onnx.py     # minimal inference example
├── run_all.sh                   # reproduce everything
└── requirements.txt
```

---

## 1. Problem and data

Cardiotocography records the **fetal heart rate (FHR)** and **uterine contractions** during pregnancy. The
SisPorto 2.0 software extracts 21 numeric features from each CTG segment, and three expert obstetricians
assigned a consensus fetal-state label, the target **`NSP`**:

| NSP | Meaning |
|---|---|
| 1 | Normal |
| 2 | Suspect |
| 3 | Pathological |

The dataset is the original UCI **Cardiotocography** file (2,126 records; source: J. Bernardes, Faculdade de
Medicina, Universidade do Porto; reference: D. Ayres de Campos et al., *SisPorto 2.0*, J Matern Fetal Med 2000).
The paper used the Kaggle copy ([fetal-health-classification](https://www.kaggle.com/datasets/andrewmvd/fetal-health-classification)),
which holds the same 2,126 records, 21 features and class counts.

![Class distribution](images/class_distribution.png)

The classes are imbalanced: about 78% Normal, 14% Suspect and 8% Pathological.

---

## 2. What the data inspection found

The full assessment is in [`results/data_assessment.txt`](results/data_assessment.txt).

| Finding | Decision |
|---|---|
| No missing values; all values physiologically plausible | No imputation, no outlier removal |
| `CLASS` and `A … SUSP` are expert FHR-pattern labels assigned together with NSP (e.g. CLASS 8 is always Pathological) | **Excluded: target leakage** |
| `LBE` identical to `LB`; `DR` always 0; `b`/`e` are segment times; raw event counts duplicate the per-second rates | Excluded |
| File name and date identify the examination | Excluded; replaced by an anonymous `GroupID` |
| 12 exact duplicate copies (same exam, identical values and label) | Removed, leaving **2,114 records** |
| 2 pairs with identical features but different labels (expert disagreement) | Kept |
| Record CTG0001: histogram Mean 137 > Max 126 | Kept unchanged, documented |
| **2,126 records come from only 352 exam files, and segments of the same exam overlap in time.** File names such as `Mabp_4/6/15` suggest several files per patient | **Grouped split by patient proxy (192 groups)** |

The last point matters most. A random row split, as used in the paper, places overlapping segments of the same
examination in both training and test data, which inflates the scores. Here, **no patient group appears in both**.

---

## 3. Pipeline

```mermaid
flowchart LR
    A[CTG.xls<br/>2,126 records] --> B[Clean and de-identify<br/>2,114 records, 21 features]
    B --> C{{Grouped stratified split<br/>by patient proxy}}
    C -->|80%: 1,692 records| D[Grouped 5-fold CV<br/>8 algorithms x 3 imbalance strategies<br/>SMOTE inside training folds only]
    C -->|20%: 422 records| E[Held-out test set<br/>used once]
    D --> F[Select LightGBM + SMOTE]
    F --> E
    E --> G[Retrain on all 2,114 records]
    G --> H[Export ONNX]
    H --> I[Reload and verify<br/>in a fresh process]
```

Key safeguards:
- Every learned step (SMOTE, scaling for linear models, hyperparameter search) runs **inside** the training folds.
- The test set keeps its natural class distribution and was used **once**, for the CV-selected model.
- SMOTE is a training-time step only. The exported model never creates synthetic records, and
  `Final_Dataset.csv` contains **only real records**.
- One random seed (`42`) is used throughout.

---

## 4. Model selection

Each algorithm was tuned with a small grid and compared with grouped 5-fold cross-validation on the training
split. **Balanced accuracy** was the selection metric because it weights the three classes equally.

![Model comparison](images/cv_model_comparison.png)

Best configuration per algorithm (full table: [`results/cv_comparison.csv`](results/cv_comparison.csv)):

| Algorithm | Imbalance handling | CV balanced acc. | CV macro F1 | Suspect recall | Pathological recall |
|---|---|---|---|---|---|
| **LightGBM** | SMOTE | 0.880 ± 0.028 | 0.855 | 0.829 | 0.886 |
| HistGB | SMOTE | 0.874 ± 0.031 | 0.848 | 0.829 | 0.872 |
| RandomForest | class weights | 0.869 ± 0.047 | 0.833 | 0.837 | 0.857 |
| SVM-RBF | class weights | 0.848 ± 0.060 | 0.786 | 0.859 | 0.822 |
| LogReg | class weights | 0.847 ± 0.038 | 0.776 | 0.833 | 0.850 |
| ExtraTrees | SMOTE | 0.839 ± 0.051 | 0.817 | 0.756 | 0.843 |
| KNN | SMOTE | 0.807 ± 0.058 | 0.753 | 0.765 | 0.808 |
| MLP | SMOTE | 0.800 ± 0.055 | 0.775 | 0.670 | 0.822 |

Every algorithm improved with an imbalance correction. **LightGBM + SMOTE** had the highest balanced accuracy,
the highest Pathological recall and low fold-to-fold variability, so it was selected. It is also the best
method reported in the paper.

---

## 5. Test-set performance

| Metric | Normal | Suspect | Pathological |
|---|---|---|---|
| Sensitivity (recall) | 0.933 | 0.655 | 0.886 |
| Specificity | 0.774 | 0.975 | 0.959 |
| Precision | 0.936 | 0.809 | 0.660 |
| F1-score | 0.935 | 0.724 | 0.756 |
| ROC-AUC (one-vs-rest) | 0.959 | 0.955 | 0.988 |
| Test records | 329 | 58 | 35 |

<p align="center">
  <img src="images/confusion_matrix.png" width="48%" alt="Confusion matrix"/>
  <img src="images/roc_curves.png" width="48%" alt="ROC curves"/>
</p>

![Per-class metrics](images/per_class_metrics.png)

How to read these results:
- **Pathological** cases are detected well: 31 of 35, sensitivity 0.886. Missing one is the costliest
  error, and 4 pathological records were predicted Normal.
- **Suspect** is the hardest class (sensitivity 0.655). Most misses were called Normal, which is
  plausible because Suspect sits between the other two classes.
- 13 Normal records were flagged as Pathological. For a decision support tool, these false alarms are the
  more acceptable direction of error.
- Training accuracy is 0.999: boosted trees fit their training data almost perfectly. The CV and
  test results describe generalization.
- **Calibration:** probabilities are roughly calibrated on average but slightly overestimate Pathological
  (0.112 predicted vs 0.083 observed).

**Comparison with the paper:** the paper reports 91.34% balanced accuracy with a random row split. This
project's grouped split keeps each patient entirely in train or in test, so the two numbers are not comparable;
the grouped estimate is the more realistic one for new patients.

---

## 6. Which features matter

![Feature importance](images/feature_importance.png)

The final model relies most on **ALTV** (26.9% of split gain), **ASTV** (24.2%)
and the histogram **Mean** (16.0%): the percentage of time with abnormal long- and short-term
variability, and the mean of the FHR histogram. The paper's Random Forest ranking puts the same three features
on top. Gain importance shows what the model uses, not a causal effect.

---

## 7. Using the model (no retraining)

**Input:** tensor `input`, `float32`, shape `[N, 21]`, columns in exactly this order:

| # | Feature | Meaning |
|---|---|---|
| 1 | LB | Baseline FHR (beats per minute) |
| 2 | AC | Accelerations **per second** |
| 3 | FM | Fetal movements **per second** |
| 4 | UC | Uterine contractions **per second** |
| 5 | DL | Light decelerations **per second** |
| 6 | DS | Severe decelerations **per second** |
| 7 | DP | Prolonged decelerations **per second** |
| 8 | ASTV | % of time with abnormal short-term variability |
| 9 | MSTV | Mean value of short-term variability |
| 10 | ALTV | % of time with abnormal long-term variability |
| 11 | MLTV | Mean value of long-term variability |
| 12 | Width | Width of the FHR histogram |
| 13 | Min | Histogram minimum |
| 14 | Max | Histogram maximum |
| 15 | Nmax | Number of histogram peaks |
| 16 | Nzeros | Number of histogram zeros |
| 17 | Mode | Histogram mode |
| 18 | Mean | Histogram mean |
| 19 | Median | Histogram median |
| 20 | Variance | Histogram variance |
| 21 | Tendency | Histogram tendency (−1 left-asymmetric, 0 symmetric, 1 right-asymmetric) |

**Outputs:**

| Name | Type | Shape | Meaning |
|---|---|---|---|
| `label` | int64 | `[N]` | Predicted NSP: 1 Normal, 2 Suspect, 3 Pathological |
| `probabilities` | float32 | `[N, 3]` | Class probabilities, columns in order 1, 2, 3 |

No scaling, encoding or imputation is needed. All 21 values must be present: the model does not check for
missing or out-of-range values, so the calling system must validate them.

```python
import numpy as np, onnxruntime as ort

session = ort.InferenceSession("submission/Trained_Model.onnx")
x = np.array([[134, 0.001049317943, 0, 0.01049317943, 0.00944386149, 0, 0.002098635887,
               26, 5.9, 0, 0, 150, 50, 200, 5, 3, 76, 107, 107, 170, 0]], dtype=np.float32)
label, probabilities = session.run(None, {"input": x})
print(label[0], probabilities[0])    # -> 3 (Pathological)
```

The same example is in [`examples/predict_onnx.py`](examples/predict_onnx.py). Any runtime that supports the
standard `ai.onnx.ml` operators should load the model (for example the C#/.NET, Java and JavaScript ONNX Runtime
packages); it was verified with onnxruntime 1.29.0 in Python.

### Verification of the saved model

[`src/07_verify_onnx.py`](src/07_verify_onnx.py) reloads the ONNX file in a separate process, without fitting
anything, and checks it ([`results/onnx_verification.txt`](results/onnx_verification.txt)):
- ONNX predictions agree with the source LightGBM model on **all 2,114 records** (largest probability
  difference about 1e-7).
- Labels are always 1, 2 or 3; probability rows sum to 1; the probability column order matches the labels.
- Inputs with the wrong number of columns, or float64 instead of float32, are rejected with an error.

---

## 8. Reproduce everything

```bash
python -m venv .venv && source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

```bash
./run_all.sh
```

The full run takes about 2 minutes on 4 CPU cores and rebuilds the dataset, metrics, ONNX model,
`Model_Info.txt` and figures from `data/raw/CTG.xls`. A rerun reproduced every result exactly except the two MLP
rows of the CV table, which differed in the third decimal: neural-network training uses multithreaded linear
algebra. The selected model and all reported metrics are unaffected.

---

## 9. Limitations

- **Segment-level model:** each record is a CTG segment, and one exam contributes several segments. The patient
  grouping is inferred from file names, not confirmed by the data source.
- **Small test set:** 58 Suspect and 35 Pathological test records. Suspect sensitivity (0.655) is the weakest result.
- **Single source:** one centre (Porto, 1980–1998) and one software version (SisPorto 2.0). Features computed
  by other CTG software may not match these definitions. No external validation was performed.
- **Probabilities** were not recalibrated; treat them as relative risk scores.
- This model is a **decision-support aid built for a student project**. It is not a medical device and does
  not replace clinical interpretation of the CTG.

---

## Acknowledgements

- Paper: Nazli et al., Diagnostics 2025, 15, 1250, published open access under CC BY 4.0.
- Data: Cardiotocography data set, UCI Machine Learning Repository; J. Bernardes, Faculdade de Medicina,
  Universidade do Porto; D. Ayres de Campos et al., *SisPorto 2.0: A Program for Automated Analysis of
  Cardiotocograms*, J Matern Fetal Med 2000.
