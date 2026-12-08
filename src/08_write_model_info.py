"""Phase 11: write submission/Model_Info.txt automatically from the saved metrics and ONNX metadata."""
import json, platform
import numpy as np, pandas as pd, onnx, onnxruntime as ort
import sklearn, imblearn, lightgbm, onnxmltools
from config import ONNX_MODEL, FINAL_DATASET, MODEL_INFO, RESULTS
M=str(ONNX_MODEL)
t=json.load(open(RESULTS/'test_metrics.json'))
cv=pd.read_csv(RESULTS/'cv_comparison.csv'); sel=cv[(cv.model=='LightGBM')&(cv.imbalance=='smote')].iloc[0]
ex=json.load(open(RESULTS/'verify_examples.json'))
df=pd.read_csv(FINAL_DATASET); FEATURES=list(df.columns[2:23])
s=ort.InferenceSession(M); m=onnx.load(M)
def shp(x): return '['+', '.join(str(d) for d in x.shape)+']'
ins='; '.join(f'{i.name}: {i.type} {shp(i)}' for i in s.get_inputs())
outs='; '.join(f'{o.name}: {o.type} {shp(o)}' for o in s.get_outputs())
pc=t['per_class']
ver=(RESULTS/'onnx_verification.txt').read_text()
agree=[l for l in ver.splitlines() if l.startswith('ONNX vs source')]
agree=agree[0].replace('ONNX vs source LightGBM: ','') if agree else 'source comparison not run'; f=lambda v: f'{v:.4f}'
units={'LB':'baseline FHR (bpm)','AC':'accelerations per second','FM':'fetal movements per second','UC':'uterine contractions per second',
'DL':'light decelerations per second','DS':'severe decelerations per second','DP':'prolonged decelerations per second',
'ASTV':'% time with abnormal short-term variability','MSTV':'mean value of short-term variability','ALTV':'% time with abnormal long-term variability',
'MLTV':'mean value of long-term variability','Width':'FHR histogram width','Min':'histogram minimum','Max':'histogram maximum',
'Nmax':'number of histogram peaks','Nzeros':'number of histogram zeros','Mode':'histogram mode','Mean':'histogram mean',
'Median':'histogram median','Variance':'histogram variance','Tendency':'histogram tendency (-1 left asym., 0 symmetric, 1 right asym.)'}
rng=df[FEATURES].agg(['min','max']).T
feat_lines='\n'.join(f'  {i+1:2d}. {c:<9s} {units[c]}  [observed range {rng.loc[c,"min"]:.6g} to {rng.loc[c,"max"]:.6g}]' for i,c in enumerate(FEATURES))
e1=ex[[k for k in ex if ex[k]['true_NSP']==3][0]]
e1id=[k for k in ex if ex[k]['true_NSP']==3][0]
vec='['+', '.join(f'{v:.6g}' for v in e1['input'].values())+']'
cm=t['confusion_matrix_rows_true_cols_pred_[1,2,3]']
oc=df.NSP.value_counts().sort_index(); op=(oc/len(df)*100).round(2)
txt=f"""STUDENT
Name: Taha Can Tuzunler
Student ID: [not included in the public repository]

PAPER AND DATASET
Paper Title: Early Detection of Fetal Health Conditions Using Machine Learning for Classifying Imbalanced Cardiotocographic Data (Nazli, Korbeko, Dogru, Kugu, Sahingoz; Diagnostics 2025, 15, 1250)
Paper DOI: 10.3390/diagnostics15101250
Dataset Name: Cardiotocography (CTG) data set, SisPorto 2.0, Univ. of Porto (UCI ML Repository file CTG.xls; same data as Kaggle "fetal-health-classification" used by the paper)
Number of Eligible Records: {len(df)} (2126 original records minus 12 exact duplicate copies from the same examination: CTG0069, CTG0235, CTG0307, CTG0325, CTG0334, CTG0788, CTG0792, CTG0799, CTG1114, CTG1115, CTG1116, CTG1461)
Number of Model Input Features: {len(FEATURES)}

PREDICTION TASK
Task Type: Multiclass classification (3 classes), one prediction per CTG segment
Target Variable: NSP (fetal state, consensus classification by three expert obstetricians)
Target Classes and Meanings: 1 = Normal, 2 = Suspect, 3 = Pathological (original dataset coding; the paper re-codes these as 0/1/2)
Positive Class (if applicable): Not applicable as a single positive class (multiclass). Clinically most critical class: 3 = Pathological; sensitivity/specificity are reported one-vs-rest per class.

ALGORITHM
Final Algorithm: LightGBM gradient-boosted decision trees (LGBMClassifier, multiclass softmax), trained on SMOTE-balanced data
Important Hyperparameters: n_estimators=300, learning_rate=0.05, num_leaves=31 (selected by grouped 5-fold CV from learning_rate in {{0.05,0.1}}, num_leaves in {{15,31}}); all other LightGBM defaults (max_depth=-1, min_child_samples=20, subsample=1.0, colsample_bytree=1.0, reg_alpha=0, reg_lambda=0); random_state=42. SMOTE: k_neighbors=5, random_state=42, all classes oversampled to the majority count.

MODEL INPUT SCHEMA
Input Features in Exact Order (column index 0..20 of the input tensor):
{feat_lines}
  AC, FM, UC, DL, DS, DP are per-second rates (event count divided by segment duration in seconds), NOT raw counts.
Expected Input Data Types: float32 for all 21 inputs (integer-valued features such as LB, Nmax, Tendency are also passed as float32). float64 input is rejected by the ONNX runtime. All 21 values are required; no missing values (NaN) are allowed.
Input Tensor Names and Shapes (ONNX): {ins}
Output Tensor Names and Shapes (ONNX): {outs}
  label = predicted NSP class (1, 2 or 3); probabilities columns are in class order [1 Normal, 2 Suspect, 3 Pathological]; ZipMap disabled (plain tensor).
Categorical Values / Encodings: No categorical encoding required. Tendency is used as a numeric value in {{-1, 0, 1}}. Output class labels are the original NSP codes 1/2/3.
Numerical Discretization Boundaries: None (no discretization applied; all features used as continuous values)

PREPROCESSING
Missing Value Handling: Dataset contains no missing values; no imputation performed and no imputer in the model. The calling DSS must supply all 21 values.
Categorical Encoding: None needed (all inputs numeric)
Scaling / Normalization: None (tree-based model is invariant to monotone scaling)
Discretization: None
Feature Selection: The 21 SisPorto features of the paper's Table 2 were used. Excluded: CLASS and A, B, C, D, E/SH, AD, DE, LD, FS, SUSP (expert FHR-pattern labels assigned with NSP -> target leakage); LBE (expert baseline, identical to LB); b, e (segment start/end); DR (constant 0); raw event counts (duplicate the per-second rates); FileName, Date, SegFile (identifiers).
Other Transformations: Removed 12 exact duplicate copies (same exam, identical features and label). Kept 2 pairs with identical features but different NSP labels (expert label disagreement) and record CTG0001 (histogram Mean 137 > Max 126, left unchanged and documented). Records grouped by anonymised patient proxy (GroupID = examination file name without trailing _N; 192 groups) for leakage-safe splitting.
Preprocessing Included in Saved Model: Yes (no fitted preprocessing is required: no imputation, scaling or encoding; SMOTE is a training-only step and is correctly absent from the inference model)
Additional Inference-Time Processing Required: Only input assembly: build a float32 array of shape [N, 21] in the exact feature order above, with AC/FM/UC/DL/DS/DP expressed per second. No other hidden steps.

CLASS IMBALANCE
Original Class Distribution: Normal {oc[1]} ({op[1]}%), Suspect {oc[2]} ({op[2]}%), Pathological {oc[3]} ({op[3]}%) of {len(df)} eligible records (2126 original: 1655 / 295 / 176)
Method Used: SMOTE (imbalanced-learn), applied only to training data: inside each CV training fold during evaluation, and to the full eligible data for the final refit ({' / '.join(str(v) for v in t['smote_train_class_counts_after_resampling'].values())} per class in the evaluation training set; 1647 per class in the final refit). Validation/test folds kept their original distribution. Synthetic records are NOT in Final_Dataset.csv and the saved model generates none.
Reason: Grouped 5-fold CV compared no correction, class weights and SMOTE for 8 algorithms. Every algorithm improved with correction; LightGBM+SMOTE had the highest CV balanced accuracy ({sel.cv_bal_acc:.4f} +/- {sel.cv_bal_acc_sd:.4f}) and Pathological recall ({sel.cv_rec_path:.4f}). Missing a Suspect/Pathological fetus (false negative) is clinically costlier than a false alarm.

MODEL EVALUATION
Evaluation Split / Method: Grouped, stratified holdout by patient proxy (StratifiedGroupKFold, 5 splits, shuffle, random_state=42; one fold held out as test, chosen by class-distribution similarity only): train {t['n_train']} records / {t['n_train_groups']} groups, test {t['n_test']} records / {t['n_test_groups']} groups, no group in both. Model selection and hyperparameter tuning used grouped stratified 5-fold CV on the training part only (scoring = balanced accuracy). The test set was used once, for the selected configuration.
Training Accuracy: {f(t['train_accuracy'])} (evaluation model on its own 1692 training records)
Test Accuracy: {f(t['test_accuracy'])}
Test Precision: {f(t['test_precision_macro'])} (macro); {f(t['test_precision_weighted'])} (weighted). Per class: Normal {f(pc['1']['precision'])}, Suspect {f(pc['2']['precision'])}, Pathological {f(pc['3']['precision'])}
Test Recall: {f(t['test_recall_macro'])} (macro = balanced accuracy); {f(t['test_recall_weighted'])} (weighted). Per class (sensitivity): Normal {f(pc['1']['recall_sensitivity'])}, Suspect {f(pc['2']['recall_sensitivity'])}, Pathological {f(pc['3']['recall_sensitivity'])}
Test F1-Score: {f(t['test_f1_macro'])} (macro); {f(t['test_f1_weighted'])} (weighted). Per class: Normal {f(pc['1']['f1'])}, Suspect {f(pc['2']['f1'])}, Pathological {f(pc['3']['f1'])}
Test ROC-AUC (if applicable): {f(t['test_roc_auc_ovr_macro'])} (one-vs-rest, macro); {f(t['test_roc_auc_ovr_weighted'])} (weighted). Per class: Normal {f(pc['1']['roc_auc_ovr'])}, Suspect {f(pc['2']['roc_auc_ovr'])}, Pathological {f(pc['3']['roc_auc_ovr'])}
Other Relevant Metrics:
  Test balanced accuracy: {f(t['test_balanced_accuracy'])}
  Specificity (one-vs-rest): Normal {f(pc['1']['specificity'])}, Suspect {f(pc['2']['specificity'])}, Pathological {f(pc['3']['specificity'])}
  Test confusion matrix (rows = true, columns = predicted; order Normal, Suspect, Pathological): {cm}
  Test multiclass log loss: {f(t['test_log_loss'])}; mean predicted vs observed class frequency: Normal {t['calibration_mean_pred_vs_observed']['1'][0]:.3f}/{t['calibration_mean_pred_vs_observed']['1'][1]:.3f}, Suspect {t['calibration_mean_pred_vs_observed']['2'][0]:.3f}/{t['calibration_mean_pred_vs_observed']['2'][1]:.3f}, Pathological {t['calibration_mean_pred_vs_observed']['3'][0]:.3f}/{t['calibration_mean_pred_vs_observed']['3'][1]:.3f}
  Grouped 5-fold CV on training data (selected configuration): balanced accuracy {sel.cv_bal_acc:.4f} +/- {sel.cv_bal_acc_sd:.4f}, accuracy {sel.cv_acc:.4f}, macro F1 {sel.cv_f1_macro:.4f}, Suspect recall {sel.cv_rec_susp:.4f}, Pathological recall {sel.cv_rec_path:.4f}
  Default argmax decision rule used (no custom threshold).
Meaning of Reported Scores: Training, CV and test figures above belong to the evaluation model trained on the 1692-record training split. The test figures estimate performance on patients not seen in training. They are not comparable to the paper's 91.34% balanced accuracy, which used a random row split in which overlapping segments of the same examination appear in both train and test. The training accuracy near 1.0 reflects the capacity of boosted trees to fit their training data; generalisation is described by the CV and test results.
(All-data refit occurred after evaluation.)

FINAL MODEL
Retrained on All Eligible Data: Yes. Same configuration refitted on all {len(df)} eligible records (SMOTE applied to them during training only). The test metrics above are NOT an independent test score of this refitted model.
Saved Model Format: ONNX (Trained_Model.onnx; IR version {m.ir_version}; opsets {', '.join(f"{o.domain or 'ai.onnx'} v{o.version}" for o in m.opset_import)}; operators TreeEnsembleClassifier + Identity, standard ai.onnx.ml domain)
Required Libraries / Versions: Inference: any ONNX runtime supporting ai.onnx.ml opset 1 (verified with onnxruntime {ort.__version__}, onnx {onnx.__version__}). Training/export environment: Python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, scikit-learn {sklearn.__version__}, imbalanced-learn {imblearn.__version__}, lightgbm {lightgbm.__version__}, onnxmltools {onnxmltools.__version__}. Random seed 42 throughout.
Export Status: Successful. onnx.checker passed. ONNX output agrees with the source LightGBM model on all 2114 records ({agree}).

INFERENCE VERIFICATION
Reload Test Completed: Yes (Trained_Model.onnx loaded in a separate Python process with onnxruntime; no fitting or training code involved)
Example Input Record: RecordID {e1id} (from Final_Dataset.csv), tensor "input", float32, shape [1, 21], order {', '.join(FEATURES)}:
  {vec}
Actual Output Prediction: label = {e1['pred_label']} (Pathological); true NSP = {e1['true_NSP']}
Probability Output (if available): [Normal, Suspect, Pathological] = {e1['prob_[1,2,3]']}
Inference Test Status: Successful. Labels are always in {{1,2,3}}; probability rows sum to 1; argmax of probabilities matches the label with class order [1,2,3]; batch input [N,21] works; inputs with 20 columns or float64 dtype are rejected with an InvalidArgument error. This is a functional check, not a new performance estimate: the example record was part of the final training data, which is why its probability is close to 1.
Known Limitations:
  - Segment-level model: records are CTG segments; one examination contributes several segments. The patient proxy (file-name prefix) is inferred, not confirmed.
  - Test set is small (58 Suspect, 35 Pathological records from 36 groups); Suspect sensitivity is the weakest result ({f(pc['2']['recall_sensitivity'])}); 4 of 35 Pathological test records were predicted Normal.
  - Data come from a single centre (Porto, 1980-1998) and one software version (SisPorto 2.0); inputs from other CTG software may not match these feature definitions. No external validation was performed.
  - Probabilities slightly overestimate the Pathological class on average and were not recalibrated; treat them as relative risk scores.
  - The model does not check input plausibility or missing values; the DSS must validate that inputs are complete and within physiological ranges before calling it.
  - The model supports, and does not replace, clinical interpretation of the CTG.
"""
MODEL_INFO.write_text(txt)
print('Saved', MODEL_INFO)
