# Predicting 30-Day Hospital Readmissions for Diabetic Patients

*A machine-learning project by Sarah Yasser (221001902).*

This is the submission package — the cleaned dataset, the executed end-to-end notebook, eight figures, the trained model artifacts, and a runnable Flask web app.

## What this is

This project trains a model that looks at a single hospital encounter for a diabetic patient and tries to estimate the probability that the same patient will be back within 30 days of discharge. The same model powers a small Flask app where you punch in encounter details and get a probability back.

I picked this problem because it felt practical — the kind of thing a hospital ops team might actually use to triage discharge planning. The honest result is a ROC-AUC of about **0.67**, which is in line with published baselines on this dataset when you stick to structured fields.

## The dataset

I worked with the **UCI Diabetes 130-US Hospitals** dataset — encounters from 1999 to 2008, around 102k rows. Each encounter carries one of three readmission labels: `NO`, `>30`, or `<30`. I collapsed those into a binary target where `1` means the patient came back in less than 30 days. After dropping rows with missing readmission status and the few rows tagged `Unknown/Invalid` for gender, I had **101,763 encounters** with a positive rate around **11 %**.

The cleaning is already applied to the shipped CSV. The choices that mattered:

- `?` strings → proper `NaN`.
- Age bins like `[60-70)` → midpoints in years (so `[60-70)` → 65).
- For `race`, `payer_code`, and `medical_specialty`, kept `Unknown` as an explicit category instead of dropping the rows.

## How the model is built

### Twenty-one features

Nine numeric (age, length of stay, lab counts, medication counts, prior visits) and twelve categorical (demographics, admission and discharge codes, lab results, insulin status, medical specialty, payer code).

### Preprocessing without leakage

Everything sits inside one scikit-learn `Pipeline`:

```
ColumnTransformer
├── numeric     → SimpleImputer(median) → StandardScaler
└── categorical → SimpleImputer(most_frequent) → OneHotEncoder(handle_unknown='ignore', min_frequency=500)
```

`min_frequency=500` collapses very rare categorical levels into one `infrequent` bucket; `handle_unknown='ignore'` keeps the deployed pipeline from raising on a label the training set never contained.

### Sample and split

A stratified sample of 70,000 encounters, then 80/20 train/test split (also stratified). Both halves keep the ~11 % positive rate.

### Models

Three candidates, each wrapped in the same preprocessing pipeline:

- **Logistic Regression**, `class_weight='balanced'`.
- **Random Forest**, `class_weight='balanced_subsample'`, `max_depth=18`, `min_samples_leaf=20`.
- **Extra Trees**, `class_weight='balanced'`, `min_samples_leaf=10`.

Selection on **ROC-AUC**, then a separate threshold sweep (0.10 → 0.90, step 0.01) for the F1-maximising cutoff.

## Results

Random Forest won on AUC and on every metric except recall. At the tuned threshold (around 0.51):

| Metric | Score |
|---|---:|
| Accuracy | 0.7592 |
| Precision (`<30d`) | 0.2104 |
| Recall (`<30d`) | 0.4206 |
| F1 (`<30d`) | 0.2805 |
| ROC-AUC | 0.6685 |

Side-by-side at the default 0.5:

| Model | Acc | Prec | Recall | F1 | AUC |
|---|---:|---:|---:|---:|---:|
| **Random Forest** | 0.741 | 0.203 | 0.451 | 0.280 | **0.668** |
| Extra Trees | 0.734 | 0.193 | 0.436 | 0.268 | 0.659 |
| Logistic Regression | 0.665 | 0.173 | 0.529 | 0.261 | 0.656 |

### Being honest about that AUC

0.67 isn't a number to brag about. It also isn't bad, given:

1. The data is from **1999-2008**. Clinical practice plus ICD coding have shifted a lot since then.
2. Heavy missingness in `weight`, `medical_specialty`, and `payer_code`.
3. Whether someone is readmitted depends on a lot of things the encounter record doesn't capture — insurance, social support, transport.
4. With only ~11 % positives, *any* threshold that gives useful recall will have low precision.

So I treat the model as a **screening signal**, not as something that should drive billing or punitive decisions.

## The plots

Eight figures in `figures/`, also embedded inline in the notebook. The palette comes from the web UI's CSS variables: success-green for *not readmitted*, danger-rose for *readmitted in <30 days*, focus-purple for the ROC line, and the `flare` colormap for the confusion matrix.

The eight: target balance, age distribution by outcome, length of stay by outcome, readmission rate by insulin status, a five-metric model comparison bar chart, the final confusion matrix, the ROC curve, and the F1 curve from the threshold sweep.

## The web app

The Flask app loads the saved pipeline, threshold, feature order, and metadata at startup. It renders a responsive form on port **5000**: numeric fields and categorical dropdowns split into two fieldsets, every input pre-filled with a sensible default. The result card lights up green for low risk and rose for high risk and shows the predicted probability.

I wrapped the loaded artifacts in a frozen `Artifacts` dataclass at startup. That way the request handlers don't have to juggle a pile of module globals, and a small `_base_context()` helper is the single source of truth for the variables passed to the template.

The prediction itself is a single call: `model.predict_proba(...)[0, 1]`, then a comparison against the saved threshold, mirroring the inference cell in the notebook.

## Running it on your machine

```bash
pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:5000>. On Windows, `run.bat` does both steps.

To rerun the analysis end-to-end, open `notebook.ipynb` and *Restart Kernel and Run All*. It reads `data/diabetes_readmission_model.csv` and overwrites the four `sarah_readmit_*` artifact files in this folder.

## Submission layout

```
submission/
├── README.md
├── requirements.txt
├── run.bat
│
├── notebook.ipynb
├── app.py
├── templates/index.html
│
├── data/diabetes_readmission_model.csv
├── figures/  (8 PNGs)
│
├── sarah_readmit_model.pkl
├── sarah_readmit_features.pkl
├── sarah_readmit_threshold.pkl
└── sarah_readmit_metadata.json
```

## A note on reproducibility

One `RANDOM_STATE = 42` constant drives the stratified sample, the train/test split, and every tree-based model. Dependencies are floor-pinned in `requirements.txt`. Categorical preprocessing uses `handle_unknown='ignore'`. Restart kernel, run all → byte-equivalent artifacts.
