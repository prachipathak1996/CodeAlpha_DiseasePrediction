# CodeAlpha Disease Prediction from Medical Data

**CodeAlpha Machine Learning Internship — Task 4: Disease Prediction from Medical Data**

## Objective

Build and compare machine learning classification models that predict whether a breast tumour is **malignant** or **benign** from numerical measurements of cell nuclei, and select the best model using metrics that focus on detecting malignant cases.

## Dataset

- **Dataset:** Breast Cancer Wisconsin (Diagnostic)
- **Original source:** UCI Machine Learning Repository
- **How it is loaded:** through `sklearn.datasets.load_breast_cancer`, the copy of the UCI dataset bundled with scikit-learn, so no separate download is needed.
- **Rows:** 569
- **Features:** 30 numerical features
- **Missing values:** 0
- **Duplicate feature rows:** 0
- **Class distribution:** 357 benign, 212 malignant

The 30 features are the mean, standard error, and "worst" (largest) values of ten measurements computed from digitised images of a breast mass, including radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, and fractal dimension. For example, the feature list includes `mean radius`, `mean texture`, `worst perimeter`, and `worst concave points`.

### Target encoding (important)

scikit-learn encodes this dataset as **malignant = 0** and **benign = 1**. That is the opposite of the usual convention where the condition of interest is the positive class.

In this project the target is re-encoded before modelling:

| Class | Project encoding |
|---|---|
| Malignant | **1 (positive class)** |
| Benign | 0 (negative class) |

All precision, recall, F1-score, and ROC-AUC values in this README and in the saved results are therefore for **detecting malignant cases**. For example, recall of 0.9286 means the model found 92.86% of the malignant cases in the test set.

## Approach

1. **Load and inspect the data** — shape, missing values, duplicate rows, class distribution, and summary statistics for the first five features (basic EDA). An EDA summary is saved to `results/eda_summary.json`.
2. **Re-encode the target** so malignant is the positive class (see above).
3. **Split the data** into training and test sets using a stratified 80/20 split (`test_size=0.20`, `random_state=42`), giving 455 training rows and 114 test rows (72 benign, 42 malignant). Stratification keeps the benign/malignant proportion similar in both sets.
4. **Train three models:**
   - **Logistic Regression** in a pipeline with `StandardScaler` (`max_iter=1000`).
   - **Support Vector Machine (SVM)** with an RBF kernel (`C=1.0`, `gamma="scale"`) in a pipeline with `StandardScaler`.
   - **Random Forest** with 300 trees. Tree-based models do not need feature scaling, so no scaler is used.
5. **Evaluate** each model on the test set using accuracy, precision, recall, F1-score, and ROC-AUC. ROC-AUC uses the malignant-class score: the decision function for Logistic Regression and SVM, and the predicted probability for Random Forest.
6. **Select the best model** by the highest F1-score for the malignant class, with ROC-AUC as the tie-breaker. F1 is used because it balances precision (avoiding false alarms) and recall (not missing malignant cases).
7. **Save outputs** — metrics, a comparison table, plots, and the trained best model.

## Results

These are the actual results from running `main.py` on the held-out test set of 114 rows. Precision, recall, F1-score, and ROC-AUC are for the malignant class.

| Model | Accuracy | Precision (malignant) | Recall (malignant) | F1-score (malignant) | ROC-AUC (malignant) |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9649 | 0.9750 | 0.9286 | 0.9512 | 0.9960 |
| **SVM** | **0.9737** | **1.0000** | **0.9286** | **0.9630** | **0.9947** |
| Random Forest | 0.9737 | 1.0000 | 0.9286 | 0.9630 | 0.9944 |

### Best model: SVM

The SVM and Random Forest tied on malignant F1-score (0.9630), accuracy (0.9737), precision (1.0000), and recall (0.9286). The SVM was selected because it had the slightly higher ROC-AUC in the tie-break (0.9947 vs 0.9944). Logistic Regression had the highest ROC-AUC overall (0.9960) but a lower malignant F1-score (0.9512), so it was not selected under the stated criterion.

On the test set, the SVM confusion matrix was:

|  | Predicted benign | Predicted malignant |
|---|---:|---:|
| **Actual benign** | 72 | 0 |
| **Actual malignant** | 3 | 39 |

So the SVM correctly identified 39 of the 42 malignant cases, missed 3 malignant cases (false negatives), and produced no false alarms on benign cases in this test set. The 3 missed malignant cases are the most important errors clinically, which is why recall and F1 for the malignant class are reported alongside accuracy.

Because an RBF-kernel SVM does not provide one coefficient per original feature, feature relevance for the best model is shown with **permutation importance** (mean decrease in F1-score when a feature is shuffled, measured on the test set). In this run, `worst texture` had the largest permutation importance, followed by `mean fractal dimension` and `worst concave points`. Permutation importance shows how much this trained model relied on a feature; it does not prove a medical cause.

### Plots

![Confusion matrix for the best model (SVM)](results/confusion_matrix.svg)

![ROC curves for all three models](results/roc_curve.svg)

![Top 15 features by permutation importance for the SVM](results/feature_importance.svg)

The plots above are the SVG versions, which display directly on GitHub. Running `main.py` also generates PNG copies of each plot and the trained model file (`results/best_model.joblib`) locally.

## How to Run

```bash
pip install -r requirements.txt
python main.py
```

The script prints the EDA summary, each model's metrics and classification report, the selected best model, and the list of saved output files. It uses a fixed `random_state=42`, so the split and results are reproducible.

## Requirements

See `requirements.txt`:

- `joblib`
- `matplotlib`
- `numpy`
- `pandas`
- `scikit-learn`

## Output Files

Running `main.py` creates or updates these files in `results/`:

| File | Contents |
|---|---|
| `results/metrics.json` | Metrics for all three models, best model, selection criterion, and best-model confusion matrix |
| `results/model_comparison.csv` | Model comparison table in CSV format |
| `results/eda_summary.json` | Dataset shape, feature names, missing values, and class distribution |
| `results/confusion_matrix.svg` / `.png` | Confusion matrix for the best model (SVM) |
| `results/roc_curve.svg` / `.png` | ROC curves for all three models, malignant as positive class |
| `results/feature_importance.svg` / `.png` | Top 15 features by permutation importance for the best model (SVM) |
| `results/best_model.joblib` | Trained best model (scaler + SVM pipeline), saved with joblib; generated locally by running `main.py` |

## Project Structure

```text
CodeAlpha_DiseasePrediction/
├── main.py
├── README.md
├── requirements.txt
├── VIDEO_SCRIPT.md
├── LINKEDIN_POST.md
├── .gitignore
└── results/
    ├── best_model.joblib        (generated locally)
    ├── confusion_matrix.png     (generated locally)
    ├── confusion_matrix.svg
    ├── eda_summary.json
    ├── feature_importance.png   (generated locally)
    ├── feature_importance.svg
    ├── metrics.json
    ├── model_comparison.csv
    ├── roc_curve.png            (generated locally)
    └── roc_curve.svg
```

## Limitations

- **This is a learning project, not a medical diagnostic tool.** It must not be used to diagnose, screen, or make treatment decisions for any real person.
- The dataset is small (569 rows) and comes from one historical source, so the results may not generalise to other hospitals, imaging methods, populations, or present-day clinical data.
- Models were compared on a single 80/20 train/test split without cross-validation or hyperparameter tuning, so small differences between models (such as the SVM vs Random Forest tie-break) should not be over-interpreted.
- The SVM still missed 3 of 42 malignant cases in the test set. In a real clinical setting, false negatives can be very harmful, and a model would need much more validation, calibration, fairness checks, and regulatory review.
- The features are pre-computed measurements from images; the project does not process raw medical images or patient records.
