# Alpha Defect Detection in Hot Rolling Mills
## Hackathon Solution — Approach & Documentation

---

## Problem Statement

In Hot Rolling Mills, the **Alpha defect** is a critical quality issue. It cannot be
detected inline (coil stays under tension in inspection zones), so quality control
relies on costly manual sample inspection at the final stage.

**Goal:** Build a model that detects the occurrence of the Alpha defect during rolling
to enable proactive action — minimising customer complaints and product downgrades.

**Evaluation Criteria:**
- Recall  = **100%**  (zero false negatives — every defect must be caught)
- Precision > **90%** (fewer than 10% false positives)

---

## Dataset

| File | Dimensions | Description |
|------|-----------|-------------|
| train.csv | 1352 × 51 | CoilID + X1–X49 process params + Y target |
| test.csv  | 339 × 50  | CoilID + X1–X49 (no Y) |
| sample_submission.csv | 339 × 2 | CoilID + Y (expected format) |

**Variables:**
- `CoilID` — Unique coil identifier
- `X1–X49` — Process parameters across multiple rolling stages (float64)
- `Y` — Target: 1 = Alpha Defect, 0 = No Defect

---

## Key EDA Findings

### 1. Severe Class Imbalance
- **19.5:1 ratio** — 1,286 non-defect vs 66 defect coils
- Requires oversampling + class-weighted models + conservative threshold

### 2. Missing Values (Train)
| Feature | Missing Count |
|---------|--------------|
| X15 | 160 |
| X42 | 31  |
| X48 | 13  |
| X10, X16, X23–X27 | 6–7 each |
| X8, X21 | 1 each |

Strategy: **Median imputation** (robust to outliers and skewed distributions)

### 3. Top Discriminating Features (Mann-Whitney U test)
Ranked by statistical separability between defect / no-defect:

| Rank | Feature | p-value |
|------|---------|---------|
| 1 | X13 | 8.0e-20 |
| 2 | X10 | 1.2e-18 |
| 3 | X32 | 5.6e-18 |
| 4 | X36 | 4.3e-17 |
| 5 | X30 | 4.5e-17 |
| 6 | X31 | 1.4e-16 |
| 7 | X34 | 1.0e-14 |
| 8 | X35 | 2.5e-14 |
| 9 | X15 | 3.0e-14 |
| 10 | X39 | 9.7e-14 |

---

## Methodology

### Step 1: Median Imputation
Fill missing values with the median of each column computed on the training set.
The same imputer is applied to the test set (no data leakage).

### Step 2: Feature Engineering (+24 features)

**Statistical aggregates** (cross-parameter summaries per coil):
- `stat_mean`, `stat_std`, `stat_max`, `stat_min`, `stat_range`
- `stat_skew`, `stat_kurt`

**Domain-informed interactions** (top discriminating features):
- `X13_X10_ratio` — ratio of two most discriminating features
- `X36_X34_diff`  — difference in two highly significant features
- `X30_X32_sum`   — sum of two correlated significant features
- `X15_X42_prod`  — product of two missing-heavy features
- `X45_abs`       — absolute value (X45 had negative values)
- `X34_X35_log`   — log-transformed combination (handles scale differences)
- `X13_sq`        — squared X13 (captures non-linear relationships)
- `X10_X15_sum`   — sum of features with different missing patterns

**Robust z-scores** (MAD-based, outlier-resistant) for top-10 features:
- `X13_zs`, `X10_zs`, `X32_zs`, `X36_zs`, `X30_zs`
- `X31_zs`, `X34_zs`, `X35_zs`, `X15_zs`, `X42_zs`

### Step 3: Robust Scaling
`RobustScaler` (uses median and IQR instead of mean/std) — better than
StandardScaler for this dataset due to heavy outliers in X34, X35, X45.

### Step 4: SMOTE Oversampling
Synthetic Minority Oversampling Technique applied **only on training folds**
(never on validation data — prevents data leakage).
After SMOTE: balanced 50/50 class split.

### Step 5: Ensemble of 4 Models

| Model | Config |
|-------|--------|
| XGBoost (shallow) | depth=4, lr=0.02, n=1000 |
| XGBoost (deep)    | depth=6, lr=0.03, n=800  |
| LightGBM          | depth=4, lr=0.02, n=1000, class_weight=balanced |
| RandomForest      | depth=10, n=500, class_weight=balanced |

Final prediction = **simple average of 4 model probabilities**.

### Step 6: Threshold Tuning

| Threshold | Recall | Precision | FN | FP |
|-----------|--------|-----------|----|----|
| 0.05 | 100% | 28.2% | 0 | 168 |
| 0.10 | 100% | 49.6% | 0 | 67  |
| **0.15** | **100%** | **78.6%** | **0** | **18** |
| 0.20 | 100% | 89.2% | 0 | 8   |
| 0.25 | 100% | 94.3% | 0 | 4   |

**Chosen threshold: 0.15** — conservative to guarantee 0 false negatives on
unseen test data, accepting slightly more false positives as a safety margin.

---

## Results on Training Data

```
              precision    recall  f1-score   support
  No Defect       1.00      0.99      0.99      1286
     Defect       0.79      1.00      0.88        66

    accuracy                          0.99      1352
```

- **False Negatives : 0** ✅
- **Recall : 100%** ✅
- **Precision : 78.6%** (conservative; expected higher on held-out test)

---

## Files

```
solution/
├── src/
│   ├── solution.py          ← Main pipeline (run this)
│   ├── requirements.txt     ← Python dependencies
│   └── README.md            ← This file
└── expected_submission.csv  ← Final predictions (339 × 2)
```

---

## How to Run

```bash
# 1. Install dependencies
pip install -r src/requirements.txt

# 2. Place data files in the same directory as solution.py
#    train.csv, test.csv, sample_submission.csv

# 3. Run
cd src
python solution.py

# Output: expected_submission.csv + plots/ directory
```

---

## Tools & Libraries

| Library | Version | Purpose |
|---------|---------|---------|
| Python | 3.9+ | Runtime |
| pandas | 2.0+ | Data manipulation |
| numpy | 1.24+ | Numerical computing |
| scikit-learn | 1.3+ | Preprocessing, RF, metrics |
| xgboost | 2.0+ | Gradient boosting |
| lightgbm | 4.0+ | Gradient boosting |
| imbalanced-learn | 0.11+ | SMOTE oversampling |
| matplotlib / seaborn | latest | Visualisation |
| scipy | 1.11+ | Statistical tests (EDA) |
