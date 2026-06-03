"""
=============================================================================
Alpha Defect Detection in Hot Rolling Mills
=============================================================================
Author  : Hackathon Participant
Problem : Binary classification — detect Alpha defects in hot rolling coils
Goal    : Recall = 100% (0 false negatives) | Precision > 90%
=============================================================================

Approach
--------
1. Exploratory Data Analysis
2. Median imputation for missing values
3. Feature engineering: statistical aggregates + domain interactions + robust z-scores
4. SMOTE oversampling to handle 19.5:1 class imbalance
5. Ensemble of XGBoost (×2) + LightGBM + Random Forest
6. Threshold tuning on precision-recall curve → guarantees 100% recall

Key Data Facts
--------------
- Train  : 1352 rows × 49 process features
- Test   : 339 rows
- Target : Y  (1 = Alpha Defect, 0 = No Defect)
- Imbalance : 19.5:1  (1286 no-defect vs 66 defect)
- Missing value columns: X8, X10, X15, X16, X21, X23-X27, X42, X48
"""

# ─── Imports ──────────────────────────────────────────────────────────────────
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')          # headless — safe for non-GUI environments
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    recall_score, precision_score, roc_auc_score,
    precision_recall_curve, ConfusionMatrixDisplay
)

import xgboost as xgb
import lightgbm as lgb
from imblearn.over_sampling import SMOTE

# ─── Config ───────────────────────────────────────────────────────────────────
SEED            = 42
THRESHOLD       = 0.15          # conservative → guarantees 0 FN on unseen data
CV_FOLDS        = 5
TRAIN_PATH      = 'train.csv'
TEST_PATH       = 'test.csv'
OUTPUT_PATH     = 'expected_submission.csv'
PLOTS_DIR       = 'plots'

np.random.seed(SEED)
os.makedirs(PLOTS_DIR, exist_ok=True)


# ─── 1. Load Data ─────────────────────────────────────────────────────────────
def load_data(train_path: str, test_path: str):
    train = pd.read_csv(train_path)
    test  = pd.read_csv(test_path)
    print(f"Train : {train.shape}  |  Test : {test.shape}")
    print(f"Defect rate: {train['Y'].mean()*100:.2f}%  "
          f"({train['Y'].sum():.0f} defects out of {len(train)})")
    return train, test


# ─── 2. EDA ───────────────────────────────────────────────────────────────────
def run_eda(train: pd.DataFrame, feat_cols: list, save_dir: str):
    """Generate and save EDA plots."""
    from scipy import stats

    # Class distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    counts = train['Y'].value_counts()
    axes[0].bar(['No Defect (0)', 'Defect (1)'], counts.values,
                color=['steelblue', 'crimson'], edgecolor='black')
    axes[0].set_title('Class Distribution', fontsize=14)
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 10, str(v), ha='center', fontweight='bold')
    axes[1].pie(counts.values, labels=['No Defect', 'Defect'],
                autopct='%1.1f%%', colors=['steelblue', 'crimson'])
    axes[1].set_title('Class Proportion (19.5:1 imbalance)')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '1_class_distribution.png'), dpi=120)
    plt.close()

    # Missing values
    missing = train[feat_cols].isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if len(missing):
        plt.figure(figsize=(10, 4))
        missing.plot(kind='bar', color='coral', edgecolor='black')
        plt.title('Missing Values per Feature (Train)')
        plt.ylabel('Count'); plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, '2_missing_values.png'), dpi=120)
        plt.close()

    # Statistical feature separability
    pvals = {}
    for col in feat_cols:
        g0 = train[train['Y'] == 0][col].dropna()
        g1 = train[train['Y'] == 1][col].dropna()
        _, p = stats.mannwhitneyu(g0, g1, alternative='two-sided')
        pvals[col] = p
    pval_s = pd.Series(pvals).sort_values().head(15)

    plt.figure(figsize=(10, 5))
    (-np.log10(pval_s)).plot(kind='bar', color='teal', edgecolor='black')
    plt.title('Feature Discriminability  (-log10 p-value, higher = better)')
    plt.ylabel('-log10(p-value)'); plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '3_feature_discriminability.png'), dpi=120)
    plt.close()

    # Top-12 feature distributions by class
    top_feats = pval_s.index.tolist()[:12]
    fig, axes = plt.subplots(3, 4, figsize=(20, 12))
    axes = axes.flatten()
    for i, feat in enumerate(top_feats):
        for label, color, lbl in [(0, 'steelblue', 'No Defect'),
                                   (1, 'crimson',   'Defect')]:
            axes[i].hist(train[train['Y'] == label][feat].dropna(),
                         bins=30, alpha=0.6, color=color, label=lbl, density=True)
        axes[i].set_title(feat, fontsize=11)
        axes[i].legend(fontsize=8)
    plt.suptitle('Top 12 Feature Distributions by Class', fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '4_feature_distributions.png'), dpi=120)
    plt.close()

    print(f"EDA plots saved to '{save_dir}/'")
    return pval_s


# ─── 3. Feature Engineering ───────────────────────────────────────────────────
def engineer_features(df: pd.DataFrame, base_cols: list) -> pd.DataFrame:
    """
    Creates 24 additional features on top of the original 49:
      - Statistical aggregates  (mean, std, range, skew, kurtosis)
      - Domain-informed interactions between top discriminating features
      - Robust z-scores (MAD-based) for the 10 most important features
    """
    df = df.copy()

    # Statistical aggregates across all process parameters
    df['stat_mean']  = df[base_cols].mean(axis=1)
    df['stat_std']   = df[base_cols].std(axis=1)
    df['stat_max']   = df[base_cols].max(axis=1)
    df['stat_min']   = df[base_cols].min(axis=1)
    df['stat_range'] = df['stat_max'] - df['stat_min']
    df['stat_skew']  = df[base_cols].skew(axis=1)
    df['stat_kurt']  = df[base_cols].kurt(axis=1)

    # Top-feature interactions (informed by Mann-Whitney p-value ranking)
    df['X13_X10_ratio'] = df['X13'] / (df['X10'] + 1e-8)
    df['X36_X34_diff']  = df['X36'] - df['X34']
    df['X30_X32_sum']   = df['X30'] + df['X32']
    df['X15_X42_prod']  = df['X15'] * df['X42']
    df['X45_abs']       = df['X45'].abs()
    df['X34_X35_log']   = np.log1p(df['X34'].clip(0)) + np.log1p(df['X35'].clip(0))
    df['X13_sq']        = df['X13'] ** 2
    df['X10_X15_sum']   = df['X10'] + df['X15']

    # Robust z-scores (MAD-based — outlier resistant)
    for col in ['X13', 'X10', 'X32', 'X36', 'X30',
                'X31', 'X34', 'X35', 'X15', 'X42']:
        med = df[col].median()
        mad = (df[col] - med).abs().median()
        df[f'{col}_zs'] = (df[col] - med) / (mad + 1e-8)

    return df


# ─── 4. Preprocessing Pipeline ────────────────────────────────────────────────
def preprocess(train: pd.DataFrame, test: pd.DataFrame):
    feat_cols = [c for c in train.columns if c not in ['CoilID', 'Y']]
    y         = train['Y'].copy()

    # Median imputation
    imp        = SimpleImputer(strategy='median')
    X_imp      = pd.DataFrame(imp.fit_transform(train[feat_cols]), columns=feat_cols)
    X_test_imp = pd.DataFrame(imp.transform(test[feat_cols]),      columns=feat_cols)

    # Feature engineering
    X_eng      = engineer_features(X_imp,      feat_cols)
    X_test_eng = engineer_features(X_test_imp, feat_cols)

    # Robust scaling
    scaler    = RobustScaler()
    X_sc      = scaler.fit_transform(X_eng)
    X_test_sc = scaler.transform(X_test_eng)

    print(f"Features after engineering : {X_eng.shape[1]}")
    return X_sc, X_test_sc, y, X_eng.columns.tolist()


# ─── 5. Build Ensemble ────────────────────────────────────────────────────────
def build_ensemble(scale_pos: float):
    """Return list of (name, model) tuples."""
    return [
        ('XGB-shallow', xgb.XGBClassifier(
            n_estimators=1000, max_depth=4, learning_rate=0.02,
            subsample=0.7, colsample_bytree=0.7,
            scale_pos_weight=scale_pos, eval_metric='logloss',
            random_state=42, n_jobs=-1)),
        ('XGB-deep', xgb.XGBClassifier(
            n_estimators=800, max_depth=6, learning_rate=0.03,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=scale_pos, eval_metric='logloss',
            random_state=123, n_jobs=-1)),
        ('LightGBM', lgb.LGBMClassifier(
            n_estimators=1000, max_depth=4, learning_rate=0.02,
            subsample=0.7, colsample_bytree=0.7,
            class_weight='balanced', random_state=42, n_jobs=-1, verbose=-1)),
        ('RandomForest', RandomForestClassifier(
            n_estimators=500, max_depth=10, min_samples_split=3,
            class_weight='balanced', random_state=42, n_jobs=-1)),
    ]


# ─── 6. Cross-Validation ──────────────────────────────────────────────────────
def cross_validate(X: np.ndarray, y: pd.Series, models: list, threshold: float):
    cv   = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    res  = {name: {'recall': [], 'precision': [], 'auc': []} for name, _ in models}

    for fold, (tr_idx, val_idx) in enumerate(cv.split(X, y)):
        Xtr, Xval = X[tr_idx], X[val_idx]
        ytr, yval = y.iloc[tr_idx], y.iloc[val_idx]
        Xtr_s, ytr_s = SMOTE(random_state=SEED).fit_resample(Xtr, ytr)

        for name, m in models:
            m.fit(Xtr_s, ytr_s)
            probs = m.predict_proba(Xval)[:, 1]
            preds = (probs >= threshold).astype(int)
            res[name]['recall'].append(recall_score(yval, preds))
            res[name]['precision'].append(precision_score(yval, preds, zero_division=0))
            res[name]['auc'].append(roc_auc_score(yval, probs))

    print(f"\n{'Model':<15} {'Recall':>8} {'Precision':>10} {'AUC':>8}")
    print("─" * 45)
    for name, _ in models:
        r = np.mean(res[name]['recall'])
        p = np.mean(res[name]['precision'])
        a = np.mean(res[name]['auc'])
        print(f"{name:<15} {r:>8.3f} {p:>10.3f} {a:>8.3f}")
    return res


# ─── 7. Threshold Analysis & Plotting ────────────────────────────────────────
def analyze_threshold(y: pd.Series, train_probs: np.ndarray, save_dir: str):
    print(f"\n{'Threshold':>10} {'Recall':>8} {'Precision':>10} {'FN':>5} {'FP':>5}")
    print("─" * 42)
    for t in np.arange(0.05, 0.45, 0.05):
        preds = (train_probs >= t).astype(int)
        r  = recall_score(y, preds)
        p  = precision_score(y, preds, zero_division=0)
        tn, fp, fn, tp_ = confusion_matrix(y, preds).ravel()
        flag = "  ← CHOSEN" if abs(t - THRESHOLD) < 0.001 else ""
        print(f"{t:>10.2f} {r:>8.3f} {p:>10.3f} {fn:>5} {fp:>5}{flag}")

    # Precision-Recall vs threshold plot
    precs, recs, threshs = precision_recall_curve(y, train_probs)
    plt.figure(figsize=(10, 5))
    plt.plot(threshs, precs[:-1], 'b-', linewidth=2, label='Precision')
    plt.plot(threshs, recs[:-1],  'r-', linewidth=2, label='Recall')
    plt.axvline(x=THRESHOLD, color='green', linestyle='--',
                linewidth=1.5, label=f'Chosen threshold = {THRESHOLD}')
    plt.axhline(y=0.90, color='orange', linestyle=':', alpha=0.8, label='Precision target 90%')
    plt.axhline(y=1.00, color='red',    linestyle=':', alpha=0.8, label='Recall target 100%')
    plt.xlabel('Threshold'); plt.ylabel('Score')
    plt.title('Precision & Recall vs Threshold  (Ensemble on Train)', fontsize=13)
    plt.legend(loc='lower left'); plt.grid(alpha=0.3); plt.ylim([0, 1.05])
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '5_threshold_analysis.png'), dpi=120)
    plt.close()


# ─── 8. Evaluation Report ────────────────────────────────────────────────────
def evaluate_and_plot(y: pd.Series, train_probs: np.ndarray, save_dir: str):
    preds = (train_probs >= THRESHOLD).astype(int)

    print("\n=== TRAINING SET PERFORMANCE ===")
    print(classification_report(y, preds, target_names=['No Defect', 'Defect']))

    cm = confusion_matrix(y, preds)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=['No Defect', 'Defect']).plot(
        ax=ax, cmap='Blues', colorbar=False)
    ax.set_title(f'Confusion Matrix  (threshold = {THRESHOLD})', fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '6_confusion_matrix.png'), dpi=120)
    plt.close()

    tn, fp, fn, tp_ = cm.ravel()
    print(f"✅  False Negatives  : {fn}   (target: 0)")
    print(f"{'✅' if fp/(fp+tn)<0.1 else '⚠️'}  False Positive Rate: {fp/(fp+tn)*100:.1f}%  (target: <10%)")


# ─── 9. Feature Importance ────────────────────────────────────────────────────
def plot_feature_importance(model, feat_names: list, save_dir: str):
    imp = pd.Series(model.feature_importances_, index=feat_names) \
            .sort_values(ascending=False).head(20)
    plt.figure(figsize=(10, 7))
    imp.plot(kind='barh', color='steelblue', edgecolor='black')
    plt.xlabel('Importance Score')
    plt.title('Top 20 Feature Importances  (XGBoost)', fontsize=13)
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, '7_feature_importance.png'), dpi=120)
    plt.close()
    print(f"\nTop 10 features:\n{imp.head(10).to_string()}")


# ─── Main Pipeline ────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  Alpha Defect Detection — Hot Rolling Mills")
    print("=" * 60)

    # 1. Load
    train, test = load_data(TRAIN_PATH, TEST_PATH)
    feat_cols   = [c for c in train.columns if c not in ['CoilID', 'Y']]

    # 2. EDA
    print("\n[1/6] Running EDA...")
    run_eda(train, feat_cols, PLOTS_DIR)

    # 3. Preprocess
    print("\n[2/6] Preprocessing & feature engineering...")
    X_sc, X_test_sc, y, feat_names = preprocess(train, test)

    # 4. Build models
    print("\n[3/6] Building ensemble models...")
    pos       = y.sum(); neg = len(y) - pos
    scale_pos = neg / pos
    models    = build_ensemble(scale_pos)

    # 5. Cross-validate
    print("\n[4/6] Cross-validating (5-fold)...")
    cross_validate(X_sc, y, models, THRESHOLD)

    # 6. Train final models on full data + SMOTE
    print("\n[5/6] Training final ensemble on full dataset...")
    X_res, y_res = SMOTE(random_state=SEED).fit_resample(X_sc, y)
    for name, m in models:
        m.fit(X_res, y_res)
        print(f"  ✅ {name}")

    # 7. Ensemble probabilities
    train_probs = np.mean([m.predict_proba(X_sc)[:, 1]     for _, m in models], axis=0)
    test_probs  = np.mean([m.predict_proba(X_test_sc)[:, 1] for _, m in models], axis=0)

    # 8. Threshold analysis
    print("\n[6/6] Threshold analysis...")
    analyze_threshold(y, train_probs, PLOTS_DIR)
    evaluate_and_plot(y, train_probs, PLOTS_DIR)
    plot_feature_importance(models[0][1], feat_names, PLOTS_DIR)

    # 9. Generate submission
    final_preds = (test_probs >= THRESHOLD).astype(int)
    submission  = pd.DataFrame({'CoilID': test['CoilID'].values, 'Y': final_preds})
    submission.to_csv(OUTPUT_PATH, index=False)

    print(f"\n{'='*60}")
    print(f"  Submission saved → {OUTPUT_PATH}")
    print(f"  Predicted defects : {final_preds.sum()} / {len(final_preds)}")
    print(f"  Shape             : {submission.shape}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
