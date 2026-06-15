# train_models.py
# ─────────────────────────────────────────────────────────────────────────────
# Trains both classifiers (Logistic Regression + XGBoost) on NSL-KDD data
# and saves all artifacts to models/.
#
# This file is the entry point for the Adversarial IDS project.
# All other modules (attack, defense, evaluation) load from models/.
#
# Run order:
#   1. python train_models.py       ← this file
#   2. python attack_fgsm.py
#   3. python evaluate_robustness.py
#   4. python defense_adversarial.py
# ─────────────────────────────────────────────────────────────────────────────

import os
import joblib
import numpy as np
import matplotlib.pyplot as plt
import xgboost as xgb

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Reused from the original IDS project
from load_data import load_raw_train
from encode_data import preprocess_and_encode, NUMERIC_FEATURES


# ── Constants ─────────────────────────────────────────────────────────────────

MODELS_DIR    = "models"
DATA_DIR      = "data"
TEST_SIZE     = 0.2
RANDOM_STATE  = 42


# ── Helpers ───────────────────────────────────────────────────────────────────

def save(obj, filename: str):
    """Saves any object to models/ using joblib."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = os.path.join(MODELS_DIR, filename)
    joblib.dump(obj, path)
    print(f"      Saved -> {path}")


def load(filename: str):
    """Loads an object from models/."""
    path = os.path.join(MODELS_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Artifact not found: {path}")
    return joblib.load(path)


# ── Training pipelines ────────────────────────────────────────────────────────

def train_logistic_regression(X_train, X_test, y_train, y_test, scaler):
    """
    Trains a Logistic Regression model on scaled features.

    Why scaling?
        LR uses gradient-based optimization. Without scaling, features
        like src_bytes (0–1e9) dominate over serror_rate (0–1), causing
        slow convergence and biased decision boundaries.

    Returns:
        Trained LogisticRegression model.
    """
    print("\n[LR] Training Logistic Regression...")
    X_train_np = X_train.values if hasattr(X_train, "values") else X_train
    X_test_np  = X_test.values  if hasattr(X_test, "values")  else X_test
    X_train_scaled = scaler.transform(X_train_np)
    X_test_scaled  = scaler.transform(X_test_np)

    model = LogisticRegression(
        max_iter=2000,
        solver="lbfgs",
        class_weight="balanced",
        random_state=RANDOM_STATE
    )
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    print(f"[LR] Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(classification_report(y_test, y_pred,
                                target_names=["Normal", "Attack"]))
    return model


def train_xgboost(X_train, X_test, y_train, y_test):
    """
    Trains an XGBoost classifier on raw (unscaled) features.

    Why no scaling?
        Tree-based models split on feature thresholds, not distances.
        Scaling does not affect split quality, so it is unnecessary.

    Returns:
        Trained XGBClassifier model.
    """
    print("\n[XGB] Training XGBoost...")
    X_train = X_train.values if hasattr(X_train, "values") else X_train
    X_test  = X_test.values  if hasattr(X_test, "values")  else X_test
    model = xgb.XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=6,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        tree_method="hist"
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print(f"[XGB] Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(classification_report(y_test, y_pred,
                                target_names=["Normal", "Attack"]))
    return model


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 55)
    print("  Adversarial IDS — Model Training")
    print("=" * 55)

    # 1. Load and encode data
    print("\n[1/5] Loading NSL-KDD dataset...")
    raw_df = load_raw_train()
    X, y   = preprocess_and_encode(raw_df)
    print(f"      Samples: {X.shape[0]}  |  Features: {X.shape[1]}")
    print(f"      Attack rate: {y.mean()*100:.1f}%")

    # 2. Train/test split
    # random_state=42 is used consistently across ALL files in this project.
    # This guarantees that attack, defense, and evaluation modules all
    # see the exact same test set.
    print("\n[2/5] Splitting data (80/20 stratified)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )
    print(f"      Train: {X_train.shape[0]}  |  Test: {X_test.shape[0]}")

    # 3. Fit scaler on training data only
    # IMPORTANT: scaler is fitted ONLY on X_train.
    # Fitting on the full dataset would leak test distribution info
    # into the scaler, inflating evaluation metrics (data leakage).
    print("\n[3/5] Fitting StandardScaler on training data only...")
    # Convert to numpy arrays before fitting to avoid sklearn's
    # "feature names" warning when later calling .transform() on
    # plain numpy arrays (in attack_fgsm.py, defense_adversarial.py, etc.)
    X_train_np = X_train.values if hasattr(X_train, "values") else X_train
    scaler = StandardScaler()
    scaler.fit(X_train_np)

    # 4. Train both models
    print("\n[4/5] Training models...")
    model_lr  = train_logistic_regression(X_train, X_test, y_train, y_test, scaler)
    model_xgb = train_xgboost(X_train, X_test, y_train, y_test)

    # 5. Save all artifacts
    # Other modules import these files — do not rename them.
    print("\n[5/5] Saving artifacts...")
    save(model_lr,  "logistic_model.pkl")
    save(model_xgb, "xgboost_model.pkl")
    save(scaler,    "scaler.pkl")

    # Save test set so attack/defense modules use the exact same split
    os.makedirs(DATA_DIR, exist_ok=True)
    np.save(os.path.join(DATA_DIR, "X_test.npy"),  X_test.values)
    np.save(os.path.join(DATA_DIR, "y_test.npy"),  y_test.values)
    np.save(os.path.join(DATA_DIR, "X_train.npy"), X_train.values)
    np.save(os.path.join(DATA_DIR, "y_train.npy"), y_train.values)
    print(f"      Test set  saved -> data/X_test.npy  ({X_test.shape[0]} samples)")
    print(f"      Train set saved -> data/X_train.npy ({X_train.shape[0]} samples)")

    print("\n" + "=" * 55)
    print("  Training complete. Run attack_fgsm.py next.")
    print("=" * 55)


if __name__ == "__main__":
    main()
