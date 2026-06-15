import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import os

from load_data import load_raw_train
from encode_data import preprocess_and_encode
from model_saver import save_artifact


def train_xgboost():
    """
    Training pipeline for the XGBoost classifier.

    Changes from v1:
        - Data is now split BEFORE fitting. In v1 the model trained on
          the full dataset, so evaluation metrics were inflated
          (the model had already seen the test samples during training).
        - model_saver is used for artifact persistence (consistent with
          the rest of the codebase).
        - Feature importance chart is saved to evaluation/.

    Why XGBoost?
        Gradient boosted trees handle non-linear feature interactions
        and missing values natively. On tabular network-traffic data
        like NSL-KDD they typically outperform linear models.
    """
    print("=" * 50)
    print("  XGBoost Training Pipeline")
    print("=" * 50)

    # ── 1. Load data ──────────────────────────────────────
    print("\n[1/4] Loading dataset...")
    X, y = preprocess_and_encode(load_raw_train())
    print(f"      Samples: {X.shape[0]}  |  Features: {X.shape[1]}")

    # ── 2. Split ──────────────────────────────────────────
    # XGBoost does not require scaling, but we still split to get
    # honest evaluation metrics on unseen data.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"      Train: {X_train.shape[0]}  |  Test: {X_test.shape[0]}")

    # ── 3. Train ──────────────────────────────────────────
    print("\n[2/4] Training XGBoost classifier...")
    model = xgb.XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=6,
        eval_metric="logloss",
        random_state=42,
        tree_method="hist"   # efficient histogram-based algorithm
    )
    model.fit(X_train, y_train)

    # ── 4. Evaluate ───────────────────────────────────────
    print("\n[3/4] Evaluation on test set:")
    y_pred = model.predict(X_test)
    print(f"\n      Accuracy: {accuracy_score(y_test, y_pred):.4f}\n")
    print(classification_report(y_test, y_pred,
                                target_names=["Normal", "Attack"]))

    # ── 5. Save model ─────────────────────────────────────
    print("\n[4/4] Saving artifacts...")
    save_artifact(model, "xgboost_model.pkl")

    # Feature importance chart
    os.makedirs("evaluation", exist_ok=True)
    plt.figure(figsize=(12, 8))
    xgb.plot_importance(
        model,
        max_num_features=15,
        ax=plt.gca(),
        grid=False,
        importance_type="weight"
    )
    plt.title("Top 15 Network Features — XGBoost IDS")
    plt.tight_layout()
    plt.savefig("evaluation/feature_importance.png", dpi=300)
    plt.close()
    print("      Feature importance chart → evaluation/feature_importance.png")

    print("\n" + "=" * 50)
    print("  Training complete.")
    print("=" * 50)

    return model


if __name__ == "__main__":
    train_xgboost()
