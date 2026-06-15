# attack_fgsm.py
# ─────────────────────────────────────────────────────────────────────────────
# Implements FGSM (Fast Gradient Sign Method) adversarial attack against
# the Logistic Regression model, then tests transferability to XGBoost.
#
# FGSM formula:
#     x_adv = x + epsilon * sign(grad_x Loss(model, x, y))
#
# For Logistic Regression with sigmoid output, the gradient of the
# binary cross-entropy loss w.r.t. input x has a closed-form expression:
#
#     grad_x Loss = (sigmoid(w·x + b) - y) * w
#
# where w is the weight vector. This lets us compute FGSM WITHOUT
# needing a deep learning framework (no PyTorch/TensorFlow required).
#
# XGBoost has no such gradient w.r.t. input — it is a tree ensemble.
# So we test TRANSFERABILITY: do perturbations crafted for LR also
# fool XGBoost? This is a well-studied phenomenon in adversarial ML.
#
# Run order:
#   1. python train_models.py
#   2. python attack_fgsm.py        ← this file
#   3. python evaluate_robustness.py
#   4. python defense_adversarial.py
# ─────────────────────────────────────────────────────────────────────────────

import os
import joblib
import numpy as np

from sklearn.metrics import accuracy_score


# ── Constants ─────────────────────────────────────────────────────────────────

MODELS_DIR   = "models"
DATA_DIR     = "data"
EPSILONS     = [0.01, 0.05, 0.1, 0.3, 0.5]


# ── Helpers ───────────────────────────────────────────────────────────────────

def load(filename: str):
    path = os.path.join(MODELS_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Artifact not found: {path}\n"
            f"Run train_models.py first."
        )
    return joblib.load(path)


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    return np.where(z >= 0,
                    1 / (1 + np.exp(-z)),
                    np.exp(z) / (1 + np.exp(z)))


# ── FGSM core ─────────────────────────────────────────────────────────────────

def fgsm_gradient(model_lr, X_scaled: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Computes the gradient of binary cross-entropy loss w.r.t. input,
    for a scikit-learn LogisticRegression model.

    Derivation:
        Loss(x) = -[y*log(p) + (1-y)*log(1-p)]   where p = sigmoid(w·x + b)
        dLoss/dx = (p - y) * w

    Args:
        model_lr : trained LogisticRegression
        X_scaled : scaled input features, shape (n_samples, n_features)
        y        : true labels, shape (n_samples,)

    Returns:
        Gradient array, same shape as X_scaled.
    """
    w = model_lr.coef_[0]                      # shape (n_features,)
    z = X_scaled @ w + model_lr.intercept_[0]   # linear combination
    p = sigmoid(z)                              # predicted probability

    # (p - y) is the error term; outer product with w gives per-sample gradient
    error = (p - y).reshape(-1, 1)              # shape (n_samples, 1)
    grad  = error * w.reshape(1, -1)            # shape (n_samples, n_features)
    return grad


def fgsm_attack(X_scaled: np.ndarray, grad: np.ndarray, epsilon: float) -> np.ndarray:
    """
    Applies the FGSM perturbation.

    x_adv = x + epsilon * sign(grad)

    Args:
        X_scaled : original scaled features
        grad     : gradient from fgsm_gradient()
        epsilon  : perturbation magnitude

    Returns:
        Adversarial examples, same shape as X_scaled.
    """
    return X_scaled + epsilon * np.sign(grad)


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate_attack(model_lr, model_xgb, scaler,
                    X_test: np.ndarray, y_test: np.ndarray):
    """
    Runs FGSM at multiple epsilon values and measures accuracy drop
    for both the white-box model (LR) and the transfer target (XGBoost).

    Returns:
        dict: {
            'epsilon'      : list of epsilon values (including 0.0 baseline),
            'lr_accuracy'  : LR accuracy at each epsilon,
            'xgb_accuracy' : XGBoost accuracy at each epsilon (transferred attack)
        }
    """
    X_scaled = scaler.transform(X_test)

    results = {"epsilon": [0.0], "lr_accuracy": [], "xgb_accuracy": []}

    # Baseline (epsilon = 0, i.e. unperturbed)
    lr_pred_base  = model_lr.predict(X_scaled)
    xgb_pred_base = model_xgb.predict(X_test)
    results["lr_accuracy"].append(accuracy_score(y_test, lr_pred_base))
    results["xgb_accuracy"].append(accuracy_score(y_test, xgb_pred_base))

    print(f"\n{'Epsilon':>8} | {'LR Accuracy':>12} | {'XGB Accuracy':>13} (transferred)")
    print("-" * 42)
    print(f"{0.0:>8.2f} | {results['lr_accuracy'][0]:>12.4f} | {results['xgb_accuracy'][0]:>13.4f}  (baseline)")

    # Compute gradient once (depends only on original X, not epsilon)
    grad = fgsm_gradient(model_lr, X_scaled, y_test)

    for eps in EPSILONS:
        X_adv_scaled = fgsm_attack(X_scaled, grad, eps)

        # LR evaluated in scaled space
        lr_pred_adv = model_lr.predict(X_adv_scaled)
        lr_acc = accuracy_score(y_test, lr_pred_adv)

        # XGBoost expects RAW (unscaled) features.
        # Convert adversarial examples back to raw scale via inverse_transform
        # so XGBoost sees perturbations in the same units it was trained on.
        X_adv_raw = scaler.inverse_transform(X_adv_scaled)
        xgb_pred_adv = model_xgb.predict(X_adv_raw)
        xgb_acc = accuracy_score(y_test, xgb_pred_adv)

        results["epsilon"].append(eps)
        results["lr_accuracy"].append(lr_acc)
        results["xgb_accuracy"].append(xgb_acc)

        print(f"{eps:>8.2f} | {lr_acc:>12.4f} | {xgb_acc:>13.4f}")

    return results


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  FGSM Adversarial Attack — IDS Robustness Test")
    print("=" * 60)

    # 1. Load models and data
    print("\n[1/3] Loading models and test data...")
    model_lr  = load("logistic_model.pkl")
    model_xgb = load("xgboost_model.pkl")
    scaler    = load("scaler.pkl")

    X_test = np.load(os.path.join(DATA_DIR, "X_test.npy"))
    y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"))
    print(f"      Test set: {X_test.shape[0]} samples, {X_test.shape[1]} features")

    # 2. Run attack at multiple epsilons
    print("\n[2/3] Running FGSM at multiple perturbation strengths...")
    print("      (LR = white-box attack | XGB = transferred attack)")
    results = evaluate_attack(model_lr, model_xgb, scaler, X_test, y_test)

    # 3. Save results for evaluate_robustness.py
    print("\n[3/3] Saving results...")
    os.makedirs(DATA_DIR, exist_ok=True)
    joblib.dump(results, os.path.join(DATA_DIR, "fgsm_results.pkl"))
    print(f"      Saved -> {DATA_DIR}/fgsm_results.pkl")

    # Quick summary
    lr_drop  = results["lr_accuracy"][0]  - results["lr_accuracy"][-1]
    xgb_drop = results["xgb_accuracy"][0] - results["xgb_accuracy"][-1]
    print(f"\n      LR  accuracy drop  (eps=0 -> eps={EPSILONS[-1]}): {lr_drop*100:.1f} pp")
    print(f"      XGB accuracy drop  (eps=0 -> eps={EPSILONS[-1]}): {xgb_drop*100:.1f} pp")

    print("\n" + "=" * 60)
    print("  Done. Run evaluate_robustness.py next.")
    print("=" * 60)


if __name__ == "__main__":
    main()
