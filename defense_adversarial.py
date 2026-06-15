# defense_adversarial.py
# -----------------------------------------------------------------------------
# Implements Adversarial Training as a defense against FGSM attacks.
#
# Concept:
#     Standard training only shows the model "clean" examples.
#     Adversarial training augments the training set with adversarial
#     examples (generated via FGSM), so the model learns to classify
#     correctly even when inputs are perturbed.
#
#     new_training_set = original_training_set + FGSM(original_training_set)
#
# This is one of the most widely-used defenses in adversarial ML
# literature (Goodfellow et al., 2015; Madry et al., 2018).
#
# This script:
#   1. Generates adversarial examples from the TRAINING set
#   2. Retrains Logistic Regression on (clean + adversarial) data
#   3. Evaluates the new model on the same FGSM attacks from attack_fgsm.py
#   4. Compares robustness: original model vs adversarially-trained model
#
# Run order:
#   1. python train_models.py
#   2. python attack_fgsm.py
#   3. python evaluate_robustness.py
#   4. python defense_adversarial.py   <- this file
# -----------------------------------------------------------------------------

import os
import joblib
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

from attack_fgsm import fgsm_gradient, fgsm_attack, EPSILONS


MODELS_DIR = "models"
DATA_DIR   = "data"
EVAL_DIR   = "evaluation"

# Epsilon used to GENERATE adversarial training examples.
# Using a mid-range value (not the largest) is standard practice -
# training on the strongest attack only can hurt clean accuracy too much.
TRAIN_EPSILON = 0.1


def load(filename: str, directory: str = MODELS_DIR):
    path = os.path.join(directory, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Not found: {path}\nRun previous steps first.")
    return joblib.load(path)


def save(obj, filename: str):
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = os.path.join(MODELS_DIR, filename)
    joblib.dump(obj, path)
    print(f"      Saved -> {path}")


# -- Adversarial training --------------------------------------------------------

def generate_adversarial_training_set(model_lr, scaler, X_train, y_train, epsilon):
    """
    Generates adversarial versions of the training set using FGSM,
    gradients computed from the ALREADY-TRAINED model.

    This is "single-step" adversarial training (as opposed to iterative
    methods like PGD). It is simpler and faster, suitable for linear
    models like Logistic Regression.

    Args:
        model_lr : original trained LogisticRegression
        scaler   : fitted StandardScaler
        X_train  : raw training features
        y_train  : training labels
        epsilon  : perturbation magnitude

    Returns:
        X_adv_scaled : adversarial examples in scaled space
    """
    X_train_scaled = scaler.transform(X_train)
    grad = fgsm_gradient(model_lr, X_train_scaled, y_train)
    X_adv_scaled = fgsm_attack(X_train_scaled, grad, epsilon)
    return X_adv_scaled


def train_robust_model(model_original, scaler, X_train, y_train, epsilon):
    """
    Retrains a Logistic Regression model on (clean + adversarial) data.

    Returns:
        New LogisticRegression model trained on the augmented dataset.
    """
    X_train_scaled = scaler.transform(X_train)
    X_adv_scaled   = generate_adversarial_training_set(
        model_original, scaler, X_train, y_train, epsilon
    )

    # Combine clean and adversarial examples
    X_combined = np.vstack([X_train_scaled, X_adv_scaled])
    y_combined = np.concatenate([y_train, y_train])

    print(f"      Original training set : {X_train_scaled.shape[0]} samples")
    print(f"      Augmented training set: {X_combined.shape[0]} samples "
          f"(clean + adversarial @ eps={epsilon})")

    model_robust = LogisticRegression(
        max_iter=2000,
        solver="lbfgs",
        class_weight="balanced",
        random_state=42
    )
    model_robust.fit(X_combined, y_combined)
    return model_robust


# -- Comparison ---------------------------------------------------------------

def compare_models(model_original, model_robust, scaler, X_test, y_test):
    """
    Compares the original and adversarially-trained models under FGSM
    attacks at multiple epsilon values.

    Returns:
        dict with epsilon, original_accuracy, robust_accuracy lists
    """
    X_scaled = scaler.transform(X_test)

    results = {"epsilon": [0.0], "original_accuracy": [], "robust_accuracy": []}

    # Baseline (clean data)
    results["original_accuracy"].append(
        accuracy_score(y_test, model_original.predict(X_scaled))
    )
    results["robust_accuracy"].append(
        accuracy_score(y_test, model_robust.predict(X_scaled))
    )

    print(f"\n{'Epsilon':>8} | {'Original Acc':>13} | {'Robust Acc':>11} | Improvement")
    print("-" * 52)
    print(f"{0.0:>8.2f} | {results['original_accuracy'][0]:>13.4f} | "
          f"{results['robust_accuracy'][0]:>11.4f} | "
          f"{(results['robust_accuracy'][0]-results['original_accuracy'][0])*100:+.1f}pp  (baseline)")

    # Gradients computed from the ORIGINAL model (consistent attack)
    grad = fgsm_gradient(model_original, X_scaled, y_test)

    for eps in EPSILONS:
        X_adv_scaled = fgsm_attack(X_scaled, grad, eps)

        acc_original = accuracy_score(y_test, model_original.predict(X_adv_scaled))
        acc_robust   = accuracy_score(y_test, model_robust.predict(X_adv_scaled))

        results["epsilon"].append(eps)
        results["original_accuracy"].append(acc_original)
        results["robust_accuracy"].append(acc_robust)

        improvement = (acc_robust - acc_original) * 100
        print(f"{eps:>8.2f} | {acc_original:>13.4f} | {acc_robust:>11.4f} | {improvement:+.1f}pp")

    return results


# -- Plot -----------------------------------------------------------------------

def plot_defense_comparison(results: dict, out_path: str):
    """
    Line chart comparing original vs adversarially-trained model
    accuracy across attack strengths.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    eps = results["epsilon"]
    ax.plot(eps, results["original_accuracy"], marker="o", color="darkorange",
            linewidth=2, label="Original Model (no defense)")
    ax.plot(eps, results["robust_accuracy"], marker="s", color="seagreen",
            linewidth=2, label="Adversarially-Trained Model")

    ax.set_xlabel("Epsilon (perturbation magnitude)", fontsize=10)
    ax.set_ylabel("Accuracy", fontsize=10)
    ax.set_title("Defense Effectiveness: Adversarial Training vs FGSM",
                 fontsize=13, fontweight="bold", pad=12)
    ax.set_ylim([0, 1.05])
    ax.legend(loc="lower left", fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()


# -- Main -------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("  Adversarial Training - Defense Pipeline")
    print("=" * 60)

    # 1. Load original model and data
    print("\n[1/4] Loading original model and data...")
    model_original = load("logistic_model.pkl")
    scaler         = load("scaler.pkl")

    X_train = np.load(os.path.join(DATA_DIR, "X_train.npy"))
    y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"))
    X_test  = np.load(os.path.join(DATA_DIR, "X_test.npy"))
    y_test  = np.load(os.path.join(DATA_DIR, "y_test.npy"))
    print(f"      Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

    # 2. Train robust model
    print(f"\n[2/4] Training adversarially-robust model (eps={TRAIN_EPSILON})...")
    model_robust = train_robust_model(
        model_original, scaler, X_train, y_train, TRAIN_EPSILON
    )

    # Sanity check: clean accuracy should remain similar
    X_test_scaled = scaler.transform(X_test)
    clean_acc_original = accuracy_score(y_test, model_original.predict(X_test_scaled))
    clean_acc_robust   = accuracy_score(y_test, model_robust.predict(X_test_scaled))
    print(f"\n      Clean accuracy - Original model : {clean_acc_original:.4f}")
    print(f"      Clean accuracy - Robust model   : {clean_acc_robust:.4f}")
    print(f"      (Robust model should have similar clean accuracy)")

    # 3. Compare under attack
    print("\n[3/4] Comparing robustness under FGSM attack...")
    results = compare_models(model_original, model_robust, scaler, X_test, y_test)

    # 4. Save model and plot
    print("\n[4/4] Saving robust model and comparison plot...")
    save(model_robust, "logistic_model_robust.pkl")

    os.makedirs(EVAL_DIR, exist_ok=True)
    out_path = os.path.join(EVAL_DIR, "defense_comparison.png")
    plot_defense_comparison(results, out_path)
    print(f"      Saved -> {out_path}")

    joblib.dump(results, os.path.join(DATA_DIR, "defense_results.pkl"))

    avg_improvement = np.mean(
        [r - o for r, o in zip(results["robust_accuracy"][1:],
                                results["original_accuracy"][1:])]
    ) * 100
    print(f"\n      Average accuracy improvement under attack: +{avg_improvement:.1f}pp")

    print("\n" + "=" * 60)
    print("  Done. Run run_pipeline.py to execute everything end-to-end.")
    print("=" * 60)


if __name__ == "__main__":
    main()
