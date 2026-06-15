# evaluate_robustness.py
# -----------------------------------------------------------------------------
# Generates visualizations comparing model robustness under FGSM attack.
#
# Produces:
#   1. Accuracy vs Epsilon line chart (LR white-box + XGBoost transfer)
#   2. Confusion matrices before/after attack (epsilon = max)
#   3. Summary table image
#
# Run order:
#   1. python train_models.py
#   2. python attack_fgsm.py
#   3. python evaluate_robustness.py   <- this file
#   4. python defense_adversarial.py
# -----------------------------------------------------------------------------

import os
import joblib
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import confusion_matrix, accuracy_score

from attack_fgsm import fgsm_gradient, fgsm_attack, EPSILONS


MODELS_DIR = "models"
DATA_DIR   = "data"
EVAL_DIR   = "evaluation"


def load(filename: str, directory: str = MODELS_DIR):
    path = os.path.join(directory, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Not found: {path}\nRun previous steps first.")
    return joblib.load(path)


# -- Plot 1: Accuracy vs Epsilon ------------------------------------------------

def plot_accuracy_vs_epsilon(ax, results: dict):
    """
    Line chart showing how accuracy degrades as the perturbation
    magnitude (epsilon) increases.

    Two lines:
        - Logistic Regression (white-box attack: gradient computed directly)
        - XGBoost (transferred attack: same perturbed inputs, different model)
    """
    eps = results["epsilon"]
    lr  = results["lr_accuracy"]
    xgb = results["xgb_accuracy"]

    ax.plot(eps, lr,  marker="o", color="steelblue",  linewidth=2,
            label="Logistic Regression (white-box)")
    ax.plot(eps, xgb, marker="s", color="darkorange", linewidth=2,
            label="XGBoost (transferred attack)")

    ax.set_xlabel("Epsilon (perturbation magnitude)", fontsize=10)
    ax.set_ylabel("Accuracy", fontsize=10)
    ax.set_title("Model Accuracy vs FGSM Attack Strength",
                 fontsize=12, fontweight="bold", pad=10)
    ax.set_ylim([0, 1.05])
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(True, alpha=0.3)


# -- Plot 2: Confusion matrices before/after -----------------------------------

def plot_confusion_pair(ax, cm, title, cmap):
    """Renders a single 2x2 confusion matrix with annotations."""
    im = ax.imshow(cm, interpolation="nearest", cmap=cmap)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=8)

    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]),
                    ha="center", va="center", fontsize=12,
                    color="white" if cm[i, j] > thresh else "black")

    ax.set_xlabel("Predicted", fontsize=9)
    ax.set_ylabel("True", fontsize=9)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Normal", "Attack"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Normal", "Attack"])
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


# -- Plot 3: Summary table -------------------------------------------------------

def plot_summary_table(ax, results: dict):
    """Renders a table of accuracy values at each epsilon for both models."""
    ax.axis("off")

    cols = ["Epsilon", "LR Accuracy", "XGB Accuracy", "LR Drop", "XGB Drop"]
    rows = []
    base_lr  = results["lr_accuracy"][0]
    base_xgb = results["xgb_accuracy"][0]

    for i, eps in enumerate(results["epsilon"]):
        lr_acc  = results["lr_accuracy"][i]
        xgb_acc = results["xgb_accuracy"][i]
        rows.append([
            f"{eps:.2f}",
            f"{lr_acc:.4f}",
            f"{xgb_acc:.4f}",
            f"-{(base_lr - lr_acc)*100:.1f}pp",
            f"-{(base_xgb - xgb_acc)*100:.1f}pp"
        ])

    tbl = ax.table(cellText=rows, colLabels=cols,
                   cellLoc="center", loc="center",
                   bbox=[0, 0.1, 1, 0.85])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)

    # Set explicit column widths so headers don't overlap.
    # Epsilon and accuracy columns are narrow; drop columns need more room.
    col_widths = [0.14, 0.18, 0.18, 0.18, 0.18]
    for row_idx in range(len(rows) + 1):  # +1 for header row
        for col_idx, width in enumerate(col_widths):
            tbl[row_idx, col_idx].set_width(width)

    for j in range(len(cols)):
        tbl[0, j].set_facecolor("#2c3e50")
        tbl[0, j].set_text_props(color="white", fontweight="bold")
        tbl[0, j].set_height(0.12)

    ax.set_title("Accuracy Degradation Summary",
                 fontsize=12, fontweight="bold", pad=20)


# -- Main -----------------------------------------------------------------------

def main():
    print("=" * 60)
    print("  Robustness Evaluation - Generating Plots")
    print("=" * 60)

    # 1. Load everything
    print("\n[1/4] Loading models, data, and attack results...")
    model_lr  = load("logistic_model.pkl")
    model_xgb = load("xgboost_model.pkl")
    scaler    = load("scaler.pkl")

    X_test = np.load(os.path.join(DATA_DIR, "X_test.npy"))
    y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"))

    results_path = os.path.join(DATA_DIR, "fgsm_results.pkl")
    if not os.path.exists(results_path):
        raise FileNotFoundError(
            f"{results_path} not found. Run attack_fgsm.py first."
        )
    results = joblib.load(results_path)
    print("      OK")

    # 2. Recompute confusion matrices: baseline vs max-epsilon attack
    print("\n[2/4] Computing confusion matrices (baseline vs attacked)...")
    X_scaled = scaler.transform(X_test)
    grad     = fgsm_gradient(model_lr, X_scaled, y_test)
    eps_max  = EPSILONS[-1]

    X_adv_scaled = fgsm_attack(X_scaled, grad, eps_max)
    X_adv_raw    = scaler.inverse_transform(X_adv_scaled)

    # XGBoost: baseline vs attacked (transferred perturbation)
    cm_xgb_base = confusion_matrix(y_test, model_xgb.predict(X_test))
    cm_xgb_adv  = confusion_matrix(y_test, model_xgb.predict(X_adv_raw))

    print(f"      Baseline XGB accuracy : {accuracy_score(y_test, model_xgb.predict(X_test)):.4f}")
    print(f"      Attacked XGB accuracy : {accuracy_score(y_test, model_xgb.predict(X_adv_raw)):.4f}")
    print(f"      (epsilon = {eps_max})")

    # 3. Build figure
    print("\n[3/4] Generating figure...")
    fig = plt.figure(figsize=(18, 10))
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    # Top row: accuracy-vs-epsilon (wide) + summary table
    ax_line  = fig.add_subplot(gs[0, :2])
    ax_table = fig.add_subplot(gs[0, 2])
    plot_accuracy_vs_epsilon(ax_line, results)
    plot_summary_table(ax_table, results)

    # Bottom row: XGBoost confusion matrices before/after
    ax_cm1 = fig.add_subplot(gs[1, 0])
    ax_cm2 = fig.add_subplot(gs[1, 1])
    plot_confusion_pair(ax_cm1, cm_xgb_base,
                        f"XGBoost - Before Attack (eps=0)", cmap="Greens")
    plot_confusion_pair(ax_cm2, cm_xgb_adv,
                        f"XGBoost - After Attack (eps={eps_max})", cmap="Reds")

    # Bottom-right: text summary
    ax_text = fig.add_subplot(gs[1, 2])
    ax_text.axis("off")
    drop_xgb = (results["xgb_accuracy"][0] - results["xgb_accuracy"][-1]) * 100
    drop_lr  = (results["lr_accuracy"][0]  - results["lr_accuracy"][-1])  * 100
    summary_text = (
        f"Attack Method: FGSM\n"
        f"Gradient source: Logistic Regression\n"
        f"Max epsilon: {eps_max}\n\n"
        f"Logistic Regression:\n"
        f"  {results['lr_accuracy'][0]*100:.1f}% -> "
        f"{results['lr_accuracy'][-1]*100:.1f}%\n"
        f"  (-{drop_lr:.1f} pp)\n\n"
        f"XGBoost (transferred):\n"
        f"  {results['xgb_accuracy'][0]*100:.1f}% -> "
        f"{results['xgb_accuracy'][-1]*100:.1f}%\n"
        f"  (-{drop_xgb:.1f} pp)"
    )
    ax_text.text(0.05, 0.95, summary_text, transform=ax_text.transAxes,
                 fontsize=11, verticalalignment="top", fontfamily="monospace",
                 bbox=dict(boxstyle="round", facecolor="#f0f0f0", alpha=0.8))

    fig.suptitle("FGSM Adversarial Attack - Robustness Evaluation",
                 fontsize=16, fontweight="bold", y=0.98)

    # 4. Save
    os.makedirs(EVAL_DIR, exist_ok=True)
    out_path = os.path.join(EVAL_DIR, "robustness_evaluation.png")
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"\n[4/4] Saved -> {out_path}")

    print("\n" + "=" * 60)
    print("  Done. Run defense_adversarial.py next.")
    print("=" * 60)


if __name__ == "__main__":
    main()