# run_pipeline.py
# -----------------------------------------------------------------------------
# Runs the entire Adversarial IDS pipeline end-to-end, in order:
#
#   1. train_models.py        - trains LR and XGBoost on NSL-KDD
#   2. attack_fgsm.py          - runs FGSM attack at multiple epsilons
#   3. evaluate_robustness.py  - generates robustness comparison plots
#   4. defense_adversarial.py  - trains and evaluates the defended model
#
# Usage:
#   python run_pipeline.py
#
# Each step is run as a subprocess so that any errors are reported clearly
# with the exact stage that failed.
# -----------------------------------------------------------------------------

import subprocess
import sys


STEPS = [
    ("Training models",          "train_models.py"),
    ("Running FGSM attack",       "attack_fgsm.py"),
    ("Evaluating robustness",     "evaluate_robustness.py"),
    ("Training defended model",   "defense_adversarial.py"),
]


def run_step(title: str, script: str) -> bool:
    """
    Runs a single pipeline script as a subprocess.

    Returns:
        True if the script exited successfully, False otherwise.
    """
    print("\n" + "=" * 60)
    print(f"  STEP: {title}  ({script})")
    print("=" * 60)

    result = subprocess.run([sys.executable, script])

    if result.returncode != 0:
        print(f"\n[FAILED] {script} exited with code {result.returncode}")
        return False
    return True


def main():
    print("#" * 60)
    print("#  ADVERSARIAL IDS - FULL PIPELINE")
    print("#" * 60)

    for title, script in STEPS:
        success = run_step(title, script)
        if not success:
            print("\nPipeline stopped due to an error.")
            print(f"Fix the issue in '{script}' and re-run this script,")
            print("or run the remaining steps individually.")
            sys.exit(1)

    print("\n" + "#" * 60)
    print("#  PIPELINE COMPLETE")
    print("#" * 60)
    print("\nGenerated files:")
    print("  models/logistic_model.pkl")
    print("  models/xgboost_model.pkl")
    print("  models/scaler.pkl")
    print("  models/logistic_model_robust.pkl")
    print("  evaluation/robustness_evaluation.png")
    print("  evaluation/defense_comparison.png")
    


if __name__ == "__main__":
    main()
