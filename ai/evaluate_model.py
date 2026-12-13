"""Evaluate the trained Tactical Radar Decision Tree on the synthetic test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.features import CLASS_NAMES, FEATURE_NAMES  # noqa: E402

DEFAULT_MODEL_DIR = REPO_ROOT / "ai" / "model"
DEFAULT_REPORTS_DIR = REPO_ROOT / "reports"


def save_confusion_matrix_plot(cm: np.ndarray, output_path: Path) -> None:
    """Render and save a clean confusion matrix visualization."""
    fig, ax = plt.subplots(figsize=(8, 6.5), dpi=150)
    fig.patch.set_facecolor("#0b1310")
    ax.set_facecolor("#0f1a15")

    im = ax.imshow(cm, interpolation="nearest", cmap="Greens")
    cbar = ax.figure.colorbar(im, ax=ax)
    cbar.ax.tick_params(colors="#b8e6c8")

    ax.set(
        xticks=np.arange(len(CLASS_NAMES)),
        yticks=np.arange(len(CLASS_NAMES)),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ylabel="Synthetic Ground Truth",
        xlabel="Predicted Class",
        title="Tactical Radar AI Confusion Matrix (Synthetic Test Split)",
    )
    ax.title.set_color("#8fffa8")
    ax.xaxis.label.set_color("#b8e6c8")
    ax.yaxis.label.set_color("#b8e6c8")
    ax.tick_params(axis="x", colors="#d4f7df", rotation=22)
    ax.tick_params(axis="y", colors="#d4f7df")

    thresh = cm.max() / 2.0 if cm.size else 0.0
    row_sums = cm.sum(axis=1, keepdims=True)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            pct = (100.0 * cm[i, j] / row_sums[i, 0]) if row_sums[i, 0] > 0 else 0.0
            color = "#08120c" if cm[i, j] > thresh else "#e6fff0"
            ax.text(
                j,
                i,
                f"{cm[i, j]}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=9,
                fontweight="bold",
            )

    fig.text(
        0.5,
        0.01,
        "Note: Metrics measure performance on synthetic rule-generated data only.",
        ha="center",
        fontsize=8,
        color="#92b8a0",
    )
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def evaluate_model(
    model_dir: Path = DEFAULT_MODEL_DIR,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
) -> dict:
    """Evaluate model on held-out synthetic test split and write report artifacts."""
    model_path = model_dir / "decision_tree.joblib"
    config_path = model_dir / "training_config.json"
    test_path = model_dir / "test_split.csv"

    if not model_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            "Model or test split missing. Run `python ai/train_model.py` first."
        )

    clf = joblib.load(model_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    df_test = pd.read_csv(test_path)

    X_test = df_test[list(FEATURE_NAMES)]
    y_true = df_test["label_id"].astype(int).to_numpy()
    y_pred = clf.predict(X_test)

    acc = float(accuracy_score(y_true, y_pred))
    prec_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    prec_weighted = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    rec_weighted = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1_weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    cls_report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES))),
        target_names=list(CLASS_NAMES),
        digits=4,
        zero_division=0,
    )

    reports_dir.mkdir(parents=True, exist_ok=True)
    cm_path = reports_dir / "confusion_matrix.png"
    save_confusion_matrix_plot(cm, cm_path)

    report_lines = [
        "========================================================================",
        "TACTICAL RADAR AI MODEL - SYNTHETIC EVALUATION REPORT",
        "========================================================================",
        "IMPORTANT DISCLAIMER:",
        "These metrics measure performance exclusively on a synthetic dataset",
        "generated from simulation rules. They do NOT establish real-world",
        "sensor accuracy or physical field performance.",
        "",
        f"Model Type        : {config['model_type']} (criterion={config['criterion']})",
        f"Max Depth Config  : {config['max_depth']} (actual depth={config['actual_tree_depth']}, leaves={config['num_leaves']})",
        f"Random Seed       : {config['random_seed']}",
        f"Total Dataset     : {config['total_records']} records",
        f"Test Split Size   : {len(df_test)} records (15% stratified hold-out)",
        f"Val Accuracy      : {config['validation_accuracy_synthetic']:.4f}",
        "",
        "OVERALL TEST METRICS (SYNTHETIC DATA)",
        "------------------------------------------------------------------------",
        f"Accuracy          : {acc:.4f}",
        f"Precision (Macro) : {prec_macro:.4f}   | Precision (Weighted): {prec_weighted:.4f}",
        f"Recall    (Macro) : {rec_macro:.4f}   | Recall    (Weighted): {rec_weighted:.4f}",
        f"F1-Score  (Macro) : {f1_macro:.4f}   | F1-Score  (Weighted): {f1_weighted:.4f}",
        "",
        "PER-CLASS CLASSIFICATION REPORT",
        "------------------------------------------------------------------------",
        cls_report.strip(),
        "",
        "CONFUSION MATRIX (rows=true, cols=predicted)",
        "------------------------------------------------------------------------",
        f"Classes: {', '.join(CLASS_NAMES)}",
        np.array2string(cm, separator=", "),
        "========================================================================",
    ]
    report_text = "\n".join(report_lines) + "\n"

    report_path = reports_dir / "evaluation_report.txt"
    report_path.write_text(report_text, encoding="utf-8")

    return {
        "accuracy": acc,
        "precision_macro": prec_macro,
        "recall_macro": rec_macro,
        "f1_macro": f1_macro,
        "report_path": str(report_path),
        "confusion_matrix_path": str(cm_path),
        "report_text": report_text,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Tactical Radar Decision Tree model.")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    args = parser.parse_args()

    results = evaluate_model(model_dir=args.model_dir, reports_dir=args.reports_dir)
    print(results["report_text"])
    print(f"Saved evaluation report -> {results['report_path']}")
    print(f"Saved confusion matrix  -> {results['confusion_matrix_path']}")


if __name__ == "__main__":
    main()
