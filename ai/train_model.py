"""Train a DecisionTreeClassifier on the synthetic Tactical Radar dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ai.features import CLASS_NAMES, FEATURE_NAMES  # noqa: E402

DEFAULT_DATA_PATH = REPO_ROOT / "data" / "sensor_data.csv"
DEFAULT_MODEL_DIR = REPO_ROOT / "ai" / "model"
DEFAULT_SEED = 42
DEFAULT_MAX_DEPTH = 6
DEFAULT_MIN_SAMPLES_LEAF = 10


def train_model(
    data_path: Path = DEFAULT_DATA_PATH,
    model_dir: Path = DEFAULT_MODEL_DIR,
    seed: int = DEFAULT_SEED,
    max_depth: int = DEFAULT_MAX_DEPTH,
    min_samples_leaf: int = DEFAULT_MIN_SAMPLES_LEAF,
) -> dict:
    """Train the Decision Tree model with train/validation/test splits."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {data_path}. Run `python ai/generate_dataset.py` first."
        )

    df = pd.read_csv(data_path)
    X = df[list(FEATURE_NAMES)]
    y = df["label_id"].astype(int)

    # 70% train, 15% validation, 15% test (stratified).
    X_train, X_temp, y_train, y_temp, df_train, df_temp = train_test_split(
        X,
        y,
        df,
        test_size=0.30,
        random_state=seed,
        stratify=y,
    )
    X_val, X_test, y_val, y_test, df_val, df_test = train_test_split(
        X_temp,
        y_temp,
        df_temp,
        test_size=0.50,
        random_state=seed,
        stratify=y_temp,
    )

    clf = DecisionTreeClassifier(
        criterion="gini",
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=seed,
    )
    clf.fit(X_train, y_train)

    train_acc = float(accuracy_score(y_train, clf.predict(X_train)))
    val_acc = float(accuracy_score(y_val, clf.predict(X_val)))

    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "decision_tree.joblib"
    joblib.dump(clf, model_path)

    df_val.to_csv(model_dir / "val_split.csv", index=False)
    df_test.to_csv(model_dir / "test_split.csv", index=False)

    config = {
        "model_type": "DecisionTreeClassifier",
        "criterion": "gini",
        "max_depth": max_depth,
        "min_samples_leaf": min_samples_leaf,
        "actual_tree_depth": int(clf.get_depth()),
        "num_leaves": int(clf.get_n_leaves()),
        "random_seed": seed,
        "dataset_path": str(data_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "total_records": int(len(df)),
        "split_sizes": {
            "train": int(len(df_train)),
            "validation": int(len(df_val)),
            "test": int(len(df_test)),
        },
        "feature_names": list(FEATURE_NAMES),
        "class_names": list(CLASS_NAMES),
        "train_accuracy_synthetic": round(train_acc, 6),
        "validation_accuracy_synthetic": round(val_acc, 6),
        "disclaimer": (
            "Model trained and validated exclusively on synthetic rule-generated sensor data. "
            "Synthetic metrics do not establish real-world physical accuracy."
        ),
    }

    config_path = model_dir / "training_config.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Tactical Radar Decision Tree model.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-depth", type=int, default=DEFAULT_MAX_DEPTH)
    parser.add_argument("--min-samples-leaf", type=int, default=DEFAULT_MIN_SAMPLES_LEAF)
    args = parser.parse_args()

    config = train_model(
        data_path=args.data,
        model_dir=args.model_dir,
        seed=args.seed,
        max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
    )
    print("Training complete:")
    print(f"  Tree depth: {config['actual_tree_depth']}, Leaves: {config['num_leaves']}")
    print(f"  Train records: {config['split_sizes']['train']}")
    print(f"  Validation records: {config['split_sizes']['validation']}")
    print(f"  Test records: {config['split_sizes']['test']}")
    print(f"  Train accuracy (synthetic): {config['train_accuracy_synthetic']:.4f}")
    print(f"  Validation accuracy (synthetic): {config['validation_accuracy_synthetic']:.4f}")
    print(f"  Saved model & config -> {args.model_dir}")


if __name__ == "__main__":
    main()
