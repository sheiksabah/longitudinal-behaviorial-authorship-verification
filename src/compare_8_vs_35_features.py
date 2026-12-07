
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


# --------------------------------------------------
# PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

POE_FILE = ROOT / "data/processed/poe_features_35.csv"
HUMAN_FILE = ROOT / "data/processed/other_human_features_35.csv"
AI_FILE = ROOT / "data/longitudinal/metadata/longitudinal_features_35.csv"

OUTPUT_FILE = ROOT / "results/feature_set_comparison_8_vs_35.csv"


# --------------------------------------------------
# FEATURE DEFINITIONS
# --------------------------------------------------

BASELINE_FEATURES = [
    "average_sentence_length",
    "sentence_length_std",
    "type_token_ratio",
    "average_word_length",
    "word_length_std",
    "pronoun_frequency_per_1000_words",
    "comma_frequency_per_1000_words",
    "semicolon_frequency_per_1000_words"
]


def load_datasets():
    poe = pd.read_csv(POE_FILE)
    human = pd.read_csv(HUMAN_FILE)
    ai = pd.read_csv(AI_FILE)

    # Identify all 35 features from the Poe dataset.
    all_features = [
        column for column in poe.columns
        if column not in ["story", "chunk", "word_count"]
    ]

    if len(all_features) != 35:
        raise ValueError(
            f"Expected 35 Poe features, found {len(all_features)}"
        )

    if not set(BASELINE_FEATURES).issubset(all_features):
        raise ValueError("Some baseline features are missing.")

    # Verify identical feature sets across datasets.
    for name, dataset in [
        ("Other human", human),
        ("AI-generated", ai)
    ]:
        missing = set(all_features) - set(dataset.columns)

        if missing:
            raise ValueError(
                f"{name} dataset is missing features: {sorted(missing)}"
            )

    print("DATASETS LOADED")
    print("----------------")
    print("Poe samples:", len(poe))
    print("Other-human samples:", len(human))
    print("AI samples:", len(ai))
    print("Baseline features:", len(BASELINE_FEATURES))
    print("Expanded features:", len(all_features))

    return poe, human, ai, all_features


# --------------------------------------------------
# PREPARE CLASSIFICATION DATA
# --------------------------------------------------

def prepare_comparison(poe, comparison, comparison_type, features):
    poe_data = poe.copy()
    comparison_data = comparison.copy()

    poe_data["label"] = 1
    comparison_data["label"] = 0

    # Group chunks from the same Poe story together.
    poe_data["group"] = (
        "poe_" + poe_data["story"].astype(str)
    )

    if comparison_type == "human":
        # Group chunks from the same comparison source file.
        comparison_data["group"] = (
            "human_"
            + comparison_data["comparison_author"].astype(str)
            + "_"
            + comparison_data["source_file"].astype(str)
        )

    elif comparison_type == "ai":
        # Each AI story remains in one fold.
        comparison_data["group"] = (
            "ai_" + comparison_data["filename"].astype(str)
        )

    combined = pd.concat(
        [poe_data, comparison_data],
        ignore_index=True
    )

    X = combined[features].apply(
        pd.to_numeric,
        errors="raise"
    )

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Feature dataset contains NaN or infinite values.")

    y = combined["label"].to_numpy()
    groups = combined["group"].to_numpy()

    return X, y, groups


# --------------------------------------------------
# MODELS
# --------------------------------------------------

def get_models():
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
                random_state=42
            )
        ),

        "SVM": make_pipeline(
            StandardScaler(),
            SVC(
                kernel="rbf",
                class_weight="balanced"
            )
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
    }


# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

def evaluate_models(X, y, groups, experiment_name, feature_name):
    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    results = []

    for model_name, model in get_models().items():

        fold_metrics = []

        for train_index, test_index in splitter.split(
            X, y, groups
        ):
            X_train = X.iloc[train_index]
            X_test = X.iloc[test_index]

            y_train = y[train_index]
            y_test = y[test_index]

            model.fit(X_train, y_train)

            predictions = model.predict(X_test)

            # Use continuous scores for ROC-AUC.
            if hasattr(model, "predict_proba"):
                scores = model.predict_proba(X_test)[:, 1]
            else:
                scores = model.decision_function(X_test)

            metrics = {
                "accuracy": accuracy_score(
                    y_test, predictions
                ),
                "balanced_accuracy": balanced_accuracy_score(
                    y_test, predictions
                ),
                "precision": precision_score(
                    y_test, predictions, zero_division=0
                ),
                "recall": recall_score(
                    y_test, predictions, zero_division=0
                ),
                "f1": f1_score(
                    y_test, predictions, zero_division=0
                ),
                "roc_auc": roc_auc_score(
                    y_test, scores
                )
            }

            fold_metrics.append(metrics)

        # Average results across five folds.
        for metric in fold_metrics[0]:
            values = [
                fold[metric] for fold in fold_metrics
            ]

            results.append({
                "experiment": experiment_name,
                "feature_set": feature_name,
                "model": model_name,
                "metric": metric,
                "mean": np.mean(values),
                "std": np.std(values, ddof=1)
            })

    return results


# --------------------------------------------------
# RUN EXPERIMENTS
# --------------------------------------------------

def main():
    poe, human, ai, all_features = load_datasets()

    experiments = [
        ("Poe vs Other Human", human, "human"),
        ("Poe vs AI", ai, "ai")
    ]

    feature_sets = {
        "8_features": BASELINE_FEATURES,
        "35_features": all_features
    }

    all_results = []

    for experiment_name, comparison, comparison_type in experiments:

        print("\n" + "=" * 65)
        print(experiment_name)
        print("=" * 65)

        for feature_name, features in feature_sets.items():

            X, y, groups = prepare_comparison(
                poe,
                comparison,
                comparison_type,
                features
            )

            print(f"\nTesting {feature_name}")
            print("Samples:", len(X))
            print("Groups:", len(np.unique(groups)))
            print("Features:", len(features))

            results = evaluate_models(
                X,
                y,
                groups,
                experiment_name,
                feature_name
            )

            all_results.extend(results)

    # Save all results.
    results_df = pd.DataFrame(all_results)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results_df.to_csv(OUTPUT_FILE, index=False)

    print("\n" + "=" * 65)
    print("FEATURE COMPARISON COMPLETE")
    print("=" * 65)

    print("\nResults by experiment:")
    for experiment in results_df["experiment"].unique():

        print(f"\n{experiment}")

        subset = results_df[
            results_df["experiment"] == experiment
        ]

        summary = subset.pivot_table(
            index=["model", "feature_set"],
            columns="metric",
            values="mean"
        )

        print(summary.round(4).to_string())

    print("\nSaved results to:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
