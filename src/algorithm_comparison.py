
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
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

FEATURES = [
    "average_sentence_length",
    "sentence_length_std",
    "type_token_ratio",
    "average_word_length",
    "word_length_std",
    "pronoun_frequency_per_1000_words",
    "comma_frequency_per_1000_words",
    "semicolon_frequency_per_1000_words"
]

# Loading datasets..
poe = pd.read_csv("data/processed/compact_behavioral_dataset.csv")
human = pd.read_csv("data/processed/other_human_features.csv")
ai = pd.read_csv("data/longitudinal/metadata/longitudinal_features.csv")

# Preparing Poe
poe_data = poe[FEATURES + ["story"]].copy()
poe_data["label"] = 1
poe_data["group"] = "poe_" + poe_data["story"].astype(str)

# prepare other human writers...
human_data = human[FEATURES + ["source_file"]].copy()
human_data["label"] = 0
human_data["group"] = (
    human["comparison_author"].astype(str)
    + "_"
    + human["source_file"].astype(str)
)

# AI preparation
ai_data = ai[FEATURES + ["filename"]].copy()
ai_data["label"] = 0
ai_data["group"] = "ai_" + ai["filename"].astype(str)

MODELS = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ))
    ]),

    "SVM (RBF)": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(
            kernel="rbf",
            class_weight="balanced",
            probability=True,
            random_state=42
        ))
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}


def run_experiment(name, comparison_data, output_name):
    data = pd.concat([poe_data, comparison_data], ignore_index=True)

    X = data[FEATURES]
    y = data["label"]
    groups = data["group"]

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    results = []

    print(f"\n{'=' * 55}")
    print(name)
    print("=" * 55)

    for model_name, model in MODELS.items():
        predictions = cross_val_predict(
            model,
            X,
            y,
            groups=groups,
            cv=cv,
            method="predict"
        )

        probabilities = cross_val_predict(
            model,
            X,
            y,
            groups=groups,
            cv=cv,
            method="predict_proba"
        )[:, 1]

        metrics = {
            "experiment": name,
            "model": model_name,
            "accuracy": accuracy_score(y, predictions),
            "balanced_accuracy": balanced_accuracy_score(y, predictions),
            "precision": precision_score(y, predictions, zero_division=0),
            "recall": recall_score(y, predictions, zero_division=0),
            "f1": f1_score(y, predictions, zero_division=0),
            "roc_auc": roc_auc_score(y, probabilities)
        }

        results.append(metrics)

        print(f"\n{model_name}")
        for metric, value in metrics.items():
            if metric not in ("experiment", "model"):
                print(f"{metric}: {value:.4f}")

    return results


all_results = []

all_results.extend(
    run_experiment(
        "Poe vs Other Human",
        human_data,
        "poe_vs_other_human"
    )
)

all_results.extend(
    run_experiment(
        "Poe vs AI Generated",
        ai_data,
        "poe_vs_ai"
    )
)

results = pd.DataFrame(all_results)

output = "results/algorithm_comparison.csv"
results.to_csv(output, index=False)

print("\nFINAL MODEL COMPARISON")
print("----------------------")
print(results.to_string(index=False))

print(f"\nSaved results to {output}")
