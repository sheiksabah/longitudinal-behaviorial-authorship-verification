
from pathlib import Path

import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

# Configuration
N_SPLITS = 5
RANDOM_STATE = 42

POE_FILE = Path(
    "data/processed/poe_features_35_sentence_chunks.csv"
)

HUMAN_FILE = Path(
    "data/processed/other_human_features_35_sentence_chunks.csv"
)

OUTPUT_FILE = Path(
    "results/poe_vs_other_human_35_sentence_chunks.csv"
)

# Load datasets
poe = pd.read_csv(POE_FILE)
human = pd.read_csv(HUMAN_FILE)

# Identifying the 35 shared stylometric feature
metadata = {
    "story",
    "chunk",
    "word_count",
    "first_publication_year",
    "version_publication_year",
    "chronological_period",
}

features = [column for column in poe.columns if column not in metadata]

human_metadata = {
    "sample_id",
    "author_id",
    "comparison_author",
    "assistance_type",
    "source_file",
    "chunk_number",
    "word_count",
}

human_features = [
    column for column in human.columns
    if column not in human_metadata
]

if set(features) != set(human_features):
    raise ValueError("Poe and Other Human feature columns do not match.")

if len(features) != 35:
    raise ValueError(f"Expected 35 features, found {len(features)}.")

# Prepare Poe samples
poe_data = poe[features + ["story"]].copy()
poe_data["label"] = 1
poe_data["group"] = "poe_" + poe_data["story"].astype(str)

# Prepare other-human samples
human_data = human[features + ["source_file"]].copy()
human_data["label"] = 0
human_data["group"] = (
    "human_" + human_data["source_file"].astype(str)
)

# Combine datasets
data = pd.concat(
    [poe_data, human_data],
    ignore_index=True
)

X = data[features]
y = data["label"]
groups = data["group"]

# Model
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )),
])

# Group-aware cross-validation
cv = StratifiedGroupKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE,
)

predictions = cross_val_predict(
    model,
    X,
    y,
    groups=groups,
    cv=cv,
    method="predict",
)

probabilities = cross_val_predict(
    model,
    X,
    y,
    groups=groups,
    cv=cv,
    method="predict_proba",
)[:, 1]

# Evaluation
print("\n" + "=" * 50)
print("POE VS OTHER HUMAN WRITERS")
print("=" * 50)

print("Features:", len(features))
print("Total samples:", len(data))
print("Poe samples:", (y == 1).sum())
print("Other-human samples:", (y == 0).sum())
print("Independent groups:", groups.nunique())

print(f"\nAccuracy: {accuracy_score(y, predictions):.4f}")
print(
    "Balanced accuracy:",
    f"{balanced_accuracy_score(y, predictions):.4f}",
)
print(f"ROC-AUC: {roc_auc_score(y, probabilities):.4f}")

print("\nClassification report:")
print(classification_report(
    y,
    predictions,
    labels=[0, 1],
    target_names=["Other Human", "Poe"],
    zero_division=0,
))

print("Confusion matrix (rows=actual, columns=predicted):")
print(confusion_matrix(y, predictions, labels=[0, 1]))

# Save results
data["predicted_label"] = predictions
data["poe_probability"] = probabilities

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
data.to_csv(OUTPUT_FILE, index=False)

print(f"\nSaved: {OUTPUT_FILE}")
