
from pathlib import Path

import numpy as np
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

AI_FILE = Path(
    "data/longitudinal/metadata/longitudinal_features_35.csv"
)

OUTPUT_FILE = Path(
    "results/poe_vs_ai_35_sentence_chunks.csv"
)

# Load datasets
poe = pd.read_csv(POE_FILE)
ai = pd.read_csv(AI_FILE)

# Identifying the 35 shared features
metadata = {
    "story",
    "chunk",
    "word_count",
    "first_publication_year",
    "version_publication_year",
    "chronological_period",
}

features = [column for column in poe.columns if column not in metadata]

ai_metadata = {
    "sample_id",
    "author_id",
    "date",
    "session_id",
    "writing_context",
    "prompt_id",
    "assistance_type",
    "ai_tool",
    "assistance_description",
    "word_count",
    "filename",
}

ai_features = [
    column for column in ai.columns
    if column not in ai_metadata
]

if set(features) != set(ai_features):
    raise ValueError("Poe and AI feature columns do not match.")

if len(features) != 35:
    raise ValueError(f"Expected 35 features, found {len(features)}.")

# Check feature integrity
for name, df in [("Poe", poe), ("AI", ai)]:
    values = df[features].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(f"{name} dataset contains missing or infinite features.")

# Preparing Poe samples
poe_data = poe[features + ["story", "word_count"]].copy()
poe_data["label"] = 1
poe_data["group"] = "poe_" + poe_data["story"].astype(str)

# Preparing AI samples
ai_data = ai[features + ["filename", "word_count"]].copy()
ai_data["label"] = 0
ai_data["group"] = "ai_" + ai_data["filename"].astype(str)

# Combining datasets
data = pd.concat(
    [poe_data, ai_data],
    ignore_index=True
)

X = data[features]
y = data["label"]
groups = data["group"]

# Model!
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

# Evaluationnn
print("\n" + "=" * 50)
print("POE VS AI-GENERATED WRITING")
print("=" * 50)

print("Features:", len(features))
print("Total samples:", len(data))
print("Poe chunks:", (y == 1).sum())
print("AI stories:", (y == 0).sum())
print("Independent groups:", groups.nunique())

print("\nWord count comparison:")
print(data.groupby("label")["word_count"].describe())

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
    target_names=["AI-generated", "Poe"],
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
