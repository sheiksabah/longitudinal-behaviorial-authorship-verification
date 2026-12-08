
import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# --------------------------------------------------
# 1. Load datasets
# --------------------------------------------------

poe = pd.read_csv(
    "data/processed/story_level_chronological_dataset.csv"
)

ai = pd.read_csv(
    "data/longitudinal/metadata/longitudinal_features.csv"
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

# --------------------------------------------------
# 2 Prepare labels
# --------------------------------------------------

poe["label"] = 1
ai["label"] = 0

poe = poe[FEATURES + ["story", "label"]].copy()
ai = ai[FEATURES + ["filename", "label"]].copy()

# Combine datasets
data = pd.concat([poe, ai], ignore_index=True)

X = data[FEATURES]
y = data["label"]

print("DATASET")
print("-------")
print(f"Total samples: {len(data)}")
print(f"Poe stories: {(y == 1).sum()}")
print(f"AI-generated stories: {(y == 0).sum()}")

# --------------------------------------------------
# 3. Create model
# --------------------------------------------------

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ))
])

# --------------------------------------------------
# 4. Cross-validation
# --------------------------------------------------

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Each document is predicted by a model that did not
# train on that document.
predictions = cross_val_predict(
    model,
    X,
    y,
    cv=cv,
    method="predict"
)

probabilities = cross_val_predict(
    model,
    X,
    y,
    cv=cv,
    method="predict_proba"
)[:, 1]

# --------------------------------------------------
# 5. Evaluation?
# --------------------------------------------------

print("\nCLASSIFICATION RESULTS")
print("----------------------")

print(f"Accuracy: {accuracy_score(y, predictions):.4f}")
print(
    f"Balanced accuracy: "
    f"{balanced_accuracy_score(y, predictions):.4f}"
)
print(f"ROC-AUC: {roc_auc_score(y, probabilities):.4f}")

print("\nCLASSIFICATION REPORT")
print(
    classification_report(
        y,
        predictions,
        labels=[0, 1],
        target_names=["AI-generated", "Poe"],
        zero_division=0
    )
)

print("\nCONFUSION MATRIX")
print("Rows = actual, columns = predicted")
print(confusion_matrix(y, predictions, labels=[0, 1]))

# --------------------------------------------------
# 6. Save predictions
# --------------------------------------------------

data["predicted_label"] = predictions
data["poe_probability"] = probabilities

data.to_csv(
    "results/poe_authorship_predictions.csv",
    index=False
)

print("\nSaved predictions to:")
print("results/poe_authorship_predictions.csv")
