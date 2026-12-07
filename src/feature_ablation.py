
import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score

poe = pd.read_csv(
    "data/processed/story_level_chronological_dataset.csv"
)

ai = pd.read_csv(
    "data/longitudinal/metadata/longitudinal_features.csv"
)

ALL_FEATURES = [
    "average_sentence_length",
    "sentence_length_std",
    "type_token_ratio",
    "average_word_length",
    "word_length_std",
    "pronoun_frequency_per_1000_words",
    "comma_frequency_per_1000_words",
    "semicolon_frequency_per_1000_words"
]

FEATURE_SETS = {
    "Full model": ALL_FEATURES,

    "Without sentence structure": [
        "type_token_ratio",
        "average_word_length",
        "word_length_std",
        "pronoun_frequency_per_1000_words",
        "comma_frequency_per_1000_words",
        "semicolon_frequency_per_1000_words"
    ],

    "Without punctuation": [
        "average_sentence_length",
        "sentence_length_std",
        "type_token_ratio",
        "average_word_length",
        "word_length_std",
        "pronoun_frequency_per_1000_words"
    ]
}

poe["label"] = 1
ai["label"] = 0

data = pd.concat([
    poe[ALL_FEATURES + ["label"]],
    ai[ALL_FEATURES + ["label"]]
], ignore_index=True)

y = data["label"]

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("\nFEATURE ABLATION RESULTS")
print("------------------------")

for name, features in FEATURE_SETS.items():

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ))
    ])

    predictions = cross_val_predict(
        model,
        data[features],
        y,
        cv=cv
    )

    accuracy = accuracy_score(y, predictions)
    balanced = balanced_accuracy_score(y, predictions)

    print(f"\n{name}")
    print(f"Features: {len(features)}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Balanced accuracy: {balanced:.4f}")
