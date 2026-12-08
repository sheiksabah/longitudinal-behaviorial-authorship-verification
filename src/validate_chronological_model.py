
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from pathlib import Path

# load dataset..
DATA_PATH = "data/processed/story_level_chronological_dataset.csv"

df = pd.read_csv(DATA_PATH)
df = df.sort_values("first_publication_year").reset_index(drop=True)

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

YEAR_COL = "first_publication_year"

# minimum historical observations before making predictions..
MIN_TRAINING_STORIES = 8

results = []

# Testing each publication year using only earlier years
for year in sorted(df[YEAR_COL].unique()):

    train = df[df[YEAR_COL] < year]
    test = df[df[YEAR_COL] == year]

    if len(train) < MIN_TRAINING_STORIES:
        continue

    X_train = train[[YEAR_COL]].values
    X_test = test[[YEAR_COL]].values

    for _, story in test.iterrows():

        static_errors = []
        longitudinal_errors = []

        for feature in FEATURES:

            y_train = train[feature].values
            actual = story[feature]

            # Static model: predict using historical mean
            static_prediction = y_train.mean()

            # Longitudinal model: predict using historical trend
            model = LinearRegression()
            model.fit(X_train, y_train)

            longitudinal_prediction = model.predict(
                [[story[YEAR_COL]]]
            )[0]

            # Normalizing errors using historical variation
            scale = y_train.std(ddof=1)

            if scale == 0:
                continue

            static_error = abs(actual - static_prediction) / scale
            longitudinal_error = (
                abs(actual - longitudinal_prediction) / scale
            )

            static_errors.append(static_error)
            longitudinal_errors.append(longitudinal_error)

        results.append({
            "story": story["story"],
            "year": year,
            "training_stories": len(train),
            "static_error": np.mean(static_errors),
            "longitudinal_error": np.mean(longitudinal_errors)
        })

# Converting results to DataFrame
results_df = pd.DataFrame(results)

# Comparing model performance
summary = pd.DataFrame({
    "model": ["Static Baseline", "Longitudinal Model"],
    "mean_error": [
        results_df["static_error"].mean(),
        results_df["longitudinal_error"].mean()
    ]
})

# calculating improvement
static_error = summary.loc[0, "mean_error"]
longitudinal_error = summary.loc[1, "mean_error"]

improvement = (
    (static_error - longitudinal_error) / static_error
) * 100

# saving results
Path("results").mkdir(exist_ok=True)

results_df.to_csv(
    "results/chronological_validation_predictions.csv",
    index=False
)

summary.to_csv(
    "results/chronological_validation_summary.csv",
    index=False
)

print("\nCHRONOLOGICAL VALIDATION")
print("------------------------")
print(f"Stories evaluated: {len(results_df)}")
print(f"Static baseline error: {static_error:.4f}")
print(f"Longitudinal model error: {longitudinal_error:.4f}")
print(f"Relative improvement: {improvement:.2f}%")

print("\nMODEL COMPARISON")
print(summary.to_string(index=False))

print("\nINDIVIDUAL PREDICTIONS")
print(results_df.to_string(index=False))

print("\nResults saved in the results/ directory.")
