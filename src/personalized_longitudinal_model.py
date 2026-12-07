
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.covariance import LedoitWolf


ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "data/processed/story_level_chronological_dataset.csv"
OUTPUT = ROOT / "results/poe_personalized_longitudinal_scores.csv"
SUMMARY = ROOT / "results/poe_personalized_longitudinal_summary.csv"

FEATURES = [
    "average_sentence_length",
    "sentence_length_std",
    "type_token_ratio",
    "average_word_length",
    "word_length_std",
    "pronoun_frequency_per_1000_words",
    "comma_frequency_per_1000_words",
    "semicolon_frequency_per_1000_words",
]

YEAR_COLUMN = "first_publication_year"


def mahalanobis_score(model, observation):
    """Calculate Mahalanobis distance using a fitted Ledoit-Wolf model."""
    difference = observation - model.location_

    distance_squared = (
        difference @ model.precision_ @ difference.T
    )

    return float(np.sqrt(max(distance_squared, 0)))


def global_baseline_loo(X):
    """
    Evaluate each story against the global stylistic profile
    constructed from all other stories.
    """
    scores = []

    for i in range(len(X)):
        train = np.delete(X, i, axis=0)
        test = X[i:i + 1]

        scaler = StandardScaler()
        train_scaled = scaler.fit_transform(train)
        test_scaled = scaler.transform(test)

        covariance = LedoitWolf().fit(train_scaled)

        score = mahalanobis_score(covariance, test_scaled[0])
        scores.append(score)

    return scores


def temporal_baseline_loo(X, years):
    """
    Fit a separate linear time trend for each feature.

    Evaluate each held-out story against the residual
    stylistic variation of the other stories.
    """
    scores = []
    residual_records = []

    for i in range(len(X)):
        train_mask = np.arange(len(X)) != i

        X_train = X[train_mask]
        X_test = X[i:i + 1]

        years_train = years[train_mask]
        year_test = years[i]

        # Center and scale years using training data only
        year_mean = years_train.mean()
        year_std = years_train.std()

        if year_std == 0:
            year_std = 1

        t_train = (years_train - year_mean) / year_std
        t_test = (year_test - year_mean) / year_std

        train_residuals = np.zeros_like(X_train)
        test_residual = np.zeros(X.shape[1])

        # Learn a chronological trend for every feature
        for j in range(X.shape[1]):
            slope, intercept = np.polyfit(
                t_train,
                X_train[:, j],
                deg=1
            )
  
            train_predictions = slope * t_train + intercept
            test_prediction = slope * t_test + intercept

            train_residuals[:, j] = (
            X_train[:, j] - train_predictions
            )

            test_residual[j] = (
            X_test[0, j] - test_prediction
            ) 
        
# Standardize residual features
        residual_scaler = StandardScaler()
        train_residuals_scaled = residual_scaler.fit_transform(
            train_residuals
        )

        test_residual_scaled = residual_scaler.transform(
            test_residual.reshape(1, -1)
        )

        covariance = LedoitWolf().fit(
            train_residuals_scaled
        )

        score = mahalanobis_score(
            covariance,
            test_residual_scaled[0]
        )

        scores.append(score)
        residual_records.append(test_residual)

    return scores, residual_records


def main():
    df = pd.read_csv(INPUT)

    required = FEATURES + [YEAR_COLUMN, "chronological_period"]
    missing = [column for column in required if column not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if df[required].isna().any().any():
        raise ValueError(
            "Missing values found in model inputs. "
            "Inspect the dataset before proceeding."
        )

    X = df[FEATURES].to_numpy(dtype=float)
    years = df[YEAR_COLUMN].to_numpy(dtype=float)

    if len(df) < 15:
        raise ValueError("Too few stories for this exploratory model.")

    print("Training personalized longitudinal model...")
    print(f"Stories: {len(df)}")
    print(f"Features: {len(FEATURES)}")

    # Model A: Global author baseline
    global_scores = global_baseline_loo(X)

    # Model B: Chronological author baseline
    temporal_scores, residuals = temporal_baseline_loo(X, years)

    results = df.copy()

    results["global_deviation_score"] = global_scores
    results["temporal_deviation_score"] = temporal_scores

    # Store the feature-level temporal residuals
    residual_array = np.asarray(residuals)

    for index, feature in enumerate(FEATURES):
        results[f"{feature}_temporal_residual"] = (
            residual_array[:, index]
        )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    results.to_csv(OUTPUT, index=False)

    # Descriptive comparison
    summary = pd.DataFrame({
        "metric": [
            "Mean global deviation",
            "Mean temporal deviation",
            "Median global deviation",
            "Median temporal deviation",
        ],
        "value": [
            np.mean(global_scores),
            np.mean(temporal_scores),
            np.median(global_scores),
            np.median(temporal_scores),
        ]
    })

    summary.to_csv(SUMMARY, index=False)

    print("\nMODEL RESULTS")
    print(summary.to_string(index=False))

    print("\nHighest global deviations:")
    print(
        results.nlargest(5, "global_deviation_score")[
            [YEAR_COLUMN, "global_deviation_score"]
        ].to_string(index=False)
    )

    print("\nHighest temporal deviations:")
    print(
        results.nlargest(5, "temporal_deviation_score")[
            [YEAR_COLUMN, "temporal_deviation_score"]
        ].to_string(index=False)
    )

    print(f"\nDetailed results saved to: {OUTPUT}")
    print(f"Summary saved to: {SUMMARY}")


if __name__ == "__main__":
    main()
