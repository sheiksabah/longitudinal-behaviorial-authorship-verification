
import pandas as pd
from pathlib import Path

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# --------------------------------
# Configuration
# --------------------------------

INPUT = Path("data/processed/compact_behavioral_dataset.csv")
OUTPUT = Path("data/processed")

FEATURE_COLUMNS = [
    "average_sentence_length",
    "sentence_length_std",
    "type_token_ratio",
    "average_word_length",
    "word_length_std",
    "pronoun_frequency_per_1000_words",
    "comma_frequency_per_1000_words",
    "semicolon_frequency_per_1000_words",
]

# --------------------------------
# Loading data
# --------------------------------

df = pd.read_csv(INPUT)

results = []

stories = df["story"].unique()

# --------------------------------
# Leave-one-story-out evaluation!!
# --------------------------------

for held_out_story in stories:

    reference = df[df["story"] != held_out_story]
    test = df[df["story"] == held_out_story]

    X_reference = reference[FEATURE_COLUMNS]
    X_test = test[FEATURE_COLUMNS]

    # Standardize using reference data only..
    scaler = StandardScaler()

    X_reference_scaled = scaler.fit_transform(X_reference)
    X_test_scaled = scaler.transform(X_test)

    # Training Isolation Forest
    model = IsolationForest(
        n_estimators=300,
        contamination="auto",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_reference_scaled)

    # Higher scores show greater anomaly
    anomaly_scores = -model.decision_function(X_test_scaled)

    # -1 = anomaly, 1 = normal
    predictions = model.predict(X_test_scaled)

    # Storing results
    for i, (_, row) in enumerate(test.iterrows()):

        results.append({
            "story": held_out_story,
            "chunk": row["chunk"],
            "anomaly_score": anomaly_scores[i],
            "prediction": predictions[i],
            "is_anomaly": predictions[i] == -1
        })

# --------------------------------
# Save chunk-level results
# --------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT / "isolation_forest_scores.csv",
    index=False
)

# --------------------------------
# Summarize by story
# --------------------------------

summary = (
    results_df
    .groupby("story")
    .agg(
        mean_anomaly_score=("anomaly_score", "mean"),
        max_anomaly_score=("anomaly_score", "max"),
        anomaly_count=("is_anomaly", "sum"),
        chunk_count=("chunk", "count")
    )
    .reset_index()
    .sort_values("mean_anomaly_score", ascending=False)
)

summary.to_csv(
    OUTPUT / "isolation_forest_summary.csv",
    index=False
)

# --------------------------------
# Display results
# --------------------------------

print("\nIsolation Forest Results:")
print(summary.round(4).to_string(index=False))

print("\nExperiment complete!")
print("Stories evaluated:", len(stories))
print("Chunks evaluated:", len(results_df))
print("Features used:", len(FEATURE_COLUMNS))
print("Anomalies identified:", results_df["is_anomaly"].sum())

print("\nGenerated:")
print("- data/processed/isolation_forest_scores.csv")
print("- data/processed/isolation_forest_summary.csv")
