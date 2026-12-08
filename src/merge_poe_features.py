
import pandas as pd
from pathlib import Path

BASELINE_FILE = Path("data/processed/compact_behavioral_dataset.csv")
ADDITIONAL_FILE = Path("data/processed/additional_chunk_features.csv")
OUTPUT_FILE = Path("data/processed/poe_features_35.csv")

baseline = pd.read_csv(BASELINE_FILE)
additional = pd.read_csv(ADDITIONAL_FILE)

# Keeping only the additional features excluding duplicate identifiers
additional_features = additional.drop(columns=["word_count"])

# Combining using story and chunk identifiers
combined = baseline.merge(
    additional_features,
    on=["story", "chunk"],
    how="inner",
    validate="one_to_one"
)

combined.to_csv(OUTPUT_FILE, index=False)

print("Poe feature merge complete!")
print(f"Baseline chunks: {len(baseline)}")
print(f"Additional chunks: {len(additional)}")
print(f"Matched chunks: {len(combined)}")
print(f"Total features: {len(combined.columns) - 3}")
print(f"Saved to: {OUTPUT_FILE}")

if len(combined) != len(baseline):
    print("WARNING: Some baseline chunks did not match.")

print("\nFeature columns:")
print(combined.columns.tolist())
