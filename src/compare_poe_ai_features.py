import pandas as pd

poe = pd.read_csv(
    "data/processed/story_level_chronological_dataset.csv"
)

ai = pd.read_csv(
    "data/longitudinal/metadata/longitudinal_features.csv"
)

features = [
    "average_sentence_length",
    "sentence_length_std",
    "type_token_ratio",
    "average_word_length",
    "word_length_std",
    "pronoun_frequency_per_1000_words",
    "comma_frequency_per_1000_words",
    "semicolon_frequency_per_1000_words"
]

comparison = pd.DataFrame({
    "Poe Mean": poe[features].mean(),
    "AI Mean": ai[features].mean(),
    "Poe Std": poe[features].std(),
    "AI Std": ai[features].std()
})

comparison["Mean Difference"] = (
    comparison["Poe Mean"] - comparison["AI Mean"]
)

print("\nFEATURE COMPARISON")
print("------------------")
print(comparison.round(3))

comparison.to_csv(
    "results/poe_ai_feature_comparison.csv"
)

print("\nSaved to results/poe_ai_feature_comparison.csv")
