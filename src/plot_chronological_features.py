
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "data/processed/chronological_behavioral_dataset.csv"
OUTPUT = ROOT / "results/poe_chronological_features.png"

df = pd.read_csv(INPUT)

features = [
    "average_sentence_length",
    "sentence_length_std",
    "type_token_ratio",
    "average_word_length",
    "word_length_std",
    "pronoun_frequency_per_1000_words",
    "comma_frequency_per_1000_words",
    "semicolon_frequency_per_1000_words",
]

df = df.dropna(subset=["first_publication_year"])

fig, axes = plt.subplots(2, 4, figsize=(18, 10))
axes = axes.flatten()

for ax, feature in zip(axes, features):

    # Individual chunks
    ax.scatter(
        df["first_publication_year"],
        df[feature],
        alpha=0.55,
        label="Individual chunks"
    )

    # Average feature value for each publication year
    yearly_mean = (
        df.groupby("first_publication_year")[feature]
        .mean()
        .sort_index()
    )

    ax.plot(
        yearly_mean.index,
        yearly_mean.values,
        marker="o",
        linewidth=2,
        label="Yearly mean"
    )

    ax.set_title(feature.replace("_", " ").title())
    ax.set_xlabel("First publication year")
    ax.set_ylabel("Feature value")
    ax.grid(alpha=0.25)

    ax.legend(fontsize=7)

plt.suptitle(
    "Edgar Allan Poe: Chronological Stylistic Variation",
    fontsize=16
)

plt.tight_layout()
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUTPUT, dpi=300, bbox_inches="tight")

print(f"Saved visualization to: {OUTPUT}")

plt.show()
