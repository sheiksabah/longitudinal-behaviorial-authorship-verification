
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "data/processed/chronological_behavioral_dataset.csv"
OUTPUT = ROOT / "data/processed/story_level_chronological_dataset.csv"
PLOT = ROOT / "results/poe_story_level_chronology.png"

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


def main():
    df = pd.read_csv(INPUT)

    # Identifying the story column
    candidates = [
        "story_id",
        "story",
        "filename",
        "source_file",
    ]

    story_column = next(
        (col for col in candidates if col in df.columns),
        None
    )

    if story_column is None:
        raise ValueError(
            f"Story column not found. Columns: {list(df.columns)}"
        )

    required = FEATURES + [
        "first_publication_year",
        "chronological_period",
    ]

    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # One row per story, averaging its chunk-level features
    story_df = (
        df.groupby(story_column, as_index=False)
        .agg({
            **{feature: "mean" for feature in FEATURES},
            "first_publication_year": "first",
            "chronological_period": "first",
        })
    )

    # Number of chunks contributing to each story profile
    chunk_counts = (
        df.groupby(story_column)
        .size()
        .rename("chunk_count")
    )

    story_df = story_df.merge(
        chunk_counts,
        left_on=story_column,
        right_index=True
    )

    story_df = story_df.sort_values(
        "first_publication_year"
    )

    story_df.to_csv(OUTPUT, index=False)

    print("\nStory-level dataset created.")
    print(f"Stories: {len(story_df)}")
    print(f"Output: {OUTPUT}")

    print("\nStories by chronological period:")
    print(story_df["chronological_period"].value_counts())

    print("\nFeature averages by period:")
    print(
        story_df.groupby("chronological_period")[FEATURES]
        .mean()
        .round(3)
    )

    # plotting story-level observations
    fig, axes = plt.subplots(2, 4, figsize=(18, 10))
    axes = axes.flatten()

    for ax, feature in zip(axes, FEATURES):

        ax.scatter(
            story_df["first_publication_year"],
            story_df[feature],
            alpha=0.7,
            s=55
        )

        # Mean across stories published in each year
        yearly_mean = (
            story_df.groupby("first_publication_year")[feature]
            .mean()
            .sort_index()
        )

        ax.plot(
            yearly_mean.index,
            yearly_mean.values,
            marker="o",
            linewidth=2
        )

        ax.set_title(feature.replace("_", " ").title())
        ax.set_xlabel("First publication year")
        ax.set_ylabel("Feature value")
        ax.grid(alpha=0.25)

    plt.suptitle(
        "Poe: Story-Level Chronological Stylistic Variation",
        fontsize=16
    )

    plt.tight_layout()

    PLOT.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(PLOT, dpi=300, bbox_inches="tight")

    print(f"\nPlot saved to: {PLOT}")

    plt.show()


if __name__ == "__main__":
    main()
