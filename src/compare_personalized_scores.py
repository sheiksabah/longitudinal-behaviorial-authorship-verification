
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "results/poe_personalized_longitudinal_scores.csv"
OUTPUT = ROOT / "results/poe_model_comparison.csv"
PLOT = ROOT / "results/poe_model_comparison.png"

df = pd.read_csv(INPUT)

# Identifing story column
candidates = ["story_id", "story", "filename", "source_file"]
story_col = next(
    (c for c in candidates if c in df.columns),
    None
)

if story_col is None:
    raise ValueError(f"Story column not found: {list(df.columns)}")

# Calculate rankings (1 = highest deviation)
df["global_rank"] = (
    df["global_deviation_score"]
    .rank(ascending=False, method="min")
    .astype(int)
)

df["temporal_rank"] = (
    df["temporal_deviation_score"]
    .rank(ascending=False, method="min")
    .astype(int)
)

df["rank_change"] = df["global_rank"] - df["temporal_rank"]

df["rank_changed"] = df["rank_change"] != 0

comparison = df.sort_values("temporal_rank")

comparison.to_csv(OUTPUT, index=False)

# Plotting scores side by side
plot_df = comparison.sort_values(
    "global_deviation_score",
    ascending=True
)

fig, ax = plt.subplots(figsize=(12, 9))

y = range(len(plot_df))
height = 0.38

ax.barh(
    [i - height / 2 for i in y],
    plot_df["global_deviation_score"],
    height=height,
    label="Global deviation"
)

ax.barh(
    [i + height / 2 for i in y],
    plot_df["temporal_deviation_score"],
    height=height,
    label="Temporal deviation"
)

ax.set_yticks(list(y))
ax.set_yticklabels(plot_df[story_col])
ax.set_xlabel("Mahalanobis deviation score")
ax.set_title("Poe: Global vs. Temporal Stylistic Deviation")
ax.legend()
ax.grid(axis="x", alpha=0.25)

plt.tight_layout()

PLOT.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(PLOT, dpi=300, bbox_inches="tight")
plt.show()

print("\nTOP 5 — GLOBAL MODEL")
print(
    df.nlargest(5, "global_deviation_score")[
        [story_col, "global_rank", "temporal_rank"]
    ].to_string(index=False)
)

print("\nTOP 5 — TEMPORAL MODEL")
print(
    df.nsmallest(5, "temporal_rank")[
        [story_col, "global_rank", "temporal_rank"]
    ].to_string(index=False)
)

print("\nStories whose rankings changed:", df["rank_changed"].sum())
print("Comparison saved:", OUTPUT)
print("Chart saved:", PLOT)
