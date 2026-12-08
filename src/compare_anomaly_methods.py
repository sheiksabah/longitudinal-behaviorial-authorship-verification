import pandas as pd
from pathlib import Path

DATA = Path("data/processed")

# loading scores and renaming columns before merging
isolation = pd.read_csv(DATA / "isolation_forest_scores.csv")
mahalanobis = pd.read_csv(DATA / "mahalanobis_anomaly_scores.csv")
zscore = pd.read_csv(DATA / "behavioral_anomaly_scores.csv")

isolation = isolation.rename(columns={
    "anomaly_score": "isolation_score",
    "is_anomaly": "isolation_flag"
})

mahalanobis = mahalanobis.rename(columns={
    "mahalanobis_score": "mahalanobis_score"
})

zscore = zscore.rename(columns={
    "anomaly_score": "zscore_score"
})

# merging by chunk identity
df = (
    isolation[["story", "chunk", "isolation_score", "isolation_flag"]]
    .merge(mahalanobis, on=["story", "chunk"])
    .merge(zscore, on=["story", "chunk"])
)

# Match the Isolation Forest's anomaly count
top_n = int(df["isolation_flag"].sum())

df["mahalanobis_flag"] = (
    df["mahalanobis_score"]
    .rank(method="first", ascending=False) <= top_n
)

df["zscore_flag"] = (
    df["zscore_score"]
    .rank(method="first", ascending=False) <= top_n
)

# Count agreement
df["methods_flagging"] = (
    df["isolation_flag"].astype(int)
    + df["mahalanobis_flag"].astype(int)
    + df["zscore_flag"].astype(int)
)

# Save comparison..
df.to_csv(DATA / "anomaly_method_comparison.csv", index=False)

methods = {
    "Isolation Forest": set(
        df.loc[df["isolation_flag"], "story"] + "::" +
        df.loc[df["isolation_flag"], "chunk"]
    ),
    "Mahalanobis": set(
        df.loc[df["mahalanobis_flag"], "story"] + "::" +
        df.loc[df["mahalanobis_flag"], "chunk"]
    ),
    "Z-score": set(
        df.loc[df["zscore_flag"], "story"] + "::" +
        df.loc[df["zscore_flag"], "chunk"]
    )
}

print("\nAnomaly counts:")
for name, flagged in methods.items():
    print(f"{name}: {len(flagged)}")

print("\nPairwise overlap:")
names = list(methods)

for i in range(len(names)):
    for j in range(i + 1, len(names)):
        intersection = methods[names[i]] & methods[names[j]]
        union = methods[names[i]] | methods[names[j]]

        print(
            f"{names[i]} vs {names[j]}: "
            f"{len(intersection)} shared chunks "
            f"(Jaccard: {len(intersection) / len(union):.3f})"
        )

print("\nAgreement:")
print("Flagged by all three:", (df["methods_flagging"] == 3).sum())
print("Flagged by at least two:", (df["methods_flagging"] >= 2).sum())
print("Flagged by exactly one:", (df["methods_flagging"] == 1).sum())

print("\nChunks flagged by all three:")
print(
    df.loc[df["methods_flagging"] == 3, ["story", "chunk"]]
    .to_string(index=False)
)

print("\nSaved: data/processed/anomaly_method_comparison.csv")
