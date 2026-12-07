
from pathlib import Path
import re
import pandas as pd

DATA_DIR = Path("data/raw/other_human")

records = []

for path in sorted(DATA_DIR.rglob("*.txt")):
    text = path.read_text(encoding="utf-8", errors="replace")

    # Remove Project Gutenberg header and footer for counting.
    start = re.search(
        r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG",
        text,
        re.IGNORECASE
    )

    end = re.search(
        r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG",
        text,
        re.IGNORECASE
    )

    if start:
        text = text[start.end():]

    if end:
        text = text[:end.start()]

    words = re.findall(r"\b[\w'-]+\b", text)

    records.append({
        "filename": path.name,
        "author_folder": path.parent.name,
        "word_count": len(words),
        "file_size_kb": round(path.stat().st_size / 1024, 2),
        "possible_collection": len(words) > 15000
    })

df = pd.DataFrame(records)

print("\nOTHER AUTHORS DATASET INVENTORY")
print("--------------------------------")
print(df.to_string(index=False))

print("\nSUMMARY")
print("-------")
print(df.groupby("author_folder")["word_count"].agg(
    ["count", "sum", "mean"]
))

output = Path("results/other_authors_inventory.csv")
output.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output, index=False)

print(f"\nSaved inventory to {output}")
