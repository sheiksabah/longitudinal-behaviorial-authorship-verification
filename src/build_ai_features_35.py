
from pathlib import Path
import re
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data/longitudinal"
RAW_DIR = ROOT / "data/raw"

METADATA_FILE = DATA_DIR / "metadata/writing_samples.csv"
OUTPUT_FILE = DATA_DIR / "metadata/longitudinal_features_35.csv"

sys.path.insert(0, str(Path(__file__).resolve().parent))

from extract_longitudinal_features import (
    extract_features as extract_baseline_features
)

from extract_additional_features import (
    extract_features as extract_additional_features
)


def resolve_story_path(filename):
    """Find an AI story in either the longitudinal or raw directory."""

    candidates = [
        DATA_DIR / filename,
        RAW_DIR / "ai_generated" / Path(filename).name
    ]

    for path in candidates:
        if path.exists():
            return path

    # Final fallback...search for the filename under data/.
    matches = list((ROOT / "data").rglob(Path(filename).name))

    if matches:
        return matches[0]

    return None


def main():
    if not METADATA_FILE.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_FILE}"
        )

    metadata = pd.read_csv(METADATA_FILE)

    ai_metadata = metadata[
        metadata["assistance_type"] == "ai_generated"
    ].copy()

    if ai_metadata.empty:
        raise ValueError("No AI-generated records found in metadata.")

    records = []

    for _, sample in ai_metadata.iterrows():

        file_path = resolve_story_path(str(sample["filename"]))

        if file_path is None:
            print(
                f"WARNING: Missing file: {sample['filename']}"
            )
            continue

        text = file_path.read_text(
            encoding="utf-8",
            errors="replace"
        )

        # Extract original eight baseline features.
        baseline = extract_baseline_features(text)

        # Extract 27 additional features.
        additional = extract_additional_features(text)

        # Combine both feature sets.
        features = {
            **baseline,
            **additional
        }

        # Remove duplicate word_count from feature extraction.
        features.pop("word_count", None)

        words = re.findall(r"\b[\w']+\b", text.lower())

        records.append({
            "sample_id": sample["sample_id"],
            "author_id": sample["author_id"],
            "date": sample["date"],
            "session_id": sample["session_id"],
            "writing_context": sample["writing_context"],
            "prompt_id": sample["prompt_id"],
            "assistance_type": sample["assistance_type"],
            "ai_tool": sample["ai_tool"],
            "assistance_description": sample["assistance_description"],
            "word_count": len(words),
            "filename": sample["filename"],
            **features
        })

        print(
            f"Processed: {sample['sample_id']} "
            f"({len(words)} words)"
        )

    if not records:
        raise RuntimeError(
            "No AI stories were processed. Check the metadata paths."
        )

    result = pd.DataFrame(records)

    metadata_columns = [
        "sample_id",
        "author_id",
        "date",
        "session_id",
        "writing_context",
        "prompt_id",
        "assistance_type",
        "ai_tool",
        "assistance_description",
        "word_count",
        "filename"
    ]

    feature_columns = [
        column for column in result.columns
        if column not in metadata_columns
    ]

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_FILE, index=False)

    print("\nAI FEATURE EXTRACTION COMPLETE")
    print("--------------------------------")
    print("Stories registered:", len(ai_metadata))
    print("Stories processed:", len(result))
    print("Features extracted:", len(feature_columns))
    print("Saved to:", OUTPUT_FILE)

    if len(result) != len(ai_metadata):
        print(
            "WARNING: Some registered stories could not be processed."
        )

    if len(feature_columns) != 35:
        print(
            f"WARNING: Expected 35 features, found {len(feature_columns)}."
        )

    print("\nFeature columns:")
    print(feature_columns)


if __name__ == "__main__":
    main()
