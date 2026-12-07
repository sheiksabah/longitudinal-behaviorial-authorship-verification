
from pathlib import Path
import re
import sys
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from extract_longitudinal_features import (
    extract_features as extract_baseline_features
)

from extract_additional_features import (
    extract_features as extract_additional_features
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

INPUT_DIR = Path("data/raw/other_human")

OUTPUT_FILE = Path(
    "data/processed/other_human_features_35_sentence_chunks.csv"
)

TARGET_WORDS = 1000
MIN_WORDS = 500

WORD_PATTERN = re.compile(r"\b[\w']+\b")


# --------------------------------------------------
# Text preprocessing
# --------------------------------------------------

def clean_gutenberg_text(text):
    """Remove Project Gutenberg headers and footers."""

    start = re.search(
        r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG.*?\*\*\*",
        text,
        re.IGNORECASE | re.DOTALL
    )

    end = re.search(
        r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG.*?\*\*\*",
        text,
        re.IGNORECASE | re.DOTALL
    )

    if start:
        text = text[start.end():]

    if end:
        text = text[:end.start()]

    return text.strip()


def count_words(text):
    """Count words using the project's existing tokenization pattern."""

    return len(WORD_PATTERN.findall(text))


# --------------------------------------------------
# Sentence segmentation
# --------------------------------------------------

def split_into_sentences(text):
    """
    Split text using the same basic sentence-boundary
    convention as extract_longitudinal_features.py.

    Sentence-ending punctuation is preserved.
    """

    sentences = re.findall(
        r"[^.!?]+(?:[.!?]+|$)",
        text
    )

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip() and count_words(sentence) > 0
    ]


# --------------------------------------------------
# Sentence-aware chunking
# --------------------------------------------------

def split_into_sentence_chunks(text):
    """
    Group complete sentences into approximately 1,000-word chunks.

    Rules:
    - Never split a sentence intentionally.
    - Target approximately 1,000 words per chunk.
    - Keep chunks of at least 500 words.
    - Merge a short final chunk with its predecessor.
    - Preserve all sentence-ending punctuation.
    """

    sentences = split_into_sentences(text)

    chunks = []
    current_sentences = []
    current_word_count = 0

    for sentence in sentences:

        sentence_words = count_words(sentence)

        # Start a new chunk when adding another sentence
        # would exceed the target.
        if (
            current_sentences
            and current_word_count + sentence_words > TARGET_WORDS
            and current_word_count >= MIN_WORDS
        ):
            chunks.append(" ".join(current_sentences))

            current_sentences = []
            current_word_count = 0

        current_sentences.append(sentence)
        current_word_count += sentence_words

    # Add the remaining sentences.
    if current_sentences:
        chunks.append(" ".join(current_sentences))

    # Merge a short final chunk with the preceding chunk.
    if (
        len(chunks) >= 2
        and count_words(chunks[-1]) < MIN_WORDS
    ):
        chunks[-2] += " " + chunks[-1]
        chunks.pop()

    # Retain only chunks meeting the minimum size.
    chunks = [
        chunk
        for chunk in chunks
        if count_words(chunk) >= MIN_WORDS
    ]

    return chunks


# --------------------------------------------------
# Feature extraction and dataset construction
# --------------------------------------------------

def main():

    records = []

    files = sorted(INPUT_DIR.rglob("*.txt"))

    oversized_chunks = []
    total_sentences = 0

    for file_path in files:

        author_folder = file_path.parent.name

        text = file_path.read_text(
            encoding="utf-8",
            errors="replace"
        )

        text = clean_gutenberg_text(text)

        sentences = split_into_sentences(text)
        chunks = split_into_sentence_chunks(text)

        total_sentences += len(sentences)

        for index, chunk in enumerate(chunks, start=1):

            word_count = count_words(chunk)

            # Record unusually large chunks for inspection.
            if word_count > TARGET_WORDS * 1.5:
                oversized_chunks.append({
                    "file": file_path.name,
                    "chunk": index,
                    "word_count": word_count
                })

            # Extract the original eight features.
            baseline = extract_baseline_features(chunk)

            # Extract the additional 27 features.
            additional = extract_additional_features(chunk)

            features = {
                **baseline,
                **additional
            }

            records.append({
                "sample_id": f"{file_path.stem}_chunk_{index}",
                "author_id": "other_human",
                "comparison_author": author_folder,
                "assistance_type": "human_only",
                "source_file": file_path.name,
                "chunk_number": index,
                "word_count": word_count,
                **features
            })

        print(
            f"{file_path.name}: "
            f"{len(sentences)} sentences, "
            f"{len(chunks)} chunks"
        )

    # --------------------------------------------------
    # Save dataset
    # --------------------------------------------------

    result = pd.DataFrame(records)

    if result.empty:
        raise RuntimeError(
            "No comparison samples were generated."
        )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    result.to_csv(OUTPUT_FILE, index=False)

    metadata_columns = {
        "sample_id",
        "author_id",
        "comparison_author",
        "assistance_type",
        "source_file",
        "chunk_number",
        "word_count"
    }

    feature_columns = [
        column
        for column in result.columns
        if column not in metadata_columns
    ]

    # --------------------------------------------------
    # Report
    # --------------------------------------------------

    print("\nSENTENCE-AWARE PROCESSING COMPLETE")
    print("-----------------------------------")

    print("Files processed:", len(files))
    print("Total sentences:", total_sentences)
    print("Total chunks:", len(result))
    print("Features extracted:", len(feature_columns))

    print(
        "Average chunk size:",
        round(result["word_count"].mean(), 2)
    )

    print(
        "Minimum chunk size:",
        result["word_count"].min()
    )

    print(
        "Maximum chunk size:",
        result["word_count"].max()
    )

    print("Saved to:", OUTPUT_FILE)

    print("\nSamples by comparison author:")
    print(result.groupby("comparison_author").size())

    print("\nOversized chunks (> 1,500 words):")

    if oversized_chunks:
        for item in oversized_chunks:
            print(
                f"{item['file']} | "
                f"Chunk {item['chunk']} | "
                f"{item['word_count']} words"
            )
    else:
        print("None")

    print(
        "\nMissing values:",
        result.isna().sum().sum()
    )

    if len(feature_columns) != 35:
        print(
            "\nWARNING: Expected 35 features, "
            f"found {len(feature_columns)}."
        )


if __name__ == "__main__":
    main()

