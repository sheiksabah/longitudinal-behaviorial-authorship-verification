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

# Configuration
INPUT_DIR = Path("data/processed/corpus")
CHUNKS_DIR = Path("data/processed/chunks_sentence_aware/poe")
OUTPUT_FILE = Path(
    "data/processed/poe_features_35_sentence_chunks.csv"
)

TARGET_WORDS = 1000
MIN_WORDS = 500

WORD_PATTERN = re.compile(r"\b[\w']+\b")

PUBLICATION_YEARS = {
    "a_descent_into_the_maelstrom": 1841,
    "berenice": 1835,
    "the_black_cat": 1843,
    "the_cask_of_amontillado": 1846,
    "the_domain_of_arnheim": 1842,
    "eleonora": 1841,
    "the_facts_in_the_case_of_m_valdemar": 1845,
    "the_fall_of_the_house_of_usher": 1839,
    "the_imp_of_the_perverse": 1845,
    "the_island_of_the_fay": 1841,
    "landor_s_cottage": 1849,
    "mesmeric_revelation": 1844,
    "the_masque_of_the_red_death": 1842,
    "the_pit_and_the_pendulum": 1842,
    "the_premature_burial": 1844,
    "the_purloined_letter": 1844,
    "silence_a_fable": 1838,
    "the_tell_tale_heart": 1843,
    "the_thousand_and_second_tale_of_scheherazade": 1845,
    "von_kempelen_and_his_discovery": 1849,
    "william_wilson": 1839,
    "the_assignation": 1834,
}


def count_words(text):
    return len(WORD_PATTERN.findall(text))


def split_into_sentences(text):
    sentences = re.findall(r"[^.!?]+(?:[.!?]+|$)", text)

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip() and count_words(sentence) > 0
    ]


def split_into_sentence_chunks(text):
    sentences = split_into_sentences(text)

    chunks = []
    current_sentences = []
    current_word_count = 0

    for sentence in sentences:
        sentence_words = count_words(sentence)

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

    if current_sentences:
        chunks.append(" ".join(current_sentences))

    if (
        len(chunks) >= 2
        and count_words(chunks[-1]) < MIN_WORDS
    ):
        chunks[-2] += " " + chunks[-1]
        chunks.pop()

    return [
        chunk for chunk in chunks
        if count_words(chunk) >= MIN_WORDS
    ]


def get_period(year):
    if year <= 1838:
        return "Early"
    elif year <= 1843:
        return "Middle"
    return "Late"


def main():
    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)

    records = []
    oversized_chunks = []

    files = sorted(INPUT_DIR.glob("*.txt"))

    if not files:
        raise FileNotFoundError(f"No Poe stories found in {INPUT_DIR}")

    for file_path in files:
        story = file_path.stem
        year = PUBLICATION_YEARS.get(story)

        if year is None:
            print(f"WARNING: No publication year for {story}")
            continue

        text = file_path.read_text(
            encoding="utf-8",
            errors="replace"
        )

        chunks = split_into_sentence_chunks(text)

        story_dir = CHUNKS_DIR / story
        story_dir.mkdir(parents=True, exist_ok=True)

        for index, chunk in enumerate(chunks, start=1):
            word_count = count_words(chunk)

            chunk_file = story_dir / f"chunk_{index:03}.txt"
            chunk_file.write_text(chunk, encoding="utf-8")

            features = extract_baseline_features(chunk)
            additional = extract_additional_features(chunk)

            record = {
                "story": story,
                "chunk": index,
                "word_count": word_count,
                "first_publication_year": year,
                "version_publication_year": (
                    1847 if story == "the_domain_of_arnheim" else pd.NA
                ),
                "chronological_period": get_period(year),
            }

            record.update(features)
            record.update(additional)

            records.append(record)

            if word_count > TARGET_WORDS * 1.5:
                oversized_chunks.append(
                    (story, index, word_count)
                )

        print(
            f"{story}: {len(chunks)} chunks "
            f"(year: {year})"
        )

    df = pd.DataFrame(records)
    df.to_csv(OUTPUT_FILE, index=False)

    print("\n===== PROCESSING SUMMARY =====")
    print(f"Stories processed: {df['story'].nunique()}")
    print(f"Total chunks: {len(df)}")
    print(f"Total columns: {len(df.columns)}")
    print(f"Average words/chunk: {df['word_count'].mean():.2f}")
    print(f"Minimum words/chunk: {df['word_count'].min()}")
    print(f"Maximum words/chunk: {df['word_count'].max()}")
    print(f"Missing values: {df.isna().sum().sum()}")

    print("\nChunks by chronological period:")
    print(df.groupby("chronological_period")["story"].nunique())

    print("\nOversized chunks (>1500 words):")
    for story, index, count in oversized_chunks:
        print(f"{story}, chunk {index}: {count} words")

    print(f"\nSaved dataset: {OUTPUT_FILE}")
    print(f"Saved chunk files: {CHUNKS_DIR}")


if __name__ == "__main__":
    main()
