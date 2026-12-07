
from pathlib import Path
from collections import Counter
import re
import pandas as pd

INPUT_DIR = Path("data/processed/chunks")
OUTPUT_FILE = Path("data/processed/additional_chunk_features.csv")

ARTICLES = {"a", "an", "the"}

PRONOUNS = {
    "i", "me", "my", "mine", "we", "us", "our", "ours",
    "you", "your", "yours", "he", "him", "his",
    "she", "her", "hers", "it", "its",
    "they", "them", "their", "theirs",
    "this", "that", "these", "those"
}

CONJUNCTIONS = {
    "and", "but", "or", "nor", "for", "yet", "so",
    "although", "because", "since", "unless", "while",
    "whereas", "if", "whether", "though"
}

PREPOSITIONS = {
    "about", "above", "across", "after", "against", "along",
    "among", "around", "at", "before", "behind", "below",
    "beneath", "beside", "between", "beyond", "by", "down",
    "during", "for", "from", "in", "inside", "into", "near",
    "of", "off", "on", "onto", "out", "outside", "over",
    "through", "throughout", "to", "toward", "under",
    "until", "up", "upon", "with", "within", "without"
}

FUNCTION_WORDS = (
    ARTICLES | PRONOUNS | CONJUNCTIONS | PREPOSITIONS
)

INDIVIDUAL_FUNCTION_WORDS = [
    "the", "a", "an", "and", "but",
    "or", "if", "while", "although", "because",
    "of", "to", "in", "on", "at",
    "by", "with", "from", "for", "as"
]


def extract_features(text):
    words = re.findall(r"\b[\w']+\b", text.lower())
    word_count = len(words)

    if word_count == 0:
        return {}

    word_counts = Counter(words)

    word_lengths = [len(word) for word in words]

    hapax_count = sum(
        1 for count in word_counts.values() if count == 1
    )

    function_word_count = sum(
        word_counts[word] for word in FUNCTION_WORDS
    )

    pronoun_count = sum(
        word_counts[word] for word in PRONOUNS
    )

    article_count = sum(
        word_counts[word] for word in ARTICLES
    )

    conjunction_count = sum(
        word_counts[word] for word in CONJUNCTIONS
    )

    preposition_count = sum(
        word_counts[word] for word in PREPOSITIONS
    )

    features = {
        "hapax_ratio": hapax_count / word_count,

        "function_word_frequency_per_1000_words":
            function_word_count / word_count * 1000,

        "article_frequency_per_1000_words":
            article_count / word_count * 1000,

        "conjunction_frequency_per_1000_words":
            conjunction_count / word_count * 1000,

        "preposition_frequency_per_1000_words":
            preposition_count / word_count * 1000,

        "question_frequency_per_1000_words":
            text.count("?") / word_count * 1000,

        "exclamation_frequency_per_1000_words":
            text.count("!") / word_count * 1000
    }

    # Individual function-word frequencies.
    for word in INDIVIDUAL_FUNCTION_WORDS:
        features[f"{word}_frequency"] = (
            word_counts[word] / word_count * 1000
        )

    return features


def main():
    results = []

    for story_dir in sorted(INPUT_DIR.iterdir()):
        if not story_dir.is_dir():
            continue

        for chunk_file in sorted(story_dir.glob("*.txt")):
            text = chunk_file.read_text(encoding="utf-8")

            features = extract_features(text)

            if not features:
                continue

            words = re.findall(r"\b[\w']+\b", text.lower())

            results.append({
                "story": story_dir.name,
                "chunk": chunk_file.stem,
                "word_count": len(words),
                **features
            })

    df = pd.DataFrame(results)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)

    print("Additional feature extraction complete!")
    print(f"Chunks processed: {len(df)}")
    print(f"Features extracted: {len(df.columns) - 3}")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
