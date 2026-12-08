
from pathlib import Path
import re
import pandas as pd

# Project root
ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "data/processed/compact_behavioral_dataset.csv"
OUTPUT = ROOT / "data/processed/chronological_behavioral_dataset.csv"

# First publication years...
publication_years = {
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

def normalize(value):
    value = str(value).lower()
    value = re.sub(r"\.txt$", "", value)
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return value.strip("_")

def get_period(year):
    if pd.isna(year):
        return "Unknown"
    if year <= 1838:
        return "Early"
    elif year <= 1843:
        return "Middle"
    return "Late"


def main():
    df = pd.read_csv(INPUT)

    # finding the column identifying each story...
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
            f"Could not identify story column. "
            f"Available columns: {list(df.columns)}"
        )

    normalized_dates = {
        normalize(story): year
        for story, year in publication_years.items()
    }

    df["story_key"] = df[story_column].apply(normalize)

    df["first_publication_year"] = (
        df["story_key"].map(normalized_dates)
    )

    # The Domain of Arnheim was originally published
    # as The Landscape Garden in 1842, then revised
    # and retitled in 1847.
    df["version_publication_year"] = pd.NA
    domain_mask = df["story_key"].str.contains(
        "domain_of_arnheim", na=False
    )
    df.loc[domain_mask, "version_publication_year"] = 1847

    df["chronological_period"] = (
        df["first_publication_year"].apply(get_period)
    )

    unmatched = df.loc[
        df["first_publication_year"].isna(),
        story_column
    ].drop_duplicates()

    if not unmatched.empty:
        print("\nWARNING: These stories were not matched:")
        print(unmatched.to_string(index=False))

    df.to_csv(OUTPUT, index=False)

    print("\nChronological metadata added.")
    print(f"Input:  {INPUT}")
    print(f"Output: {OUTPUT}")

    print("\nStories by chronological period:")
    print(
        df.drop_duplicates("story_key")
          ["chronological_period"]
          .value_counts()
    )

    print("\nPublication-year summary:")
    print(
        df.groupby("first_publication_year", dropna=False)
          .size()
          .sort_index()
    )


if __name__ == "__main__":
    main()
