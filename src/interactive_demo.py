
import streamlit as st
import pandas as pd
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from extract_longitudinal_features import extract_features as extract_original
from extract_additional_features import extract_features as extract_additional


# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Edgar Allan Poe - Stylometric Analyzer",
    page_icon="📖",
    layout="wide"
)

POE_PATH = "data/processed/poe_features_35_sentence_chunks.csv"
HUMAN_PATH = "data/processed/other_human_features_35_sentence_chunks.csv"

FEATURES = [
    "average_sentence_length",
    "sentence_length_std",
    "type_token_ratio",
    "average_word_length",
    "word_length_std",
    "pronoun_frequency_per_1000_words",
    "comma_frequency_per_1000_words",
    "semicolon_frequency_per_1000_words",
    "hapax_ratio",
    "function_word_frequency_per_1000_words",
    "article_frequency_per_1000_words",
    "conjunction_frequency_per_1000_words",
    "preposition_frequency_per_1000_words",
    "question_frequency_per_1000_words",
    "exclamation_frequency_per_1000_words",
    "the_frequency",
    "a_frequency",
    "an_frequency",
    "and_frequency",
    "but_frequency",
    "or_frequency",
    "if_frequency",
    "while_frequency",
    "although_frequency",
    "because_frequency",
    "of_frequency",
    "to_frequency",
    "in_frequency",
    "on_frequency",
    "at_frequency",
    "by_frequency",
    "with_frequency",
    "from_frequency",
    "for_frequency",
    "as_frequency",
]


# LOAD REFERENCE DATA
# ============================================================

@st.cache_data
def load_data():

    poe = pd.read_csv(POE_PATH)
    human = pd.read_csv(HUMAN_PATH)

    missing_poe = set(FEATURES) - set(poe.columns)
    missing_human = set(FEATURES) - set(human.columns)

    if missing_poe or missing_human:
        raise ValueError(
            f"Missing features. Poe: {missing_poe}; "
            f"Human: {missing_human}"
        )

    poe = poe.dropna(subset=FEATURES)
    human = human.dropna(subset=FEATURES)

    return poe, human


# TRAIN POE VS OTHER-HUMAN MODEL
# ============================================================

@st.cache_resource
def train_model():

    poe, human = load_data()

    X_poe = poe[FEATURES]
    X_human = human[FEATURES]

    X = pd.concat(
        [X_poe, X_human],
        ignore_index=True
    )

    # 1 = Edgar Allan Poe
    # 0 = Other human authors

    y = np.concatenate([
        np.ones(len(X_poe)),
        np.zeros(len(X_human))
    ])

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=42
        ))
    ])

    model.fit(X, y)

    return model, poe, human


# EXTRACT FEATURES FROM SUBMITTED TEXT

def extract_text_features(text):

    original = extract_original(text)
    additional = extract_additional(text)

    features = {
        **original,
        **additional
    }

    missing = set(FEATURES) - set(features.keys())

    if missing:
        raise ValueError(
            f"Feature extraction did not produce: {missing}"
        )

    values = {
        feature: features[feature]
        for feature in FEATURES
    }

    return pd.DataFrame([values], columns=FEATURES)


# ANALYSIS
# ============================================================

def analyze_text(text, model):

    input_features = extract_text_features(text)

    probabilities = model.predict_proba(input_features)[0]

    poe_index = list(model.classes_).index(1)

    poe_score = probabilities[poe_index]

    scaler = model.named_steps["scaler"]
    classifier = model.named_steps["classifier"]

    scaled_features = scaler.transform(input_features)[0]

    contributions = (
        scaled_features * classifier.coef_[0]
    )

    contribution_df = pd.DataFrame({
        "Feature": FEATURES,
        "Contribution": contributions
    })

    contribution_df = contribution_df.sort_values(
        "Contribution",
        ascending=False
    )

    return input_features, poe_score, contribution_df


# USER INTERFACE
# ============================================================

st.title("Edgar Allan Poe: Stylometric Resemblance Analyzer")

# ============================================================
# LOAD MODEL
# ============================================================

try:

    model, poe_data, human_data = train_model()

except Exception as error:

    st.error(f"Could not load or train the model: {error}")
    st.stop()


# REFERENCE CORPUS INFORMATION
# ============================================================

st.subheader("Reference corpus")

col1, col2, col3 = st.columns(3)

col1.metric("Poe samples", len(poe_data))
col2.metric("Other human samples", len(human_data))
col3.metric("Stylometric features", len(FEATURES))

st.caption(
    "Poe: sentence-aware chunks from 22 stories. "
    "Comparison: sentence-aware chunks from Bierce, Hawthorne, and Melville."
)

st.divider()


# ============================================================
# TEXT INPUT
# ============================================================

st.subheader("Submit a writing sample")

text = st.text_area(
    "Paste the text you want to analyze:",
    height=250,
    placeholder="Paste a passage here..."
)

word_count = len(text.split())

st.caption(f"Word count: {word_count}")

if st.button("Analyze text", type="primary"):

    if word_count < 100:
        st.warning(
            "The sample contains fewer than 100 words. "
            "Stylometric measurements may be unstable."
        )

    if word_count < 10:
        st.error("Please enter at least 10 words.")
        st.stop()

    try:

        input_features, poe_score, contributions = analyze_text(
            text,
            model
        )

        st.divider()

        # ----------------------------------------------------
        # RESULT
        # ----------------------------------------------------

        st.subheader("Poe resemblance analysis")

        st.metric(
            "Poe-class model score",
            f"{poe_score * 100:.2f}%"
        )

        if poe_score >= 0.5:
            st.success(
                "The model classifies this sample as closer to "
                "the Poe reference class."
            )
        else:
            st.info(
                "The model classifies this sample as not close to"
                " the Poe's writing style."
            )

        st.progress(float(poe_score))

        st.caption(
            "This score is the model's estimated Poe-class score, "
            "not a calibrated probability of authorship."
        )

        # ----------------------------------------------------
        # FEATURE CONTRIBUTIONS
        # ----------------------------------------------------

        st.divider()

        positive = contributions.head(10)

        negative = contributions.tail(10).sort_values(
            "Contribution"
        )

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Features pushing toward Poe**")
            st.bar_chart(
                positive.set_index("Feature")["Contribution"]
            )

        with col2:
            st.markdown("**Features pushing away from Poe**")
            st.bar_chart(
                negative.set_index("Feature")["Contribution"]
            )

        # ----------------------------------------------------
        # COMPLETE FEATURE TABLE
        # ----------------------------------------------------

        st.divider()

        st.subheader("Extracted stylometric features")

        st.dataframe(
            input_features.T.rename(
                columns={0: "Submitted Text"}
            ),
            use_container_width=True
        )

        # ----------------------------------------------------
        # DOWNLOAD
        # ----------------------------------------------------

        csv = input_features.to_csv(index=False)

        st.download_button(
            "Download extracted features",
            data=csv,
            file_name="poe_analysis_features.csv",
            mime="text/csv"
        )

    except Exception as error:

        st.error(f"Analysis failed: {error}")
        st.exception(error)
