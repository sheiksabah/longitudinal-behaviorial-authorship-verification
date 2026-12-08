# Behavioral Authorship Verification

## Overview

With the rapid growth of generative AI, it has become increasingly difficult to distinguish between human-written and AI-generated text. Many existing AI detection approaches analyze a document on its own, looking for general patterns in vocabulary, sentence structure, and other writing characteristics. However, people naturally develop and change their writing styles over time. This raises an interesting question: can we use someone's previous writing to better understand whether a new piece of writing reflects their natural style?

**Behavioral Authorship Verification** explores this idea by looking at writing as something that evolves rather than something that stays the same. The goal of this project was to investigate whether a personalized writing profile, built from an author's previous work, could help identify unusual changes in their writing behavior.

To explore this, I developed a pipeline using Natural Language Processing (NLP), stylometry, statistical analysis, and machine learning. The project focuses on 35 writing features, including sentence length, vocabulary diversity, word usage, punctuation, and other linguistic patterns.

I used the works of Edgar Allan Poe as the primary case study and compared his writing against selected human authors and ChatGPT-generated Poe-inspired stories. I also explored different approaches to anomaly detection and tested whether accounting for chronological changes in writing style could improve the results.

The project includes the data processing pipeline, machine learning experiments, statistical analysis, visualizations, and an interactive web application built with Streamlit.

Rather than trying to build a universal AI detector, this project focuses on understanding the potential and limitations of using an individual's writing history as an additional source of evidence for authorship verification.

## Research Question

**Can a personalized writing model distinguish natural stylistic evolution from AI-assisted changes in an author's writing?**

## Project Components

### 1. Stylometric Feature Extraction

The first step was converting writing samples into numerical features that could be analyzed by machine learning models.

I extracted 35 stylometric features, covering three main areas:

- **Structural features:** Average sentence length and variation in sentence length.
- **Lexical features:** Vocabulary diversity, average word length, hapax ratio, and function-word frequency.
- **Punctuation and grammatical features:** Comma, semicolon, question mark, and exclamation mark frequency, among others.

These features provide a way to compare writing samples based on measurable characteristics rather than relying only on the actual content.

### 2. Authorship Classification

I used Logistic Regression to investigate how well the extracted features could distinguish between different categories of writing.

Two experiments were conducted:

- **Poe vs. Other Human Writers:** Compared Edgar Allan Poe's writing against selected works by Ambrose Bierce, Nathaniel Hawthorne, and Herman Melville.
- **Poe vs. AI-Generated Stories:** Compared Poe's original writing against 20 ChatGPT-generated Poe-inspired stories.

Both experiments used five-fold Stratified Group K-Fold cross-validation. This helped evaluate the models while ensuring that samples from the same original story or source file were kept together during training and testing.

### 3. Anomaly Detection

In addition to classification, I explored ways to identify writing samples that differ from an established writing profile.

For this part, I experimented with:

- Isolation Forest
- Mahalanobis distance
- Ledoit-Wolf covariance estimation

These methods look for unusual patterns in writing based on its stylometric characteristics. They do not directly determine whether a sample was written by AI. Instead, they identify deviations that could be examined further.

### 4. Longitudinal and Temporal Modeling

One of the main ideas behind this project was that an author's writing style can change naturally over time. I wanted to investigate whether accounting for those changes could improve anomaly detection.

To test this, I compared two approaches:

- **Static Baseline:** Uses one overall profile of Poe's writing and measures how much individual stories deviate from it.
- **Longitudinal Model:** Uses chronological trends in stylometric features to account for how Poe's writing characteristics changed over the years.

I started with eight earlier stories as the initial training history and evaluated the models on the remaining 14 stories using chronological validation.

The results were not what I initially expected. The static baseline performed better than the longitudinal model. This suggests that simply adding chronological information does not necessarily improve anomaly detection, especially when the available writing samples are limited.

### 5. Interactive Demonstration

I also built an interactive web application using Streamlit. It allows users to submit a writing sample and see how its stylometric characteristics compare to the writing patterns represented in the dataset.

The application includes:

- Extraction of 35 stylometric features.
- Feature standardization.
- Logistic Regression classification.
- Visualizations showing features that influence the prediction.
- A table displaying the extracted features.
- An option to download the extracted feature data as a CSV file.

The current demonstration compares submitted writing against Poe and selected human comparison authors. It is intended to demonstrate the classification pipeline, not function as a general-purpose AI detector.

## Experimental Results

| Experiment | Model / Approach | Result |
|---|---|---:|
| Poe vs. Other Human Writers | Logistic Regression | 91.26% accuracy |
| Poe vs. Other Human Writers | Logistic Regression | 0.9484 ROC-AUC |
| Poe vs. AI-Generated Stories | Logistic Regression | 100% accuracy |
| Static Baseline | Mahalanobis Distance | 0.8813 error |
| Longitudinal Model | Temporal Trend Modeling | 0.9907 error |

The Poe vs. Other Human experiment achieved 91.26% accuracy and a ROC-AUC score of 0.9484, showing that the model was able to distinguish Poe's writing from the selected comparison authors.

The Poe vs. AI experiment achieved 100% accuracy on the selected dataset. However, this result should be interpreted carefully. The experiment used only 20 ChatGPT-generated Poe-inspired stories, so it does not demonstrate that the model can reliably detect AI-generated writing in general.

The chronological experiment produced a different result. The static baseline had an error of 0.8813, while the longitudinal model had an error of 0.9907. In this experiment, accounting for chronological changes did not improve performance.

## Dataset

The project uses three main collections of writing samples:

| Dataset | Samples | Description |
|---|---:|---|
| Edgar Allan Poe | 22 stories / 95 chunks | Original works by Edgar Allan Poe |
| Other Human Writers | 740 chunks | Works by Ambrose Bierce, Nathaniel Hawthorne, and Herman Melville |
| AI-Generated | 20 stories | ChatGPT-generated Poe-inspired stories |

The texts were processed and converted into stylometric features before being used in the experiments.

## Technologies Used

- **Language:** Python
- **Machine Learning:** Scikit-learn
- **Data Analysis:** Pandas, NumPy
- **Visualization:** Matplotlib
- **Interactive Application:** Streamlit
- **Version Control:** Git and GitHub

## Running the Interactive Demo

The project includes a Streamlit application that runs locally in your browser.

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd longitudinal-behaviorial-authorship-verification
```

### 2. Install the dependencies

Make sure Python is installed. If the repository includes a `requirements.txt` file, install the dependencies with:

```bash
pip install -r requirements.txt
```

### 3. Run the application

From the root directory of the project, run:

```bash
python -m streamlit run src/interactive_demo.py
```

### 4. Open the application

Streamlit should open the application automatically in your browser.

If it doesn't, go to:

```text
http://localhost:8501
```

You can then enter a writing sample and explore the model's prediction, feature contributions, and extracted stylometric features.

## Project Structure

```text
longitudinal-behaviorial-authorship-verification/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── longitudinal/
│
├── notebooks/
│
├── results/
│
├── src/
│   ├── interactive_demo.py
│   ├── expanded_authorship_evaluation.py
│   ├── poe_vs_ai_evaluation.py
│   ├── validate_chronological_model.py
│   ├── isolation_forest_anomaly.py
│   ├── mahalanobis_anomaly.py
│   └── ...
│
└── README.md
```

## Limitations and Future Work

Although the project provides a working research pipeline, there are several limitations worth mentioning.

- The main case study focuses on a historical author rather than writing samples collected from actual individuals over time.
- The AI-generated dataset contains only 20 Poe-inspired stories.
- The experiments did not include a controlled dataset of human writing that was edited or assisted by AI.
- The longitudinal model did not outperform the static baseline in the chronological experiment.
- Stylometric similarities and statistical anomalies alone cannot establish whether someone used AI.

There are several ways this project could be expanded in the future. One direction would be to collect writing samples from actual individuals over an extended period of time. Another would be to conduct controlled experiments involving human-only, AI-assisted, and AI-generated writing. More advanced approaches to modeling changes in writing behavior could also be explored.

## Conclusion

This project allowed me to explore how machine learning and stylometric analysis can be used to study individual writing patterns. I developed a pipeline for extracting writing features, training classification models, identifying anomalies, and comparing static and longitudinal approaches.

One of the biggest takeaways was that writing style is more complicated than a fixed set of linguistic characteristics. People naturally change how they write, and accounting for those changes is not as straightforward as simply adding a timeline to a model.

Although the longitudinal approach did not outperform the static baseline in my experiments, the results helped identify some of the challenges involved in building personalized authorship verification systems. The project provides a starting point for further research into how writing history and behavioral patterns could contribute to authorship analysis in the age of generative AI.
