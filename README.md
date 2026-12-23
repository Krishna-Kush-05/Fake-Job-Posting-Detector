# Fake Job Posting Detector

An NLP classification project that screens a job advertisement for patterns associated with fraudulent postings. The Streamlit app combines text features and three posting attributes to return a risk flag and practical verification checks. It is a decision-support prototype, not proof that a posting is genuine or fraudulent.

## Pipeline

```text
Job title + description → clean text → TF-IDF (unigrams + bigrams)
Remote job / company logo / screening questions → three binary features
                              ↓
                 Sparse feature vector → Linear SVM → risk flag
```

The text preprocessing removes URLs, HTML, non-alphabetic characters and English stopwords, then lemmatizes words using NLTK. The training script performs a stratified 80:20 split before fitting TF-IDF, compares five classifiers and selects the highest fraud-class F1 score.

## Dataset and recorded evaluation

The saved [model metadata](models/model_metadata.json) records 17,590 modeling rows, including 856 fraudulent postings (about 4.9%). The 14,072 training rows and 3,518 test rows use random seed 42. The [committed evaluation CSV](reports/model_metrics.csv) reports:

| Model | Accuracy | Fraud precision | Fraud recall | Fraud F1 |
|---|---:|---:|---:|---:|
| Linear SVM **(selected)** | 97.50% | 84.30% | 59.65% | 0.699 |
| Balanced Linear SVM | 96.73% | 63.86% | 75.44% | 0.692 |
| Random Forest | 97.58% | 98.86% | 50.88% | 0.672 |
| Logistic Regression | 96.79% | 91.43% | 37.43% | 0.531 |
| Naive Bayes | 96.56% | 90.32% | 32.75% | 0.481 |

The selected Linear SVM gives the strongest fraud-class F1 in the recorded comparison. Because fraudulent examples are rare, accuracy alone is misleading. Balanced Linear SVM detected more fraudulent examples but produced more false alarms.

These are the stored results, not a new benchmark. Since model selection used these test-set scores, they are not an untouched final evaluation; a separate independent holdout would provide a stronger estimate.

## Run locally

The trained classifier and TF-IDF vectorizer are included under `models/`.

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run Streamlit_app.py
```

To retrain, provide the matching Kaggle `fake_job_postings.csv` in `data/`, then run:

```bash
python train_model.py
```

The script saves the new model and vectorizer together, plus metrics and metadata. This replaces local artifacts, so preserve previous copies if comparing runs. NLTK resources download automatically as needed.

## Repository layout

- [`Streamlit_app.py`](Streamlit_app.py) — interactive application and inference.
- [`train_model.py`](train_model.py) — training and evaluation.
- `notebook/EDA.ipynb` — exploratory data analysis.
- `models/` — matching trained model, TF-IDF vectorizer and metadata.
- `reports/model_metrics.csv` — recorded classifier comparison.
- `data/` — dataset location.

## Limitations

- The chosen model misses a meaningful fraction of fraudulent examples and can mislabel legitimate posts.
- A Linear SVM's decision margin is not a calibrated fraud probability.
- Use employer websites, verified recruitment channels and independent checks before sharing personal details or paying fees.
- Future work: independent temporal/duplicate-aware evaluation, class imbalance experiments, explainability and monitoring for new scam patterns.
