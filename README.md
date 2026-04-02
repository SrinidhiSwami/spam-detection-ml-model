# SMS Spam Detection

A machine learning project that classifies SMS messages as **spam** or **ham** (not spam) using three different classification algorithms, all evaluated on the same dataset and feature pipeline.

## Dataset

- **Source file:** `spam.csv` (encoded in `latin-1`)
- **Raw columns:** `v1` (label), `v2` (message text), plus unnamed/redundant columns
- **Labels:** `ham` → `0`, `spam` → `1`
- **Split:** 80% training / 20% validation (`random_state=42`)

## Pipeline

### 1. Preprocessing
- Irrelevant columns are dropped; columns are renamed to `label` and `text`
- Labels are mapped: `ham` → `0`, `spam` → `1`
- Text is cleaned with a custom `clean_text()` function:
  - Strips HTML tags (`<...>`)
  - Collapses whitespace
  - Lowercases and strips leading/trailing spaces

### 2. Feature Extraction — TF-IDF
All three models share the same vectorizer:

```python
TfidfVectorizer(
    max_features=100000,
    ngram_range=(1, 2),   # unigrams and bigrams
    min_df=3,
    stop_words='english'
)
```

### 3. Models

| Model | Key Hyperparameters | Accuracy | Spam F1 |
|---|---|---|---|
| Logistic Regression | `C=0.4`, `solver='saga'`, `class_weight='balanced'` | 98% | 0.91 |
| Multinomial Naive Bayes | `alpha=0.1` | 98% | 0.93 |
| Support Vector Machine | `C=0.5`, `kernel='linear'`, `probability=True` | 98% | 0.92 |

Each model is evaluated with a **classification report** and an **ROC curve**.

## Model Persistence

Trained models and the vectorizer are saved using `joblib`:

```
lr.plk      # Logistic Regression model
nb.plk      # Naive Bayes model
svm.plk     # SVM model
tfid.plk    # TF-IDF vectorizer
```

## Inference

Each model has a corresponding prediction function. Example:

```python
# Logistic Regression
predict_text_lr("win bumper prize worth 1000000!!!!!")  # → spam

# Naive Bayes
predict_text_nb("hello, I am John")                    # → ham

# SVM
predict_text_svm("win bumper prize worth 1000000!!!!!") # → spam
```

## Requirements

```
pandas
numpy
scikit-learn
matplotlib
joblib
```

## Usage

1. Place `spam.csv` in the working directory.
2. Open and run the notebook `spam-detection.ipynb` top to bottom.
3. Trained models will be saved as `.plk` files for later inference.
