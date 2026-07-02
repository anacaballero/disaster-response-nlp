# NLP Multi-Label Classification Pipeline — Disaster Response

End-to-end NLP pipeline for classifying disaster response messages into 36 emergency categories (medical help, water, food, shelter, search and rescue, infrastructure, etc.).

## Architecture

1. **ETL Pipeline** — loads raw disaster messages, merges with category labels, cleans and stores in SQLite
2. **ML Pipeline** — NLTK tokenization + lemmatization → TF-IDF → Random Forest classifier, wrapped in scikit-learn `Pipeline` with `GridSearchCV`
3. **Web Dashboard** — Flask application for real-time message classification (enter any message → model outputs activated emergency categories)

## Key techniques

- Multi-label classification (36 simultaneous binary classifiers)
- Custom NLTK tokenizer with URL detection, lemmatization, and stopword removal
- `Pipeline` + `GridSearchCV` for systematic hyperparameter search
- SQLite for ETL result storage

## Stack

NLTK · scikit-learn · pandas · SQLite · Flask · joblib

**Dataset:** ~26,000 real disaster response messages (FigureEight/Appen)
