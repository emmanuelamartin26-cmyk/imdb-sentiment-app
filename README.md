# IMDB Movie Review Sentiment Analysis App

A sentiment analysis web application built with **scikit-learn** and **Streamlit**, trained on the 50,000-row IMDB movie review dataset (`review` and `sentiment` columns).

## Project Structure

```text
imdb-sentiment/
├── IMDB Dataset.csv                  # Local dataset (excluded from Git via .gitignore)
├── train.py                          # Cleans HTML tags, trains TF-IDF + Logistic Regression, saves model
├── app.py                            # Interactive Streamlit web app (single review + batch upload)
├── requirements.txt                  # Python dependencies
├── .gitignore                        # Ignores large CSV and cache files
└── model/
    └── imdb_sentiment_pipeline.joblib
    