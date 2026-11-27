import os
import re
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

DATA_PATH = "IMDB Dataset.csv"
TEXT_COL = "review"
LABEL_COL = "sentiment"
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "imdb_sentiment_pipeline.joblib")


def clean_html(text: str) -> str:
    # Remove HTML tags such as <br /><br /> found in IMDB reviews
    text = re.sub(r"<[^>]+>", " ", str(text))
    return re.sub(r"\s+", " ", text).strip()


def main():
    print(f"Loading {DATA_PATH}...")
    df = pd.read_csv(DATA_PATH)

    # Drop any missing values and clean HTML breaks
    df = df[[TEXT_COL, LABEL_COL]].dropna()
    df[TEXT_COL] = df[TEXT_COL].apply(clean_html)
    df = df[df[TEXT_COL] != ""]

    X = df[TEXT_COL]
    y = df[LABEL_COL]

    # 80/20 stratified split (40,000 train / 10,000 test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=30000,
            sublinear_tf=True
        )),
        ("clf", LogisticRegression(max_iter=1000))
    ])

    print("Training model on 40,000 reviews...")
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    print(f"\nTest Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()