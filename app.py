import re
import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = "model/imdb_sentiment_pipeline.joblib"

st.set_page_config(page_title="IMDB Movie Review Sentiment", page_icon="🎬", layout="centered")


def clean_html(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", str(text))
    return re.sub(r"\s+", " ", text).strip()


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:
    model = load_model()
except FileNotFoundError:
    st.error("Model not found. Run `python train_model.py` first to train on IMDB Dataset.csv.")
    st.stop()

st.title("🎬 IMDB Movie Review Sentiment Analyzer")
st.write("Trained on 50,000 IMDB movie reviews to classify sentiment as **positive** or **negative**.")

tab1, tab2 = st.tabs(["Single Review", "Batch File Upload"])

with tab1:
    samples = {
        "Select a sample review...": "",
        "Positive Review": "Wow! A wonderful little production with brilliant acting, sharp writing, and seamless editing.",
        "Negative Review": "A complete waste of two hours. The plot made no sense and the dialogue was painfully dull.",
        "Mixed / Subtle Review": "The cinematography and soundtrack were impressive, though the pacing dragged badly in the second half."
    }
    selected = st.selectbox("Try a sample movie review:", list(samples.keys()))
    user_review = st.text_area("Enter a movie review:", value=samples[selected], height=150)

    if st.button("Analyze Sentiment", type="primary"):
        cleaned = clean_html(user_review)
        if not cleaned:
            st.warning("Please enter a review first.")
        else:
            pred = model.predict([cleaned])[0]
            probs = model.predict_proba([cleaned])[0]
            classes = model.classes_
            confidence = max(probs) * 100

            if pred == "positive":
                st.success(f"Sentiment: **POSITIVE** ({confidence:.1f}% confidence)")
            else:
                st.error(f"Sentiment: **NEGATIVE** ({confidence:.1f}% confidence)")

            prob_df = pd.DataFrame({
                "Sentiment": classes,
                "Probability": probs
            }).set_index("Sentiment")
            st.bar_chart(prob_df)

with tab2:
    uploaded_file = st.file_uploader("Upload a CSV or JSON file", type=["csv", "json"])
    if uploaded_file is not None:
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            try:
                df = pd.read_json(uploaded_file)
            except ValueError:
                uploaded_file.seek(0)
                df = pd.read_json(uploaded_file, lines=True)

        st.write("Preview:", df.head(3))
        default_idx = list(df.columns).index("review") if "review" in df.columns else 0
        text_col = st.selectbox("Select text column:", df.columns, index=default_idx)

        if st.button("Predict Batch"):
            cleaned_texts = df[text_col].fillna("").apply(clean_html)
            df["predicted_sentiment"] = model.predict(cleaned_texts)
            probs = model.predict_proba(cleaned_texts)
            df["confidence"] = probs.max(axis=1).round(4)

            st.success(f"Processed {len(df)} rows!")
            st.dataframe(df.head(20))

            csv_bytes = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Predictions CSV",
                data=csv_bytes,
                file_name="imdb_predictions.csv",
                mime="text/csv"
            )

            