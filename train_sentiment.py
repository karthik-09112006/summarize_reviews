import pandas as pd
import joblib
import numpy as np
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split


# Load the dataset.
# The prompt specifies columns named 'text' and 'sentiment'; this script also
# supports the current workspace file by mapping 'review' -> 'text' and
# deriving sentiment from the 'positive'/'negative' indicator columns when needed.
df = pd.read_csv("hotel_reviews.csv")

if "text" not in df.columns and "review" in df.columns:
    df["text"] = df["review"]

if "sentiment" not in df.columns:
    if {"positive", "negative"}.issubset(df.columns):
        df["sentiment"] = np.where(
            df["positive"].astype(int) > 0,
            "Positive",
            np.where(df["negative"].astype(int) > 0, "Negative", "Neutral"),
        )
    else:
        raise ValueError("Expected a 'sentiment' column or 'positive'/'negative' columns in the dataset.")

# Keep only rows with usable text and a binary-style sentiment label.
df = df[["text", "sentiment"]].dropna().copy()
df["text"] = df["text"].astype(str)
df["sentiment"] = df["sentiment"].astype(str).str.strip()

# For the binary sentiment task, retain only Positive/Negative examples.
# This keeps the training objective aligned with the requested sentiment setup.
df = df[df["sentiment"].isin(["Positive", "Negative"])].copy()


# Load spaCy English model.
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    raise RuntimeError(
        "spaCy model 'en_core_web_sm' is not available. "
        "Run: python -m spacy download en_core_web_sm"
    )


def preprocess_text(text: str) -> str:
    """Lowercase, remove punctuation/stop words, and lemmatize text."""
    doc = nlp(text.lower())
    tokens = []
    for token in doc:
        if token.is_space or token.is_punct or token.is_stop or not token.is_alpha:
            continue
        tokens.append(token.lemma_.lower())
    return " ".join(tokens)


# Apply preprocessing to the text column.
df["clean_text"] = df["text"].apply(preprocess_text)

# Split into train and test sets (80/20) with stratification for class balance.
X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"],
    df["sentiment"],
    test_size=0.2,
    random_state=42,
    stratify=df["sentiment"],
)

# Convert cleaned text into TF-IDF features.
tfidf_vectorizer = TfidfVectorizer(lowercase=False, token_pattern=r"(?u)\b\w+\b")
X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
X_test_tfidf = tfidf_vectorizer.transform(X_test)

# Train a Logistic Regression classifier.
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_tfidf, y_train)

# Evaluate on the test set.
predictions = model.predict(X_test_tfidf)
print("Classification Report:")
print(classification_report(y_test, predictions))

# Save the trained model and vectorizer for later use.
joblib.dump(model, "sentiment_model.pkl")
joblib.dump(tfidf_vectorizer, "tfidf_vectorizer.pkl")

print("\nSaved model to sentiment_model.pkl")
print("Saved vectorizer to tfidf_vectorizer.pkl")
