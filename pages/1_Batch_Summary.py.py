import streamlit as st
import joblib
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer

st.title("📊 Quick Batch Summary")
st.write("Paste a few reviews below to instantly categorize them and find the primary issue.")

# Load your local ML models into memory (cached so it only loads once)
@st.cache_resource
def load_models():
    model = joblib.load('sentiment_model.pkl')
    vectorizer = joblib.load('tfidf_vectorizer.pkl')
    nlp = spacy.load('en_core_web_sm')
    return model, vectorizer, nlp

try:
    model, vectorizer, nlp = load_models()
except Exception:
    st.error("Error loading models. Ensure 'sentiment_model.pkl' and 'tfidf_vectorizer.pkl' are in the main folder.")
    st.stop()

def clean_text(text):
    doc = nlp(str(text).lower())
    tokens = [token.lemma_ for token in doc if not token.is_stop and not token.is_punct and token.is_alpha]
    return " ".join(tokens)

# The UI Input Component
user_input = st.text_area("Paste new reviews here (one per line):", height=200, placeholder="The room was perfectly clean.\nThe AC was broken and staff was rude.")

# The UI Action Button
if st.button("Analyze Batch"):
    if user_input.strip():
        # Split the text box into individual lines
        reviews = [r.strip() for r in user_input.split('\n') if r.strip()]
        
        with st.spinner("Analyzing sentiments locally..."):
            cleaned = [clean_text(r) for r in reviews]
            vectors = vectorizer.transform(cleaned)
            predictions = model.predict(vectors)
            
            neg_reviews = [reviews[i] for i in range(len(reviews)) if predictions[i] == 'Negative']
            pos_count = len(reviews) - len(neg_reviews)
            
            # The UI Output Components (Metrics)
            st.markdown("---")
            col1, col2 = st.columns(2)
            col1.metric("Positive Reviews 🟢", pos_count)
            col2.metric("Negative Reviews 🔴", len(neg_reviews))
            
            # Extract Major Drawback
            if neg_reviews:
                st.subheader("🚨 Primary Drawback Detected")
                cleaned_bad = [clean_text(r) for r in neg_reviews]
                issue_vec = TfidfVectorizer(ngram_range=(2, 3), max_features=1)
                try:
                    issue_matrix = issue_vec.fit_transform(cleaned_bad)
                    top_issue = issue_vec.get_feature_names_out()[0].title()
                    st.error(f"**{top_issue}**")
                except ValueError:
                    st.info("Not enough negative patterns to extract a cohesive multi-word phrase.")
            else:
                st.success("No major drawbacks detected! 🎉")
    else:
        st.warning("Please paste some text into the box first.")