import streamlit as st
import pandas as pd
import joblib
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer

st.title("📂 Monthly Issue Extractor")
st.write("Upload your monthly reviews CSV to extract the top 5 operational complaints.")

@st.cache_resource
def load_models():
    model = joblib.load('sentiment_model.pkl')
    vectorizer = joblib.load('tfidf_vectorizer.pkl')
    nlp = spacy.load('en_core_web_sm')
    return model, vectorizer, nlp

try:
    model, vectorizer, nlp = load_models()
except Exception:
    st.error("Error loading models.")
    st.stop()

def clean_text(text):
    doc = nlp(str(text).lower())
    tokens = [token.lemma_ for token in doc if not token.is_stop and not token.is_punct and token.is_alpha]
    return " ".join(tokens)

# The UI File Uploader Component
uploaded_file = st.file_uploader("Upload CSV Document", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    
    # Automatically find the column containing the text
    text_col = 'text' if 'text' in df.columns else 'review_text' if 'review_text' in df.columns else None
        
    if not text_col:
        st.error("Your CSV must contain a column named 'text' or 'review_text'.")
        st.stop()
        
    with st.spinner(f"Processing {len(df)} reviews..."):
        cleaned = [clean_text(r) for r in df[text_col].astype(str)]
        vectors = vectorizer.transform(cleaned)
        df['Predicted_Sentiment'] = model.predict(vectors)
        
        neg_df = df[df['Predicted_Sentiment'] == 'Negative']
        
        # The UI Output Components
        st.markdown("---")
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Reviews", len(df))
        col2.metric("Positive 🟢", len(df) - len(neg_df))
        col3.metric("Negative 🔴", len(neg_df))
        
        if not neg_df.empty:
            st.subheader("🚨 Top 5 Operational Complaints")
            cleaned_bad = [clean_text(r) for r in neg_df[text_col].astype(str)]
            
            issue_vec = TfidfVectorizer(ngram_range=(2, 3), min_df=1, max_features=5)
            try:
                issue_matrix = issue_vec.fit_transform(cleaned_bad)
                scores = zip(issue_vec.get_feature_names_out(), issue_matrix.sum(axis=0).tolist()[0])
                sorted_issues = sorted(scores, key=lambda x: x[1], reverse=True)
                
                for idx, (issue, score) in enumerate(sorted_issues, 1):
                    st.warning(f"**{idx}. {issue.title()}** (Impact Score: {score:.2f})")
            except ValueError:
                st.info("Not enough negative text to extract patterns.")
        else:
            st.success("No negative reviews found!")
            
        # Add a dropdown to see the actual raw data
        with st.expander("View Categorized Data"):
            st.dataframe(df[[text_col, 'Predicted_Sentiment']])