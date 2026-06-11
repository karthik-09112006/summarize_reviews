import streamlit as st

st.set_page_config(page_title="Review AI", page_icon="🏨", layout="centered")

st.title("🏨 Token-Free Review Analytics")
st.markdown("""
Welcome to the internal dashboard. Use the sidebar to navigate between tools:

* **Batch Summary:** Paste in a handful of new reviews to get a quick sentiment breakdown.
* **Issue Extractor:** Upload a full CSV of monthly reviews to extract the top operational complaints.

*Powered by local Logistic Regression and TF-IDF.*
""")
st.info("👈 Select a tool from the sidebar to get started.")