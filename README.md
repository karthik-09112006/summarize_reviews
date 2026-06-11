### **Problem Statement**

Hotels and hospitality businesses receive a massive, continuous influx of unstructured customer reviews across multiple platforms. Manually reading and aggregating these reviews to identify operational bottlenecks is highly unscalable and prone to human bias. While routing this data through commercial Large Language Models (LLMs) provides deep contextual understanding, it introduces linear scaling costs (API token burn) and latency. For daily, high-throughput batch processing, relying on external, paid generative AI APIs is financially inefficient and computationally excessive for the core requirement of isolating major operational complaints.

### **The Solution**

We developed a **Token-Free Review Analytics Agent**, a localized Natural Language Processing (NLP) pipeline that provides zero-cost, high-speed sentiment analysis and issue extraction. By bypassing external LLM dependencies, the system processes thousands of reviews instantaneously on local hardware.

The architecture consists of two primary operational phases wrapped in an interactive Streamlit dashboard:

1. **Sentiment Categorization (Supervised ML):** Raw review data undergoes rigorous NLP preprocessing (lemmatization, stop-word removal via `spaCy`). The cleaned text is vectorized and passed through a locally trained Logistic Regression model, achieving high-accuracy binary classification (Positive/Negative) to filter out satisfactory experiences.
2. **Complaint Extraction (Statistical NLP):**
The isolated subset of negative reviews is processed using Term Frequency-Inverse Document Frequency (TF-IDF). The algorithm extracts and ranks the most statistically significant N-grams (2-word and 3-word combinations), mathematically bubbling up the most severe, recurring operational drawbacks (e.g., "slow service," "broken ac") without requiring generative AI interpretation.
