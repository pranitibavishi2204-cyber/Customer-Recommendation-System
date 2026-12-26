
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity

# Page configuration
st.set_page_config(
    page_title="Customer Recommendation System",
    page_icon="🛍️",
    layout="wide"
)

# Load saved model files
@st.cache_resource
def load_model():
    matrix = load_npz("customer_product_matrix.npz")
    metadata = joblib.load("metadata.pkl")
    return matrix, metadata

matrix, metadata = load_model()

customer_ids = metadata["customer_ids"]
product_names = metadata["product_names"]

# Recommendation function
def recommend_products(customer_id, n=10):

    customer_index = customer_ids.index(customer_id)

    customer_vector = matrix[customer_index]

    similarities = cosine_similarity(
        customer_vector,
        matrix
    ).flatten()

    similarities[customer_index] = 0

    top_indices = np.argsort(similarities)[::-1][:10]

    scores = np.asarray(
        matrix[top_indices].T.dot(similarities[top_indices])
    ).flatten()

    purchased = customer_vector.toarray().flatten()

    scores[purchased > 0] = 0

    recommended_indices = np.argsort(scores)[::-1]

    recommended_indices = [
        i for i in recommended_indices
        if scores[i] > 0
    ][:n]

    return pd.DataFrame({
        "Product": [product_names[i] for i in recommended_indices],
        "Recommendation Score": [
            round(float(scores[i]), 3)
            for i in recommended_indices
        ]
    })

# Application interface
st.title("🛍️ Customer Recommendation System")

st.write(
    "Discover personalized product recommendations "
    "using Machine Learning."
)

selected_customer = st.selectbox(
    "Select Customer ID",
    customer_ids
)

if st.button("Get Recommendations"):
    results = recommend_products(selected_customer)

    st.subheader("Recommended Products")

    if results.empty:
        st.info("No recommendations available.")
    else:
        st.dataframe(
            results,
            use_container_width=True
        )

st.caption("Powered by Python, Scikit-learn and Collaborative Filtering")
