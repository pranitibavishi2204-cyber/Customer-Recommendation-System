# 🛍️ Customer Recommendation System

## Project Overview
A Machine Learning-based Customer Recommendation System that provides personalized product recommendations based on customer purchasing behaviour.

The project uses User-Based Collaborative Filtering and Cosine Similarity to identify customers with similar purchasing patterns and recommend products they have not previously purchased.

## 🚀 Live Application
[Click beside to try the Customer Recommendation System](https://customer-recommendation-system-7vpr6opvcirrvqi92w5b85.streamlit.app/)

## Features
- Customer selection through an interactive interface.
- Personalized product recommendations.
- Recommendation ranking based on similarity scores.
- Interactive Streamlit dashboard.

## Machine Learning Algorithm
**User-Based Collaborative Filtering**

Cosine Similarity is used to measure similarities between customers based on their purchase history.

## 📊 Dataset
Online Retail Dataset from the UCI Machine Learning Repository.

Dataset: https://archive.ics.uci.edu/dataset/352/online+retail

## 🛠️ Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- SciPy
- Joblib
- Streamlit
- Google Colab
- GitHub

## Project Structure
```text
Customer-Recommendation-System/
│
├── app.py
├── requirements.txt
├── customer_product_matrix.npz
├── metadata.pkl
└── README.md
```

## ⚙️ Installation and Usage

1. Clone the repository:
```bash
git clone https://github.com/YOUR-USERNAME/Customer-Recommendation-System.git
```

2. Navigate to the project directory:
```bash
cd Customer-Recommendation-System
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Run the Streamlit application:
```bash
streamlit run app.py
```

## Model Evaluation
A basic Precision@10 evaluation was implemented as an initial recommendation-quality experiment.

## Project Objective
To demonstrate how Machine Learning techniques can be applied to customer purchase behaviour to generate personalized product recommendations.

## Developed By
Praniti Bavishi

**Machine Learning | Artificial Intelligence | Python**
