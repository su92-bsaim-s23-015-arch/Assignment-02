"""
Assignment 02 - Model Comparison UI
Breast Cancer Classification
Author: su92-bsaim-s23-015
"""

import streamlit as st
import numpy as np
import pickle
import os

st.set_page_config(page_title="Breast Cancer Classifier", page_icon="🔬", layout="wide")

BASE        = os.path.dirname(__file__)
MODELS_PATH = os.path.join(BASE, '..', 'saved_models')
PLOTS_PATH  = os.path.join(BASE, '..', 'model', 'plots')

@st.cache_resource
def load_models():
    models = {}
    for name, fname in [('KNN', 'knn'), ('Decision Tree', 'decision_tree'), ('Naive Bayes', 'naive_bayes')]:
        with open(os.path.join(MODELS_PATH, f'{fname}.pkl'), 'rb') as f:
            models[name] = pickle.load(f)
    with open(os.path.join(MODELS_PATH, 'scaler.pkl'), 'rb') as f:
        scaler = pickle.load(f)
    with open(os.path.join(MODELS_PATH, 'feature_names.pkl'), 'rb') as f:
        feature_names = pickle.load(f)
    return models, scaler, feature_names

try:
    models, scaler, feature_names = load_models()
    loaded = True
except:
    loaded = False

st.title("🔬 Breast Cancer Classifier")
st.markdown("**Assignment 02 - Model Comparison: KNN | Decision Tree | Naive Bayes**")
st.markdown("*Roll No: su92-bsaim-s23-015*")
st.markdown("---")

if not loaded:
    st.error("⚠️ Models not found! Please run train_models.py first.")
    st.stop()

st.subheader("🧪 Enter Tumor Features")
st.info("Adjust the values to input tumor measurement values.")

col1, col2, col3 = st.columns(3)

inputs = {}
feature_defaults = {
    'mean radius': 14.0, 'mean texture': 19.0, 'mean perimeter': 92.0,
    'mean area': 654.0, 'mean smoothness': 0.096, 'mean compactness': 0.104,
    'mean concavity': 0.089, 'mean concave points': 0.049,
    'mean symmetry': 0.181, 'mean fractal dimension': 0.062
}

selected_features = list(feature_defaults.keys())

for i, feat in enumerate(selected_features):
    col = [col1, col2, col3][i % 3]
    with col:
        default = feature_defaults[feat]
        inputs[feat] = st.number_input(
            feat.title(),
            min_value=0.0,
            max_value=default * 5,
            value=default,
            step=default * 0.01,
            format="%.4f"
        )

from sklearn.datasets import load_breast_cancer
cancer_data = load_breast_cancer()
feature_means = np.mean(cancer_data.data, axis=0)
feature_vector = feature_means.copy()

for i, fname in enumerate(feature_names):
    if fname in inputs:
        feature_vector[i] = inputs[fname]

features_scaled = scaler.transform([feature_vector])

st.markdown("---")
model_choice = st.selectbox("🤖 Select Model for Prediction", ["All Models", "KNN", "Decision Tree", "Naive Bayes"])

if st.button("🔍 Predict", use_container_width=True):

    if model_choice == "All Models":
        st.subheader("📊 Predictions from All Models")
        cols = st.columns(3)
        colors = {'KNN': '#E63946', 'Decision Tree': '#457B9D', 'Naive Bayes': '#2A9D8F'}

        for col, (name, model) in zip(cols, models.items()):
            pred  = model.predict(features_scaled)[0]
            proba = model.predict_proba(features_scaled)[0]
            label = "🟢 Benign" if pred == 1 else "🔴 Malignant"
            color = colors[name]

            with col:
                st.markdown(
                    f"""<div style="background:{color}22; border-left:5px solid {color};
                        padding:15px; border-radius:8px; text-align:center">
                        <h4 style="color:{color}; margin:0">{name}</h4>
                        <h3 style="margin:8px 0">{label}</h3>
                        <p>Benign: <b>{proba[1]*100:.1f}%</b></p>
                        <p>Malignant: <b>{proba[0]*100:.1f}%</b></p>
                    </div>""",
                    unsafe_allow_html=True
                )
    else:
        model = models[model_choice]
        pred  = model.predict(features_scaled)[0]
        proba = model.predict_proba(features_scaled)[0]
        label = "🟢 Benign" if pred == 1 else "🔴 Malignant"
        color = '#2A9D8F' if pred == 1 else '#E63946'

        st.markdown(
            f"""<div style="background:{color}22; border-left:5px solid {color};
                padding:20px; border-radius:8px;">
                <h2 style="color:{color}; margin:0">{label}</h2>
                <p style="margin:8px 0 0 0">Model: {model_choice}</p>
            </div>""",
            unsafe_allow_html=True
        )
        st.subheader("📊 Prediction Probabilities")
        st.write("🟢 **Benign**")
        st.progress(float(proba[1]), text=f"{proba[1]*100:.1f}%")
        st.write("🔴 **Malignant**")
        st.progress(float(proba[0]), text=f"{proba[0]*100:.1f}%")

st.markdown("---")
st.subheader("📈 Model Evaluation & Comparison")

tab1, tab2, tab3, tab4 = st.tabs(["Accuracy", "All Metrics", "Confusion Matrices", "Cross Validation"])

for tab, fname in zip([tab1, tab2, tab3, tab4],
                      ['accuracy_comparison.png', 'metrics_comparison.png',
                       'confusion_matrices.png', 'cv_scores.png']):
    with tab:
        path = os.path.join(PLOTS_PATH, fname)
        if os.path.exists(path):
            st.image(path, use_container_width=True)
        else:
            st.info("Run train_models.py to generate plots.")

st.markdown("---")
st.subheader("📋 Model Performance Summary")
import pandas as pd
summary = pd.DataFrame({
    'Model':     ['KNN', 'Decision Tree', 'Naive Bayes'],
    'Accuracy':  ['96.49%', '92.11%', '92.98%'],
    'Precision': ['95.95%', '95.65%', '94.44%'],
    'Recall':    ['98.61%', '91.67%', '94.44%'],
    'F1-Score':  ['97.26%', '93.62%', '94.44%'],
    'CV Score':  ['96.49%', '91.91%', '92.79%'],
})
st.table(summary)
st.success("🏆 Best Model: KNN with 96.49% Accuracy!")

st.markdown("---")
st.markdown("<p style='text-align:center; color:#888'>Assignment 02 - Model Comparison - su92-bsaim-s23-015</p>", unsafe_allow_html=True)