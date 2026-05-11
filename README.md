# 🔬 Assignment 02 — Model Comparison

**Roll No:** su92-bsaim-s23-015  
**Subject:** Machine Learning  
**Dataset:** Breast Cancer Classification (CSV/Tabular)

---

## 📌 Overview

This project implements and compares three classification algorithms:

- 🔵 K-Nearest Neighbors (KNN)
- 🟢 Decision Tree
- 🟠 Naive Bayes

---

## 📁 Project Structure

```
assignment02/
├── model/
│   ├── train_models.py
│   └── plots/
│       ├── accuracy_comparison.png
│       ├── metrics_comparison.png
│       ├── confusion_matrices.png
│       └── cv_scores.png
├── ui/
│   └── app.py
├── saved_models/
│   ├── knn.pkl
│   ├── decision_tree.pkl
│   ├── naive_bayes.pkl
│   └── scaler.pkl
├── requirements.txt
└── README.md
```

---

## ⚙️ How to Run

### Step 1: Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Train the models
```bash
cd model
python train_models.py
```

### Step 3: Launch the UI
```bash
cd ui
streamlit run app.py
```

---

## 📊 Results

| Model         | Accuracy | Precision | Recall  | F1-Score | CV Score |
|---------------|----------|-----------|---------|----------|----------|
| **KNN**       | **96.49%** | **95.95%** | **98.61%** | **97.26%** | **96.49%** |
| Decision Tree | 92.11%   | 95.65%    | 91.67%  | 93.62%   | 91.91%   |
| Naive Bayes   | 92.98%   | 94.44%    | 94.44%  | 94.44%   | 92.79%   |

🏆 **Best Model: KNN with 96.49% Accuracy**

---

## 🛠️ Preprocessing Steps

1. **Missing value handling** — filled with column mean
2. **Feature scaling** — StandardScaler normalization
3. **Train/Test split** — 80% train, 20% test (stratified)

---

## 📸 Screenshots

### Accuracy Comparison
![Accuracy Comparison](model/plots/accuracy_comparison.png)

### All Metrics Comparison
![Metrics Comparison](model/plots/metrics_comparison.png)

### Confusion Matrices
![Confusion Matrices](model/plots/confusion_matrices.png)

### Cross Validation Scores
![CV Scores](model/plots/cv_scores.png)

---

## 🔗 Tech Stack

- Python 3.10+
- scikit-learn
- pandas, numpy
- matplotlib, seaborn
- Streamlit (UI)
