"""
Assignment 02: Model Comparison
KNN vs Decision Tree vs Naive Bayes
Dataset: Breast Cancer Classification
Author: su92-bsaim-s23-015
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, classification_report)
import pickle
import os

os.makedirs('plots', exist_ok=True)
os.makedirs('../saved_models', exist_ok=True)

print("=" * 60)
print("   ASSIGNMENT 02: MODEL COMPARISON")
print("   KNN | Decision Tree | Naive Bayes")
print("   Dataset: Breast Cancer Classification")
print("=" * 60)

# ─────────────────────────────────────────────
# 1. Load Dataset
# ─────────────────────────────────────────────
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)

print(f"\n📦 Dataset Shape: {X.shape}")
print(f"🔬 Classes: {list(data.target_names)}")
print(f"\n📊 First 5 rows:\n{X.head()}")

# ─────────────────────────────────────────────
# 2. Preprocessing
# ─────────────────────────────────────────────
print("\n── Preprocessing ──")

# Check missing values
print(f"Missing values: {X.isnull().sum().sum()} total")
X = X.fillna(X.mean())

# Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("✅ StandardScaler normalization applied")

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
print(f"🔀 Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

# ─────────────────────────────────────────────
# 3. Train & Evaluate Models
# ─────────────────────────────────────────────
models = {
    'KNN':           KNeighborsClassifier(n_neighbors=5),
    'Decision Tree': DecisionTreeClassifier(max_depth=5, random_state=42),
    'Naive Bayes':   GaussianNB()
}

results = {}
print("\n── Training Models ──")

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)
    cv   = cross_val_score(model, X_scaled, y, cv=5).mean()

    results[name] = {
        'Accuracy':  round(acc  * 100, 2),
        'Precision': round(prec * 100, 2),
        'Recall':    round(rec  * 100, 2),
        'F1-Score':  round(f1   * 100, 2),
        'CV Score':  round(cv   * 100, 2),
    }

    print(f"\n✅ {name}")
    print(f"   Accuracy : {acc*100:.2f}%")
    print(f"   Precision: {prec*100:.2f}%")
    print(f"   Recall   : {rec*100:.2f}%")
    print(f"   F1-Score : {f1*100:.2f}%")
    print(f"   CV Score : {cv*100:.2f}%")
    print(classification_report(y_test, y_pred, target_names=data.target_names))

# Comparison Table
results_df = pd.DataFrame(results).T
print("\n── Model Comparison Table ──")
print(results_df.to_string())

# ─────────────────────────────────────────────
# 4. Plots
# ─────────────────────────────────────────────
colors = ['#E63946', '#457B9D', '#2A9D8F']

# Plot 1: Accuracy Comparison
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(results_df.index, results_df['Accuracy'], color=colors, width=0.5)
ax.set_title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
ax.set_ylabel('Accuracy (%)')
ax.set_ylim(80, 100)
for bar, val in zip(bars, results_df['Accuracy']):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
            f'{val}%', ha='center', va='bottom', fontweight='bold')
plt.tight_layout()
plt.savefig('plots/accuracy_comparison.png', dpi=150)
plt.close()

# Plot 2: All Metrics Grouped Bar Chart
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
x = np.arange(len(metrics))
width = 0.25
fig, ax = plt.subplots(figsize=(10, 6))
for i, (name, color) in enumerate(zip(results.keys(), colors)):
    vals = [results[name][m] for m in metrics]
    ax.bar(x + i*width, vals, width, label=name, color=color, alpha=0.85)
ax.set_title('All Metrics Comparison', fontsize=14, fontweight='bold')
ax.set_xticks(x + width)
ax.set_xticklabels(metrics)
ax.set_ylabel('Score (%)')
ax.set_ylim(75, 105)
ax.legend()
plt.tight_layout()
plt.savefig('plots/metrics_comparison.png', dpi=150)
plt.close()

# Plot 3: Confusion Matrices
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle('Confusion Matrices', fontsize=14, fontweight='bold')
for ax, (name, model) in zip(axes, models.items()):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=data.target_names,
                yticklabels=data.target_names)
    ax.set_title(name)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
plt.tight_layout()
plt.savefig('plots/confusion_matrices.png', dpi=150)
plt.close()

# Plot 4: Cross Validation Scores
fig, ax = plt.subplots(figsize=(8, 5))
cv_scores = [results[name]['CV Score'] for name in results]
bars = ax.bar(list(results.keys()), cv_scores, color=colors, width=0.5)
ax.set_title('Cross Validation Scores (5-Fold)', fontsize=14, fontweight='bold')
ax.set_ylabel('CV Score (%)')
ax.set_ylim(80, 100)
for bar, val in zip(bars, cv_scores):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
            f'{val}%', ha='center', va='bottom', fontweight='bold')
plt.tight_layout()
plt.savefig('plots/cv_scores.png', dpi=150)
plt.close()

print("\n📊 All plots saved to plots/")

# ─────────────────────────────────────────────
# 5. Save Models & Scaler
# ─────────────────────────────────────────────
for name, model in models.items():
    fname = name.lower().replace(' ', '_')
    with open(f'../saved_models/{fname}.pkl', 'wb') as f:
        pickle.dump(model, f)

with open('../saved_models/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

with open('../saved_models/feature_names.pkl', 'wb') as f:
    pickle.dump(list(X.columns), f)

print("💾 Models and scaler saved!")
print("\n✅ Training complete!")
