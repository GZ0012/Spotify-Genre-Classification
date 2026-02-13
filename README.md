# 🎵 Spotify Genre Classification

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-orange.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A structured machine learning project exploring audio-feature-based music genre classification. This project benchmarks **Random Forest** and **Linear SVM**, evaluating them with and without **PCA** dimensionality reduction.

---

## 📌 Project Overview

The goal is to classify tracks into their respective genres using Spotify's acoustic features (e.g., *acousticness, danceability, energy, tempo*).

### 🔬 Core Comparisons
* **Random Forest (RF)** vs. **Linear SVM**
* **Raw Features** vs. **PCA-Reduced Features**

### 📊 Evaluation Metrics
* **Accuracy** & **Multi-class ROC-AUC (OvR)**
* **Confusion Matrix** (Heatmap Visualization)

---

## 📁 Project Structure

```text
Spotify-Genre-Classification/
├── data/                  # Dataset (musicData.csv)
├── src/genreclf/          # Source code for data cleaning
├── scripts/               # Execution scripts
│   ├── train_rf.py        # Random Forest training
│   ├── train_svm.py       # Linear SVM training
│   ├── run_pca_analysis.py# PCA variance analysis
│   └── visualize/         # Confusion matrix plotting
├── outputs/               # Metrics, CSVs, and PNG plots
├── requirements.txt       # Dependencies
└── README.md


1. Environment Configuration
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

2. PCA Analysis
Run this to determine the optimal number of components for 95% variance:
python scripts/run_pca_analysis.py

3. Model Training & Visualization
Example for training the Random Forest model:
# Train the model and save metrics
python scripts/train_rf.py

# Generate the confusion matrix plot
python scripts/visualize/plot_confusion_matrix.py \
  --cm-csv outputs/rf/confusion_matrix.csv \
  --classes-json outputs/rf/classes.json \
  --out-png outputs/rf/confusion_matrix.png

Key Findings:
- Model Performance: Random Forest consistently outperforms Linear SVM. This suggests the decision boundaries for music genres are non-linear and rely on complex feature interactions.
- The PCA Impact: PCA did not improve performance. In this dataset, the 25+ audio features are already relatively low-dimensional; reducing them further leads to a loss of discriminative information.
- Robustness: RF handles the varied scales of features (e.g., Tempo vs. Speechiness) more effectively than SVM without requiring hyper-precise scaling.

Technologies:
- Logic: Python, Pandas, NumPy
- Machine Learning: Scikit-learn
- Visualization: Matplotlib, Seaborn


Future Roadmap
[ ] Implement Hyperparameter Tuning (GridSearchCV/Optuna).
[ ] Test Gradient Boosting models (XGBoost / LightGBM).
[ ] Explore Feature Engineering (e.g., tempo binning or key encoding).