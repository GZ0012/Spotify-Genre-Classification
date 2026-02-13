 Spotify Genre Classification

A structured machine learning project exploring audio-feature-based music genre classification using Spotify-style acoustic features.
This project compares:
Random Forest
Linear SVM
PCA + Random Forest
PCA + Linear SVM

and evaluates them using:
Accuracy
Multi-class ROC-AUC (OvR)
Confusion Matrix

📁 Project Structure
Spotify-Genre-Classification/
├── data/
│   └── musicData.csv
├── src/genreclf/
│   ├── __init__.py
│   └── data_cleaning.py
├── scripts/
│   ├── train_rf.py
│   ├── train_rf_pca.py
│   ├── train_svm.py
│   ├── train_svm_pca.py
│   ├── run_pca_analysis.py
│   └── visualize/
│       └── plot_confusion_matrix.py
├── outputs/
│   ├── rf/
│   ├── rf_pca/
│   ├── svm/
│   ├── svm_pca/
│   └── pca/
├── requirements.txt
└── README.md

⚙️ Setup
- Create virtual environment
python -m venv .venv
source .venv/bin/activate

- Install dependencies
pip install -r requirements.txt

Data Processing

All data cleaning is handled in:
src/genreclf/data_cleaning.py


Key steps:

Drop non-informative columns:
instance_id
track_name
artist_name
Convert tempo to numeric
Handle missing values
Separate features (X) and target (y)

To audit dataset:
python scripts/data_audit.py

PCA Analysis
To analyze explained variance:
python scripts/run_pca_analysis.py


This:
Applies StandardScaler
Performs PCA
Saves explained variance curve
Computes components needed for 95% variance
Saves results to:
outputs/pca/

Random Forest
Train RF
python scripts/train_rf.py


Outputs:
outputs/rf/


Includes:
metrics.json
confusion_matrix.csv
classes.json
classification_report.json

Train RF + PCA
python scripts/train_rf_pca.py

PCA components are automatically loaded from:
outputs/pca/explained_variance.json

Linear SVM
Train SVM
python scripts/train_svm.py


Uses:
StandardScaler
LinearSVC
Multi-class ROC-AUC (OvR)

Train SVM + PCA
python scripts/train_svm_pca.py

Visualization
To generate confusion matrix plot:
python scripts/visualize/plot_confusion_matrix.py \
  --cm-csv outputs/rf/confusion_matrix.csv \
  --classes-json outputs/rf/classes.json \
  --out-png outputs/rf/confusion_matrix.png

🧪 Experimental Results
🔍 Key Findings

Random Forest consistently outperformed Linear SVM
- Higher Accuracy
- Higher ROC-AUC
- More stable confusion matrix

PCA did NOT improve performance
For both RF and SVM:
- Accuracy slightly decreased
- ROC-AUC slightly decreased

Why PCA Did Not Help
Although PCA captured 95% of total variance:
- PCA preserves variance
- But classification depends on discriminative structure

In this dataset:
- Audio features are already low-dimensional (~25 effective features)
- Tree-based models (Random Forest) naturally handle correlated features
- PCA removes interpretability and weakens feature-specific splits

Therefore:

PCA reduces dimensionality but does not improve class separability in this Spotify dataset.
Why Random Forest Outperformed SVM
Random Forest is better suited because:
- Captures nonlinear relationships
- Handles feature interactions automatically
- Robust to correlated features
- No need for strict feature scaling

Linear SVM:
- Assumes linear separation
- Sensitive to feature scaling
- Struggles with non-linear genre boundaries

Conclusion:

Spotify audio features appear to contain nonlinear structure,
making Random Forest a better modeling choice.

Technologies Used:
- Python
- pandas
- numpy
- scikit-learn
- matplotlib
- PCA
- Random Forest
- Linear SVM

📎 Notes
Random seed: 11680395
Stratified train/test split
Evaluation uses:
Accuracy
Multi-class ROC-AUC (OvR)
Confusion Matrix

Future Improvements:
- Hyperparameter tuning (GridSearchCV)
- Try Gradient Boosting (XGBoost / LightGBM)
- Neural networks
- Feature engineering (tempo binning, key encoding improvements)