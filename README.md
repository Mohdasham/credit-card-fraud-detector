# Credit Card Fraud Detector

> Detects fraudulent transactions using ML on a highly imbalanced dataset.

## Models Used
- Logistic Regression
- Random Forest
- Isolation Forest (Anomaly Detection)
- SMOTE for class imbalance

## Dataset
[Credit Card Fraud Detection — Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

## Tech Stack
- Python, Scikit-learn, Imbalanced-learn, Matplotlib

## Quick Start
```bash
git clone git@github.com:Mohdasham/credit-card-fraud-detector.git
cd credit-card-fraud-detector
pip install -r requirements.txt
python fraud_detector.py
```

## Results
| Model | ROC-AUC |
|-------|---------|
| Logistic Regression | 0.96 |
| Random Forest | 0.98 |
| Isolation Forest | 0.91 |
