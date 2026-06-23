import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, precision_recall_curve, roc_auc_score
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt

#Generate synthetic credit card data
np.random.seed(42)
n_normal = 10000
n_fraud = 200  # Only 2% fraud = realistic!

normal_data = np.random.randn(n_normal, 28)
fraud_data = np.random.randn(n_fraud, 28) + 2  # Slightly different distribution

X = np.vstack([normal_data, fraud_data])
y = np.array([0] * n_normal + [1] * n_fraud)

#Add meaningful features
df = pd.DataFrame(X, columns=[f'V{i}' for i in range(1, 29)])
df['Amount'] = np.abs(np.random.exponential(100, len(df)))
df['Time'] = np.random.uniform(0, 172800, len(df))
df['Class'] = y

print(f"Dataset: {len(df)} transactions")
print(f"Fraud rate: {y.mean()*100:.1f}%")
print(f"Normal: {(y==0).sum()}, Fraud: {(y==1).sum()}")

X_data = df.drop('Class', axis=1)
y_data = df['Class']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_data)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_data, test_size=0.2, stratify=y_data, random_state=42
)

#Apply SMOTE to balance training data
sm = SMOTE(random_state=42)
X_train_sm, y_train_sm = sm.fit_resample(X_train, y_train)
print(f"\nAfter SMOTE — Normal: {(y_train_sm==0).sum()}, Fraud: {(y_train_sm==1).sum()}")


lr = LogisticRegression(max_iter=1000)
lr.fit(X_train_sm, y_train_sm)
lr_preds = lr.predict(X_test)
lr_proba = lr.predict_proba(X_test)[:, 1]


rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train_sm, y_train_sm)
rf_preds = rf.predict(X_test)
rf_proba = rf.predict_proba(X_test)[:, 1]


iso = IsolationForest(contamination=0.02, random_state=42)
iso.fit(X_train)
iso_preds = iso.predict(X_test)
iso_preds = (iso_preds == -1).astype(int)

print("\n Logistic Regression:")
print(classification_report(y_test, lr_preds, target_names=['Normal', 'Fraud']))
print(f"ROC-AUC: {roc_auc_score(y_test, lr_proba):.4f}")

print("\n Random Forest:")
print(classification_report(y_test, rf_preds, target_names=['Normal', 'Fraud']))
print(f"ROC-AUC: {roc_auc_score(y_test, rf_proba):.4f}")

print("\n Isolation Forest (Anomaly Detection):")
print(classification_report(y_test, iso_preds, target_names=['Normal', 'Fraud']))

# Precision-Recall Curve (better than ROC for imbalanced)
precision, recall, _ = precision_recall_curve(y_test, rf_proba)
plt.figure(figsize=(8, 6))
plt.plot(recall, precision, label='Random Forest')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve — Fraud Detection')
plt.legend()
plt.savefig('precision_recall.png', dpi=100)
print("\n PR curve saved!")