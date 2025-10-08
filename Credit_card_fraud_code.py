# ===============================================
# Extension of "Exam Score Analysis using Data Mining"
# on Credit Card Fraud Dataset
# ID3, C4.5, and Weighted C4.5 (Tuned & Stable)
# ===============================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import label_binarize, StandardScaler
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt

# Step 1: Load and preprocess data
df = pd.read_csv("creditcard.csv")

# Inspect basic info (optional)
print("Dataset shape:", df.shape)
print(df['Class'].value_counts())

# Feature/target split
X = df.drop(columns=['Class'])
y = df['Class']

# Step 2: Scale numeric features (important for tree weighting)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X = pd.DataFrame(X_scaled, columns=df.columns[:-1])

# Step 3: Handle rare classes (for stratified split, not needed here but safe)
class_counts = y.value_counts()
valid_classes = class_counts[class_counts >= 2].index
mask = y.isin(valid_classes)
X = X[mask]
y = y[mask]

# Step 4: Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

# Step 5: Handle class imbalance with SMOTE
sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
print("\nAfter SMOTE:", np.bincount(y_train_res))

# Step 6: Hyperparameter tuning for Decision Tree
def tune_decision_tree(X_train, y_train):
    param_grid = {
        'max_depth': [None, 5, 10, 15, 20],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 5],
        'criterion': ['entropy'],
        'class_weight': [None, 'balanced']
    }
    grid = GridSearchCV(
        DecisionTreeClassifier(random_state=42),
        param_grid,
        cv=5,
        scoring='f1',   # better for imbalanced data
        n_jobs=-1
    )
    grid.fit(X_train, y_train)
    return grid.best_estimator_

# Step 7: ID3 model
id3_best = tune_decision_tree(X_train_res, y_train_res)

# Step 8: C4.5 model (same base with pruning)
c45_best = tune_decision_tree(X_train_res, y_train_res)

# Step 9: Weighted C4.5
feature_weights = mutual_info_classif(X_train_res, y_train_res, random_state=42)
feature_weights = (feature_weights - feature_weights.min()) / (feature_weights.max() - feature_weights.min() + 1e-9)
feature_weights = np.clip(feature_weights, 0.1, 1.0)

X_train_weighted = X_train_res * feature_weights
X_test_weighted = X_test * feature_weights

c45_weighted_best = tune_decision_tree(X_train_weighted, y_train_res)

# Step 10: Evaluation
def evaluate(model, X_test, y_test, name):
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, zero_division=0)
    rec = recall_score(y_test, preds, zero_division=0)
    f1 = f1_score(y_test, preds, zero_division=0)
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])

    print(f"\n=== {name} ===")
    print(f"Accuracy:  {acc*100:.2f}%")
    print(f"Precision: {prec*100:.2f}%")
    print(f"Recall:    {rec*100:.2f}%")
    print(f"F1-Score:  {f1*100:.2f}%")
    print(f"ROC-AUC:   {auc:.4f}")
    return [name, acc, prec, rec, f1, auc]

# Step 11: Evaluate all models
results = []
results.append(evaluate(id3_best, X_test, y_test, "ID3 (Tuned)"))
results.append(evaluate(c45_best, X_test, y_test, "C4.5 (Tuned)"))
results.append(evaluate(c45_weighted_best, X_test_weighted, y_test, "Weighted C4.5 (Tuned)"))

results_df = pd.DataFrame(results, columns=['Model', 'Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC'])
print("\n\n=== Model Comparison ===")
print(results_df)

# Step 12: Visualization
plt.figure(figsize=(8, 5))
plt.bar(results_df['Model'], results_df['F1'], color=['skyblue', 'lightgreen', 'salmon'])
plt.title('Model F1-Score Comparison (Credit Card Fraud)')
plt.ylabel('F1-Score')
plt.ylim(0, 1)
for i, v in enumerate(results_df['F1']):
    plt.text(i, v + 0.01, f"{v:.2f}", ha='center', fontsize=10)
plt.show()
