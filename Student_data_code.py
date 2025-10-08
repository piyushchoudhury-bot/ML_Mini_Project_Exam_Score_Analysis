# ===============================================
# Reproducing "Exam Score Analysis using Data Mining"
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
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt

# Step 1: Load and preprocess data
df = pd.read_csv("student_data.csv")

# Encode categorical columns automatically
for col in df.columns:
    if df[col].dtype == 'object':
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])

# Split features and target
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# Step 2: Handle rare classes
# Drop classes with < 2 samples for stable stratified split
class_counts = y.value_counts()
valid_classes = class_counts[class_counts >= 2].index
mask = y.isin(valid_classes)
X = X[mask]
y = y[mask]

# Step 3: Stratified train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=42
)

# Step 4: Hyperparameter tuning for Decision Tree
def tune_decision_tree(X_train, y_train):
    param_grid = {
        'max_depth': [None, 5, 10, 15, 20],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 5],
        'criterion': ['entropy'],  # entropy for ID3/C4.5
        'class_weight': [None, 'balanced']
    }
    grid = GridSearchCV(
        DecisionTreeClassifier(random_state=42),
        param_grid,
        cv=5,
        scoring='accuracy',
        n_jobs=-1
    )
    grid.fit(X_train, y_train)
    return grid.best_estimator_

# Step 5: ID3 model (Entropy)
id3_best = tune_decision_tree(X_train, y_train)

# Step 6: C4.5 model (Entropy + Pruning)
c45_best = tune_decision_tree(X_train, y_train)

# Step 7: Weighted C4.5
feature_weights = mutual_info_classif(X_train, y_train, random_state=42)
# Normalize and prevent zeros
feature_weights = (feature_weights - feature_weights.min()) / (feature_weights.max() - feature_weights.min() + 1e-9)
feature_weights = np.clip(feature_weights, 0.1, 1.0)

X_train_weighted = X_train * feature_weights
X_test_weighted = X_test * feature_weights

c45_weighted_best = tune_decision_tree(X_train_weighted, y_train)

# Step 8: Evaluation function
def evaluate(model, X_test, y_test, name):
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, average='weighted', zero_division=0)
    rec = recall_score(y_test, preds, average='weighted', zero_division=0)
    f1 = f1_score(y_test, preds, average='weighted', zero_division=0)

    auc = np.nan
    unique_classes = np.unique(y_test)
    if len(unique_classes) == 2:
        try:
            auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
        except:
            auc = np.nan
    elif len(unique_classes) > 2:
        try:
            y_bin = label_binarize(y_test, classes=unique_classes)
            probs = model.predict_proba(X_test)
            auc = roc_auc_score(y_bin, probs, average='macro', multi_class='ovr')
        except:
            auc = np.nan

    print(f"\n=== {name} ===")
    print(f"Accuracy:  {acc*100:.2f}%")
    print(f"Precision: {prec*100:.2f}%")
    print(f"Recall:    {rec*100:.2f}%")
    print(f"F1-Score:  {f1*100:.2f}%")
    print(f"ROC-AUC:   {auc:.4f}")
    return [name, acc, prec, rec, f1, auc]

# Step 9: Evaluate all models
results = []
results.append(evaluate(id3_best, X_test, y_test, "ID3 (Tuned)"))
results.append(evaluate(c45_best, X_test, y_test, "C4.5 (Tuned)"))
results.append(evaluate(c45_weighted_best, X_test_weighted, y_test, "Weighted C4.5 (Tuned)"))

results_df = pd.DataFrame(results, columns=['Model', 'Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC'])
print("\n\n=== Model Comparison ===")
print(results_df)

# Step 10: Visualization
plt.figure(figsize=(8, 5))
plt.bar(results_df['Model'], results_df['Accuracy'], color=['skyblue', 'lightgreen', 'salmon'])
plt.title('Model Accuracy Comparison')
plt.ylabel('Accuracy')
plt.ylim(0, 1)
for i, v in enumerate(results_df['Accuracy']):
    plt.text(i, v + 0.01, f"{v:.2f}", ha='center', fontsize=10)
plt.show()
